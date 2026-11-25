"""
Routines for object detection and photometry.
"""

import os, shutil, tempfile, shlex
import numpy as np

from astropy.wcs import WCS
from astropy.io import fits
from astropy.stats import mad_std, sigma_clipped_stats
from astropy.table import Table

import warnings
from astropy.wcs import FITSFixedWarning

# warnings.simplefilter(action='ignore', category=FITSFixedWarning)
# warnings.simplefilter(action='ignore', category=FutureWarning)

try:
    import sep_x as sep
except ImportError:
    import sep
import photutils
import photutils.background
import photutils.aperture
import photutils.segmentation
import photutils.detection
from astropy.utils import minversion

# photutils 3.0 renamed a number of arguments, attributes and table columns;
# old names still work there, with deprecation warnings, until 4.0.
_PHOTUTILS_3 = minversion(photutils, '3.0')
if _PHOTUTILS_3:
    _PU_NPIXELS, _PU_NLEVELS = 'n_pixels', 'n_levels'
    _PU_XCENTROID, _PU_YCENTROID = 'x_centroid', 'y_centroid'
    _PU_SEMIMAJOR, _PU_SEMIMINOR = 'semimajor_axis', 'semiminor_axis'
else:
    _PU_NPIXELS, _PU_NLEVELS = 'npixels', 'nlevels'
    _PU_XCENTROID, _PU_YCENTROID = 'xcentroid', 'ycentroid'
    _PU_SEMIMAJOR, _PU_SEMIMINOR = 'semimajor_sigma', 'semiminor_sigma'

# Put these to common namespace
from .photometry_model import match, make_sn_model, get_detection_limit_sn, format_color_term
from .photometry_measure import measure_objects, _is_callable_fwhm, _fwhm_median, _get_sep_psf

# _HAS_SEP_OPTIMAL is True when sep-x is installed, and then all features of
# its latest version are assumed; with plain SEP only its basic API is used.
from .photometry_measure import measure_objects_sep, _HAS_SEP_OPTIMAL

# Detection kernel sigma as a fraction of the PSF sigma when it follows a known
# FWHM in get_objects_sep(): near-matched-filter completeness for faint stars,
# while pairs ~1.2 FWHM apart are still resolved (they merge at 1.0).
_DETECT_KERNEL_FWHM_FRACTION = 0.8

# minnthresh='auto' in get_objects_sep(): pixels above the per-pixel threshold
# required beyond a single sharp pixel plus this many sigma of the noise-only
# (binomial) count in the footprint.
_MINNTHRESH_AUTO_NSIGMA = 2.0

from .photometry_background import (
    get_background,
    get_background_percentile,
    get_background_morphology,
    estimate_background_rms_percentile,
    estimate_background_rms_local,
)

try:
    import cv2

    # Much faster dilation
    dilate = lambda image, mask: cv2.dilate(image.astype(np.uint8), mask).astype(bool)
except:
    from scipy.signal import fftconvolve

    dilate = lambda image, mask: fftconvolve(image, mask, mode='same') > 0.9

from . import utils


def make_kernel(r0=1.0, ext=1.0):
    x, y = np.mgrid[
        np.floor(-ext * r0) : np.ceil(ext * r0 + 1),
        np.floor(-ext * r0) : np.ceil(ext * r0 + 1),
    ]
    r = np.hypot(x, y)
    image = np.exp(-(r**2) / 2 / r0**2)

    return image


def _detection_noise_factor(kernel=None, psf=None, shape=None):
    """Noise of the detection image relative to the per-pixel one.

    ``sqrt(sum(k**2)) / sum(k) = 1 / sqrt(n_eff)`` for the detection filter
    *kernel*, or for the PSF stamp at the image center when *psf* (PSF-matched
    detection) is given; 1 without filtering.
    """
    if psf is not None:
        if isinstance(psf, dict):
            from .psf import get_psf_stamp

            y0, x0 = (np.asarray(shape) - 1) / 2 if shape is not None else (0, 0)
            kernel = get_psf_stamp(psf, x=x0, y=y0, normalize=True)
        else:
            # sep.PSF: no stamp access, use the Gaussian of the same FWHM
            kernel = make_kernel(psf.fwhm / 2.3548, ext=3.0)
    if kernel is None:
        return 1.0

    kernel = np.asarray(kernel, dtype=float)
    ksum = np.sum(kernel)
    if not np.isfinite(ksum) or ksum <= 0:
        return 1.0

    return float(min(1.0, np.sqrt(np.sum(kernel**2)) / ksum))


def _minnthresh_auto(npix, thresh_pixel, nsigma=_MINNTHRESH_AUTO_NSIGMA):
    """Per-object pixel count above *thresh_pixel* (sigma) not explained by noise.

    A single sharp pixel plus ``Binomial(npix - 1, p)`` noise pixels above the
    threshold, ``p = P(z > thresh_pixel)``: the required count exceeds its mean
    by *nsigma* standard deviations.
    """
    from scipy.special import ndtr

    p = ndtr(-thresh_pixel)
    n = np.maximum(np.asarray(npix, dtype=float) - 1, 0)
    limit = 1 + n * p + nsigma * np.sqrt(n * p * (1 - p))

    return np.floor(limit).astype(int) + 1


def _count_footprint_pixels(image, err, segm, nobj, thresh):
    """Number of pixels with ``image > thresh * err`` in each segmentation label 1..nobj."""
    good = image > thresh * err
    good &= segm > 0

    return np.bincount(segm[good], minlength=nobj + 1)[1 : nobj + 1]


def estimate_fwhm(values, *, good=None, fwhm_range=(1.0, 20.0), min_candidates=5):
    """Robust global FWHM estimate from per-object FWHM measurements.

    Uses a sliding-window mode estimator (narrowest quartile interval) that is
    resistant to outliers from galaxies, blends, and non-Gaussian tails.

    Parameters
    ----------
    values : array-like
        1-D array of per-object FWHM values in pixels.
    good : array-like of bool, optional
        Boolean mask, True = use this object. The caller is responsible for
        applying any S/N, flag, or ellipticity cuts before calling, or
        encoding them in this mask.
    fwhm_range : tuple of float
        Hard clip range ``(lo, hi)`` in pixels. Values outside this range
        are excluded before the mode calculation.
    min_candidates : int
        Minimum number of surviving candidates required.

    Returns
    -------
    float
        Scalar FWHM estimate in pixels, or ``np.nan`` on failure.
    """

    values = np.asarray(values, dtype=float).ravel()
    mask = np.isfinite(values)

    if good is not None:
        mask &= np.asarray(good, dtype=bool).ravel()

    mask &= (values >= fwhm_range[0]) & (values < fwhm_range[1])

    f = np.sort(values[mask])

    if len(f) < min_candidates:
        return np.nan

    if len(f) == 1:
        return float(f[0])

    # Sliding-window mode: find the narrowest interval spanning n//4 objects
    nw = max(len(f) // 4, 1)
    widths = f[nw:] - f[:-nw]
    i = int(np.argmin(widths))

    return float(0.5 * (f[i] + f[i + nw]))


def _weighted_median(values, weights):
    """Weighted median of *values* using *weights*.

    Both arrays must already be filtered to finite, positive entries.
    Returns ``np.nan`` if fewer than 2 values survive.
    """
    if len(values) < 2 or not np.any(weights > 0):
        return np.nan
    idx = np.argsort(values)
    cumw = np.cumsum(weights[idx])
    cumw /= cumw[-1]
    return float(values[idx[np.searchsorted(cumw, 0.5)]])


def _poly_terms(order):
    """Yield 2-D polynomial term exponents ``(i, j)`` with ``i + j <= order``,
    ``j`` varying fastest. Shared by :func:`_fit_spatial_fwhm` (design matrix)
    and :class:`FWHMMap` (evaluation) so the two always agree."""
    for i in range(order + 1):
        for j in range(order + 1 - i):
            yield i, j


class FWHMMap:
    """Position-dependent FWHM estimator backed by a 2-D polynomial.

    Produced by :func:`estimate_fwhm_from_objects` when ``spatial_order >= 1``.
    Coordinates are normalised internally to roughly ``[-1, 1]`` for numerical
    stability.

    Instances are callable: ``fwhm_map(x, y)`` returns FWHM in pixels at the
    requested pixel coordinates (``x``, ``y`` may be scalars or broadcastable
    arrays; the result has the broadcast shape). Instances are also
    convertible via ``float(fwhm_map)`` to the scalar median summary, so they
    can be dropped into APIs that still expect a single number.

    Attributes
    ----------
    coeffs : ndarray
        Flat array of polynomial coefficients, ordered by
        ``(i, j)`` with ``i + j <= order`` and ``j`` varied fastest.
    order : int
        Polynomial order.
    x0, y0, sx, sy : float
        Coordinate normalisation: ``xn = (x - x0) / sx``.
    median : float
        Representative scalar FWHM (median of the fitted surface over the
        good candidates). Used by ``float(self)``.
    n_used : int
        Number of candidates retained after sigma-clipping.
    fwhm_range : tuple of float
        Output clipping range in pixels.
    """

    __slots__ = (
        'coeffs',
        'order',
        'x0',
        'y0',
        'sx',
        'sy',
        'median',
        'n_used',
        'fwhm_range',
    )

    def __init__(self, coeffs, order, x0, y0, sx, sy, median, n_used, fwhm_range):
        self.coeffs = np.asarray(coeffs, dtype=float).ravel()
        self.order = int(order)
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.sx = float(sx)
        self.sy = float(sy)
        self.median = float(median)
        self.n_used = int(n_used)
        self.fwhm_range = (float(fwhm_range[0]), float(fwhm_range[1]))

    def __call__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        xn = (x - self.x0) / self.sx
        yn = (y - self.y0) / self.sy
        shape = np.broadcast_shapes(xn.shape, yn.shape)
        xn = np.broadcast_to(xn, shape)
        yn = np.broadcast_to(yn, shape)
        out = np.zeros(shape, dtype=float)
        for k, (i, j) in enumerate(_poly_terms(self.order)):
            out = out + self.coeffs[k] * (xn**i) * (yn**j)
        return np.clip(out, self.fwhm_range[0], self.fwhm_range[1])

    def __float__(self):
        return self.median

    def __repr__(self):
        return "FWHMMap(order=%d, median=%.3f, n_used=%d)" % (self.order, self.median, self.n_used)


def _fit_spatial_fwhm(
    values,
    x,
    y,
    good,
    *,
    order,
    fwhm_range,
    image_shape=None,
    clip_sigma=3.0,
    clip_iters=2,
    log=None,
):
    """Fit a 2-D polynomial to per-object FWHM with sigma-clipping.

    Returns a :class:`FWHMMap` on success, or ``None`` when fewer than
    ``3 * nterms`` candidates survive (so callers can fall back to the scalar
    path).
    """
    _log = log or (lambda *a, **k: None)
    values = np.asarray(values, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    good = np.asarray(good, dtype=bool)
    good = good & np.isfinite(values) & np.isfinite(x) & np.isfinite(y)
    good = good & (values >= fwhm_range[0]) & (values < fwhm_range[1])

    nterms = (order + 1) * (order + 2) // 2
    if good.sum() < 3 * nterms:
        _log(
            "Spatial FWHM fit: only %d candidates for %d terms — "
            "falling back to scalar" % (int(good.sum()), nterms)
        )
        return None

    # Work on the candidate subset only
    vals = values[good]
    xg = x[good]
    yg = y[good]

    # Coordinate normalisation
    if image_shape is not None:
        H, W = image_shape[:2]
        x0 = 0.5 * float(W)
        y0 = 0.5 * float(H)
        sx = max(0.5 * float(W), 1.0)
        sy = max(0.5 * float(H), 1.0)
    else:
        x0 = 0.5 * (xg.min() + xg.max())
        y0 = 0.5 * (yg.min() + yg.max())
        sx = max(0.5 * (xg.max() - xg.min()), 1.0)
        sy = max(0.5 * (yg.max() - yg.min()), 1.0)

    xn = (xg - x0) / sx
    yn = (yg - y0) / sy

    D = np.column_stack([(xn**i) * (yn**j) for i, j in _poly_terms(order)])

    mask = np.ones(len(vals), dtype=bool)
    coeffs = None
    # Some numpy/BLAS builds emit spurious fp warnings from matmul even on
    # well-formed inputs; suppress them for the fit's own arithmetic.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        for it in range(max(clip_iters, 1)):
            if mask.sum() < nterms:
                break
            coeffs, *_ = np.linalg.lstsq(D[mask], vals[mask], rcond=None)
            resid = vals[mask] - D[mask] @ coeffs
            if it == clip_iters - 1:
                break
            sig = mad_std(resid, ignore_nan=True)
            if not np.isfinite(sig) or sig == 0:
                break
            idx = np.flatnonzero(mask)
            mask = np.zeros_like(mask)
            mask[idx[np.abs(resid) < clip_sigma * sig]] = True

        if coeffs is None:
            return None

        n_used = int(mask.sum())
        if n_used == 0:
            return None
        fit_vals = np.clip(D[mask] @ coeffs, fwhm_range[0], fwhm_range[1])
    median = float(np.nanmedian(fit_vals))
    if not np.isfinite(median):
        return None

    return FWHMMap(
        coeffs=coeffs,
        order=order,
        x0=x0,
        y0=y0,
        sx=sx,
        sy=sy,
        median=median,
        n_used=n_used,
        fwhm_range=fwhm_range,
    )


def _fwhm_value_candidates(obj, names, a=None, b=None):
    """Per-object FWHM proxies available in a detection table, in priority
    order: half-light radius (most stable), then FWHM column, then second
    moments. Returns a list of ``(source_name, values)`` pairs.

    For a Gaussian profile ``FWHM = 2 * R_half``. This slightly
    underestimates for Moffat profiles but the mode estimator naturally
    centres on the stellar peak, compensating for the conversion factor
    difference.
    """
    candidates = []

    fr_col = (
        'flux_radius'
        if 'flux_radius' in names
        else 'FLUX_RADIUS'
        if 'FLUX_RADIUS' in names
        else None
    )
    if fr_col is not None:
        candidates.append(('flux_radius', 2.0 * np.asarray(obj[fr_col], dtype=float)))

    if 'fwhm' in names:
        candidates.append(('fwhm', np.asarray(obj['fwhm'], dtype=float)))
    elif 'FWHM_IMAGE' in names:
        candidates.append(('FWHM_IMAGE', np.asarray(obj['FWHM_IMAGE'], dtype=float)))
    elif a is not None and b is not None:
        candidates.append(('moments', 2.0 * np.sqrt(np.log(2) * (a**2 + b**2))))

    return candidates


def _estimate_fwhm_with_guard(values, good, ab, fwhm_range, min_candidates, log, label):
    """Robust mode FWHM with the ``a*b``-weighted-median contamination guard.

    The weighted median replaces the mode when it exceeds it by more than
    10% — the signature of the mode being biased low by sub-stellar
    contaminants (cosmic rays, hot pixels).

    Returns ``(estimate, mode_ok)`` where ``mode_ok`` tells whether the mode
    estimation itself succeeded, so callers may fall back to another FWHM
    proxy otherwise. ``estimate`` may be NaN when nothing usable survives.
    """
    mode = estimate_fwhm(values, good=good, fwhm_range=fwhm_range, min_candidates=min_candidates)

    if ab is not None:
        valid = good & np.isfinite(values) & (values >= fwhm_range[0]) & (values < fwhm_range[1])
        weighted = _weighted_median(values[valid], ab[valid])
    else:
        weighted = np.nan

    if np.isfinite(mode) and np.isfinite(weighted):
        ratio = weighted / mode
        if ratio > 1.1:
            log(
                "FWHM (%s): mode=%.2f, ab-weighted median=%.2f (ratio %.2f) "
                "— mode likely biased by sub-stellar objects, using weighted median"
                % (label, mode, weighted, ratio)
            )
            return weighted, True
        log(
            "FWHM (%s): mode=%.2f, ab-weighted median=%.2f (ratio %.2f) — consistent"
            % (label, mode, weighted, ratio)
        )
        return mode, True

    if np.isfinite(mode):
        log("FWHM (%s): mode=%.2f" % (label, mode))
        return mode, True

    if np.isfinite(weighted):
        log(
            "FWHM (%s): mode estimation failed (too few candidates), "
            "falling back to ab-weighted median %.2f" % (label, weighted)
        )
    else:
        log("FWHM (%s): estimation failed — no usable candidates" % label)

    return weighted, False


def estimate_fwhm_from_objects(
    obj,
    *,
    snr_min=10.0,
    max_ellipticity=0.3,
    use_flags=True,
    fwhm_range=(1.0, 20.0),
    min_candidates=5,
    spatial_order=0,
    xy_cols=('x', 'y'),
    image_shape=None,
    verbose=False,
):
    """Estimate global FWHM from an object table (SEP or SExtractor).

    Extracts per-object FWHM values and builds a quality mask from the
    available catalog columns, then delegates to :func:`estimate_fwhm`.

    When a ``flux_radius`` column is present (half-light radius, as
    produced by :func:`get_objects_sep`), it is converted to an
    equivalent Gaussian FWHM via ``FWHM = 2 * flux_radius`` and used
    as the primary estimator.  Half-light radii are 2--3× more stable
    than SEP's Gaussian-core FWHM (relative IQR ~0.2 vs ~0.7) and far
    less susceptible to bias from sub-stellar contaminants, because the
    measurement integrates flux over many pixels rather than fitting a
    slope to a handful of core pixels.

    When ``flux_radius`` is not available, the function falls back to
    the ``fwhm`` / ``FWHM_IMAGE`` column or moment-derived FWHM,
    and applies an ``a*b``-weighted median correction if the mode
    appears biased (weighted median exceeds mode by > 10 %).

    Parameters
    ----------
    obj : `~astropy.table.Table` or structured ndarray
        Detection results. Recognized columns (checked in priority order):
        ``flux_radius`` (half-light radius), ``fwhm``, ``FWHM_IMAGE``,
        or derived from ``a``/``b`` (``A_IMAGE``/``B_IMAGE``) moments.
    snr_min : float or None
        Minimum S/N for candidate selection (via ``magerr``).
        Set to None to disable.
    max_ellipticity : float or None
        Maximum ellipticity ``1 - b/a``. Set to None to disable.
        If the median ellipticity of the candidates passing the S/N and
        flag cuts exceeds this value — the signature of an elongated
        PSF (trailed image, strong aberrations) where a fixed roundness
        cut would reject real stars and keep mostly round contaminants —
        the cut is replaced by an adaptive window around the population
        median ellipticity.
    use_flags : bool
        If True, reject objects with nonzero flags.
    fwhm_range : tuple of float
        Passed through to :func:`estimate_fwhm`.
    min_candidates : int
        Passed through to :func:`estimate_fwhm`.
    spatial_order : int
        Polynomial order for a position-dependent FWHM model. ``0`` (default)
        preserves the historical behaviour and returns a scalar. ``>=1``
        attempts to fit a 2-D polynomial ``FWHM(x, y)`` to the per-object
        values and returns a :class:`FWHMMap` callable. The fit uses the same
        anti-contamination guard as the scalar path: candidates are windowed
        to 0.5--2 times the guarded scalar estimate before the sigma-clipped
        fit, so sub-stellar spikes and extended sources cannot pull the
        surface. If too few candidates survive the quality cuts for the
        requested order, the function falls back to the scalar path.
    xy_cols : tuple of str
        Column names used for pixel coordinates when ``spatial_order >= 1``.
        Defaults to ``('x', 'y')`` (SEP-style). Use ``('X_IMAGE', 'Y_IMAGE')``
        for SExtractor output. Falls back to the scalar path if either column
        is missing.
    image_shape : tuple of int, optional
        ``(H, W)`` image shape used to normalise pixel coordinates to roughly
        ``[-1, 1]`` when ``spatial_order >= 1``. If not provided, the min/max
        of the candidate coordinates are used.
    verbose : bool or callable
        If True, log diagnostic information about the estimation.

    Returns
    -------
    float or FWHMMap
        Scalar FWHM in pixels when ``spatial_order == 0``. A :class:`FWHMMap`
        callable otherwise, or a scalar on fallback. Returns ``np.nan`` if no
        usable candidates survive.
    """

    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    names = obj.dtype.names if hasattr(obj, 'dtype') else obj.colnames

    # --- Extract shape columns for ab-weighting (if available) ---
    ab = None
    a = b = None
    if 'a' in names and 'b' in names:
        a = np.asarray(obj['a'], dtype=float)
        b = np.asarray(obj['b'], dtype=float)
        ab = a * b
    elif 'A_IMAGE' in names and 'B_IMAGE' in names:
        a = np.asarray(obj['A_IMAGE'], dtype=float)
        b = np.asarray(obj['B_IMAGE'], dtype=float)
        ab = a * b

    # --- Build quality mask ---
    good = np.ones(len(obj), dtype=bool)

    if snr_min is not None:
        if 'magerr' in names:
            good &= np.isfinite(obj['magerr']) & (obj['magerr'] < 1.0 / snr_min)
            good &= np.asarray(obj['magerr'], dtype=float) > 0
        elif 'MAGERR_APER' in names:
            magerr = np.asarray(obj['MAGERR_APER'], dtype=float)
            if magerr.ndim > 1:
                magerr = magerr[:, 0]
            good &= np.isfinite(magerr) & (magerr < 1.0 / snr_min) & (magerr > 0)

    if use_flags:
        if 'flags' in names:
            good &= np.asarray(obj['flags']) == 0
        elif 'flag' in names:
            good &= np.asarray(obj['flag']) == 0
        elif 'FLAGS' in names:
            good &= np.asarray(obj['FLAGS']) == 0

    # Ellipticity handling comes after the flag cut so that flagged
    # detections (e.g. cosmics, which are often round) do not distort the
    # median-ellipticity regime decision below.
    if max_ellipticity is not None and a is not None:
        with np.errstate(invalid='ignore', divide='ignore'):
            ell = np.where(a > 0, 1.0 - b / a, np.nan)
        sel = good & np.isfinite(ell)
        med_ell = np.median(ell[sel]) if np.any(sel) else np.nan

        if np.isfinite(med_ell) and med_ell >= max_ellipticity:
            # The typical quality candidate is more elongated than the
            # roundness cut allows — elongated PSF (trailed image, strong
            # aberrations). A fixed cut would reject real stars and keep
            # mostly round contaminants (noise spikes, cosmics), so select
            # a window around the population ellipticity instead.
            mad_ell = 1.48 * np.median(np.abs(ell[sel] - med_ell))
            margin = max(3.0 * mad_ell, 0.15)
            lo, hi = med_ell - margin, min(med_ell + margin, 0.95)
            log(
                "Median candidate ellipticity %.2f exceeds max_ellipticity=%.2f "
                "— sources appear elongated (trailed image?), keeping "
                "ellipticity range %.2f..%.2f instead" % (med_ell, max_ellipticity, lo, hi)
            )
            good &= np.isfinite(ell) & (ell >= lo) & (ell <= hi)
        else:
            with np.errstate(invalid='ignore'):
                good &= (a > 0) & (ell < max_ellipticity)

    # --- Per-object FWHM proxies, in priority order ---
    candidates = _fwhm_value_candidates(obj, names, a=a, b=b)

    # --- Spatial (polynomial) path ---
    # When requested, attempt a 2-D polynomial fit of FWHM(x, y) using the
    # highest-priority FWHM proxy. Falls back to the scalar path if
    # coordinates are missing or too few candidates survive.
    if spatial_order >= 1:
        xcol, ycol = xy_cols
        if xcol in names and ycol in names:
            if candidates:
                sp_source, sp_values = candidates[0]

                # Anti-contamination: window the candidates around the same
                # guarded scalar estimate as used by the scalar path, so that
                # neither sub-stellar spikes nor extended sources can pull
                # the polynomial surface.
                fwhm_ref, _ = _estimate_fwhm_with_guard(
                    sp_values, good, ab, fwhm_range, min_candidates, log, sp_source
                )
                good_sp = good
                if np.isfinite(fwhm_ref):
                    with np.errstate(invalid='ignore'):
                        good_sp = (
                            good & (sp_values > 0.5 * fwhm_ref) & (sp_values < 2.0 * fwhm_ref)
                        )

                fmap = _fit_spatial_fwhm(
                    sp_values,
                    np.asarray(obj[xcol], dtype=float),
                    np.asarray(obj[ycol], dtype=float),
                    good_sp,
                    order=spatial_order,
                    fwhm_range=fwhm_range,
                    image_shape=image_shape,
                    log=log,
                )
                if fmap is not None:
                    log(
                        "Spatial FWHM (%s, order=%d): median=%.2f, "
                        "n_used=%d" % (sp_source, spatial_order, fmap.median, fmap.n_used)
                    )
                    return fmap
        else:
            log(
                "Spatial FWHM requested but coord columns %r/%r missing — "
                "falling back to scalar" % (xcol, ycol)
            )

    # --- Scalar path ---
    # Try each FWHM proxy in turn; move on to the next one when the mode
    # estimation fails (the last proxy's guarded estimate is returned as-is,
    # possibly NaN).
    for k, (source, values) in enumerate(candidates):
        estimate, mode_ok = _estimate_fwhm_with_guard(
            values, good, ab, fwhm_range, min_candidates, log, source
        )
        if mode_ok or k == len(candidates) - 1:
            return estimate

    log("FWHM estimation failed: no usable FWHM columns in the table")
    return np.nan


def get_objects_sep(
    image,
    header=None,
    mask=None,
    mask_detect=None,
    err=None,
    thresh=4.0,
    aper=3.0,
    bkgann=None,
    r0=0.0,
    gain=1,
    edge=0,
    minnthresh=0,
    minarea=5,
    relfluxradius=2.0,
    wcs=None,
    bg_size=64,
    fwhm=False,
    optimal=False,
    group_sources=True,
    group_radius_factor=1.0,
    group_halo_factor=1.2,
    centroid=False,
    centroid_sigma_scale=1.0,
    centroid_maxstep_scale=1.0,
    centroid_maxshift_scale=0.5,
    use_mask_large=False,
    subtract_bg=True,
    npix_large=100,
    sn=10.0,
    get_segmentation=False,
    deblend_fwhm=0,
    deblend_method='watershed',
    clip_sigma=3.0,
    clip_iters=5,
    fwhm_spatial_order=0,
    psf=None,
    verbose=True,
    **kwargs,
):
    """Object detection and aperture/optimal photometry using
    `SEP <https://github.com/kbarbary/sep>`_.

    Signature is as similar as possible to
    :func:`~stdpipe.photometry.get_objects_sextractor`.

    Algorithm: background estimation → object detection with optional
    smoothing and deblending (watershed by default) → optional windowed
    centroiding → edge rejection → per-object FWHM estimation → aperture
    or optimal extraction photometry → S/N quality cut.

    Detection flags are documented at
    https://sep.readthedocs.io/en/v1.1.x/reference.html —
    they differ from SExtractor flags.

    Parameters
    ----------
    image : numpy.ndarray
        Input 2-D image.
    header : astropy.io.fits.Header, optional
        Image header.
    mask : numpy.ndarray of bool, optional
        Pixel mask (True = masked). Used for background estimation and
        photometry. Objects whose detection footprint overlaps this mask
        are flagged with 0x100 but not excluded from detection.
    mask_detect : numpy.ndarray of bool, optional
        Detection mask (True = exclude from detection). Combined (OR) with
        non-finite pixel mask. Use this to exclude entire regions (e.g. bad
        columns, satellite trails). If None, only non-finite pixels are
        masked during detection.
    err : numpy.ndarray, optional
        Noise map.
    thresh : float
        Detection threshold in sigmas above local background. With *psf*,
        in units of the PSF-matched S/N.
    aper : float
        Aperture radius in pixels, or in FWHM units when *fwhm* is
        provided/estimated.
    bkgann : tuple of float, optional
        Background annulus ``(r_in, r_out)`` in pixels (or FWHM units).
        Uses arithmetic mean of unmasked pixels inside the annulus.
        If None, the global background model is used.
    r0 : float, None or 'auto'
        Smoothing kernel sigma (pixels) for detection; 0 (default) disables
        smoothing, as in :func:`get_objects_sextractor`.
        If None, it follows *fwhm* when that is a number or a
        callable (its median): ``r0 = 0.8 * FWHM / 2.355``, which is close to
        a matched filter for faint stars but still resolves pairs ~1.2 FWHM
        apart; otherwise ``r0 = 0.5``. ``'auto'`` does the same with a known
        *fwhm*, and otherwise detects twice: with ``r0 = 0.5``, then with the
        kernel following the FWHM robustly estimated from unflagged first-pass
        detections (if there is no such estimate, the first pass is kept).
        Apertures still use the first-pass FWHM estimate. Ignored when *psf*
        is given.
    gain : float
        Detector gain, e-/ADU.
    edge : int
        Reject objects closer to image edge than this many pixels.
    minnthresh : int or 'auto'
        Minimum number of unsmoothed image pixels per object footprint above
        the per-pixel threshold ``thresh * err * f``, where
        ``f = sqrt(sum(k**2)) / sum(k) = 1 / sqrt(n_eff)`` is the noise of
        the detection image (smoothed with kernel *k*, or PSF-matched with
        *psf*) relative to the per-pixel one: each pixel must be as significant
        as the detection image had to be. Rejects sharp artefacts (hot pixels,
        cosmic rays) that smoothing spreads into a footprint, while faint stars,
        with no single pixel above *thresh*, are kept. Without smoothing
        (``f = 1``) these are the pixels above *thresh*. 0 (default) disables
        the cut. Good values grow with the kernel size (e.g. ~2 for
        ``r0=0.5`` and ~5 for the kernel following FWHM=3), as the footprints
        of sharp artefacts grow and more noise pixels pass the lower
        threshold. ``'auto'`` sets it per object from its footprint size
        *npix*: more pixels than a single sharp pixel plus the noise-only
        count, ``1 + (npix - 1) p``, by 2 standard deviations of the latter,
        with ``p`` the fraction of noise pixels above the threshold. This
        assumes uncorrelated noise and a correct *err*, and also rejects stars
        in undersampled images (FWHM below ~1.5 pixels) or, without smoothing,
        faint stars with a single pixel above *thresh*.
    minarea : int
        Minimum number of pixels in an object footprint on the detection
        image. For a source whose profile there is a Gaussian of width
        ``sigma_e``, the footprint above *thresh* has
        ``2 pi sigma_e**2 ln(peak / thresh)`` pixels, so *minarea* also raises
        the effective detection threshold to
        ``thresh * exp(minarea / (2 pi sigma_e**2))``, with
        ``sigma_e**2 = sigma_psf**2 + r0**2`` for a Gaussian kernel and
        ``2 sigma_psf**2`` for PSF-matched detection (*psf*). With the default
        of 5 this is negligible for well-sampled PSFs (thresh x1.3 at FWHM=3
        with *psf*), but strong for undersampled ones (x2.7 at FWHM=1.5, x4.6
        at FWHM=1.2, where faint stars have 1-3 pixel footprints). For such
        images use a smaller *minarea* (e.g. 1), together with a *thresh*
        set for the acceptable false detection rate and possibly
        ``minnthresh='auto'`` against single-pixel artefacts.
    relfluxradius : float
        Multiplier for rough FWHM when computing ``flux_radius`` search
        radius (internal use).
    wcs : astropy.wcs.WCS, optional
        WCS for sky coordinate assignment.
    bg_size : int
        Background grid cell size in pixels.
    fwhm : bool, float or callable
        FWHM handling. ``False`` (default) — per-object FWHM for output
        only. ``True`` — estimate global FWHM and scale *aper*/*bkgann*
        (interpreted as FWHM units). Numeric — use this value directly
        and scale *aper*/*bkgann*. A callable (e.g. :class:`FWHMMap`)
        is evaluated per source: *aper*/*bkgann* and the optimal PSF
        width become position-dependent.
    optimal : bool
        Use optimal extraction (``sep.sum_circle_optimal``) instead of
        aperture photometry. Requires FWHM. SEP 1.4+ only.
    group_sources : bool
        Grouped optimal extraction for overlapping sources.
        Default True (recommended). SEP 1.4+ only.
    group_radius_factor : float
        Connectivity scale for grouped optimal extraction. The default 1.0
        groups sources whose apertures overlap.
    group_halo_factor : float or None
        Local context halo scale for grouped optimal extraction. The default
        1.2 keeps a modest expanded solve context without widening source
        connectivity. ``None`` lets SEP use ``group_radius_factor``.
    centroid : bool
        Refine positions via ``sep.winpos``. Default False (windowed
        positions can be biased in crowded fields). With SEP 1.4+, uses
        ``maxstep = 0.2 * FWHM``.
    centroid_sigma_scale : float
        Multiplicative scale applied to the Gaussian sigma passed to
        ``sep.winpos``. The default 1.0 keeps the historical behavior
        ``sigma = FWHM / 2.355``. Values below 1 use a tighter window;
        values above 1 use a broader window.
    centroid_maxstep_scale : float
        Multiplicative scale applied to the SEP 1.4+ ``maxstep`` limit
        used by ``sep.winpos``. The default 1.0 keeps the historical
        cap ``maxstep = 0.2 * FWHM``. Values below 1 restrict the allowed
        centroid motion more strongly; values above 1 loosen it.
    centroid_maxshift_scale : float
        Multiplicative scale applied to the SEP 1.4+ ``maxshift`` cap on
        the *total* centroid drift across all winpos iterations (in units
        of FWHM). The default 0.5 means a centroid can move at most
        ``0.5 * FWHM`` from its initial position, complementing the
        per-iteration ``maxstep`` cap. Set to a large value to effectively
        disable. Ignored when SEP is older than 1.4 or when FWHM is not
        available.
    use_mask_large : bool
        Filter out objects with footprints larger than *npix_large*.
    npix_large : int
        Pixel-count threshold for large-object rejection.
    subtract_bg : bool
        Subtract background before detection (default True).
    sn : float or None
        Minimum S/N (``magerr < 1/sn``) for output. ``None`` or ``0``
        disables the cut (objects with non-positive flux are still dropped).
    get_segmentation : bool
        Also return the segmentation map and add ``seg_id`` column.
    deblend_fwhm : float
        Fixed Gaussian FWHM (pixels) for deterministic deblending.
        0 = adaptive shapes with stochastic assignment. SEP 1.4+ only.
    deblend_method : {'watershed', 'threshold'}
        Deblending algorithm. SEP 1.4+ only.
    clip_sigma : float
        Sigma-clipping threshold for annulus background. SEP 1.4+ only.
    clip_iters : int
        Max sigma-clipping iterations for annulus background.
        0 = disable. SEP 1.4+ only.
    fwhm_spatial_order : int
        When FWHM is auto-estimated (``fwhm=True`` or via the optimal path),
        fit a 2-D polynomial ``FWHM(x, y)`` of this order and apply it
        per source. ``0`` (default) keeps the historical scalar behaviour.
        Per-source values are used for aperture/background-annulus scaling
        and for the optimal-extraction PSF width; the windowed centroider
        still uses the scalar median. Ignored when a numeric ``fwhm`` is
        supplied directly. See :class:`FWHMMap`.
    psf : dict or sep.PSF, optional
        PSF model for PSF-matched detection: a PSFEx model from
        :func:`stdpipe.psf.run_psfex` / :func:`stdpipe.psf.load_psf`, a model
        from :func:`stdpipe.psf.create_psf_model`, or a ``sep.PSF``. If given,
        objects are detected on the PSF-matched significance image
        (``sep.psf_snr``), which follows spatial PSF variation of the model,
        instead of on the image smoothed with the *r0* kernel. Object shapes,
        fluxes and FWHM are still measured on the image, inside the detection
        footprints. Requires sep-x 1.5+.
    verbose : bool or callable
        Print progress messages.

    Returns
    -------
    astropy.table.Table or tuple
        Table of detected objects. If *get_segmentation* is True, returns
        ``(table, segmentation_map)``.

        **Columns:** x, y, xerr, yerr, flux, fluxerr, mag, magerr,
        flags, ra, dec, bg (mean background per aperture pixel),
        bg_flux, bg_fluxerr (background flux inside the aperture and its
        noise, as in :func:`measure_objects`), fwhm, flux_radius, a, b,
        theta, and optionally seg_id.
        With a position-dependent FWHM model also ``fwhm_model`` (model
        FWHM at each source, used as optimal PSF width) and, when
        *aper*/*bkgann* are scaled with it, ``aper`` (actual per-source
        aperture radius in pixels).

        **Metadata:** aper, bkgann, optimal, group_sources, fwhm_phot.

    Notes
    -----
    - FWHM estimation prefers SEP's built-in method (ported from
      SExtractor).  Falls back to 2nd moments for older SEP versions.
    - Optimal extraction assumes a Gaussian PSF.
    - Grouped extraction fits nearby sources simultaneously — dramatically
      improves accuracy for close pairs.
    - Watershed deblending often gives better completeness for pairs
      closer than ~2 FWHM.
    """

    # Simple Wrapper around print for logging in verbose mode only
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    if isinstance(r0, str) and r0 != 'auto':
        raise ValueError("r0 must be a number, None or 'auto', not %r" % r0)
    if isinstance(minnthresh, str) and minnthresh != 'auto':
        raise ValueError("minnthresh must be a number or 'auto', not %r" % minnthresh)
    # r0='auto' without a known FWHM: second detection pass with the kernel
    # following the FWHM estimated from the first one (see below)
    redetect = False
    if psf is None and (r0 is None or r0 == 'auto'):
        redetect = r0 == 'auto'
        r0 = 0.5
        if _is_callable_fwhm(fwhm) or (
            isinstance(fwhm, (int, float)) and not isinstance(fwhm, bool) and fwhm > 0
        ):
            fwhm_det = _fwhm_median(fwhm, image.shape)
            if fwhm_det is not None and np.isfinite(fwhm_det) and fwhm_det > 0:
                r0 = _DETECT_KERNEL_FWHM_FRACTION * fwhm_det / 2.3548
                redetect = False
                log("Detection kernel sigma %.2g pixels follows FWHM %.2g" % (r0, fwhm_det))

    sep_psf = None
    if psf is not None:
        if not _HAS_SEP_OPTIMAL:
            raise RuntimeError(
                "PSF-matched detection (psf=...) requires sep-x providing psf_snr()"
            )
        sep_psf = _get_sep_psf(psf, None, log)
        kernel = None
    elif r0 > 0.0:
        kernel = make_kernel(r0)
    else:
        kernel = None

    def _detect(img, **extract_kwargs):
        """sep.extract(), on the PSF-matched significance image if *psf* is set."""
        if sep_psf is None:
            return sep.extract(img, **extract_kwargs)

        # Detect and deblend on the PSF-matched S/N image, then measure the
        # objects on the image inside these footprints: moments, flux and
        # FWHM of the S/N image are those of the PSF-convolved profile.
        det_err = extract_kwargs.pop('err')
        snr = sep.psf_snr(img, sep_psf, err=det_err, mask=extract_kwargs['mask'])
        obj_snr, segm = sep.extract(snr, **extract_kwargs)
        if not len(obj_snr):
            # Released sep-x (<= 1.5.2) crashes on a segmentation map
            # without objects
            return obj_snr, segm
        return sep.extract(
            img,
            thresh=extract_kwargs['thresh'],
            err=det_err,
            mask=extract_kwargs['mask'],
            segmentation_map=segm,
        )

    log("Preparing background mask")

    if mask is None:
        mask = np.zeros_like(image, dtype=bool)

    mask_bg = np.zeros_like(mask)

    # Detection mask: non-finite pixels plus optional user-provided detection
    # mask. The main user mask is not passed to sep.extract() so that bright
    # objects with partially masked cores (e.g. saturated pixels) are detected
    # and deblended as single objects rather than being fragmented into
    # ring-shaped artifacts.  The user mask is still used for background
    # estimation and photometry.  Use mask_detect to exclude entire regions
    # (e.g. bad columns, satellite trails) from detection.
    mask_det = ~np.isfinite(image)
    if mask_detect is not None:
        mask_det = mask_det | mask_detect

    log("Building background map")

    bg = sep.Background(image, mask=mask | mask_bg, bw=bg_size, bh=bg_size)
    if subtract_bg:
        image1 = image - bg.back()
    else:
        image1 = image.copy()

    if err is None:
        err = bg.rms()
        err[~np.isfinite(err)] = 1e30
        err[err == 0] = 1e30

    sep.set_extract_pixstack(image.shape[0] * image.shape[1])

    def _detect_objects(kernel):
        """Detect objects with the given kernel and measure what FWHM estimation needs."""
        mask_segm = np.zeros_like(mask)

        if use_mask_large:
            # Mask regions around huge objects as they are most probably corrupted by saturation and blooming
            log("Extracting initial objects")

            # Minimal extraction, just to get large objects
            obj0, segm = _detect(
                image1,
                err=err,
                thresh=thresh,
                minarea=minarea,
                mask=mask_det | mask_bg,
                filter_kernel=kernel,
                segmentation_map=True,
            )

            log("Dilating large objects")

            mask_segm = np.isin(
                segm, [_ + 1 for _, npix in enumerate(obj0['npix']) if npix > npix_large]
            )
            mask_segm = dilate(mask_segm, np.ones([10, 10]))

        log("Extracting final objects")

        extract_kwargs = {
            'err': err,
            'thresh': thresh,
            'minarea': minarea,
            'mask': mask_det | mask_bg | mask_segm,
            'filter_kernel': kernel,
            'segmentation_map': True,
        }

        # Add deblending parameters if available (SEP 1.4+)
        if _HAS_SEP_OPTIMAL:
            extract_kwargs['deblend_fwhm'] = deblend_fwhm
            extract_kwargs['deblend_method'] = deblend_method

        # Merge with any additional kwargs
        extract_kwargs.update(kwargs)

        if sep_psf is not None:
            log("Detecting on PSF-matched significance image")
        obj0, segm = _detect(image1, **extract_kwargs)

        # Flag objects whose footprints overlap the user mask.
        # 0x100 = object has masked pixels within its detection footprint.
        if mask.any():
            # For each segmentation label, check if any of its pixels are masked
            # Use fast vectorized approach: find unique labels that overlap mask
            masked_labels = np.unique(segm[mask & (segm > 0)])
            # seg_id for object i is i+1 (1-based)
            obj_seg_ids = np.arange(1, len(obj0) + 1)
            has_masked = np.isin(obj_seg_ids, masked_labels)
            obj0['flag'][has_masked] |= 0x100

        # Compute half-light radius for all extracted objects.  This is done
        # early so that estimate_fwhm_from_objects can use it for FWHM
        # estimation (flux_radius is more stable than SEP's Gaussian-core FWHM).
        _x0 = obj0['x']
        _y0 = obj0['y']
        _a0 = np.maximum(obj0['a'], 0.5)
        _b0 = np.maximum(obj0['b'], 0.5)
        _theta0 = obj0['theta']
        _kronrad0, _ = sep.kron_radius(
            image1,
            _x0,
            _y0,
            _a0,
            _b0,
            _theta0,
            6.0,
            mask=mask | mask_bg | mask_segm,
        )
        _kronrad0 = np.maximum(_kronrad0, 1.0)
        _rmax0 = np.clip(relfluxradius * _kronrad0 * np.maximum(_a0, _b0), 3.0, 50.0)
        _flux_auto0, _, _ = sep.sum_circle(
            image1,
            _x0,
            _y0,
            _rmax0,
            mask=mask | mask_bg | mask_segm,
        )
        _flux_radius0, _ = sep.flux_radius(
            image1,
            _x0,
            _y0,
            _rmax0,
            0.5,
            normflux=_flux_auto0,
            subpix=5,
        )
        _flux_radius0 = np.asarray(_flux_radius0, dtype=float)

        # Build a minimal Table from obj0 so estimate_fwhm_from_objects
        # can see flux_radius alongside the standard SEP columns.
        _obj0_for_fwhm = Table(
            {
                'fwhm': obj0['fwhm']
                if 'fwhm' in obj0.dtype.names
                else 2.0 * np.sqrt(np.log(2) * (obj0['a'] ** 2 + obj0['b'] ** 2)),
                'flux_radius': _flux_radius0,
                'a': obj0['a'],
                'b': obj0['b'],
                'x': obj0['x'],
                'y': obj0['y'],
                'flags': obj0['flag'],
            }
        )

        return obj0, segm, mask_segm, _flux_radius0, _obj0_for_fwhm

    obj0, segm, mask_segm, _flux_radius0, _obj0_for_fwhm = _detect_objects(kernel)

    # Handle FWHM parameter.  ``fwhm_value`` ends up being either a scalar
    # float or a position-dependent callable (e.g. :class:`FWHMMap`) when
    # ``fwhm_spatial_order >= 1`` or a callable ``fwhm`` is supplied.
    fwhm_value = None
    fwhm_reliable = False
    scale_with_fwhm = False

    if isinstance(fwhm, (int, float)) and not isinstance(fwhm, bool) and fwhm > 0:
        # Numeric FWHM value provided directly
        fwhm_value = float(fwhm)
        scale_with_fwhm = True
        log("Using provided FWHM = %.2g" % fwhm_value)
    elif _is_callable_fwhm(fwhm):
        # User-supplied position-dependent FWHM model (e.g. FWHMMap)
        fwhm_value = fwhm
        scale_with_fwhm = True
        log(
            "Using provided spatial FWHM model (median=%.2g)"
            % _fwhm_median(fwhm, image.shape)
        )
    elif fwhm is True or (optimal and fwhm is False):
        # Estimate FWHM from detected objects using robust mode estimator
        # (either explicitly requested or needed for optimal extraction)
        fwhm_value = estimate_fwhm_from_objects(
            _obj0_for_fwhm,
            snr_min=None,
            use_flags=True,
            spatial_order=fwhm_spatial_order,
            image_shape=image.shape,
            verbose=verbose,
        )
        # Only the robust estimate from unflagged objects is trusted to set
        # the detection kernel; the fallbacks below may be biased by blends
        fwhm_reliable = _is_callable_fwhm(fwhm_value) or np.isfinite(fwhm_value)

        if not _is_callable_fwhm(fwhm_value) and not np.isfinite(fwhm_value) and len(obj0):
            # In crowded fields all objects may be flagged (e.g. deblended),
            # leaving no candidates; their moments are still usable
            log("Robust FWHM estimation failed for unflagged objects, using all objects")
            fwhm_value = estimate_fwhm_from_objects(
                _obj0_for_fwhm,
                snr_min=None,
                use_flags=False,
                spatial_order=fwhm_spatial_order,
                image_shape=image.shape,
                verbose=verbose,
            )

        if not _is_callable_fwhm(fwhm_value) and not np.isfinite(fwhm_value):
            # Fall back to plain median of per-object FWHM
            values = np.asarray(_obj0_for_fwhm['fwhm'], dtype=float)
            values = values[np.isfinite(values) & (values > 0)]
            fwhm_value = np.median(values) if len(values) else np.nan
            log("Robust FWHM estimation failed, falling back to median")

        if not _is_callable_fwhm(fwhm_value) and not np.isfinite(fwhm_value):
            # Nothing to estimate it from: proceed without FWHM rather than
            # with NaN apertures, which would silently drop every object
            log("Cannot estimate FWHM, apertures are in pixels and optimal extraction is disabled")
            fwhm_value = None
            optimal = False
        elif fwhm is True:
            # Scale aperture/annulus when explicitly requested (fwhm=True)
            scale_with_fwhm = True

        if fwhm_value is None:
            pass
        elif isinstance(fwhm_value, FWHMMap):
            log(
                "Estimated spatial FWHM (order=%d, median=%.2g)"
                % (fwhm_value.order, fwhm_value.median)
            )
        else:
            log("Estimated FWHM = %.2g" % fwhm_value)

    if redetect:
        # r0='auto': detect again with the kernel following the FWHM estimated
        # from the first pass. The first-pass estimate (from brighter, cleaner
        # stars) is kept for the apertures.
        if fwhm_value is None:
            fwhm_kernel = estimate_fwhm_from_objects(
                _obj0_for_fwhm, snr_min=None, use_flags=True, verbose=verbose
            )
            fwhm_reliable = np.isfinite(fwhm_kernel)
        else:
            fwhm_kernel = _fwhm_median(fwhm_value, image.shape)

        if fwhm_reliable and fwhm_kernel is not None and fwhm_kernel > 0:
            r0 = _DETECT_KERNEL_FWHM_FRACTION * fwhm_kernel / 2.3548
            kernel = make_kernel(r0)
            log(
                "Re-detecting with kernel sigma %.2g pixels following estimated FWHM %.2g"
                % (r0, fwhm_kernel)
            )
            obj0, segm, mask_segm, _flux_radius0, _obj0_for_fwhm = _detect_objects(kernel)
        else:
            log("No reliable FWHM estimate, keeping detection kernel sigma %.2g pixels" % r0)

    # Stash the FWHM-units base so we can evaluate per-source apertures at
    # the photometry call sites when fwhm_value is position-dependent.
    aper_base = aper
    bkgann_base = bkgann
    fwhm_is_spatial = _is_callable_fwhm(fwhm_value)
    # Scalar summary of the FWHM model for the scalar-only call sites below
    # (logging, windowed centroiding, table metadata).
    fwhm_median = _fwhm_median(fwhm_value, image.shape) if fwhm_value is not None else None

    # Scale aperture and background annulus with FWHM if requested
    if scale_with_fwhm and fwhm_value is not None:
        if fwhm_is_spatial:
            log("Scaling aperture and background annulus per source via spatial FWHM")
            log("  Aperture (median): %.2g pixels" % (aper * fwhm_median))
            if bkgann is not None:
                log(
                    "  Background annulus (median): (%.2g, %.2g) pixels"
                    % (bkgann[0] * fwhm_median, bkgann[1] * fwhm_median)
                )
        else:
            log("Scaling aperture and background annulus with FWHM")
            aper *= fwhm_value
            if bkgann is not None:
                bkgann = (bkgann[0] * fwhm_value, bkgann[1] * fwhm_value)
            log("  Aperture: %.2g pixels" % aper)
            if bkgann is not None:
                log("  Background annulus: (%.2g, %.2g) pixels" % bkgann)

    # Windowed positional parameters - use if requested
    if centroid:
        log("Refining positions using windowed centroiding")
        # sep.winpos takes a scalar sigma/maxstep, so use the median summary
        # of the spatial model when one is in play.
        fwhm_scalar = fwhm_median
        # Constrain winpos to each source's own segmentation footprint.
        # Without this, sep.winpos is segmentation-blind and deblended
        # sub-objects sharing a flux peak (e.g. saturated cores split into
        # fragments) all converge to the same point. Negative seg_id tells
        # SEP to mask every pixel except those belonging to that source.
        winpos_kwargs = {'mask': mask | mask_bg | mask_segm}
        if _HAS_SEP_OPTIMAL:
            # Segmentation-restricted centroiding is sep-x only
            winpos_kwargs['segmap'] = segm if segm.dtype == np.int32 else segm.astype(np.int32)
            winpos_kwargs['seg_id'] = -np.arange(1, len(obj0) + 1, dtype=np.int32)

            # sep-x has maxstep parameter to cap position shift per iteration
            # Set to 0.2 * FWHM to avoid excessive drift in degenerate cases
            if fwhm_scalar is not None:
                maxstep = 0.2 * fwhm_scalar * float(centroid_maxstep_scale)
            else:
                # Default to 1.0 pixel if FWHM not available
                maxstep = 1.0 * float(centroid_maxstep_scale)
            if not np.isfinite(maxstep) or maxstep <= 0:
                raise ValueError("centroid_maxstep_scale should produce a positive finite maxstep")
            winpos_kwargs['maxstep'] = maxstep

            # sep-x also has maxshift parameter to cap the *total* drift
            # across all winpos iterations. Belt-and-braces alongside the
            # segmap restriction: bounds runaway centroids even when a source
            # spans a large segment (e.g. saturated cores with bloom trails).
            if fwhm_scalar is not None:
                maxshift = fwhm_scalar * float(centroid_maxshift_scale)
                if not np.isfinite(maxshift) or maxshift <= 0:
                    raise ValueError("centroid_maxshift_scale should produce a positive finite maxshift")
                winpos_kwargs['maxshift'] = maxshift

        sig = fwhm_scalar / 2.355 if fwhm_scalar is not None else 0.5
        sig *= float(centroid_sigma_scale)
        if not np.isfinite(sig) or sig <= 0:
            raise ValueError("centroid_sigma_scale should produce a positive finite sigma")
        xwin, ywin, flag_win = sep.winpos(image1, obj0['x'], obj0['y'], sig, **winpos_kwargs)
        # Drop sep.APER_HASMASKED: our segmap restriction (seg_id=-N) masks every
        # pixel outside each source's footprint, so the winpos aperture always
        # overlaps masked pixels by construction. Keep TRUNC / ALLMASKED /
        # NONPOSITIVE — those still convey real centroiding-quality info.
        if 'segmap' in winpos_kwargs:
            flag_win &= ~int(sep.APER_HASMASKED)
    else:
        # Use initial positions from extraction
        xwin, ywin = obj0['x'], obj0['y']
        flag_win = np.zeros(len(obj0), dtype=int)

    # Filter out objects too close to frame edges
    idx = (
        (np.round(xwin) > edge)
        & (np.round(ywin) > edge)
        & (np.round(xwin) < image.shape[1] - edge)
        & (np.round(ywin) < image.shape[0] - edge)
    )  # & (obj0['flag'] == 0)

    if minnthresh:
        # Detection filter actually used (a user filter_kernel overrides r0)
        kernel_det = kwargs.get('filter_kernel', kernel)
        f_det = _detection_noise_factor(kernel=kernel_det, psf=psf, shape=image.shape)
        nthresh = _count_footprint_pixels(image1, err, segm, len(obj0), thresh * f_det)
        if minnthresh == 'auto':
            nthresh_min = _minnthresh_auto(obj0['npix'], thresh * f_det)
            log(
                "Requiring %d-%d pixels above %.2g sigma (detection noise factor %.2g), "
                "depending on footprint size"
                % (
                    np.min(nthresh_min) if len(nthresh_min) else 0,
                    np.max(nthresh_min) if len(nthresh_min) else 0,
                    thresh * f_det,
                    f_det,
                )
            )
        else:
            nthresh_min = minnthresh
            log(
                "Requiring %d pixels above %.2g sigma (detection noise factor %.2g)"
                % (minnthresh, thresh * f_det, f_det)
            )
        idx &= nthresh >= nthresh_min

    log("Measuring final objects")

    # Build per-source aperture / background annulus / PSF-width arrays when
    # a spatial FWHM model is in use. Aperture / bkgann only vary per source
    # when the user asked for FWHM-unit scaling; the optimal PSF width follows
    # the spatial model whenever one is available.
    if fwhm_is_spatial:
        _fwhm_pos = np.asarray(fwhm_value(xwin[idx], ywin[idx]), dtype=float)
        if _fwhm_pos.ndim == 0:
            _fwhm_pos = np.full(int(np.sum(idx)), float(_fwhm_pos))
    else:
        _fwhm_pos = None

    if scale_with_fwhm and fwhm_is_spatial:
        aper_phot = aper_base * _fwhm_pos
        if bkgann_base is not None:
            bkgann_phot = (
                bkgann_base[0] * _fwhm_pos,
                bkgann_base[1] * _fwhm_pos,
            )
        else:
            bkgann_phot = None
    else:
        aper_phot = aper
        bkgann_phot = bkgann

    if fwhm_is_spatial:
        fwhm_phot_arg = _fwhm_pos
    elif fwhm_value is not None:
        fwhm_phot_arg = float(fwhm_value)
    else:
        fwhm_phot_arg = None

    # Choose photometry method
    if optimal and _HAS_SEP_OPTIMAL:
        if group_sources:
            log(
                "Using grouped optimal extraction "
                "(radius_factor=%.2g, halo_factor=%s)"
                % (
                    group_radius_factor,
                    ("SEP default" if group_halo_factor is None else "%.2g" % group_halo_factor),
                )
            )
        else:
            log("Using optimal extraction")
        flux, fluxerr, flag = sep.sum_circle_optimal(
            image1,
            xwin[idx],
            ywin[idx],
            aper_phot,
            fwhm=fwhm_phot_arg,
            err=err,
            gain=gain,
            mask=mask | mask_bg | mask_segm,
            bkgann=bkgann_phot,
            grouped=group_sources,
            group_radius_factor=group_radius_factor,
            group_halo_factor=group_halo_factor,
            clip_sigma=clip_sigma,
            clip_iters=clip_iters,
        )
    else:
        if optimal and not _HAS_SEP_OPTIMAL:
            log(
                "WARNING: Optimal extraction requested but sep-x not available, falling back to aperture photometry"
            )
        # Sigma-clipped annulus background is sep-x only; plain SEP uses the
        # unclipped annulus mean
        clip_kwargs = (
            {'clip_sigma': clip_sigma, 'clip_iters': clip_iters} if _HAS_SEP_OPTIMAL else {}
        )
        flux, fluxerr, flag = sep.sum_circle(
            image1,
            xwin[idx],
            ywin[idx],
            aper_phot,
            err=err,
            gain=gain,
            mask=mask | mask_bg | mask_segm,
            bkgann=bkgann_phot,
            **clip_kwargs,
        )

    # Background flux inside the aperture and its noise. The error is
    # sqrt(sum(rms**2)) - no gain term, as bg.rms() already includes the sky
    # Poisson noise. SEP scales both for the masked aperture fraction.
    bg_flux, bg_fluxerr, _ = sep.sum_circle(
        bg.back(), xwin[idx], ywin[idx], aper_phot, err=bg.rms(), mask=mask | mask_bg | mask_segm
    )

    bgnorm = bg_flux / np.pi / np.asarray(aper_phot) ** 2

    # Fluxes to magnitudes
    mag, magerr = np.zeros_like(flux), np.zeros_like(flux)
    mag[flux > 0] = -2.5 * np.log10(flux[flux > 0])
    # magerr[flux>0] = 2.5*np.log10(1.0 + fluxerr[flux>0]/flux[flux>0])
    magerr[flux > 0] = 2.5 / np.log(10) * fluxerr[flux > 0] / flux[flux > 0]

    # FWHM estimation - prefer SEP's built-in FWHM (ported from SExtractor)
    # Fall back to 2nd moments for older SEP versions
    if 'fwhm' in obj0.dtype.names:
        # Use SEP's built-in FWHM (nearly identical to SExtractor)
        fwhm = obj0['fwhm'][idx]
    else:
        # Fall back to 2nd moments: FWHM = 2 * sqrt(ln(2) * (a^2 + b^2))
        # This is exact for Gaussian PSF, approximate for others
        # More robust than flux_radius (5-27x fewer outliers) but less accurate than SEP built-in
        fwhm = 2.0 * np.sqrt(np.log(2) * (obj0['a'][idx] ** 2 + obj0['b'][idx] ** 2))

    # Reuse the half-light radius already computed for all objects
    _flux_radius = _flux_radius0[idx]

    flag |= obj0['flag'][idx] | flag_win[idx]

    # Quality cuts
    fidx = flux > 0
    if sn is not None and sn > 0:
        fidx &= magerr < 1.0 / sn

    if wcs is None and header is not None:
        # If header is provided, we may build WCS from it
        wcs = WCS(header)

    if wcs is not None:
        # If WCS is provided we may convert x,y to ra,dec
        ra, dec = wcs.all_pix2world(obj0['x'][idx], obj0['y'][idx], 0)
    else:
        ra, dec = np.zeros_like(obj0['x'][idx]), np.zeros_like(obj0['y'][idx])

    if verbose:
        log("All done")

    obj = Table(
        {
            'x': xwin[idx][fidx],
            'y': ywin[idx][fidx],
            'xerr': np.sqrt(obj0['errx2'][idx][fidx]),
            'yerr': np.sqrt(obj0['erry2'][idx][fidx]),
            'flux': flux[fidx],
            'fluxerr': fluxerr[fidx],
            'mag': mag[fidx],
            'magerr': magerr[fidx],
            'flags': obj0['flag'][idx][fidx] | flag[fidx],
            'ra': ra[fidx],
            'dec': dec[fidx],
            'bg': bgnorm[fidx],
            'bg_flux': bg_flux[fidx],
            'bg_fluxerr': bg_fluxerr[fidx],
            'fwhm': fwhm[fidx],
            'flux_radius': _flux_radius[fidx],
            'a': obj0['a'][idx][fidx],
            'b': obj0['b'][idx][fidx],
            'theta': obj0['theta'][idx][fidx],
        }
    )

    # Per-source values actually used for photometry when they vary across
    # the field; meta below only holds their median summary.
    if fwhm_is_spatial:
        obj['fwhm_model'] = _fwhm_pos[fidx]

    if scale_with_fwhm and fwhm_is_spatial:
        obj['aper'] = aper_phot[fidx]
        obj.meta['aper'] = aper_base * fwhm_median
        if bkgann_base is not None:
            obj.meta['bkgann'] = (
                bkgann_base[0] * fwhm_median,
                bkgann_base[1] * fwhm_median,
            )
        else:
            obj.meta['bkgann'] = None
    else:
        obj.meta['aper'] = aper
        obj.meta['bkgann'] = bkgann
    obj.meta['optimal'] = optimal and _HAS_SEP_OPTIMAL
    obj.meta['group_sources'] = group_sources and optimal and _HAS_SEP_OPTIMAL
    if obj.meta['group_sources']:
        obj.meta['group_radius_factor'] = group_radius_factor
        obj.meta['group_halo_factor'] = group_halo_factor
    if fwhm_value is not None:
        # Only the scalar summary goes into meta — a live model object would
        # break table serialization (FITS/parquet writers).
        obj.meta['fwhm_phot'] = fwhm_median if fwhm_is_spatial else fwhm_value

    obj.sort('flux', reverse=True)

    if get_segmentation:
        # Segmentation map ID (sequential object number + 1, 1-based indexing)
        seg_id = np.arange(len(obj0['x'])) + 1
        obj['seg_id'] = seg_id[idx][fidx]

        return obj, segm
    else:
        return obj


def _filtered_noise_scale(image, mask, kernel, err=None, bg_size=64, clip=5.0):
    """Ratio of the background noise after and before smoothing with the kernel.

    Measured directly on the image, as the noise is rarely white on the
    scales of wide kernels. The background-subtracted image is normalized by
    the noise map (*err*, or background RMS map if not provided) so that only
    the noise correlation, not its spatial variations, enters the ratio.
    Pixels above *clip* sigmas, and the vicinity of them and of masked pixels,
    are excluded to suppress the contribution of sources.
    """
    from scipy.signal import fftconvolve

    mask = mask | ~np.isfinite(image)
    if err is not None:
        err = np.asarray(err, dtype=np.float64)
        mask = mask | ~np.isfinite(err) | (err <= 0)

    image = np.where(mask, np.nanmedian(image[~mask]), image).astype(np.float64)

    bg, rms = get_background(image, mask=mask, method='sep', size=bg_size, get_rms=True)
    if err is None:
        err = rms
        mask = mask | ~np.isfinite(err) | (err <= 0)

    z = np.zeros_like(image)
    z[~mask] = (image - bg)[~mask] / err[~mask]

    # Treat significant positive outliers (sources) as masked
    mask = mask | dilate(z > clip, np.ones((3, 3), dtype=np.uint8))
    z[mask] = 0
    fz = fftconvolve(z, kernel / np.sum(kernel), mode='same')

    # Exclude the vicinity of masked pixels and image edges, affected by zero filling
    good = ~dilate(mask, np.ones(kernel.shape, dtype=np.uint8))
    hy, hx = kernel.shape[0] // 2, kernel.shape[1] // 2
    good[:hy] = good[-hy:] = False
    good[:, :hx] = good[:, -hx:] = False

    if np.sum(good) < 100:
        # Too crowded or masked, fall back to just unmasked pixels
        good = ~mask

    return mad_std(fz[good]) / mad_std(z[good])


def get_objects_sextractor(
    image,
    header=None,
    mask=None,
    mask_detect=None,
    err=None,
    thresh=2.0,
    aper=3.0,
    r0=0.0,
    filter_type='conv',
    gain=1,
    edge=0,
    minarea=5,
    wcs=None,
    sn=3.0,
    bg_size=None,
    sort=True,
    reject_negative=True,
    mask_to_nans=True,
    checkimages=[],
    extra_params=[],
    extra={},
    psf=None,
    catfile=None,
    _workdir=None,
    _tmpdir=None,
    _exe=None,
    verbose=False,
):
    """Thin wrapper around the SExtractor binary.

    Processes the image with optional mask and noise map and returns the
    list of detected objects, optionally with SExtractor checkimages.

    See the `SExtractor documentation
    <https://sextractor.readthedocs.io/en/latest/>`_ for details.
    Detection flags are documented at
    `<https://sextractor.readthedocs.io/en/latest/Flagging.html#extraction-flags-flags>`_.
    Objects with masked pixels in their footprint additionally get flag
    ``0x100``.

    Parameters
    ----------
    image : numpy.ndarray
        Input 2-D image.
    header : astropy.io.fits.Header, optional
        Image header.
    mask : numpy.ndarray of bool, optional
        Pixel mask (True = masked). Used for SExtractor flagging
        (FLAG_IMAGE / IMAFLAGS_ISO). Objects overlapping this mask get
        flag 0x100.
    mask_detect : numpy.ndarray of bool, optional
        Detection mask (True = exclude). When *mask_to_nans* is True,
        these pixels (plus non-finite pixels) are set to NaN before
        running SExtractor.
    err : numpy.ndarray, optional
        Noise map.
    thresh : float
        Detection threshold in sigmas (``DETECT_THRESH``).
    aper : float or list of float
        Aperture radius in pixels. If a list, flux is measured for
        each aperture.
    r0 : float
        Smoothing kernel sigma (pixels, i.e. FWHM / 2.355).
    filter_type : {'conv', 'matched'}
        How *thresh* is interpreted when *r0* is non-zero, following
        ``sep.extract()`` naming. ``'conv'`` (default) is the native
        SExtractor behaviour: the threshold is applied to the filtered image
        but expressed in units of the unfiltered noise, so the effective
        significance grows with kernel size. ``'matched'`` interprets
        *thresh* in units of the filtered image noise, similar to the
        default in :func:`get_objects_sep`. The ratio of filtered to
        unfiltered noise is measured on the background-subtracted image
        normalized by the noise map (*err* or background RMS), so it
        accounts for correlated noise, and is applied to ``DETECT_THRESH``
        as a single scalar factor.
    gain : float
        Detector gain, e-/ADU.
    edge : int
        Reject objects closer to edge than this many pixels.
    minarea : int
        Minimum object area (``DETECT_MINAREA``).
    wcs : astropy.wcs.WCS, optional
        WCS for sky coordinate assignment.
    sn : float
        Minimum S/N for output.
    bg_size : int, optional
        Background grid size (``BACK_SIZE``).
    sort : bool
        Sort detections by decreasing brightness.
    reject_negative : bool
        Reject objects with negative flux.
    mask_to_nans : bool
        Replace detection-masked pixels with NaN before running
        SExtractor. Default True.
    checkimages : list of str
        SExtractor checkimage types to return (e.g. ``'BACKGROUND'``,
        ``'SEGMENTATION'``).
    extra_params : list of str
        Extra SExtractor output parameters (see ``sex -dp``).
    extra : dict
        Extra SExtractor configuration parameters (see ``sex -dd``).
    psf : str, optional
        Path to PSFEx PSF model file for PSF photometry.
    catfile : str, optional
        Copy the output catalogue to this path.
    _workdir : str, optional
        Keep temporary files in this directory (for debugging).
    _tmpdir : str, optional
        Create temp directory inside this path.
    _exe : str, optional
        Full path to SExtractor executable.
    verbose : bool or callable
        Print progress messages.

    Returns
    -------
    astropy.table.Table or list
        Table of detected objects. If *checkimages* is non-empty,
        returns ``[table, checkimage1, checkimage2, ...]``.
    """

    # Simple wrapper around print for logging in verbose mode only
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    if filter_type not in ('conv', 'matched'):
        raise ValueError(f"Unknown filter_type '{filter_type}', should be 'conv' or 'matched'")

    # Find the binary
    binname = None

    if _exe is not None:
        # Check user-provided binary path, and fail if not found
        if os.path.isfile(_exe):
            binname = _exe
    else:
        # Find SExtractor binary in common paths
        for exe in ['sex', 'sextractor', 'source-extractor']:
            binname = shutil.which(exe)
            if binname is not None:
                break

    if binname is None:
        log("Can't find SExtractor binary")
        return None
    # else:
    #     log("Using SExtractor binary at", binname)

    workdir = _workdir if _workdir is not None else tempfile.mkdtemp(prefix='sex', dir=_tmpdir)
    obj = None

    if mask is None:
        # Create minimal mask
        mask = ~np.isfinite(image)
    else:
        # Ensure the mask is boolean array
        mask = mask.astype(bool)

    # Build detection mask: non-finite pixels plus optional user-provided
    # detection mask.  When mask_to_nans is True, these pixels are set to NaN
    # so that SExtractor ignores them during detection and deblending.  The
    # user mask (FLAG_IMAGE) is kept separate for flagging only, so that
    # bright objects with partially masked cores are not fragmented.
    mask_det = ~np.isfinite(image)
    if mask_detect is not None:
        mask_det = mask_det | np.asarray(mask_detect, dtype=bool)

    if mask_to_nans and mask_det.any():
        image = (
            image.copy() if np.issubdtype(image.dtype, np.floating) else image.astype(np.float64)
        )
        image[mask_det] = np.nan

    kernel = make_kernel(r0, ext=2.0) if r0 else None

    if kernel is not None and filter_type == 'matched':
        scale = _filtered_noise_scale(
            image,
            mask | mask_det,
            kernel,
            err=err,
            bg_size=bg_size or extra.get('BACK_SIZE', 64),
        )
        thresh = thresh * scale
        log(f"Filtered image noise is {scale:.3g} of unfiltered, using DETECT_THRESH {thresh:.3g}")

    # Prepare
    if type(image) == str:
        # FIXME: this mode of operation is currently broken!
        imagename = image
    else:
        imagename = os.path.join(workdir, 'image.fits')
        fits.writeto(imagename, image, header, overwrite=True)

    # Dummy config filename, to prevent loading from current dir
    confname = os.path.join(workdir, 'empty.conf')
    utils.file_write(confname)

    opts = {
        'c': confname,
        'VERBOSE_TYPE': 'QUIET',
        'DETECT_MINAREA': minarea,
        'GAIN': gain,
        'DETECT_THRESH': thresh,
        'WEIGHT_TYPE': 'BACKGROUND',
        'MASK_TYPE': 'NONE',  # both 'CORRECT' and 'BLANK' seem to cause systematics?
        'SATUR_LEVEL': np.nanmax(image[~mask]) + 1,  # Saturation should be handled in external mask
    }

    if bg_size is not None:
        opts['BACK_SIZE'] = bg_size

    if err is not None:
        # User-provided noise model
        err = err.copy().astype(np.double)
        err[~np.isfinite(err)] = 1e30
        err[err == 0] = 1e30

        errname = os.path.join(workdir, 'errors.fits')
        fits.writeto(errname, err, overwrite=True)
        opts['WEIGHT_IMAGE'] = errname
        opts['WEIGHT_TYPE'] = 'MAP_RMS'

    flagsname = os.path.join(workdir, 'flags.fits')
    fits.writeto(flagsname, mask.astype(np.int16), overwrite=True)
    opts['FLAG_IMAGE'] = flagsname

    if np.isscalar(aper):
        opts['PHOT_APERTURES'] = aper * 2  # SExtractor expects diameters, not radii
        size = ''
    else:
        opts['PHOT_APERTURES'] = ','.join([str(_ * 2) for _ in aper])
        size = '[%d]' % len(aper)

    checknames = [os.path.join(workdir, _.replace('-', 'M_') + '.fits') for _ in checkimages]
    if checkimages:
        opts['CHECKIMAGE_TYPE'] = ','.join(checkimages)
        opts['CHECKIMAGE_NAME'] = ','.join(checknames)

    params = [
        'MAG_APER' + size,
        'MAGERR_APER' + size,
        'FLUX_APER' + size,
        'FLUXERR_APER' + size,
        'X_IMAGE',
        'Y_IMAGE',
        'ERRX2_IMAGE',
        'ERRY2_IMAGE',
        'A_IMAGE',
        'B_IMAGE',
        'THETA_IMAGE',
        'FLUX_RADIUS',
        'FWHM_IMAGE',
        'FLAGS',
        'IMAFLAGS_ISO',
        'BACKGROUND',
    ]
    params += extra_params

    if psf is not None:
        opts['PSF_NAME'] = psf
        params += [
            'MAG_PSF',
            'MAGERR_PSF',
            'FLUX_PSF',
            'FLUXERR_PSF',
            'XPSF_IMAGE',
            'YPSF_IMAGE',
            'SPREAD_MODEL',
            'SPREADERR_MODEL',
            'CHI2_PSF',
        ]

    paramname = os.path.join(workdir, 'cfg.param')
    with open(paramname, 'w') as paramfile:
        paramfile.write("\n".join(params))
    opts['PARAMETERS_NAME'] = paramname

    catname = os.path.join(workdir, 'out.cat')
    opts['CATALOG_NAME'] = catname
    opts['CATALOG_TYPE'] = 'FITS_LDAC'

    if kernel is None:
        opts['FILTER'] = 'N'
    else:
        kernelname = os.path.join(workdir, 'kernel.txt')
        np.savetxt(
            kernelname,
            kernel / np.sum(kernel),
            fmt='%.6f',
            header='CONV NORM',
            comments='',
        )
        opts['FILTER'] = 'Y'
        opts['FILTER_NAME'] = kernelname

    opts.update(extra)

    # Build the command line
    cmd = binname + ' ' + shlex.quote(imagename) + ' ' + utils.format_astromatic_opts(opts)
    if not verbose:
        cmd += ' > /dev/null 2>/dev/null'
    log('Will run SExtractor like that:')
    log(cmd)

    # Run the command!

    res = os.system(cmd)

    if res == 0 and os.path.exists(catname):
        log('SExtractor run succeeded')
        obj = Table.read(catname, hdu=2)
        obj.meta.clear()  # Remove unnecessary entries from the metadata

        idx = (obj['X_IMAGE'] > edge) & (obj['X_IMAGE'] < image.shape[1] - edge)
        idx &= (obj['Y_IMAGE'] > edge) & (obj['Y_IMAGE'] < image.shape[0] - edge)

        if np.isscalar(aper):
            if sn:
                idx &= obj['MAGERR_APER'] < 1.0 / sn
            if reject_negative:
                idx &= obj['FLUX_APER'] > 0
        else:
            if sn:
                idx &= np.all(obj['MAGERR_APER'] < 1.0 / sn, axis=1)
            if reject_negative:
                idx &= np.all(obj['FLUX_APER'] > 0, axis=1)

        obj = obj[idx]

        if wcs is None and header is not None:
            wcs = WCS(header)

        if wcs is not None:
            obj['ra'], obj['dec'] = wcs.all_pix2world(obj['X_IMAGE'], obj['Y_IMAGE'], 1)
        else:
            obj['ra'], obj['dec'] = (
                np.zeros_like(obj['X_IMAGE']),
                np.zeros_like(obj['Y_IMAGE']),
            )

        obj['FLAGS'][obj['IMAFLAGS_ISO'] > 0] |= 0x100  # Masked pixels in the footprint
        obj.remove_column('IMAFLAGS_ISO')  # We do not need this column

        # Convert variances to rms
        obj['ERRX2_IMAGE'] = np.sqrt(obj['ERRX2_IMAGE'])
        obj['ERRY2_IMAGE'] = np.sqrt(obj['ERRY2_IMAGE'])

        for _, __ in [
            ['X_IMAGE', 'x'],
            ['Y_IMAGE', 'y'],
            ['ERRX2_IMAGE', 'xerr'],
            ['ERRY2_IMAGE', 'yerr'],
            ['FLUX_APER', 'flux'],
            ['FLUXERR_APER', 'fluxerr'],
            ['MAG_APER', 'mag'],
            ['MAGERR_APER', 'magerr'],
            ['BACKGROUND', 'bg'],
            ['FLAGS', 'flags'],
            ['FWHM_IMAGE', 'fwhm'],
            ['A_IMAGE', 'a'],
            ['B_IMAGE', 'b'],
            ['THETA_IMAGE', 'theta'],
        ]:
            obj.rename_column(_, __)

        if psf:
            for _, __ in [
                ['XPSF_IMAGE', 'x_psf'],
                ['YPSF_IMAGE', 'y_psf'],
                ['MAG_PSF', 'mag_psf'],
                ['MAGERR_PSF', 'magerr_psf'],
                ['FLUX_PSF', 'flux_psf'],
                ['FLUXERR_PSF', 'fluxerr_psf'],
                ['CHI2_PSF', 'chi2_psf'],
                ['SPREAD_MODEL', 'spread_model'],
                ['SPREADERR_MODEL', 'spreaderr_model'],
            ]:
                if _ in obj.keys():
                    obj.rename_column(_, __)
                    if 'mag' in __:
                        obj[__][obj[__] == 99] = np.nan  # TODO: use masked column here?

        # SExtractor uses 1-based pixel coordinates
        obj['x'] -= 1
        obj['y'] -= 1

        if 'x_psf' in obj.keys():
            obj['x_psf'] -= 1
            obj['y_psf'] -= 1

        obj.meta['aper'] = aper

        if sort:
            if np.isscalar(aper):
                obj.sort('flux', reverse=True)
            else:
                # Table sorting by vector columns seems to be broken?..
                obj = obj[np.argsort(-obj['flux'][:, 0])]

        if catfile is not None:
            shutil.copyfile(catname, catfile)
            log("Catalogue stored to", catfile)

    else:
        log("Error", res, "running SExtractor")

    result = obj

    if checkimages:
        result = [result]

        for name in checknames:
            if os.path.exists(name):
                result.append(fits.getdata(name))
            else:
                log("Cannot find requested output checkimage file", name)
                result.append(None)

    if _workdir is None:
        shutil.rmtree(workdir)

    return result


def _empty_table(get_segmentation=False):
    """
    Return empty table with correct structure.

    Parameters
    ----------
    get_segmentation : bool
        If True, return tuple (table, None), otherwise just table

    Returns
    -------
    table : astropy.table.Table
        Empty table with standard columns
    segm : None (optional)
        None segmentation map if get_segmentation=True
    """
    obj = Table()
    obj['x'] = []
    obj['y'] = []
    obj['flux'] = []
    obj['fluxerr'] = []
    obj['mag'] = []
    obj['magerr'] = []
    obj['fwhm'] = []
    obj['a'] = []
    obj['b'] = []
    obj['theta'] = []
    obj['bg'] = []
    obj['flags'] = []
    obj['xerr'] = []
    obj['yerr'] = []

    if get_segmentation:
        return obj, None
    else:
        return obj


class ConstantBackground:
    def __init__(self, value, rms, shape):
        self.background = np.full(shape, value)
        self.background_rms = np.full(shape, rms)


def get_value(val):
    """Get array from either Quantity or ndarray"""
    if hasattr(val, 'value'):
        return val.value
    else:
        return np.asarray(val)


def get_objects_photutils(
    image,
    header=None,
    mask=None,
    mask_detect=None,
    err=None,
    # Detection parameters
    thresh=2.0,
    method='segmentation',
    deblend=True,
    minarea=5,
    saturation=None,
    # Segmentation-specific parameters
    npixels=5,
    nlevels=32,
    contrast=0.001,
    connectivity=8,
    # StarFinder-specific parameters
    fwhm=3.0,
    sharplo=0.2,
    sharphi=1.0,
    roundlo=-1.0,
    roundhi=1.0,
    # Photometry parameters
    aper=3.0,
    bkgann=None,
    # Background parameters
    bg_size=64,
    subtract_bg=True,
    # Filtering parameters
    edge=0,
    sn=3.0,
    # Output control
    wcs=None,
    get_segmentation=False,
    verbose=False,
    **kwargs,
):
    """
    Detect sources in image using photutils detection algorithms.

    This function provides an alternative to get_objects_sep() using
    photutils instead of SEP. It supports multiple detection methods
    including segmentation-based detection with deblending and
    point source detection using DAOStarFinder or IRAFStarFinder.

    Parameters
    ----------
    image : numpy.ndarray
        2D image array
    header : astropy.io.fits.Header, optional
        FITS header for WCS information
    mask : numpy.ndarray, optional
        Boolean mask (True = masked pixel). Used for background estimation,
        photometry, and flagging (0x100). Not used for detection itself.
    mask_detect : numpy.ndarray, optional
        Boolean mask for detection (True = exclude from detection). OR-ed with
        non-finite pixel mask. If None, only non-finite pixels are excluded
        from detection.
    err : numpy.ndarray, optional
        Error/uncertainty map. If None, uses background RMS
    thresh : float, optional
        Detection threshold in sigma units (default: 2.0)
    method : str, optional
        Detection method: 'segmentation', 'dao', or 'iraf' (default: 'segmentation')
    deblend : bool, optional
        Apply deblending for segmentation method (default: True)
    minarea : int, optional
        Minimum source area in pixels (default: 5)
    saturation : float, optional
        Saturation threshold for flagging saturated sources. Sources with
        peak pixel values exceeding this threshold will have flag 0x004 set.
        If None (default), saturation detection is disabled.
    npixels : int, optional
        Minimum connected pixels for segmentation (default: 5)
    nlevels : int, optional
        Number of deblending levels (default: 32)
    contrast : float, optional
        Deblending contrast threshold (default: 0.001)
    connectivity : int, optional
        Pixel connectivity (4 or 8) for segmentation (default: 8)
    fwhm : float, optional
        FWHM for StarFinder methods in pixels (default: 3.0)
    sharplo : float, optional
        Lower sharpness bound for StarFinder (default: 0.2)
    sharphi : float, optional
        Upper sharpness bound for StarFinder (default: 1.0)
    roundlo : float, optional
        Lower roundness bound for StarFinder (default: -1.0)
    roundhi : float, optional
        Upper roundness bound for StarFinder (default: 1.0)
    aper : float, optional
        Aperture radius in pixels (default: 3.0)
    bkgann : tuple, optional
        Background annulus (inner, outer) radii in pixels
    bg_size : int, optional
        Background estimation box size (default: 64)
    subtract_bg : bool, optional
        Subtract background before detection (default: True)
    edge : int, optional
        Edge exclusion in pixels (default: 0)
    sn : float, optional
        Minimum S/N ratio (default: 3.0)
    wcs : astropy.wcs.WCS, optional
        WCS for coordinate conversion. If None, extracted from header
    get_segmentation : bool, optional
        Return segmentation map (only for method='segmentation') (default: False)
    verbose : bool or callable, optional
        Verbose output (default: False)
    **kwargs
        Additional parameters passed to photutils functions

    Returns
    -------
    table : astropy.table.Table
        Table of detected sources with columns:
        - x, y: pixel coordinates (0-indexed)
        - xerr, yerr: position errors
        - flux, fluxerr: aperture flux and error
        - mag, magerr: instrumental magnitude and error
        - fwhm: FWHM estimate
        - a, b: semi-major and semi-minor axes
        - theta: position angle
        - bg: local background
        - flags: detection flags
        - ra, dec: WCS coordinates (if WCS available)
    segm : photutils.segmentation.SegmentationImage, optional
        Segmentation map (only if get_segmentation=True and method='segmentation')

    Notes
    -----
    The function follows the same workflow as get_objects_sep():
    1. Validate inputs and create mask from NaNs
    2. Estimate background using Background2D
    3. Optionally subtract background
    4. Detect sources using selected method
    5. Measure aperture photometry
    6. Apply quality filters
    7. Add WCS coordinates if available
    8. Return table with standard columns

    Detection methods:
    - 'segmentation': Uses detect_sources() with optional deblending.
      Best for extended sources and crowded fields.
    - 'dao': Uses DAOStarFinder for point sources.
      Best for stellar fields with well-defined PSF.
    - 'iraf': Uses IRAFStarFinder for IRAF-compatible detection.
      Similar to 'dao' but with IRAF-style parameters.

    Examples
    --------
    Basic segmentation detection:

    >>> obj = get_objects_photutils(image, thresh=3.0, aper=5.0)

    Segmentation with deblending:

    >>> obj = get_objects_photutils(
    ...     image, method='segmentation', deblend=True,
    ...     nlevels=32, contrast=0.001
    ... )

    Point source detection:

    >>> obj = get_objects_photutils(
    ...     image, method='dao', fwhm=3.0, thresh=5.0
    ... )

    With background annulus:

    >>> obj = get_objects_photutils(
    ...     image, aper=5.0, bkgann=(10.0, 15.0)
    ... )

    Get segmentation map:

    >>> obj, segm = get_objects_photutils(
    ...     image, method='segmentation', get_segmentation=True
    ... )
    """
    # Validate inputs
    if image.ndim != 2:
        raise ValueError("Image must be 2D array")

    # Setup logging
    log = (verbose if callable(verbose) else print) if verbose else lambda *args, **kwargs: None

    # Create detection mask from NaNs and optional mask_detect
    mask_det = ~np.isfinite(image)
    if mask_detect is not None:
        mask_det = mask_det | np.asarray(mask_detect, dtype=bool)

    if mask is None:
        mask = np.zeros(image.shape, dtype=bool)
    else:
        mask = np.array(mask).astype(bool)

    # Saturation map
    if saturation is not None:
        log(f'Using saturation level {saturation:.2f}')

        smask = image >= saturation

        # Let's subtract saturation mask from user-provided one so that it does not prevent proper segmentation
        mask = mask & (~smask)
    else:
        smask = np.zeros(image.shape, dtype=bool)

    total_mask = mask | mask_det | smask

    # Extract WCS from header if provided
    if wcs is None and header is not None:
        try:
            wcs = WCS(header)
            if not wcs.is_celestial:
                wcs = None
        except Exception:
            wcs = None

    # Estimate background using photutils
    log(f'Estimating background with {bg_size}x{bg_size} grid')

    try:
        bkg = photutils.background.Background2D(
            image,
            box_size=bg_size,
            mask=total_mask,
            bkg_estimator=photutils.background.ModeEstimatorBackground(),
            exclude_percentile=10,
        )
    except Exception as e:
        log(f'Warning: Background estimation failed: {e}')
        # Fallback to simple median
        bkg = ConstantBackground(
            np.nanmedian(image[~total_mask]) if np.any(~total_mask) else 0.0,
            np.nanstd(image[~total_mask]) if np.any(~total_mask) else 1.0,
            image.shape,
        )

    # These things are not cached internally, so let's avoid re-computing them
    bkg_back = bkg.background
    bkg_rms = bkg.background_rms

    # Optionally subtract background
    if subtract_bg:
        image_bgsub = image - bkg.background
        log(
            f'Subtracting background: median {np.nanmedian(bkg_back):.2f}, '
            f'rms {np.nanmedian(bkg_rms):.2f}'
        )
    else:
        image_bgsub = image.copy()

    # Create or use error map
    if err is None:
        err = bkg_rms
        log('Using background RMS as error map')
    else:
        log('Using provided error map')

    # Initialize variables for different methods
    segm = None
    catalog = None
    sources = None

    # Source detection based on different methods
    if method == 'segmentation':
        # Detect sources via segmentation
        threshold = thresh * err

        log(f'Detecting sources with threshold {thresh} sigma, at least {npixels} pixels')
        segm = photutils.segmentation.detect_sources(
            image_bgsub,
            threshold=threshold,
            **{_PU_NPIXELS: npixels},
            connectivity=connectivity,
            mask=mask_det,
        )

        if segm is None or len(segm.labels) == 0:
            log('No sources detected')
            return _empty_table(get_segmentation)

        log(f'Detected {len(segm.labels)} initial segments')

        # Optionally deblend sources
        if deblend and len(segm.labels) > 0:
            log(f'Deblending with nlevels {nlevels}, contrast {contrast}')
            try:
                segm_deblend = photutils.segmentation.deblend_sources(
                    image_bgsub,
                    segm,
                    **{_PU_NPIXELS: npixels, _PU_NLEVELS: nlevels},
                    contrast=contrast,
                )
                segm = segm_deblend
                log(f'Deblended to {len(segm.labels)} sources')
            except Exception as e:
                log(f'Warning: Deblending failed: {e}')

        # Extract source properties
        catalog = photutils.segmentation.SourceCatalog(
            image_bgsub,
            segm,
            error=err,
            mask=mask_det,
            background=bkg_back if subtract_bg else None,
        )

        # Convert to arrays (handle both Quantity and ndarray)
        x = get_value(getattr(catalog, _PU_XCENTROID))
        y = get_value(getattr(catalog, _PU_YCENTROID))
        area = get_value(catalog.area)

    elif method in ['dao', 'iraf']:
        # Calculate threshold
        threshold_value = thresh * np.nanmedian(err)

        if _PHOTUTILS_3:
            range_kw = dict(
                sharpness_range=(sharplo, sharphi), roundness_range=(roundlo, roundhi)
            )
        else:
            range_kw = dict(sharplo=sharplo, sharphi=sharphi, roundlo=roundlo, roundhi=roundhi)

        # Select appropriate finder
        if method == 'dao':
            log(f'Using DAOStarFinder with fwhm={fwhm}, threshold={thresh} sigma')
            finder = photutils.detection.DAOStarFinder(
                fwhm=fwhm,
                threshold=threshold_value,
                **range_kw,
                exclude_border=True,
            )
        else:  # method == 'iraf'
            log(f'Using IRAFStarFinder with fwhm={fwhm}, threshold={thresh} sigma')
            finder = photutils.detection.IRAFStarFinder(
                fwhm=fwhm,
                threshold=threshold_value,
                **range_kw,
                exclude_border=True,
            )

        # Find sources
        try:
            sources = finder(image_bgsub, mask=mask_det)
        except Exception as e:
            log(f'Warning: Source detection failed: {e}')
            sources = None

        if sources is None or len(sources) == 0:
            log('No sources detected')
            return _empty_table(get_segmentation=False)

        log(f'Detected {len(sources)} sources')

        # Extract positions (handle both Quantity and ndarray)
        x = get_value(sources[_PU_XCENTROID])
        y = get_value(sources[_PU_YCENTROID])
        # StarFinder doesn't provide area, use approximate
        area = np.full(len(sources), np.pi * (fwhm / 2) ** 2)

    else:
        raise ValueError(f"Unknown method: {method}. Use 'segmentation', 'dao', or 'iraf'")

    # Aperture photometry
    log(f'Performing aperture photometry with {aper} pixels aperture')

    # Create apertures at detected positions
    positions = np.column_stack([x, y])
    apertures = photutils.aperture.CircularAperture(positions, r=aper)

    # Optional background annulus
    if bkgann is not None:
        log(f'Using background annulus: {bkgann}')
        bkg_apertures = photutils.aperture.CircularAnnulus(
            positions, r_in=bkgann[0], r_out=bkgann[1]
        )

        # Measure background
        bkg_phot = photutils.aperture.aperture_photometry(
            image_bgsub, bkg_apertures, error=err, mask=mask
        )
        bkg_mean = bkg_phot['aperture_sum'] / bkg_apertures.area

        # Apply background correction to aperture
        phot_table = photutils.aperture.aperture_photometry(
            image_bgsub, apertures, error=err, mask=mask
        )

        # Handle both Quantity and ndarray
        aper_sum = get_value(phot_table['aperture_sum'])
        aper_sum_err = get_value(phot_table['aperture_sum_err'])
        bkg_mean_arr = get_value(bkg_mean)

        flux = aper_sum - bkg_mean_arr * apertures.area
        fluxerr = aper_sum_err
    else:
        # Simple aperture photometry
        phot_table = photutils.aperture.aperture_photometry(
            image_bgsub, apertures, error=err, mask=mask
        )

        # Handle both Quantity and ndarray
        flux = get_value(phot_table['aperture_sum'])
        fluxerr = get_value(phot_table['aperture_sum_err'])

    # Convert to magnitudes
    with np.errstate(divide='ignore', invalid='ignore'):
        mag = -2.5 * np.log10(flux)
        magerr = 2.5 / np.log(10) * fluxerr / flux

    # Build output table
    obj = Table()
    obj['x'] = x
    obj['y'] = y
    obj['flux'] = flux
    obj['fluxerr'] = fluxerr
    obj['mag'] = mag
    obj['magerr'] = magerr
    if segm is not None:
        obj['label'] = catalog.labels

    # Add shape parameters
    if method == 'segmentation':
        # Extract from catalog (handle both Quantity and ndarray)
        semimajor = get_value(getattr(catalog, _PU_SEMIMAJOR))
        semiminor = get_value(getattr(catalog, _PU_SEMIMINOR))
        orientation = get_value(catalog.orientation)

        obj['a'] = semimajor * 2.355  # Convert sigma to FWHM
        obj['b'] = semiminor * 2.355
        obj['theta'] = orientation
        obj['fwhm'] = (obj['a'] + obj['b']) / 2
        obj['flags'] = np.zeros(len(obj), dtype=int)

        # Set detection flags for segmentation method
        try:
            # 0x002: Deblended sources
            if deblend and segm is not None and hasattr(segm, 'deblended_labels'):
                deblended_labels = set(segm.deblended_labels)
                obj['flags'][np.isin(obj['label'], deblended_labels)] |= 0x002

            # 0x008: Footprint truncated at image boundary
            bbox_xmin = get_value(catalog.bbox_xmin)
            bbox_xmax = get_value(catalog.bbox_xmax)
            bbox_ymin = get_value(catalog.bbox_ymin)
            bbox_ymax = get_value(catalog.bbox_ymax)

            for i in range(len(obj)):
                if (
                    bbox_xmin[i] == 0
                    or bbox_xmax[i] >= image.shape[1]
                    or bbox_ymin[i] == 0
                    or bbox_ymax[i] >= image.shape[0]
                ):
                    obj['flags'][i] |= 0x008

            # 0x004: Saturated sources (if saturation threshold provided)
            if saturation is not None:
                max_val = get_value(catalog.max_value)
                obj['flags'][max_val >= saturation] |= 0x004

        except Exception as e:
            log(f'Warning: Flag detection failed for segmentation: {e}')

    else:  # StarFinder
        obj['fwhm'] = np.full(len(obj), fwhm)
        obj['a'] = obj['fwhm']
        obj['b'] = obj['fwhm']
        obj['theta'] = np.zeros(len(obj))
        obj['flags'] = np.zeros(len(obj), dtype=int)

        # Set detection flags for StarFinder methods
        try:
            # 0x010: Poor quality metrics (sharpness/roundness near rejection thresholds)
            margin = 0.1  # 10% margin from thresholds

            if 'sharpness' in sources.colnames:
                sharp = get_value(sources['sharpness'])
                poor_sharp = (sharp < sharplo * (1 + margin)) | (sharp > sharphi * (1 - margin))
                obj['flags'][poor_sharp] |= 0x010

            if 'roundness1' in sources.colnames:
                round1 = get_value(sources['roundness1'])
                poor_round = (round1 < roundlo * (1 + margin)) | (round1 > roundhi * (1 - margin))
                obj['flags'][poor_round] |= 0x010

            # 0x008: Truncated at boundary (near edge, even though exclude_border=True)
            near_edge = (x <= 1) | (x >= image.shape[1] - 2) | (y <= 1) | (y >= image.shape[0] - 2)
            obj['flags'][near_edge] |= 0x008

            # 0x004: Saturated sources
            if saturation is not None and 'peak' in sources.colnames:
                peak = get_value(sources['peak'])
                obj['flags'][peak >= saturation] |= 0x004

        except Exception as e:
            log(f'Warning: Flag detection failed for StarFinder: {e}')

    # 0x100: User-masked pixels in footprint (both methods)
    try:
        if np.any(mask):
            if method == 'segmentation':
                # Use segmentation map
                labels = list(set(segm.data[mask]))  # footprints with masked pixels
                obj['flags'][np.isin(obj['label'], labels)] |= 0x100
            else:
                # Check source apertures for masked pixels
                positions = np.column_stack([obj['x'], obj['y']])
                apertures = photutils.aperture.CircularAperture(positions, r=fwhm / 2)
                mres = aperture_photometry(mask.astype(int), apertures, method='center')
                obj['flags'][mres['aperture_sum'] > 0] |= 0x100
    except Exception as e:
        log(f'Warning: Masked pixel detection failed: {e}')

    # Add background at each source
    if method == 'segmentation':
        bg_at_centroid = get_value(catalog.background_centroid)
        obj['bg'] = bg_at_centroid
    else:
        obj['bg'] = [
            bkg_back[_y, _x]
            if _x >= 0 and _x < image.shape[1] and _y >= 0 and _y < image.shape[0]
            else np.nan
            for _x, _y in zip(obj['x'].astype(int), obj['y'].astype(int))
        ]

    # Add position errors (simple estimate based on S/N)
    with np.errstate(divide='ignore', invalid='ignore'):
        positional_error = 0.5 / (flux / fluxerr)
        positional_error = np.clip(positional_error, 0.1, 5.0)

    obj['xerr'] = positional_error
    obj['yerr'] = positional_error

    # Add metadata
    obj.meta['aper'] = aper
    if bkgann is not None:
        obj.meta['bkgann'] = bkgann
    obj.meta['method'] = method
    obj.meta['thresh'] = thresh
    if method == 'segmentation':
        obj.meta['deblend'] = deblend

    # Apply quality filters
    log(f'Applying quality filters: edge={edge}, sn={sn}, minarea={minarea}')

    # Edge filter
    if edge > 0:
        idx = (obj['x'] > edge) & (obj['x'] < image.shape[1] - edge)
        idx &= (obj['y'] > edge) & (obj['y'] < image.shape[0] - edge)
    else:
        idx = np.ones(len(obj), dtype=bool)

    # Area filter (for segmentation)
    if method == 'segmentation':
        idx &= area >= minarea

    # S/N filter
    if sn > 0:
        with np.errstate(divide='ignore', invalid='ignore'):
            obj_sn = flux / fluxerr
        idx &= obj_sn > sn

    # Positive flux filter
    idx &= flux > 0

    # Apply filters
    n_before = len(obj)
    obj = obj[idx]

    # Update segmentation map if needed
    if method == 'segmentation' and get_segmentation and segm is not None:
        # Filter segmentation to keep only selected sources
        # Note: This keeps the original segmentation but user can cross-reference with obj table
        pass

    log(f'Filtered {n_before} -> {len(obj)} sources')

    # Sort by brightness (flux, descending)
    if len(obj) > 0:
        obj.sort('flux', reverse=True)

    # Add RA/Dec if WCS available
    if wcs is not None and wcs.has_celestial:
        try:
            coords = wcs.all_pix2world(obj['x'], obj['y'], 0)
            obj['ra'] = coords[0]
            obj['dec'] = coords[1]
            log('Added WCS coordinates (RA, Dec)')
        except Exception as e:
            log(f'Warning: WCS conversion failed: {e}')

    log(f'Returning {len(obj)} sources')

    # Return results
    if get_segmentation:
        if method == 'segmentation':
            return obj, segm.data
        else:
            log('Warning: get_segmentation=True but method is not segmentation')
            return obj, None
    else:
        return obj
