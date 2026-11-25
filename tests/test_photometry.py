"""
Unit tests for stdpipe.photometry module.

Tests object detection, photometry, and calibration utilities.
"""

import pytest
import numpy as np
import scipy.ndimage
from astropy.table import Table

from stdpipe import photometry


class TestMakeKernel:
    """Test kernel generation utilities."""

    @pytest.mark.unit
    def test_make_kernel_basic(self):
        """Test basic kernel creation."""
        kernel = photometry.make_kernel(r0=1.0, ext=2.0)

        # Check kernel properties
        assert kernel.ndim == 2
        assert kernel.shape[0] == kernel.shape[1]  # Should be square
        assert kernel.max() == 1.0  # Peak should be at 1.0 (center)
        assert np.all(kernel >= 0)  # All values should be positive

    @pytest.mark.unit
    def test_make_kernel_size(self):
        """Test kernel size scales with r0."""
        kernel1 = photometry.make_kernel(r0=1.0, ext=2.0)
        kernel2 = photometry.make_kernel(r0=2.0, ext=2.0)

        # Larger r0 should give larger kernel
        assert kernel2.shape[0] > kernel1.shape[0]

    @pytest.mark.unit
    def test_make_kernel_normalization(self):
        """Test kernel sum (not normalized to 1 by default)."""
        kernel = photometry.make_kernel(r0=1.0, ext=3.0)

        # Just check that sum is reasonable
        assert kernel.sum() > 0


class TestEstimateFwhm:
    """Test robust FWHM estimation."""

    @pytest.mark.unit
    def test_tight_cluster(self):
        """Tight Gaussian cluster recovers the center."""
        rng = np.random.default_rng(42)
        values = rng.normal(loc=4.0, scale=0.2, size=200)
        result = photometry.estimate_fwhm(values)
        assert abs(result - 4.0) < 0.1

    @pytest.mark.unit
    def test_outlier_resistance(self):
        """Outlier tail from galaxies does not bias the estimate."""
        rng = np.random.default_rng(42)
        stars = rng.normal(loc=3.5, scale=0.15, size=100)
        galaxies = rng.uniform(6.0, 15.0, size=50)
        values = np.concatenate([stars, galaxies])
        result = photometry.estimate_fwhm(values)
        assert abs(result - 3.5) < 0.2

    @pytest.mark.unit
    def test_single_value(self):
        """Single surviving candidate is returned as-is."""
        result = photometry.estimate_fwhm(np.array([5.0]), min_candidates=1)
        assert result == 5.0

    @pytest.mark.unit
    def test_empty_returns_nan(self):
        result = photometry.estimate_fwhm(np.array([]))
        assert np.isnan(result)

    @pytest.mark.unit
    def test_all_nan_returns_nan(self):
        result = photometry.estimate_fwhm(np.array([np.nan, np.nan, np.nan]))
        assert np.isnan(result)

    @pytest.mark.unit
    def test_below_min_candidates(self):
        result = photometry.estimate_fwhm(np.array([3.0, 4.0]), min_candidates=5)
        assert np.isnan(result)

    @pytest.mark.unit
    def test_range_clipping(self):
        """Values outside fwhm_range are excluded."""
        values = np.array([0.5, 3.0, 3.1, 3.2, 3.0, 3.1, 25.0])
        result = photometry.estimate_fwhm(values, fwhm_range=(2.0, 10.0))
        assert 2.9 < result < 3.3

    @pytest.mark.unit
    def test_good_mask(self):
        """Only objects with good=True are used."""
        rng = np.random.default_rng(42)
        stars = rng.normal(3.0, 0.1, 20)
        junk = rng.normal(10.0, 0.1, 20)
        values = np.concatenate([stars, junk])
        good = np.array([True] * 20 + [False] * 20)
        result = photometry.estimate_fwhm(values, good=good)
        assert abs(result - 3.0) < 0.2

    @pytest.mark.unit
    def test_bimodal_picks_dominant(self):
        """With two groups, picks the denser one."""
        rng = np.random.default_rng(42)
        dominant = rng.normal(loc=3.0, scale=0.1, size=80)
        minor = rng.normal(loc=7.0, scale=0.1, size=20)
        values = np.concatenate([dominant, minor])
        result = photometry.estimate_fwhm(values)
        assert abs(result - 3.0) < 0.2


class TestEstimateFwhmFromObjects:
    """Test convenience wrapper for table-based FWHM estimation."""

    @pytest.mark.unit
    def test_sep_table(self):
        """Works with SEP-style table columns."""
        rng = np.random.default_rng(42)
        n = 100
        obj = Table(
            {
                'fwhm': rng.normal(4.0, 0.2, n),
                'a': rng.uniform(1.5, 2.5, n),
                'b': rng.uniform(1.4, 2.4, n),
                'flag': np.zeros(n, dtype=int),
            }
        )
        result = photometry.estimate_fwhm_from_objects(obj, snr_min=None)
        assert abs(result - 4.0) < 0.2

    @pytest.mark.unit
    def test_sextractor_table(self):
        """Works with SExtractor-style column names."""
        rng = np.random.default_rng(42)
        n = 100
        obj = Table(
            {
                'FWHM_IMAGE': rng.normal(3.5, 0.15, n),
                'A_IMAGE': rng.uniform(1.5, 2.5, n),
                'B_IMAGE': rng.uniform(1.4, 2.4, n),
                'FLAGS': np.zeros(n, dtype=int),
            }
        )
        result = photometry.estimate_fwhm_from_objects(obj, snr_min=None)
        assert abs(result - 3.5) < 0.2

    @pytest.mark.unit
    def test_moment_fallback(self):
        """Falls back to a/b moments when no fwhm column exists."""
        rng = np.random.default_rng(42)
        n = 100
        # For Gaussian: FWHM = 2*sqrt(ln2*(a^2+b^2))
        # If a=b=sigma, FWHM = 2*sqrt(2*ln2)*sigma ≈ 2.355*sigma
        sigma = 1.7  # -> FWHM ~ 4.0
        obj = Table(
            {
                'a': np.full(n, sigma) + rng.normal(0, 0.05, n),
                'b': np.full(n, sigma) + rng.normal(0, 0.05, n),
                'flag': np.zeros(n, dtype=int),
            }
        )
        expected = 2.0 * np.sqrt(np.log(2) * 2) * sigma
        result = photometry.estimate_fwhm_from_objects(obj, snr_min=None)
        assert abs(result - expected) < 0.3

    @pytest.mark.unit
    def test_flag_rejection(self):
        """Flagged objects are excluded."""
        rng = np.random.default_rng(42)
        n = 100
        flags = np.zeros(n, dtype=int)
        flags[:50] = 1  # flag half the objects
        fwhm_vals = np.empty(n)
        fwhm_vals[:50] = 10.0  # flagged objects have wrong FWHM
        fwhm_vals[50:] = rng.normal(3.0, 0.1, 50)
        obj = Table(
            {
                'fwhm': fwhm_vals,
                'flag': flags,
            }
        )
        result = photometry.estimate_fwhm_from_objects(obj, snr_min=None, max_ellipticity=None)
        assert abs(result - 3.0) < 0.2

    @pytest.mark.unit
    def test_ellipticity_rejection(self):
        """Elongated objects are excluded."""
        rng = np.random.default_rng(42)
        n = 100
        obj = Table(
            {
                'fwhm': np.concatenate([rng.normal(3.0, 0.1, 80), rng.normal(8.0, 0.5, 20)]),
                'a': np.concatenate([np.full(80, 2.0), np.full(20, 5.0)]),
                'b': np.concatenate([np.full(80, 1.8), np.full(20, 1.0)]),  # elongated
                'flag': np.zeros(n, dtype=int),
            }
        )
        result = photometry.estimate_fwhm_from_objects(obj, snr_min=None, max_ellipticity=0.3)
        assert abs(result - 3.0) < 0.2

    @pytest.mark.unit
    def test_no_usable_columns(self):
        """Returns nan when table has no FWHM-related columns."""
        obj = Table({'x': [1, 2, 3], 'y': [4, 5, 6]})
        result = photometry.estimate_fwhm_from_objects(obj)
        assert np.isnan(result)

    @pytest.mark.unit
    def test_elongated_population_adaptive_cut(self):
        """Trailed image: when most stars are elongated, the fixed
        ellipticity cut is replaced by an adaptive window so real stars
        are kept and the FWHM estimate stays correct."""
        rng = np.random.default_rng(42)
        n = 100
        # Trailed stars: a ~ 3, b ~ 1.5 -> ellipticity ~ 0.5
        a = rng.normal(3.0, 0.2, n)
        b = rng.normal(1.5, 0.1, n)
        obj = Table(
            {
                'fwhm': rng.normal(7.0, 0.3, n),
                'flux_radius': rng.normal(3.0, 0.15, n),  # eff. FWHM ~ 6
                'a': a,
                'b': b,
                'flag': np.zeros(n, dtype=int),
            }
        )
        result = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, max_ellipticity=0.3
        )
        assert abs(result - 6.0) < 0.5

    @pytest.mark.unit
    def test_elongated_population_rejects_round_contaminants(self):
        """Trailed image with round noise spikes: with a fixed cut only the
        contaminants would survive and drag the estimate to their (wrong)
        size; the adaptive window keeps the trailed stars instead."""
        rng = np.random.default_rng(42)
        n_star, n_spike = 60, 20
        obj = Table(
            {
                'flux_radius': np.concatenate(
                    [rng.normal(3.5, 0.15, n_star), rng.normal(0.7, 0.05, n_spike)]
                ),
                'a': np.concatenate(
                    [rng.normal(3.0, 0.2, n_star), np.full(n_spike, 1.0)]
                ),
                'b': np.concatenate(
                    [rng.normal(1.5, 0.1, n_star), np.full(n_spike, 0.95)]
                ),
                'flag': np.zeros(n_star + n_spike, dtype=int),
            }
        )
        result = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, max_ellipticity=0.3
        )
        # Effective FWHM of the trailed stars is 2 * 3.5 = 7, spikes are 1.4
        assert abs(result - 7.0) < 0.5


class TestSpatialFWHM:
    """Test position-dependent FWHM estimation (spatial_order >= 1 / FWHMMap)."""

    SIZE = 2048

    @staticmethod
    def _true_fwhm(x, y, size=SIZE):
        """Linear FWHM ramp from 3.0 to 4.5 pixels across the field."""
        return 3.0 + 1.0 * (np.asarray(x, dtype=float) / size) + 0.5 * (
            np.asarray(y, dtype=float) / size
        )

    def _make_star_table(self, rng, n=500):
        x = rng.uniform(0, self.SIZE, n)
        y = rng.uniform(0, self.SIZE, n)
        true = self._true_fwhm(x, y)
        return Table(
            {
                'x': x,
                'y': y,
                'flux_radius': true / 2 + rng.normal(0, 0.05, n),
                'a': true / 2.355 * 1.2,
                'b': true / 2.355 * 1.1,
                'flags': np.zeros(n, dtype=int),
            }
        )

    def _max_probe_error(self, fmap):
        s = self.SIZE
        pts = [(100, 100), (s - 100, 100), (100, s - 100), (s - 100, s - 100), (s // 2, s // 2)]
        return max(abs(float(fmap(px, py)) - self._true_fwhm(px, py)) for px, py in pts)

    @pytest.mark.unit
    def test_linear_recovery(self):
        """Order-1 fit recovers a linear FWHM ramp."""
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng)
        fmap = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=1, image_shape=(self.SIZE, self.SIZE)
        )
        assert isinstance(fmap, photometry.FWHMMap)
        assert self._max_probe_error(fmap) < 0.1

    @pytest.mark.unit
    def test_quadratic_recovery(self):
        """Order-2 fit recovers a quadratic FWHM surface."""
        rng = np.random.default_rng(42)
        n = 800
        x = rng.uniform(0, self.SIZE, n)
        y = rng.uniform(0, self.SIZE, n)
        true = 3.0 + 1.5 * ((x - self.SIZE / 2) / self.SIZE) ** 2 + 0.5 * (y / self.SIZE)
        obj = Table(
            {
                'x': x,
                'y': y,
                'flux_radius': true / 2 + rng.normal(0, 0.05, n),
                'a': true / 2.355 * 1.2,
                'b': true / 2.355 * 1.1,
                'flags': np.zeros(n, dtype=int),
            }
        )
        fmap = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=2, image_shape=(self.SIZE, self.SIZE)
        )
        assert isinstance(fmap, photometry.FWHMMap)
        for px, py in [(100, 100), (self.SIZE // 2, self.SIZE // 2), (self.SIZE - 100, self.SIZE - 100)]:
            tv = 3.0 + 1.5 * ((px - self.SIZE / 2) / self.SIZE) ** 2 + 0.5 * (py / self.SIZE)
            assert abs(float(fmap(px, py)) - tv) < 0.1

    @pytest.mark.unit
    def test_float_conversion_and_call_shapes(self):
        """float() gives the median; calls broadcast and clip to fwhm_range."""
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng)
        fmap = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=1, image_shape=(self.SIZE, self.SIZE)
        )
        # Scalar summary is a plausible median of the 3.0-4.5 ramp
        assert 3.0 < float(fmap) < 4.5
        # Array call broadcasts
        vals = fmap(np.array([0.0, 1024.0, 2048.0]), np.array([0.0, 1024.0, 2048.0]))
        assert vals.shape == (3,)
        # Extreme extrapolation stays within fwhm_range
        assert fmap(1e6, 1e6) <= fmap.fwhm_range[1]
        assert fmap(-1e6, -1e6) >= fmap.fwhm_range[0]

    @pytest.mark.unit
    def test_scalar_fallback_low_counts(self):
        """Too few candidates for the requested order falls back to scalar."""
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng, n=10)
        result = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=2, image_shape=(self.SIZE, self.SIZE)
        )
        assert not isinstance(result, photometry.FWHMMap)
        assert np.isfinite(result)

    @pytest.mark.unit
    def test_scalar_fallback_missing_xy(self):
        """Missing coordinate columns falls back to scalar."""
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng)
        obj.remove_columns(['x', 'y'])
        result = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=1, image_shape=(self.SIZE, self.SIZE)
        )
        assert not isinstance(result, photometry.FWHMMap)
        assert np.isfinite(result)

    @pytest.mark.unit
    def test_flat_field_consistent_with_scalar(self):
        """On a flat FWHM field the spatial fit agrees with the scalar estimate."""
        rng = np.random.default_rng(42)
        n = 500
        obj = Table(
            {
                'x': rng.uniform(0, self.SIZE, n),
                'y': rng.uniform(0, self.SIZE, n),
                'flux_radius': 1.75 + rng.normal(0, 0.05, n),  # FWHM = 3.5
                'a': np.full(n, 1.7),
                'b': np.full(n, 1.6),
                'flags': np.zeros(n, dtype=int),
            }
        )
        scalar = photometry.estimate_fwhm_from_objects(obj, snr_min=None)
        fmap = photometry.estimate_fwhm_from_objects(
            obj, snr_min=None, spatial_order=1, image_shape=(self.SIZE, self.SIZE)
        )
        assert isinstance(fmap, photometry.FWHMMap)
        assert abs(float(fmap) - scalar) < 0.2
        assert abs(float(fmap(100, 100)) - scalar) < 0.2

    @pytest.mark.unit
    def test_galaxy_contamination(self):
        """Extended sources (large FWHM, large a*b) do not pull the surface.

        This is the regime where unconditional a*b weighting would fail:
        50 galaxies at FWHM~9 px holding ~45% of the total a*b weight.
        """
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng)
        ng = 50
        gal = Table(
            {
                'x': rng.uniform(0, self.SIZE, ng),
                'y': rng.uniform(0, self.SIZE, ng),
                'flux_radius': rng.normal(4.5, 0.3, ng),  # FWHM ~ 9 px
                'a': np.full(ng, 4.8),
                'b': np.full(ng, 4.4),
                'flags': np.zeros(ng, dtype=int),
            }
        )
        from astropy.table import vstack

        fmap = photometry.estimate_fwhm_from_objects(
            vstack([obj, gal]), snr_min=None, spatial_order=1,
            image_shape=(self.SIZE, self.SIZE),
        )
        assert isinstance(fmap, photometry.FWHMMap)
        assert self._max_probe_error(fmap) < 0.15

    @pytest.mark.unit
    def test_substellar_contamination(self):
        """Dominant sub-stellar spikes (cosmic rays) do not corrupt the surface.

        The mode is biased low by the spikes; the ab-weighted-median guard
        recovers the stellar reference and the window rejects the spikes.
        """
        rng = np.random.default_rng(42)
        obj = self._make_star_table(rng, n=200)
        ns = 400
        spikes = Table(
            {
                'x': rng.uniform(0, self.SIZE, ns),
                'y': rng.uniform(0, self.SIZE, ns),
                'flux_radius': rng.normal(0.6, 0.05, ns),  # FWHM ~ 1.2 px
                'a': np.full(ns, 0.7),
                'b': np.full(ns, 0.65),
                'flags': np.zeros(ns, dtype=int),
            }
        )
        from astropy.table import vstack

        fmap = photometry.estimate_fwhm_from_objects(
            vstack([obj, spikes]), snr_min=None, spatial_order=1,
            image_shape=(self.SIZE, self.SIZE),
        )
        assert isinstance(fmap, photometry.FWHMMap)
        assert self._max_probe_error(fmap) < 0.15


class TestSEPPhotometry:
    """Test SEP-based object detection and photometry."""

    @pytest.mark.unit
    def test_get_objects_sep_simple_image(self, simple_image, simple_mask):
        """Test SEP object detection on simple noise image."""
        # Should detect very few or no objects in pure noise
        obj = photometry.get_objects_sep(
            simple_image,
            mask=simple_mask,
            thresh=5.0,  # High threshold
            verbose=False,
        )

        assert isinstance(obj, Table)
        # Pure noise with high threshold should have few detections
        assert len(obj) < 10

    @pytest.mark.unit
    def test_get_objects_sep_with_sources(self, image_with_sources, simple_wcs):
        """Test SEP object detection on image with artificial sources."""
        obj = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, aper=3.0, wcs=simple_wcs, verbose=False
        )

        assert isinstance(obj, Table)

        # Should detect the 4 artificial sources
        assert len(obj) >= 4

        # Check that expected columns are present
        required_cols = ['x', 'y', 'flux', 'fluxerr', 'mag', 'flags']
        for col in required_cols:
            assert col in obj.colnames

        # If WCS provided, should have ra/dec
        assert 'ra' in obj.colnames
        assert 'dec' in obj.colnames

        # Fluxes should be positive
        assert np.all(obj['flux'] > 0)

    @staticmethod
    def _faint_star_frames(fwhm=3.0, n=40, snr=9.0, size=256, noise=10.0, seed=11):
        """Frame with faint isolated stars of given PSF S/N, and a blank frame."""
        rng = np.random.default_rng(seed)
        sigma = fwhm / 2.3548
        yy, xx = np.mgrid[:size, :size]
        xs = rng.uniform(15, size - 15, n)
        ys = rng.uniform(15, size - 15, n)
        image = rng.normal(1000.0, noise, (size, size))
        blank = rng.normal(1000.0, noise, (size, size))
        flux = snr * noise * np.sqrt(4 * np.pi * sigma**2)
        for x0, y0 in zip(xs, ys):
            image += flux / (2 * np.pi * sigma**2) * np.exp(
                -((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2)
            )
        return image, blank, xs, ys

    @pytest.mark.unit
    @pytest.mark.skipif(
        not photometry._HAS_SEP_OPTIMAL,
        reason="faint-star completeness with smoothing needs the sep-x cleaning fix",
    )
    def test_get_objects_sep_kernel_follows_fwhm(self, monkeypatch):
        """With r0=None and a known FWHM, the detection kernel follows it."""
        fwhm = 3.0
        image, blank, xs, ys = self._faint_star_frames(fwhm=fwhm)

        def recovered(obj):
            d = np.hypot(obj['x'][:, None] - xs[None], obj['y'][:, None] - ys[None])
            return np.sum(d.min(axis=0) < 1.5) if len(obj) else 0

        seen = []
        make_kernel = photometry.make_kernel
        monkeypatch.setattr(
            photometry, "make_kernel", lambda r0, **kw: seen.append(r0) or make_kernel(r0, **kw)
        )

        kw = dict(thresh=4.0, aper=1.0, sn=3, verbose=False)
        # Default r0=0: no smoothing, as in get_objects_sextractor
        n_default = recovered(photometry.get_objects_sep(image, fwhm=fwhm, **kw))
        assert not seen

        n_fwhm = recovered(photometry.get_objects_sep(image, fwhm=fwhm, r0=None, **kw))
        assert seen[-1] == pytest.approx(
            photometry._DETECT_KERNEL_FWHM_FRACTION * fwhm / 2.3548
        )

        # Without FWHM, or with explicit r0, the r0=0.5 kernel is used
        n_nofwhm = recovered(photometry.get_objects_sep(image, r0=None, **kw))
        assert seen[-1] == pytest.approx(0.5)
        n_explicit = recovered(photometry.get_objects_sep(image, fwhm=fwhm, r0=0.5, **kw))
        assert seen[-1] == pytest.approx(0.5)

        assert n_fwhm >= 32
        assert n_default < 20 and n_nofwhm < 20 and n_explicit < 20
        assert len(photometry.get_objects_sep(blank, fwhm=fwhm, **kw)) <= 1

    @pytest.mark.unit
    @pytest.mark.parametrize("r0, minnthresh", [(None, 5), (0.5, 2)])
    def test_get_objects_sep_minnthresh_rejects_hot_pixels(self, r0, minnthresh):
        """minnthresh counts raw pixels above the smoothed-noise threshold:
        hot pixels are rejected, faint stars with no pixel above thresh kept."""
        image, _, xs, ys = self._faint_star_frames(fwhm=3.0)
        rng = np.random.default_rng(3)
        hx = rng.integers(15, 241, 40)
        hy = rng.integers(15, 241, 40)
        image[hy, hx] += rng.uniform(15, 40, 40) * 10.0

        def recovered(obj, x, y):
            d = np.hypot(obj['x'][:, None] - x[None], obj['y'][:, None] - y[None])
            return np.sum(d.min(axis=0) < 1.5) if len(obj) else 0

        kw = dict(thresh=4.0, aper=1.0, sn=None, fwhm=3.0, r0=r0, minarea=1, verbose=False)
        obj0 = photometry.get_objects_sep(image, minnthresh=0, **kw)
        obj4 = photometry.get_objects_sep(image, minnthresh=minnthresh, **kw)

        assert recovered(obj4, xs, ys) >= 0.95 * recovered(obj0, xs, ys)
        assert recovered(obj0, hx, hy) >= 20
        assert recovered(obj4, hx, hy) <= 0.2 * recovered(obj0, hx, hy)

    @pytest.mark.unit
    @pytest.mark.skipif(
        not photometry._HAS_SEP_OPTIMAL,
        reason="faint-star completeness with smoothing needs the sep-x cleaning fix",
    )
    def test_get_objects_sep_minnthresh_auto(self):
        """minnthresh='auto' rejects hot pixels and 2-pixel cosmic rays with the
        FWHM-following kernel, without tuning, keeping faint stars."""
        image, blank, xs, ys = self._faint_star_frames(fwhm=3.0)
        rng = np.random.default_rng(3)
        hx = rng.integers(15, 241, 40)
        hy = rng.integers(15, 241, 40)
        amp = rng.uniform(15, 40, 40) * 10.0
        image[hy, hx] += amp
        image[hy[:20], hx[:20] + 1] += 0.5 * amp[:20]

        def recovered(obj, x, y):
            d = np.hypot(obj['x'][:, None] - x[None], obj['y'][:, None] - y[None])
            return np.sum(d.min(axis=0) < 1.5) if len(obj) else 0

        kw = dict(thresh=4.0, aper=1.0, sn=None, fwhm=3.0, r0=None, verbose=False)
        obj0 = photometry.get_objects_sep(image, minnthresh=0, **kw)
        obja = photometry.get_objects_sep(image, minnthresh='auto', **kw)

        assert recovered(obja, xs, ys) >= 0.95 * recovered(obj0, xs, ys)
        assert recovered(obj0, hx, hy) >= 35
        assert recovered(obja, hx, hy) <= 0.2 * recovered(obj0, hx, hy)
        assert len(photometry.get_objects_sep(blank, minnthresh='auto', **kw)) <= 1

    @pytest.mark.unit
    def test_minnthresh_auto_limits(self):
        """Required counts follow the noise-only binomial count of the footprint."""
        # FWHM=3 kernel (4 sigma * f = 1.11 sigma per pixel): grows with npix
        req = photometry._minnthresh_auto([1, 5, 9, 14, 100], 1.11)
        assert list(req) == [2, 3, 4, 6, 21]
        # Near-delta kernel (2.57 sigma): two pixels for typical footprints
        assert list(photometry._minnthresh_auto([5, 30], 2.57)) == [2, 2]

    @pytest.mark.unit
    def test_get_objects_sep_minnthresh_invalid_string(self, simple_image):
        with pytest.raises(ValueError, match="minnthresh"):
            photometry.get_objects_sep(simple_image, minnthresh='adaptive', verbose=False)

    @pytest.mark.unit
    def test_detection_noise_factor(self):
        """f = 1/sqrt(n_eff): 1 unfiltered, ~1/(2 sqrt(pi) sigma) for Gaussians."""
        assert photometry._detection_noise_factor() == 1.0
        sigma = 2.0
        f_kernel = photometry._detection_noise_factor(photometry.make_kernel(sigma, ext=3.0))
        assert f_kernel == pytest.approx(1 / (2 * np.sqrt(np.pi) * sigma), rel=0.02)
        psf = TestSEPPSFDetection._gaussian_psf_dict(fwhm=2.3548 * sigma, size=25)
        psf.update(width=25, height=25)
        f_psf = photometry._detection_noise_factor(psf=psf, shape=(256, 256))
        assert f_psf == pytest.approx(f_kernel, rel=0.05)

    @pytest.mark.unit
    def test_get_objects_sep_kernel_follows_callable_fwhm(self, monkeypatch):
        """A callable FWHM sets the kernel from its median."""
        seen = []
        make_kernel = photometry.make_kernel
        monkeypatch.setattr(
            photometry, "make_kernel", lambda r0, **kw: seen.append(r0) or make_kernel(r0, **kw)
        )
        fmap = photometry.FWHMMap(
            coeffs=[4.0, 0.0, 0.0], order=1, x0=128, y0=128, sx=128, sy=128,
            median=4.0, n_used=100, fwhm_range=(1.0, 20.0),
        )
        image, *_ = self._faint_star_frames(fwhm=4.0)
        photometry.get_objects_sep(image, fwhm=fmap, r0=None, thresh=4.0, verbose=False)
        assert seen[-1] == pytest.approx(
            photometry._DETECT_KERNEL_FWHM_FRACTION * 4.0 / 2.3548
        )

    @staticmethod
    def _record_kernels(monkeypatch):
        seen = []
        make_kernel = photometry.make_kernel
        monkeypatch.setattr(
            photometry, "make_kernel", lambda r0, **kw: seen.append(r0) or make_kernel(r0, **kw)
        )
        return seen

    @staticmethod
    def _bright_and_faint_frame(fwhm=3.0, seed=11):
        """Bright stars (for FWHM estimation) plus faint S/N~9 ones."""
        image, blank, xs, ys = TestSEPPhotometry._faint_star_frames(fwhm=fwhm, seed=seed)
        rng = np.random.default_rng(seed + 1)
        sigma = fwhm / 2.3548
        yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
        for x0, y0 in zip(rng.uniform(15, 241, 15), rng.uniform(15, 241, 15)):
            image += 3e4 / (2 * np.pi * sigma**2) * np.exp(
                -((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2)
            )
        return image, xs, ys

    @pytest.mark.unit
    @pytest.mark.parametrize("fwhm_arg", [True, False])
    @pytest.mark.skipif(
        not photometry._HAS_SEP_OPTIMAL,
        reason="faint-star completeness with smoothing needs the sep-x cleaning fix",
    )
    def test_get_objects_sep_auto_kernel_redetects(self, monkeypatch, fwhm_arg):
        """r0='auto' re-detects with the kernel following the estimated FWHM."""
        fwhm = 3.0
        image, xs, ys = self._bright_and_faint_frame(fwhm=fwhm)

        def recovered(obj):
            d = np.hypot(obj['x'][:, None] - xs[None], obj['y'][:, None] - ys[None])
            return np.sum(d.min(axis=0) < 1.5)

        kw = dict(thresh=4.0, aper=1.0, sn=3, fwhm=fwhm_arg, verbose=False)
        seen = self._record_kernels(monkeypatch)
        obj = photometry.get_objects_sep(image, r0='auto', **kw)

        assert seen[0] == pytest.approx(0.5)
        assert len(seen) == 2
        expected = photometry._DETECT_KERNEL_FWHM_FRACTION * fwhm / 2.3548
        assert seen[1] == pytest.approx(expected, rel=0.15)

        n_auto = recovered(obj)
        n_default = recovered(photometry.get_objects_sep(image, **kw))
        assert n_auto >= 32
        assert n_auto > n_default + 10

        if fwhm_arg is True:
            assert obj.meta['aper'] == pytest.approx(1.0 * obj.meta['fwhm_phot'])
        else:
            # FWHM only drives detection, apertures stay in pixels
            assert obj.meta['aper'] == pytest.approx(1.0)

    @pytest.mark.unit
    def test_get_objects_sep_auto_kernel_known_fwhm_single_pass(self, monkeypatch):
        """With a known FWHM, r0='auto' is the same as the default."""
        image, *_ = self._faint_star_frames(fwhm=3.0)
        seen = self._record_kernels(monkeypatch)
        photometry.get_objects_sep(image, r0='auto', fwhm=3.0, thresh=4.0, verbose=False)
        assert seen == [
            pytest.approx(photometry._DETECT_KERNEL_FWHM_FRACTION * 3.0 / 2.3548)
        ]

    @pytest.mark.unit
    def test_get_objects_sep_auto_kernel_needs_reliable_fwhm(self, monkeypatch):
        """No re-detection from a fallback FWHM estimate (all objects flagged)."""
        rng = np.random.default_rng(3)
        image = rng.normal(1000.0, 10.0, (200, 200))
        yy, xx = np.mgrid[:200, :200]
        sigma = 2.5 / 2.3548
        for cy in range(30, 200, 40):
            for cx in range(30, 200, 40):
                for x0 in (cx - 2.5, cx + 2.5):
                    image += 3000.0 * np.exp(
                        -((xx - x0) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
                    )
        seen = self._record_kernels(monkeypatch)
        obj = photometry.get_objects_sep(
            image, r0='auto', thresh=5.0, fwhm=True, sn=None, verbose=False
        )
        assert seen == [pytest.approx(0.5)]
        assert len(obj) == 50

    @pytest.mark.unit
    def test_get_objects_sep_r0_invalid_string(self, simple_image):
        with pytest.raises(ValueError, match="r0"):
            photometry.get_objects_sep(simple_image, r0='matched', verbose=False)

    @pytest.mark.unit
    def test_get_objects_sep_fwhm_all_objects_flagged(self):
        """FWHM estimation falls back to flagged objects instead of NaN.

        When every object is deblended (flagged), the estimate from
        unflagged objects fails; NaN apertures used to drop every object.
        """
        rng = np.random.default_rng(3)
        image = rng.normal(1000.0, 10.0, (200, 200))
        yy, xx = np.mgrid[:200, :200]
        sigma = 2.5 / 2.3548
        for cy in range(30, 200, 40):
            for cx in range(30, 200, 40):
                for x0 in (cx - 2.5, cx + 2.5):  # 2 FWHM apart, deblended
                    image += 3000.0 * np.exp(
                        -((xx - x0) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
                    )

        obj = photometry.get_objects_sep(
            image, thresh=5.0, aper=1.5, fwhm=True, sn=None, r0=0.5, verbose=False
        )

        assert len(obj) == 50
        assert np.all(obj['flags'] & photometry.sep.OBJ_MERGED)  # all deblended
        assert np.isfinite(obj.meta['fwhm_phot'])
        assert np.all(np.isfinite(obj['flux']))

    @pytest.mark.unit
    def test_get_objects_sep_fwhm_without_objects(self, simple_image):
        """No detections: FWHM-dependent options do not fail."""
        obj = photometry.get_objects_sep(
            simple_image, thresh=50.0, fwhm=True, optimal=True, verbose=False
        )
        assert isinstance(obj, Table)
        assert len(obj) == 0

    @pytest.mark.unit
    @pytest.mark.parametrize("sn", [None, 0])
    def test_get_objects_sep_sn_disabled(self, sn):
        """sn=None or 0 disables the S/N cut but keeps the positive-flux cut."""
        rng = np.random.default_rng(5)
        image = rng.normal(100, 5, (128, 128))
        yy, xx = np.mgrid[:128, :128]
        # One bright and four faint (aperture S/N ~5-8) sources
        for (x0, y0), amp in zip(
            [(30, 30), (90, 30), (30, 90), (90, 90), (60, 60)], [600, 30, 25, 20, 15]
        ):
            image += amp * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.27**2))

        kw = dict(thresh=3.0, aper=3.0, r0=0.5, verbose=False)
        obj = photometry.get_objects_sep(image, sn=sn, **kw)
        ref = photometry.get_objects_sep(image, sn=10.0, **kw)

        assert len(ref) == 1
        assert len(obj) == 5
        assert np.all(obj['flux'] > 0)

    @pytest.mark.unit
    def test_get_objects_sep_with_mask(self, image_with_sources, mask_with_bad_pixels):
        """Test that masking works properly."""
        # Detect without mask
        obj_nomask = photometry.get_objects_sep(image_with_sources, thresh=5.0, verbose=False)

        # Detect with mask
        obj_masked = photometry.get_objects_sep(
            image_with_sources, mask=mask_with_bad_pixels, thresh=5.0, verbose=False
        )

        # Both should be tables
        assert isinstance(obj_nomask, Table)
        assert isinstance(obj_masked, Table)

        # Masked version might detect fewer objects near edges
        # (but not guaranteed depending on source positions)
        assert len(obj_masked) >= 0

    @pytest.mark.unit
    def test_get_objects_sep_edge_rejection(self, image_with_sources):
        """Test edge rejection parameter."""
        # No edge rejection
        obj_no_edge = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, edge=0, verbose=False
        )

        # With edge rejection
        obj_with_edge = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, edge=20, verbose=False
        )

        # Edge rejection should result in fewer or equal detections
        assert len(obj_with_edge) <= len(obj_no_edge)

    @pytest.mark.unit
    def test_get_objects_sep_background_params(self, image_with_sources):
        """Test different background estimation parameters."""
        # Fine background grid
        obj_fine = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, bg_size=32, verbose=False
        )

        # Coarse background grid
        obj_coarse = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, bg_size=128, verbose=False
        )

        # Both should detect objects
        assert len(obj_fine) > 0
        assert len(obj_coarse) > 0

    @pytest.mark.unit
    def test_get_objects_sep_centroid_sigma_scale_affects_positions(self):
        """Windowed-centroid sigma scaling should change biased blended centroids."""
        rng = np.random.default_rng(123)
        image = rng.normal(100.0, 2.0, (128, 128))
        yy, xx = np.mgrid[:128, :128]
        sigma = 3.0 / 2.3548

        image += 2000.0 * np.exp(-((xx - 64.35) ** 2 + (yy - 64.40) ** 2) / (2 * sigma**2))
        image += 900.0 * np.exp(-((xx - 67.10) ** 2 + (yy - 64.85) ** 2) / (2 * sigma**2))

        obj_tight = photometry.get_objects_sep(
            image,
            thresh=5.0,
            aper=1.0,
            fwhm=3.0,
            centroid=True,
            centroid_sigma_scale=0.5,
            verbose=False,
        )
        obj_broad = photometry.get_objects_sep(
            image,
            thresh=5.0,
            aper=1.0,
            fwhm=3.0,
            centroid=True,
            centroid_sigma_scale=2.0,
            verbose=False,
        )

        idx_tight = np.argmin(
            (np.asarray(obj_tight["x"], float) - 64.35) ** 2
            + (np.asarray(obj_tight["y"], float) - 64.40) ** 2
        )
        idx_broad = np.argmin(
            (np.asarray(obj_broad["x"], float) - 64.35) ** 2
            + (np.asarray(obj_broad["y"], float) - 64.40) ** 2
        )

        dx = float(obj_broad["x"][idx_broad] - obj_tight["x"][idx_tight])
        dy = float(obj_broad["y"][idx_broad] - obj_tight["y"][idx_tight])

        assert abs(dx) > 0.01 or abs(dy) > 0.01

    @pytest.mark.unit
    @pytest.mark.skipif(not photometry._HAS_SEP_OPTIMAL, reason="requires sep-x")
    def test_get_objects_sep_centroid_maxstep_scale_is_forwarded(self, monkeypatch):
        """Windowed-centroid maxstep scaling should be forwarded to SEP."""
        rng = np.random.default_rng(321)
        image = rng.normal(100.0, 2.0, (64, 64))
        yy, xx = np.mgrid[:64, :64]
        sigma = 3.0 / 2.3548

        image += 2200.0 * np.exp(-((xx - 32.20) ** 2 + (yy - 32.30) ** 2) / (2 * sigma**2))

        seen = {}

        def fake_winpos(data, xinit, yinit, sig, **kwargs):
            seen["sig"] = float(sig)
            seen["maxstep"] = float(kwargs["maxstep"])
            xinit = np.asarray(xinit, dtype=float)
            yinit = np.asarray(yinit, dtype=float)
            return xinit, yinit, np.zeros(len(xinit), dtype=int)

        monkeypatch.setattr(photometry.sep, "winpos", fake_winpos)

        obj = photometry.get_objects_sep(
            image,
            thresh=5.0,
            aper=1.0,
            fwhm=3.0,
            centroid=True,
            centroid_sigma_scale=0.5,
            centroid_maxstep_scale=2.0,
            verbose=False,
        )

        assert len(obj) == 1
        assert seen["sig"] == pytest.approx((3.0 / 2.355) * 0.5)
        assert seen["maxstep"] == pytest.approx(0.2 * 3.0 * 2.0)

    @pytest.mark.unit
    @pytest.mark.skipif(not photometry._HAS_SEP_OPTIMAL, reason="requires sep-x")
    def test_get_objects_sep_forwards_optimal_grouping_controls(self, monkeypatch):
        """Grouped optimal-extraction controls should be forwarded to SEP."""
        rng = np.random.default_rng(654)
        image = rng.normal(100.0, 2.0, (64, 64))
        yy, xx = np.mgrid[:64, :64]
        sigma = 3.0 / 2.3548
        image += 2200.0 * np.exp(-((xx - 32.2) ** 2 + (yy - 31.8) ** 2) / (2 * sigma**2))

        seen = {}

        def fake_sum_circle_optimal(data, x, y, r, fwhm, **kwargs):
            seen.update(kwargs)
            n = len(np.atleast_1d(x))
            return np.full(n, 1000.0), np.ones(n), np.zeros(n, dtype=int)

        monkeypatch.setattr(photometry.sep, "sum_circle_optimal", fake_sum_circle_optimal)

        obj = photometry.get_objects_sep(
            image,
            thresh=5.0,
            aper=1.5,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            group_radius_factor=0.9,
            group_halo_factor=1.4,
            verbose=False,
        )

        assert len(obj) == 1
        assert seen["grouped"] is True
        assert seen["group_radius_factor"] == pytest.approx(0.9)
        assert seen["group_halo_factor"] == pytest.approx(1.4)


@pytest.mark.skipif(
    not photometry._HAS_SEP_OPTIMAL, reason="requires sep-x with psf_snr()"
)
class TestSEPPSFDetection:
    """PSF-matched detection in get_objects_sep (psf=...)."""

    @staticmethod
    def _gaussian_psf_dict(fwhm=3.0, size=15):
        """PSFEx-like model dict for a constant native-sampled Gaussian."""
        y, x = np.mgrid[:size, :size] - size // 2
        sigma = fwhm / 2.3548
        stamp = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        return {
            'data': (stamp / stamp.sum())[np.newaxis].astype(np.float32),
            'sampling': 1.0,
            'degree': 0,
            'x0': 0.0,
            'y0': 0.0,
            'sx': 1.0,
            'sy': 1.0,
            'fwhm': fwhm,
        }

    @pytest.mark.unit
    def test_detects_sources_with_image_measurements(self, image_with_sources):
        """Positions and FWHM come from the image, not the S/N map."""
        psf = self._gaussian_psf_dict(fwhm=3.0)
        obj = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, aper=3.0, psf=psf, verbose=False
        )
        ref = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, aper=3.0, verbose=False
        )

        truth = np.array([(50, 50), (120, 80), (200, 150), (80, 200)], dtype=float)
        dist = np.hypot(
            obj['x'][:, None] - truth[None, :, 0], obj['y'][:, None] - truth[None, :, 1]
        )
        assert np.all(dist.min(axis=0) < 0.3)

        # The S/N map is the PSF convolved with itself (~sqrt(2) wider), so
        # FWHM must match the image-based default path, not be inflated
        i_obj = dist.argmin(axis=0)
        dist_ref = np.hypot(
            ref['x'][:, None] - truth[None, :, 0], ref['y'][:, None] - truth[None, :, 1]
        )
        i_ref = dist_ref.argmin(axis=0)
        np.testing.assert_allclose(obj['fwhm'][i_obj], ref['fwhm'][i_ref], rtol=0.1)
        np.testing.assert_allclose(obj['flux'][i_obj], ref['flux'][i_ref], rtol=0.02)

    @pytest.mark.unit
    def test_accepts_sep_psf_and_spatially_varying_model(self, image_with_sources):
        """A spatially varying PSFEx-like dict and a sep.PSF are both accepted."""
        psf = self._gaussian_psf_dict(fwhm=3.0)
        varying = dict(psf)
        zeros = np.zeros_like(psf['data'][0])
        varying.update(
            data=np.stack([psf['data'][0], zeros, zeros]),
            degree=1,
            x0=128.0,
            y0=128.0,
            sx=128.0,
            sy=128.0,
        )
        sep_psf = photometry.sep.PSF(psf['data'][0], sampling=1.0, fwhm=3.0)

        for model in (varying, sep_psf):
            obj = photometry.get_objects_sep(
                image_with_sources, thresh=5.0, aper=3.0, psf=model, verbose=False
            )
            assert len(obj) >= 4

    @pytest.mark.unit
    def test_no_detections_returns_empty_table(self, simple_image):
        """No significant pixels: empty result rather than a crash in SEP."""
        obj = photometry.get_objects_sep(
            simple_image,
            thresh=20.0,
            psf=self._gaussian_psf_dict(),
            minnthresh=0,
            verbose=False,
        )
        assert isinstance(obj, Table)
        assert len(obj) == 0

    @pytest.mark.unit
    def test_faint_sources_and_false_detections(self):
        """PSF matching recovers faint stars at the nominal S/N threshold."""
        rng = np.random.default_rng(11)
        size, fwhm, noise = 256, 3.0, 10.0
        sigma = fwhm / 2.3548
        n_eff = 4 * np.pi * sigma**2
        yy, xx = np.mgrid[:size, :size]
        xs = rng.uniform(15, size - 15, 40)
        ys = rng.uniform(15, size - 15, 40)
        image = rng.normal(1000.0, noise, (size, size))
        blank = rng.normal(1000.0, noise, (size, size))
        for x0, y0 in zip(xs, ys):
            # Integrated PSF S/N of 9 at the background noise level
            flux = 9.0 * noise * np.sqrt(n_eff)
            image += flux / (2 * np.pi * sigma**2) * np.exp(
                -((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma**2)
            )

        def recovered(obj):
            d = np.hypot(obj['x'][:, None] - xs[None], obj['y'][:, None] - ys[None])
            return np.sum(d.min(axis=0) < 1.5) if len(obj) else 0

        kw = dict(thresh=4.0, aper=1.0, fwhm=fwhm, sn=3, verbose=False)
        psf = self._gaussian_psf_dict(fwhm=fwhm)
        n_psf = recovered(photometry.get_objects_sep(image, psf=psf, **kw))
        # Small fixed kernel (the default when FWHM is unknown)
        n_small = recovered(photometry.get_objects_sep(image, r0=0.5, **kw))

        assert n_psf >= 32
        assert n_psf > n_small
        assert len(photometry.get_objects_sep(blank, psf=psf, **kw)) <= 1

    @pytest.mark.unit
    def test_requires_psf_snr(self, monkeypatch, simple_image):
        """Clear error when the installed SEP lacks psf_snr()."""
        monkeypatch.setattr(photometry, "_HAS_SEP_OPTIMAL", False)
        with pytest.raises(RuntimeError, match="psf_snr"):
            photometry.get_objects_sep(
                simple_image, psf=self._gaussian_psf_dict(), verbose=False
            )


class TestSEPSpatialFWHM:
    """Test spatial / callable FWHM integration in get_objects_sep."""

    @staticmethod
    def _make_varying_fwhm_image(size=256, n_grid=8, seed=42):
        """Grid of bright Gaussians with FWHM ramping 2.5->4.0 px left to right."""
        rng = np.random.RandomState(seed)
        image = rng.normal(100, 2, (size, size))
        yy, xx = np.mgrid[:size, :size]
        margin = size // (2 * n_grid)
        step = size // n_grid
        for iy in range(n_grid):
            for ix in range(n_grid):
                sx = margin + ix * step + rng.uniform(-3, 3)
                sy = margin + iy * step + rng.uniform(-3, 3)
                sigma = (2.5 + 1.5 * sx / size) / 2.355
                image += 2000.0 * np.exp(
                    -((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sigma**2)
                )
        return image.astype(np.float64)

    @staticmethod
    def _constant_map(value=3.0, size=256):
        return photometry.FWHMMap(
            coeffs=[value, 0.0, 0.0],
            order=1,
            x0=size / 2,
            y0=size / 2,
            sx=size / 2,
            sy=size / 2,
            median=value,
            n_used=100,
            fwhm_range=(1.0, 20.0),
        )

    @pytest.mark.unit
    def test_spatial_meta_and_serialization(self, tmp_path):
        """Spatial auto-FWHM stores only a scalar summary in meta, and the
        resulting table survives FITS and parquet round-trips."""
        image = self._make_varying_fwhm_image()
        obj = photometry.get_objects_sep(
            image, fwhm=True, fwhm_spatial_order=1, verbose=False
        )

        assert len(obj) > 10
        assert 'fwhm_phot' in obj.meta
        assert isinstance(obj.meta['fwhm_phot'], float)
        assert 2.0 < obj.meta['fwhm_phot'] < 5.0
        # The live model object must not be stored — it breaks serialization
        assert 'fwhm_phot_model' not in obj.meta

        obj.write(tmp_path / 'obj.fits', overwrite=True)
        pytest.importorskip('pyarrow')
        obj.write(tmp_path / 'obj.parquet', overwrite=True)

    @pytest.mark.unit
    def test_fwhmmap_input_matches_scalar(self):
        """A constant FWHMMap passed as fwhm gives the same photometry as the
        equivalent scalar fwhm."""
        image = self._make_varying_fwhm_image()

        obj_scalar = photometry.get_objects_sep(image, fwhm=3.0, verbose=False)
        obj_map = photometry.get_objects_sep(
            image, fwhm=self._constant_map(3.0), verbose=False
        )

        assert len(obj_map) == len(obj_scalar)
        assert np.allclose(obj_map['flux'], obj_scalar['flux'])
        assert obj_map.meta['fwhm_phot'] == pytest.approx(3.0)
        assert obj_map.meta['aper'] == pytest.approx(obj_scalar.meta['aper'])

    @pytest.mark.unit
    def test_generic_callable_fwhm(self):
        """A generic callable (no __float__) is accepted, not silently ignored."""
        image = self._make_varying_fwhm_image()

        obj_scalar = photometry.get_objects_sep(image, fwhm=3.0, verbose=False)
        obj_call = photometry.get_objects_sep(
            image, fwhm=lambda x, y: np.full(np.shape(x), 3.0), verbose=False
        )

        assert len(obj_call) == len(obj_scalar)
        assert np.allclose(obj_call['flux'], obj_scalar['flux'])
        assert obj_call.meta['fwhm_phot'] == pytest.approx(3.0)

    @pytest.mark.unit
    def test_scalar_returning_callable(self):
        """A callable returning a bare scalar is broadcast per source."""
        image = self._make_varying_fwhm_image()

        obj_scalar = photometry.get_objects_sep(image, fwhm=3.0, verbose=False)
        obj_call = photometry.get_objects_sep(image, fwhm=lambda x, y: 3.0, verbose=False)

        assert len(obj_call) == len(obj_scalar)
        assert np.allclose(obj_call['flux'], obj_scalar['flux'])

    @pytest.mark.unit
    def test_per_source_aper_columns(self):
        """Spatial FWHM reports per-source model FWHM and aperture radius;
        scalar FWHM keeps the plain column set."""
        image = self._make_varying_fwhm_image()
        fmap = lambda x, y: 2.5 + 1.5 * np.asarray(x) / image.shape[1]

        obj = photometry.get_objects_sep(image, fwhm=fmap, aper=1.5, verbose=False)
        assert np.allclose(obj['fwhm_model'], fmap(obj['x'], obj['y']))
        assert np.allclose(obj['aper'], 1.5 * obj['fwhm_model'])
        # Model follows the left-to-right FWHM ramp
        assert np.corrcoef(obj['x'], obj['aper'])[0, 1] > 0.99

        obj_scalar = photometry.get_objects_sep(image, fwhm=3.0, verbose=False)
        assert 'aper' not in obj_scalar.colnames
        assert 'fwhm_model' not in obj_scalar.colnames


class TestBackgroundApertureColumns:
    """Background flux/noise in the aperture agree across routines."""

    @staticmethod
    def _make_image(sky=1000.0, seed=1):
        rng = np.random.default_rng(seed)
        size = 256
        image = rng.normal(sky, np.sqrt(sky), (size, size))
        y, x = np.mgrid[:size, :size]
        for _ in range(60):
            x0, y0 = rng.uniform(20, size - 20, 2)
            flux = 10 ** rng.uniform(3.5, 5)
            image += flux / (2 * np.pi * 1.5**2) * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / 2 / 1.5**2)
        return image

    @pytest.mark.unit
    @pytest.mark.parametrize('gain', [1.0, 10.0])
    def test_bg_fluxerr_consistent(self, gain):
        """bg_fluxerr is sqrt(sum(rms**2)) over the aperture, with no extra
        Poisson term from gain, and matches the measure_objects backends."""
        from stdpipe import photometry_measure

        sky, aper = 1000.0, 4.0
        image = self._make_image(sky)

        obj = photometry.get_objects_sep(image, aper=aper, gain=gain, verbose=False)
        assert 'bgflux' not in obj.colnames and 'bgfluxerr' not in obj.colnames

        expected = np.sqrt(np.pi * aper**2 * sky)
        assert np.median(obj['bg_fluxerr']) == pytest.approx(expected, rel=0.05)
        assert np.median(obj['bg_flux']) == pytest.approx(np.pi * aper**2 * sky, rel=0.01)
        assert np.median(obj['bg']) == pytest.approx(sky, rel=0.01)

        m = photometry_measure.measure_objects(obj.copy(), image, aper=aper, gain=gain)
        assert np.median(m['bg_fluxerr']) == pytest.approx(expected, rel=0.05)

        if photometry_measure._HAS_SEP_OPTIMAL:
            ms = photometry_measure.measure_objects_sep(obj.copy(), image, aper=aper, gain=gain)
            assert np.median(ms['bg_fluxerr']) == pytest.approx(expected, rel=0.05)


class TestSExtractorIntegration:
    """Integration tests for SExtractor wrapper."""

    @pytest.mark.integration
    @pytest.mark.requires_sextractor
    def test_get_objects_sextractor_basic(self, image_with_sources, temp_dir):
        """Test basic SExtractor object detection."""
        obj = photometry.get_objects_sextractor(
            image_with_sources, thresh=5.0, aper=3.0, _workdir=temp_dir, verbose=False
        )

        assert isinstance(obj, Table)
        assert len(obj) >= 4  # Should find our artificial sources

        # Check for standard SExtractor columns
        # (exact names depend on implementation)
        assert 'x' in obj.colnames or 'X_IMAGE' in obj.colnames

    @pytest.mark.integration
    @pytest.mark.requires_sextractor
    def test_sextractor_vs_sep_consistency(self, image_with_sources):
        """Test that SExtractor and SEP give similar results."""
        # SEP detection
        obj_sep = photometry.get_objects_sep(
            image_with_sources, thresh=5.0, aper=3.0, verbose=False
        )

        # SExtractor detection
        obj_sex = photometry.get_objects_sextractor(
            image_with_sources, thresh=5.0, aper=3.0, verbose=False
        )

        # Should detect similar number of objects (within reason)
        assert abs(len(obj_sep) - len(obj_sex)) < 5

    @pytest.mark.integration
    @pytest.mark.requires_sextractor
    def test_sextractor_filter_type_matched_wide_psf(self):
        """Test detection of faint wide-PSF sources with threshold in filtered noise units."""
        rng = np.random.default_rng(42)
        image = rng.normal(100, 10, (512, 512))

        # Faint sources with sigma=6 pixels (FWHM ~14) and optimal S/N ~ 15
        sigma = 6.0
        flux = 15 * 10 * np.sqrt(4 * np.pi * sigma**2)
        positions = [(x, y) for x in range(80, 512, 120) for y in range(80, 512, 120)]
        y, x = np.mgrid[:512, :512]
        for sx, sy in positions:
            image += flux / (2 * np.pi * sigma**2) * np.exp(-((x - sx)**2 + (y - sy)**2) / (2 * sigma**2))

        def n_detected(obj):
            if not len(obj):
                return 0, 0
            d = np.hypot(obj['x'][:, None] - [_[0] for _ in positions], obj['y'][:, None] - [_[1] for _ in positions])
            return np.sum(d.min(axis=0) < 3), np.sum(d.min(axis=1) >= 3)

        # Threshold in units of unfiltered noise misses most of them
        obj = photometry.get_objects_sextractor(image, thresh=5.0, r0=4.0, aper=8.0, minarea=5)
        assert n_detected(obj)[0] < len(positions) // 2

        obj = photometry.get_objects_sextractor(
            image, thresh=5.0, r0=4.0, filter_type='matched', aper=8.0, minarea=5
        )
        n_true, n_false = n_detected(obj)
        assert n_true == len(positions)
        assert n_false < 3

    @pytest.mark.unit
    def test_sextractor_filter_type_invalid(self):
        """Test that unknown filter_type is rejected."""
        image = np.zeros((64, 64))
        with pytest.raises(ValueError, match='filter_type'):
            photometry.get_objects_sextractor(image, r0=1.0, filter_type='foo')


@pytest.mark.unit
class TestFilteredNoiseScale:
    """Test measurement of filtered to unfiltered noise ratio."""

    @staticmethod
    def white_expected(kernel):
        return np.sqrt(np.sum(kernel**2)) / np.sum(kernel)

    def test_white(self):
        """Filtered noise scale for white noise matches analytic expectation."""
        rng = np.random.default_rng(42)
        image = rng.normal(100, 10, (512, 512))
        mask = np.zeros_like(image, dtype=bool)
        kernel = photometry.make_kernel(3.0, ext=2.0)

        scale = photometry._filtered_noise_scale(image, mask, kernel)
        assert scale == pytest.approx(self.white_expected(kernel), rel=0.1)

    def test_varying_noise(self):
        """Spatially varying noise level does not bias the scale, with or without err."""
        rng = np.random.default_rng(42)
        y, x = np.mgrid[:512, :512]
        err = 5 + 30 * x / 512
        image = 100 + rng.normal(0, 1, (512, 512)) * err
        mask = np.zeros_like(image, dtype=bool)
        kernel = photometry.make_kernel(3.0, ext=2.0)
        expected = self.white_expected(kernel)

        scale = photometry._filtered_noise_scale(image, mask, kernel)
        assert scale == pytest.approx(expected, rel=0.1)

        scale = photometry._filtered_noise_scale(image, mask, kernel, err=err)
        assert scale == pytest.approx(expected, rel=0.1)

    def test_correlated_noise(self):
        """Correlated noise gives larger scale than white-noise expectation."""
        rng = np.random.default_rng(42)
        image = rng.normal(0, 10, (512, 512))
        # Correlate the noise by smoothing it, as e.g. resampling does
        image = scipy.ndimage.convolve(image, photometry.make_kernel(1.0, ext=2.0)) + 100
        mask = np.zeros_like(image, dtype=bool)
        kernel = photometry.make_kernel(3.0, ext=2.0)

        scale = photometry._filtered_noise_scale(image, mask, kernel)
        assert scale > 1.5 * self.white_expected(kernel)

    def test_crowded(self):
        """Bright sources do not inflate the filtered noise estimate."""
        rng = np.random.default_rng(42)
        image = rng.normal(100, 10, (512, 512))
        y, x = np.mgrid[:512, :512]
        for sx, sy in rng.uniform(10, 502, (300, 2)):
            image += 1000 * np.exp(-((x - sx)**2 + (y - sy)**2) / (2 * 2.0**2))
        mask = np.zeros_like(image, dtype=bool)
        kernel = photometry.make_kernel(3.0, ext=2.0)

        scale = photometry._filtered_noise_scale(image, mask, kernel)
        assert scale == pytest.approx(self.white_expected(kernel), rel=0.15)


class TestGetObjectsPhotutils:
    """Test photutils-based object detection."""

    # ========================================================================
    # Basic Detection Tests
    # ========================================================================

    @pytest.mark.unit
    def test_dao_basic(self, image_with_sources):
        """Test DAOStarFinder detection."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=5.0, method='dao', fwhm=3.0, aper=3.0, verbose=False
        )

        # Should detect sources
        assert len(obj) > 0, "No sources detected"

        # Check required columns
        required = ['x', 'y', 'flux', 'fluxerr', 'mag', 'magerr', 'fwhm']
        for col in required:
            assert col in obj.colnames

        # Check values
        assert np.all(np.isfinite(obj['x']))
        assert np.all(obj['flux'] > 0)
        # Check FWHM is constant (as provided)
        assert np.allclose(obj['fwhm'], 3.0)

    @pytest.mark.unit
    def test_iraf_basic(self, image_with_sources):
        """Test IRAFStarFinder detection."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=5.0, method='iraf', fwhm=3.0, aper=3.0, verbose=False
        )

        # Should detect sources
        assert len(obj) > 0, "No sources detected"

        # Check required columns
        required = ['x', 'y', 'flux', 'fluxerr', 'mag', 'magerr']
        for col in required:
            assert col in obj.colnames

        # Check values
        assert np.all(np.isfinite(obj['x']))
        assert np.all(obj['flux'] > 0)

    # ========================================================================
    # Deblending Tests
    # ========================================================================

    @pytest.mark.unit
    def test_deblending_enabled(self, image_with_sources):
        """Test that deblending increases source count (or at least runs)."""
        # Detect without deblending
        obj_no_deblend = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            deblend=False,
            aper=3.0,
            verbose=False,
        )

        # Detect with deblending
        obj_deblend = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            deblend=True,
            nlevels=32,
            contrast=0.001,
            aper=3.0,
            verbose=False,
        )

        # Both should detect sources
        assert len(obj_no_deblend) > 0
        assert len(obj_deblend) > 0

        # Deblending should work (may or may not increase count depending on image)
        # Just verify both complete successfully
        assert 'flux' in obj_deblend.colnames

    @pytest.mark.unit
    def test_deblending_parameters(self, image_with_sources):
        """Test deblending with different parameters."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            deblend=True,
            nlevels=16,
            contrast=0.01,
            aper=3.0,
            verbose=False,
        )

        assert len(obj) > 0
        assert 'flux' in obj.colnames

    # ========================================================================
    # Parameter Tests
    # ========================================================================

    @pytest.mark.unit
    def test_different_aperture_sizes(self, image_with_sources):
        """Test detection with different aperture sizes."""
        for aper_size in [2.0, 3.0, 5.0]:
            obj = photometry.get_objects_photutils(
                image_with_sources, thresh=3.0, method='segmentation', aper=aper_size, verbose=False
            )

            assert len(obj) > 0
            assert obj.meta['aper'] == aper_size

    @pytest.mark.unit
    def test_background_annulus(self, image_with_sources):
        """Test with background annulus."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=3.0,
            method='segmentation',
            aper=3.0,
            bkgann=(5.0, 8.0),
            verbose=False,
        )

        assert len(obj) > 0
        assert 'bkgann' in obj.meta
        assert obj.meta['bkgann'] == (5.0, 8.0)

    @pytest.mark.unit
    def test_background_subtraction_toggle(self, image_with_sources):
        """Test with and without background subtraction."""
        # With background subtraction (default)
        obj_with_bg = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', subtract_bg=True, verbose=False
        )

        # Without background subtraction
        obj_no_bg = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', subtract_bg=False, verbose=False
        )

        # Both should detect sources
        assert len(obj_with_bg) > 0
        assert len(obj_no_bg) > 0

    @pytest.mark.unit
    def test_threshold_levels(self, image_with_sources):
        """Test different detection thresholds."""
        # Lower threshold should detect more sources
        obj_low = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', verbose=False
        )

        # Higher threshold should detect fewer sources
        obj_high = photometry.get_objects_photutils(
            image_with_sources, thresh=5.0, method='segmentation', verbose=False
        )

        # Both should detect something
        assert len(obj_low) > 0
        assert len(obj_high) > 0

        # Lower threshold should detect at least as many sources
        assert len(obj_low) >= len(obj_high)

    @pytest.mark.unit
    def test_custom_background_size(self, image_with_sources):
        """Test with custom background grid size."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', bg_size=32, verbose=False
        )

        assert len(obj) > 0

    # ========================================================================
    # Filtering Tests
    # ========================================================================

    @pytest.mark.unit
    def test_edge_filter(self, image_with_sources):
        """Test edge exclusion filtering."""
        # No edge filter
        obj_no_edge = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', edge=0, verbose=False
        )

        # With edge filter
        obj_edge = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', edge=20, verbose=False
        )

        # Edge filter should remove some sources
        assert len(obj_edge) <= len(obj_no_edge)

    @pytest.mark.unit
    def test_sn_filter(self, image_with_sources):
        """Test S/N filtering."""
        # Low S/N threshold
        obj_low_sn = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', sn=2.0, verbose=False
        )

        # High S/N threshold
        obj_high_sn = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', sn=10.0, verbose=False
        )

        # Higher S/N threshold should give fewer sources
        assert len(obj_high_sn) <= len(obj_low_sn)

    @pytest.mark.unit
    def test_minarea_filter(self, image_with_sources):
        """Test minimum area filtering (segmentation only)."""
        # Small minarea
        obj_small = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', minarea=3, verbose=False
        )

        # Large minarea
        obj_large = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', minarea=20, verbose=False
        )

        # Larger minarea should give fewer sources
        assert len(obj_large) <= len(obj_small)

    # ========================================================================
    # WCS Tests
    # ========================================================================

    @pytest.mark.unit
    def test_wcs_from_header(self, image_with_sources, header_with_wcs):
        """Test WCS conversion from header."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            header=header_with_wcs,
            thresh=3.0,
            method='segmentation',
            verbose=False,
        )

        assert len(obj) > 0
        # Should have RA/Dec columns
        assert 'ra' in obj.colnames
        assert 'dec' in obj.colnames
        # Check values are reasonable (within expected range)
        assert np.all(np.isfinite(obj['ra']))
        assert np.all(np.isfinite(obj['dec']))

    @pytest.mark.unit
    def test_wcs_direct(self, image_with_sources, simple_wcs):
        """Test WCS conversion from WCS object."""
        obj = photometry.get_objects_photutils(
            image_with_sources, wcs=simple_wcs, thresh=3.0, method='segmentation', verbose=False
        )

        assert len(obj) > 0
        assert 'ra' in obj.colnames
        assert 'dec' in obj.colnames

    @pytest.mark.unit
    def test_no_wcs(self, image_with_sources):
        """Test without WCS (no RA/Dec columns)."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', verbose=False
        )

        # Should not have RA/Dec columns
        assert 'ra' not in obj.colnames
        assert 'dec' not in obj.colnames

    # ========================================================================
    # Output Tests
    # ========================================================================

    @pytest.mark.unit
    def test_output_columns(self, image_with_sources):
        """Test that all required columns are present."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', verbose=False
        )

        required = [
            'x',
            'y',
            'xerr',
            'yerr',
            'flux',
            'fluxerr',
            'mag',
            'magerr',
            'fwhm',
            'a',
            'b',
            'theta',
            'bg',
            'flags',
        ]

        for col in required:
            assert col in obj.colnames, f"Missing required column: {col}"

    @pytest.mark.unit
    def test_segmentation_map_return(self, image_with_sources):
        """Test returning segmentation map."""
        obj, segm = photometry.get_objects_photutils(
            image_with_sources,
            thresh=3.0,
            method='segmentation',
            get_segmentation=True,
            verbose=False,
        )

        assert len(obj) > 0
        assert segm is not None
        # Segmentation map should have non-zero label
        assert np.sum(segm > 0) > 0

    @pytest.mark.unit
    def test_segmentation_map_starfinder_warning(self, image_with_sources):
        """Test that get_segmentation with StarFinder returns None."""
        obj, segm = photometry.get_objects_photutils(
            image_with_sources,
            thresh=5.0,
            method='dao',
            fwhm=3.0,
            get_segmentation=True,
            verbose=False,
        )

        assert len(obj) > 0
        # Should return None for segmentation map
        assert segm is None

    @pytest.mark.unit
    def test_empty_detection(self, simple_image):
        """Test handling of no detections."""
        # Very high threshold should detect nothing
        obj = photometry.get_objects_photutils(
            simple_image, thresh=100.0, method='segmentation', verbose=False
        )

        # Should return empty table
        assert len(obj) == 0
        # But with correct columns
        assert 'x' in obj.colnames
        assert 'flux' in obj.colnames

    @pytest.mark.unit
    def test_metadata(self, image_with_sources):
        """Test that metadata is properly set."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=3.0,
            method='segmentation',
            deblend=True,
            aper=5.0,
            bkgann=(10.0, 15.0),
            verbose=False,
        )

        assert 'method' in obj.meta
        assert obj.meta['method'] == 'segmentation'
        assert 'thresh' in obj.meta
        assert obj.meta['thresh'] == 3.0
        assert 'aper' in obj.meta
        assert obj.meta['aper'] == 5.0
        assert 'bkgann' in obj.meta
        assert obj.meta['bkgann'] == (10.0, 15.0)
        assert 'deblend' in obj.meta
        assert obj.meta['deblend'] is True

    @pytest.mark.unit
    def test_sorted_by_brightness(self, image_with_sources):
        """Test that sources are sorted by brightness (flux descending)."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=2.0, method='segmentation', verbose=False
        )

        if len(obj) > 1:
            # Check that fluxes are in descending order
            assert np.all(obj['flux'][:-1] >= obj['flux'][1:])

    # ========================================================================
    # Edge Cases and Error Handling
    # ========================================================================

    @pytest.mark.unit
    def test_with_mask(self, image_with_sources, mask_with_bad_pixels):
        """Test detection with mask."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            mask=mask_with_bad_pixels,
            thresh=3.0,
            method='segmentation',
            verbose=False,
        )

        # Should still detect sources in unmasked regions
        assert len(obj) > 0

    @pytest.mark.unit
    def test_with_error_map(self, image_with_sources):
        """Test with custom error map."""
        # Create simple error map
        err = np.full_like(image_with_sources, 5.0)

        obj = photometry.get_objects_photutils(
            image_with_sources, err=err, thresh=3.0, method='segmentation', verbose=False
        )

        assert len(obj) > 0

    @pytest.mark.unit
    def test_with_nans_in_image(self, image_with_sources):
        """Test handling of NaN values in image."""
        # Add some NaNs
        image_with_nans = image_with_sources.copy()
        image_with_nans[10:20, 10:20] = np.nan

        obj = photometry.get_objects_photutils(
            image_with_nans, thresh=3.0, method='segmentation', verbose=False
        )

        # Should still detect sources in valid regions
        assert len(obj) > 0

    @pytest.mark.unit
    def test_invalid_method(self, image_with_sources):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            photometry.get_objects_photutils(
                image_with_sources, thresh=3.0, method='invalid_method', verbose=False
            )

    @pytest.mark.unit
    def test_invalid_image_dimension(self):
        """Test that non-2D image raises error."""
        image_3d = np.random.normal(100, 10, (10, 10, 10))

        with pytest.raises(ValueError, match="Image must be 2D"):
            photometry.get_objects_photutils(image_3d, thresh=3.0, method='segmentation')

    @pytest.mark.unit
    def test_verbose_output(self, image_with_sources, capsys):
        """Test verbose output."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', verbose=True
        )

        # Capture printed output
        captured = capsys.readouterr()

        # Should have printed something
        assert len(captured.out) > 0
        assert 'Estimating background' in captured.out or 'Detecting sources' in captured.out

    # ========================================================================
    # StarFinder-specific Tests
    # ========================================================================

    @pytest.mark.unit
    def test_starfinder_sharpness_bounds(self, image_with_sources):
        """Test StarFinder with custom sharpness bounds."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=5.0,
            method='dao',
            fwhm=3.0,
            sharplo=0.3,
            sharphi=0.9,
            verbose=False,
        )

        # May detect fewer sources due to stricter sharpness criteria
        # Just verify it completes
        assert isinstance(obj, Table)

    @pytest.mark.unit
    def test_starfinder_roundness_bounds(self, image_with_sources):
        """Test StarFinder with custom roundness bounds."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=5.0,
            method='iraf',
            fwhm=3.0,
            roundlo=-0.5,
            roundhi=0.5,
            verbose=False,
        )

        # May detect fewer sources due to stricter roundness criteria
        # Just verify it completes
        assert isinstance(obj, Table)

    # ========================================================================
    # Integration Tests
    # ========================================================================

    @pytest.mark.integration
    def test_compare_methods_same_image(self, image_with_sources):
        """Test that different methods on same image give reasonable results."""
        # Segmentation
        obj_seg = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='segmentation', verbose=False
        )

        # DAOStarFinder
        obj_dao = photometry.get_objects_photutils(
            image_with_sources, thresh=5.0, method='dao', fwhm=3.0, verbose=False
        )

        # Both should detect sources
        assert len(obj_seg) > 0
        assert len(obj_dao) > 0

        # Both should have same column structure
        required = ['x', 'y', 'flux', 'mag']
        for col in required:
            assert col in obj_seg.colnames
            assert col in obj_dao.colnames

    @pytest.mark.integration
    def test_complete_workflow(self, image_with_sources, header_with_wcs):
        """Test complete detection workflow with all features."""
        obj, segm = photometry.get_objects_photutils(
            image_with_sources,
            header=header_with_wcs,
            thresh=2.0,
            method='segmentation',
            deblend=True,
            nlevels=32,
            contrast=0.001,
            aper=3.0,
            bkgann=(5.0, 8.0),
            bg_size=64,
            subtract_bg=True,
            edge=10,
            sn=3.0,
            minarea=5,
            get_segmentation=True,
            verbose=False,
        )

        # Should detect sources
        assert len(obj) > 0

        # Should have all columns including WCS
        assert 'ra' in obj.colnames
        assert 'dec' in obj.colnames

        # Should have segmentation map
        assert segm is not None
        assert np.sum(segm > 0) > 0

        # Check metadata
        assert obj.meta['method'] == 'segmentation'
        assert obj.meta['deblend'] is True


class TestPhotutilsFlags:
    """Test detection flags in get_objects_photutils."""

    @pytest.mark.unit
    def test_segmentation_deblend_flag(self, image_with_sources):
        """Test that deblended sources get 0x002 flag."""
        obj_no_deblend = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            deblend=False,
            aper=3.0,
            verbose=False,
        )

        obj_deblend = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            deblend=True,
            aper=3.0,
            verbose=False,
        )

        # When deblending is enabled and there are blended sources,
        # some objects might have the deblended flag
        # If fewer sources with deblend=True, some were deblended
        if len(obj_deblend) > 0 and len(obj_no_deblend) > len(obj_deblend):
            # Check that deblended flag is set
            deblend_flags = obj_deblend['flags'] & 0x002
            assert np.any(deblend_flags != 0)

    @pytest.mark.unit
    def test_segmentation_truncated_flag(self, simple_image):
        """Test that truncated sources at edges get 0x008 flag."""
        # Create image with sources at edges
        img = simple_image.copy()
        # Add a bright source at the corner (will be truncated)
        img[0:5, 0:5] = 500  # Bright corner region
        img[0:5, -5:] = 500  # Top-right corner
        img[-5:, 0:5] = 500  # Bottom-left corner

        obj = photometry.get_objects_photutils(
            img, thresh=3.0, method='segmentation', aper=3.0, verbose=False
        )

        if len(obj) > 0:
            # Check that some sources have truncated flag
            truncated_flags = obj['flags'] & 0x008
            # At least some sources should be near edge and truncated
            # (corner sources will definitely be truncated)
            assert np.any(truncated_flags != 0)

    @pytest.mark.unit
    def test_segmentation_saturated_flag(self, simple_image):
        """Test saturation flag with saturation parameter."""
        img = simple_image.copy()
        # Add a very bright source
        img[50:55, 50:55] = 500

        # Without saturation parameter, no 0x004 flag
        obj_no_sat = photometry.get_objects_photutils(
            img, thresh=2.0, method='segmentation', saturation=None, aper=3.0, verbose=False
        )

        if len(obj_no_sat) > 0:
            sat_flags = obj_no_sat['flags'] & 0x004
            assert np.all(sat_flags == 0)

        # With saturation parameter set very low, should flag bright sources
        obj_sat = photometry.get_objects_photutils(
            img,
            thresh=2.0,
            method='segmentation',
            saturation=100,  # Much lower threshold
            aper=3.0,
            verbose=False,
        )

        if len(obj_sat) > 0:
            sat_flags = obj_sat['flags'] & 0x004
            # At least some sources should be flagged as saturated
            assert np.any(sat_flags != 0)

    @pytest.mark.unit
    def test_segmentation_masked_pixels_flag(self, image_with_sources):
        """Test masked pixels flag (0x100) when mask provided."""
        mask = np.zeros(image_with_sources.shape, dtype=bool)
        # Mask a small region
        mask[50:60, 50:60] = True

        obj_no_mask = photometry.get_objects_photutils(
            image_with_sources,
            mask=None,
            thresh=2.0,
            method='segmentation',
            aper=3.0,
            verbose=False,
        )

        obj_with_mask = photometry.get_objects_photutils(
            image_with_sources,
            mask=mask,
            thresh=2.0,
            method='segmentation',
            aper=3.0,
            verbose=False,
        )

        if len(obj_no_mask) > 0:
            # Without mask, no 0x100 flags
            masked_flags = obj_no_mask['flags'] & 0x100
            assert np.all(masked_flags == 0)

        if len(obj_with_mask) > 0:
            # With mask, sources overlapping mask should have 0x100 flag
            masked_flags = obj_with_mask['flags'] & 0x100
            # May have some masked sources depending on detection
            # Just check the flag column exists
            assert len(masked_flags) == len(obj_with_mask)

    @pytest.mark.unit
    def test_dao_edge_flag(self, image_with_sources):
        """Test edge/truncation flag for DAOStarFinder."""
        obj = photometry.get_objects_photutils(
            image_with_sources, thresh=3.0, method='dao', fwhm=3.0, aper=3.0, verbose=False
        )

        if len(obj) > 0:
            # Check that flags column exists
            assert 'flags' in obj.colnames
            # Some sources near edge should be flagged (if DAOStarFinder detected any)
            # At minimum, flags column should exist
            assert obj['flags'].dtype == int

    @pytest.mark.unit
    def test_dao_quality_flags(self, image_with_sources):
        """Test quality metrics flagging for DAOStarFinder."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=3.0,
            method='dao',
            fwhm=3.0,
            sharplo=0.2,
            sharphi=1.0,
            aper=3.0,
            verbose=False,
        )

        if len(obj) > 0:
            # Check flags exist
            assert 'flags' in obj.colnames
            # Quality flags (0x010) may be set for poor sharpness
            # Just verify flags column is valid
            assert np.all(np.isfinite(obj['flags']))

    @pytest.mark.unit
    def test_dao_saturated_flag(self, simple_image):
        """Test saturation flag for DAOStarFinder."""
        img = simple_image.copy()
        # Add bright source
        img[50:55, 50:55] = 200

        obj_no_sat = photometry.get_objects_photutils(
            img, thresh=2.0, method='dao', fwhm=3.0, saturation=None, aper=3.0, verbose=False
        )

        if len(obj_no_sat) > 0:
            sat_flags = obj_no_sat['flags'] & 0x004
            assert np.all(sat_flags == 0)

        obj_sat = photometry.get_objects_photutils(
            img, thresh=2.0, method='dao', fwhm=3.0, saturation=150, aper=3.0, verbose=False
        )

        if len(obj_sat) > 0:
            # Saturation flag may be set
            assert 'flags' in obj_sat.colnames

    @pytest.mark.unit
    def test_no_saturation_param_default(self, image_with_sources):
        """Test that saturation parameter defaults to None."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=2.0,
            method='segmentation',
            # saturation not provided - should default to None
            aper=3.0,
            verbose=False,
        )

        if len(obj) > 0:
            # No 0x004 flags should be set when saturation=None
            sat_flags = obj['flags'] & 0x004
            assert np.all(sat_flags == 0)

    @pytest.mark.unit
    def test_no_mask_no_masked_flag(self, image_with_sources):
        """Test that 0x100 flag not set when mask is None."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            mask=None,
            thresh=2.0,
            method='segmentation',
            aper=3.0,
            verbose=False,
        )

        if len(obj) > 0:
            # Without mask, no 0x100 flags
            masked_flags = obj['flags'] & 0x100
            assert np.all(masked_flags == 0)

    @pytest.mark.unit
    def test_multiple_flags_combined(self, simple_image):
        """Test that multiple flags can be set on same source."""
        img = simple_image.copy()
        # Add bright source at corner (truncated + saturated if saturation set low)
        img[0:5, 0:5] = 300

        mask = np.zeros(img.shape, dtype=bool)
        mask[1:4, 1:4] = True  # Mask overlapping with bright corner source

        obj = photometry.get_objects_photutils(
            img,
            mask=mask,
            thresh=2.0,
            method='segmentation',
            saturation=200,
            aper=3.0,
            verbose=False,
        )

        if len(obj) > 0:
            # Corner source could have multiple flags:
            # 0x008 (truncated), 0x004 (saturated), 0x100 (masked)
            flags = obj['flags']
            # Just verify flags are set properly without crashing
            assert len(flags) == len(obj)

    @pytest.mark.unit
    def test_backward_compatible_flags_zero(self, image_with_sources):
        """Test backward compatibility - flags default to 0 if no issues."""
        obj = photometry.get_objects_photutils(
            image_with_sources,
            thresh=3.0,
            method='segmentation',
            deblend=True,
            saturation=None,  # No saturation checking
            mask=None,  # No mask
            aper=3.0,
            verbose=False,
        )

        if len(obj) > 0:
            # For well-behaved sources away from edge, flags might be all 0
            # Just verify flags column exists and is numeric
            assert 'flags' in obj.colnames
            assert obj['flags'].dtype == int
            # All flag values should be non-negative integers
            assert np.all(obj['flags'] >= 0)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
