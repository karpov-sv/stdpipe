"""
Unit tests for stdpipe.photometry_measure module.

Tests aperture photometry, optimal extraction, and grouped fitting.
"""

import pytest
import numpy as np
from scipy.special import erf
from astropy.table import Table

from stdpipe import photometry_measure


def _create_pixel_integrated_gaussian(size, x0, y0, amplitude, sigma):
    """
    Create pixel-integrated Gaussian image.

    Uses error function to correctly integrate Gaussian flux over pixel area,
    matching the pixel-integrated PSF used in optimal extraction.
    """
    # Pixel edges (pixels span from i-0.5 to i+0.5)
    x_edges = np.arange(size + 1) - 0.5
    y_edges = np.arange(size + 1) - 0.5

    # Integrate Gaussian over pixel boundaries using CDF (error function)
    sqrt2_sigma = np.sqrt(2) * sigma
    cdf_x = 0.5 * (1 + erf((x_edges - x0) / sqrt2_sigma))
    cdf_y = 0.5 * (1 + erf((y_edges - y0) / sqrt2_sigma))

    # Flux in each pixel = difference of CDFs at edges
    flux_x = np.diff(cdf_x)
    flux_y = np.diff(cdf_y)

    # 2D Gaussian (separable)
    # Normalize to amplitude = total flux
    total_flux = 2 * np.pi * sigma**2
    image = amplitude * total_flux * np.outer(flux_y, flux_x)

    return image


def _simulate_random_field(
    rng,
    *,
    size,
    fwhm,
    n_sources,
    margin,
    min_sep,
    noise_std,
    aper,
    mask_fraction=0.0,
):
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

    xs = []
    ys = []
    attempts = 0
    while len(xs) < n_sources and attempts < 10000:
        attempts += 1
        x = rng.randint(margin, size - margin)
        y = rng.randint(margin, size - margin)
        if xs:
            dist2 = (np.array(xs) - x) ** 2 + (np.array(ys) - y) ** 2
            if np.any(dist2 < min_sep**2):
                continue
        xs.append(int(x))
        ys.append(int(y))
    assert len(xs) == n_sources

    fluxes = rng.uniform(1000.0, 5000.0, size=n_sources)
    amplitudes = fluxes / (2 * np.pi * sigma**2)
    image = rng.normal(0.0, noise_std, (size, size))
    # Use pixel-integrated Gaussian to match the PSF model in optimal extraction
    for x, y, amp in zip(xs, ys, amplitudes):
        image += _create_pixel_integrated_gaussian(size, x, y, amp, sigma)

    obj = Table()
    obj['x'] = np.array(xs, dtype=float)
    obj['y'] = np.array(ys, dtype=float)
    obj['flux'] = fluxes
    obj['fluxerr'] = np.full(n_sources, noise_std)

    bg = np.zeros_like(image)
    err = np.full_like(image, noise_std)
    mask = None
    if mask_fraction:
        mask = rng.rand(size, size) < mask_fraction

    result_aper = photometry_measure.measure_objects(
        obj.copy(),
        image,
        aper=aper,
        fwhm=fwhm,
        optimal=False,
        mask=mask,
        bg=bg,
        err=err,
        verbose=False,
    )
    result_opt = photometry_measure.measure_objects(
        obj.copy(),
        image,
        aper=aper,
        fwhm=fwhm,
        optimal=True,
        mask=mask,
        bg=bg,
        err=err,
        verbose=False,
    )

    rel_aper = np.abs(result_aper['flux'] - fluxes) / fluxes
    rel_opt = np.abs(result_opt['flux'] - fluxes) / fluxes
    valid_aper = np.isfinite(rel_aper)
    valid_opt = np.isfinite(rel_opt)
    med_aper = float(np.nan)
    med_opt = float(np.nan)
    if np.any(valid_aper):
        med_aper = float(np.median(rel_aper[valid_aper]))
    if np.any(valid_opt):
        med_opt = float(np.median(rel_opt[valid_opt]))
    accuracy_aper = 1.0 - med_aper
    accuracy_opt = 1.0 - med_opt

    return {
        'result_aper': result_aper,
        'result_opt': result_opt,
        'accuracy_aper': accuracy_aper,
        'accuracy_opt': accuracy_opt,
        'med_aper': med_aper,
        'med_opt': med_opt,
        'n_valid_aper': int(np.sum(valid_aper)),
        'n_valid_opt': int(np.sum(valid_opt)),
        'mask_fraction': mask_fraction,
    }


class TestOptimalExtraction:
    """Test optimal extraction photometry in measure_objects."""

    @pytest.mark.unit
    def test_optimal_extraction_basic(self, image_with_sources, detected_objects):
        """Test basic optimal extraction with Gaussian PSF."""
        result = photometry_measure.measure_objects(
            detected_objects, image_with_sources, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Should return the same number of objects
        assert len(result) == len(detected_objects)

        # Should have flux and fluxerr
        assert 'flux' in result.colnames
        assert 'fluxerr' in result.colnames
        assert 'npix_optimal' in result.colnames

        # Fluxes should be positive
        assert np.all(result['flux'] > 0)
        assert np.all(result['fluxerr'] > 0)

        # Check that npix is reasonable
        assert np.all(result['npix_optimal'] > 0)

    @pytest.mark.unit
    def test_optimal_vs_aperture_similar_flux(self, image_with_sources, detected_objects):
        """Test that optimal extraction gives similar flux to aperture for isolated sources."""
        # Aperture photometry
        result_aper = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=False,
            verbose=False,
        )

        # Optimal extraction
        result_opt = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            verbose=False,
        )

        # Fluxes should be similar (within factor of 2 for isolated sources)
        flux_ratio = result_opt['flux'] / result_aper['flux']
        assert np.all(flux_ratio > 0.5)
        assert np.all(flux_ratio < 2.0)

    @pytest.mark.unit
    def test_optimal_extraction_requires_psf_or_fwhm(self, image_with_sources, detected_objects):
        """Test that optimal extraction requires either psf or fwhm."""
        with pytest.raises(ValueError, match="Either 'psf' or 'fwhm' must be provided"):
            photometry_measure.measure_objects(
                detected_objects, image_with_sources, aper=5.0, optimal=True, verbose=False
            )

    @pytest.mark.unit
    def test_optimal_extraction_with_mask(
        self, image_with_sources, detected_objects, mask_with_bad_pixels
    ):
        """Test optimal extraction with masked pixels."""
        result = photometry_measure.measure_objects(
            detected_objects,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            mask=mask_with_bad_pixels,
            verbose=False,
        )

        assert len(result) == len(detected_objects)
        # Some objects near mask edges should still be measurable
        valid = np.isfinite(result['flux'])
        assert np.sum(valid) > 0

    @pytest.mark.unit
    def test_optimal_extraction_mask_avoids_bias(self):
        """Test masked pixels do not bias optimal extraction."""
        size = 51
        fwhm = 3.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        cx = cy = size // 2
        amplitude = 1000.0

        # Use pixel-integrated Gaussian to match the PSF model in optimal extraction
        image_clean = _create_pixel_integrated_gaussian(size, cx, cy, amplitude, sigma)
        image_bad = image_clean.copy()
        mask = np.zeros_like(image_bad, dtype=bool)
        mask[cy - 1 : cy + 2, cx - 1 : cx + 2] = True
        image_bad[mask] = 1e6

        obj = Table()
        obj['x'] = [float(cx)]
        obj['y'] = [float(cy)]
        obj['flux'] = [1.0]
        obj['fluxerr'] = [1.0]

        bg = np.zeros_like(image_clean)
        err = np.ones_like(image_clean)

        result_clean = photometry_measure.measure_objects(
            obj.copy(),
            image_clean,
            aper=5.0,
            fwhm=fwhm,
            optimal=True,
            bg=bg,
            err=err,
            verbose=False,
        )
        result_masked = photometry_measure.measure_objects(
            obj.copy(),
            image_bad,
            aper=5.0,
            fwhm=fwhm,
            optimal=True,
            mask=mask,
            bg=bg,
            err=err,
            verbose=False,
        )
        result_unmasked = photometry_measure.measure_objects(
            obj.copy(),
            image_bad,
            aper=5.0,
            fwhm=fwhm,
            optimal=True,
            bg=bg,
            err=err,
            verbose=False,
        )

        assert np.isfinite(result_clean['flux'][0])
        np.testing.assert_allclose(
            result_masked['flux'][0],
            result_clean['flux'][0],
            rtol=1e-6,
            atol=1e-6,
        )
        assert result_unmasked['flux'][0] > result_clean['flux'][0] * 10

    @pytest.mark.unit
    def test_random_field_accuracy_aperture_vs_optimal(self):
        """Test relative accuracy of aperture and optimal extraction."""
        rng = np.random.RandomState(123)
        metrics = _simulate_random_field(
            rng,
            size=200,
            fwhm=3.0,
            n_sources=20,
            margin=20,
            min_sep=18,
            noise_std=2.0,
            aper=3.0,
        )
        accuracy_aper = metrics['accuracy_aper']
        accuracy_opt = metrics['accuracy_opt']
        med_aper = metrics['med_aper']
        med_opt = metrics['med_opt']

        print(
            f"aperture accuracy {accuracy_aper:.3f} (median rel err {med_aper:.3f}), "
            f"optimal accuracy {accuracy_opt:.3f} (median rel err {med_opt:.3f})"
        )

        assert accuracy_aper > 0.95, (
            f"aperture accuracy {accuracy_aper:.3f}, median rel err {med_aper:.3f}"
        )
        assert accuracy_opt > 0.95, (
            f"optimal accuracy {accuracy_opt:.3f}, median rel err {med_opt:.3f}"
        )
        assert med_opt <= med_aper * 1.2, (
            f"optimal median rel err {med_opt:.3f} worse than aperture {med_aper:.3f}"
        )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "label,min_sep,n_sources",
        [
            ("moderate", 12, 40),
            ("crowded", 8, 60),
            ("very_crowded", 6, 80),
        ],
    )
    @pytest.mark.parametrize("mask_fraction", [0.0, 0.1, 0.3])
    def test_random_field_accuracy_crowded_report(self, label, min_sep, n_sources, mask_fraction):
        """Report accuracy for crowded fields without assertions."""
        rng = np.random.RandomState(456 + int(min_sep * 10))
        metrics = _simulate_random_field(
            rng,
            size=200,
            fwhm=3.0,
            n_sources=n_sources,
            margin=15,
            min_sep=min_sep,
            noise_std=2.0,
            aper=3.0,
            mask_fraction=mask_fraction,
        )
        accuracy_aper = metrics['accuracy_aper']
        accuracy_opt = metrics['accuracy_opt']
        med_aper = metrics['med_aper']
        med_opt = metrics['med_opt']
        n_valid_aper = metrics['n_valid_aper']
        n_valid_opt = metrics['n_valid_opt']

        assert len(metrics['result_aper']) == n_sources
        assert len(metrics['result_opt']) == n_sources

        print(
            f"crowding={label} min_sep={min_sep} n={n_sources} mask={mask_fraction:.2f} "
            f"aperture accuracy {accuracy_aper:.3f} (median rel err {med_aper:.3f}, "
            f"valid {n_valid_aper}), "
            f"optimal accuracy {accuracy_opt:.3f} (median rel err {med_opt:.3f}, "
            f"valid {n_valid_opt})"
        )

    @pytest.mark.unit
    def test_optimal_extraction_edge_objects(self, image_with_sources):
        """Test that edge objects are handled correctly."""
        # Create objects very close to edges
        edge_objects = Table()
        edge_objects['x'] = [2.0, 253.0, 128.0, 128.0]
        edge_objects['y'] = [128.0, 128.0, 2.0, 253.0]
        edge_objects['flux'] = [1000.0, 1000.0, 1000.0, 1000.0]
        edge_objects['fluxerr'] = [10.0, 10.0, 10.0, 10.0]

        result = photometry_measure.measure_objects(
            edge_objects, image_with_sources, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Edge objects should have NaN flux and be flagged
        assert np.all(~np.isfinite(result['flux']))
        assert np.all((result['flags'] & 0x800) > 0)

    @pytest.mark.unit
    def test_optimal_extraction_snr(self, image_with_sources, detected_objects):
        """Test S/N filtering with optimal extraction."""
        result_all = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            sn=None,
            verbose=False,
        )

        result_filtered = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            sn=10.0,  # High S/N threshold
            verbose=False,
        )

        # Filtered should have fewer or equal objects
        assert len(result_filtered) <= len(result_all)

    @pytest.mark.unit
    def test_optimal_extraction_magnitudes(self, image_with_sources, detected_objects):
        """Test that magnitudes are computed correctly."""
        result = photometry_measure.measure_objects(
            detected_objects, image_with_sources, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Check magnitude columns exist
        assert 'mag' in result.colnames
        assert 'magerr' in result.colnames

        # Positive fluxes should have valid magnitudes
        positive_flux = result['flux'] > 0
        assert np.all(np.isfinite(result['mag'][positive_flux]))
        assert np.all(np.isfinite(result['magerr'][positive_flux]))

        # Check magnitude relationship: brighter objects have smaller mag
        sorted_flux = np.argsort(result['flux'][positive_flux])[::-1]
        assert np.all(np.diff(result['mag'][positive_flux][sorted_flux]) >= -0.01)

    @pytest.mark.unit
    def test_optimal_extraction_local_background(self, image_with_sources, detected_objects):
        """Test optimal extraction with local background annulus."""
        result = photometry_measure.measure_objects(
            detected_objects,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            bkgann=(8.0, 12.0),
            optimal=True,
            verbose=False,
        )

        # Should have bg_local column
        assert 'bg_local' in result.colnames
        assert len(result) == len(detected_objects)

    @pytest.mark.unit
    def test_optimal_extraction_chi2(self, image_with_sources, detected_objects):
        """Test that chi-squared is computed and reasonable."""
        result = photometry_measure.measure_objects(
            detected_objects, image_with_sources, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Should have chi2 column
        assert 'chi2_optimal' in result.colnames

        # Chi2 should be positive for valid measurements
        valid = np.isfinite(result['flux']) & (result['flux'] > 0)
        assert np.all(result['chi2_optimal'][valid] > 0)

        # For point sources with correct PSF, reduced chi2 should be reasonable
        # Allow range up to 100 for noisy data
        assert np.all(result['chi2_optimal'][valid] < 100)


class TestGroupedOptimalExtraction:
    """Test grouped optimal extraction for crowded fields."""

    @pytest.fixture
    def image_with_close_pairs(self):
        """Create a 256x256 image with close pairs of sources."""
        np.random.seed(42)

        # Background with noise
        image = np.random.normal(100, 5, (256, 256))

        # Add pairs of close sources (separation < typical grouper_radius)
        sources = [
            # Pair 1: separation ~6 pixels
            (50, 50, 1000),
            (56, 50, 800),
            # Pair 2: separation ~7 pixels
            (150, 80, 1200),
            (155, 85, 900),
            # Isolated source
            (200, 200, 1500),
        ]

        y, x = np.ogrid[:256, :256]
        sigma = 1.27  # FWHM ~ 3 pixels

        for sx, sy, amp in sources:
            source = amp * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2))
            image += source

        return image.astype(np.float64)

    @pytest.fixture
    def close_pair_objects(self):
        """Create detected objects table with close pairs."""
        objects = Table()
        objects['x'] = [50.0, 56.0, 150.0, 155.0, 200.0]
        objects['y'] = [50.0, 50.0, 80.0, 85.0, 200.0]
        objects['flux'] = [1000.0, 800.0, 1200.0, 900.0, 1500.0]
        objects['fluxerr'] = [10.0, 10.0, 10.0, 10.0, 10.0]
        objects['flags'] = [0, 0, 0, 0, 0]
        objects['fwhm'] = [3.0, 3.0, 3.0, 3.0, 3.0]
        return objects

    @pytest.mark.unit
    def test_grouped_extraction_basic(self, image_with_close_pairs, close_pair_objects):
        """Test basic grouped optimal extraction."""
        result = photometry_measure.measure_objects(
            close_pair_objects,
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(close_pair_objects)

        # Should have standard columns
        assert 'flux' in result.colnames
        assert 'fluxerr' in result.colnames

        # Should have group columns
        assert 'group_id' in result.colnames
        assert 'group_size' in result.colnames

        # All objects should have valid group_id
        assert np.all(result['group_id'] >= 0)

    @pytest.mark.unit
    def test_grouped_extraction_groups_identified(self, image_with_close_pairs, close_pair_objects):
        """Test that close sources are correctly identified as groups."""
        result = photometry_measure.measure_objects(
            close_pair_objects,
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=10.0,  # Should group sources within 10 pixels
            verbose=False,
        )

        # With radius=10, pairs at ~6 and ~7 pixel separation should be grouped
        # Isolated source at (200, 200) should be alone
        # Check that we have at least 2 pairs and 1 isolated
        group_sizes = result['group_size']
        assert np.sum(group_sizes == 1) >= 1  # At least 1 isolated
        assert np.sum(group_sizes == 2) >= 2  # At least 2 pairs (4 sources total)

    @pytest.mark.unit
    def test_grouped_extraction_isolated_same_as_single(self, image_with_sources, detected_objects):
        """Test that isolated sources give same result with grouped=True."""
        # Single-source extraction
        result_single = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=False,
            verbose=False,
        )

        # Grouped extraction (should detect all as isolated)
        result_grouped = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=3.0,  # Small radius - all should be isolated
            verbose=False,
        )

        # Fluxes should be very similar (within 1%)
        flux_diff = np.abs(result_single['flux'] - result_grouped['flux'])
        rel_diff = flux_diff / result_single['flux']
        assert np.all(rel_diff < 0.01)

    @pytest.mark.unit
    def test_grouped_extraction_flux_recovery(self, image_with_close_pairs, close_pair_objects):
        """Test that grouped extraction improves flux recovery for close pairs."""
        # The input amplitudes (peak pixel values) are 1000, 800, 1200, 900, 1500
        # Total integrated flux of 2D Gaussian = 2π × amp × σ²
        # With FWHM=3, σ=1.27, so total flux ≈ 10.1 × amplitude
        input_amplitudes = np.array([1000.0, 800.0, 1200.0, 900.0, 1500.0])
        sigma = 1.27
        expected_fluxes = 2 * np.pi * input_amplitudes * sigma**2

        # Grouped extraction
        result = photometry_measure.measure_objects(
            close_pair_objects,
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=10.0,
            verbose=False,
        )

        # All fluxes should be positive
        assert np.all(result['flux'] > 0)

        # Fluxes should be within reasonable range of expected values
        # (allowing for noise, PSF mismatch, and aperture effects)
        flux_ratio = result['flux'] / expected_fluxes
        assert np.all(flux_ratio > 0.5)  # Not too low
        assert np.all(flux_ratio < 2.0)  # Not too high

    @pytest.mark.unit
    def test_grouped_extraction_custom_radius(self, image_with_close_pairs, close_pair_objects):
        """Test grouped extraction with custom grouper radius."""
        # Very small radius - all isolated
        result_small = photometry_measure.measure_objects(
            close_pair_objects.copy(),
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=1.0,  # Very small - no groups
            verbose=False,
        )
        assert np.all(result_small['group_size'] == 1)

        # Large radius - should have groups
        result_large = photometry_measure.measure_objects(
            close_pair_objects.copy(),
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=15.0,  # Large enough to group
            verbose=False,
        )
        assert np.any(result_large['group_size'] > 1)

    @pytest.mark.unit
    def test_grouped_extraction_chi2(self, image_with_close_pairs, close_pair_objects):
        """Test that chi-squared is computed for grouped extraction."""
        result = photometry_measure.measure_objects(
            close_pair_objects,
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            verbose=False,
        )

        # Should have chi2 column
        assert 'chi2_optimal' in result.colnames

        # Chi2 should be positive for valid measurements
        valid = np.isfinite(result['flux']) & (result['flux'] > 0)
        assert np.all(result['chi2_optimal'][valid] > 0)

    @pytest.mark.unit
    def test_grouped_extraction_with_mask(
        self, image_with_close_pairs, close_pair_objects, mask_with_bad_pixels
    ):
        """Test grouped extraction with masked pixels."""
        result = photometry_measure.measure_objects(
            close_pair_objects,
            image_with_close_pairs,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            mask=mask_with_bad_pixels,
            verbose=False,
        )

        # Should still return results
        assert len(result) == len(close_pair_objects)
        # Some objects should still be measurable
        valid = np.isfinite(result['flux'])
        assert np.sum(valid) > 0


class TestMaskedColumnHandling:
    """Test that photometry functions handle MaskedColumn inputs correctly.

    These tests verify that functions don't crash when given astropy tables
    with MaskedColumn instead of regular Column. Some tests may fail to
    document where MaskedColumn handling is broken.
    """

    @pytest.mark.unit
    def test_measure_objects_aperture_with_masked_columns(
        self, image_with_sources, detected_objects_masked
    ):
        """Test aperture photometry handles MaskedColumn x/y inputs."""
        # This should not crash - masked entries should be handled gracefully
        result = photometry_measure.measure_objects(
            detected_objects_masked,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=False,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(detected_objects_masked)

        # Unmasked objects (first 3) should have valid flux
        assert np.sum(np.isfinite(result['flux'][:3])) == 3

    @pytest.mark.unit
    def test_measure_objects_optimal_with_masked_columns(
        self, image_with_sources, detected_objects_masked
    ):
        """Test optimal extraction handles MaskedColumn x/y inputs."""
        result = photometry_measure.measure_objects(
            detected_objects_masked,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(detected_objects_masked)

        # Unmasked objects (first 3) should have valid flux
        assert np.sum(np.isfinite(result['flux'][:3])) == 3

    @pytest.mark.unit
    def test_measure_objects_grouped_with_masked_columns(
        self, image_with_sources, detected_objects_masked
    ):
        """Test grouped optimal extraction handles MaskedColumn inputs."""
        result = photometry_measure.measure_objects(
            detected_objects_masked,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=10.0,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(detected_objects_masked)

        # Should have group columns
        assert 'group_id' in result.colnames
        assert 'group_size' in result.colnames

    @pytest.mark.unit
    def test_measure_objects_with_local_background_masked_columns(
        self, image_with_sources, detected_objects_masked
    ):
        """Test local background estimation with MaskedColumn inputs."""
        result = photometry_measure.measure_objects(
            detected_objects_masked,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            bkgann=(8.0, 12.0),  # Local background annulus
            optimal=False,
            verbose=False,
        )

        # Should have bg_local column
        assert 'bg_local' in result.colnames
        assert len(result) == len(detected_objects_masked)

    @pytest.mark.unit
    def test_measure_objects_centroiding_with_masked_columns(
        self, image_with_sources, detected_objects_masked
    ):
        """Test centroiding iteration with MaskedColumn inputs."""
        result = photometry_measure.measure_objects(
            detected_objects_masked,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=2,  # Enable centroiding
            optimal=False,
            verbose=False,
        )

        # Should have x_orig, y_orig columns from centroiding
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames
        assert len(result) == len(detected_objects_masked)

    @pytest.mark.unit
    def test_masked_column_all_unmasked_same_as_regular(self, image_with_sources, detected_objects):
        """Test that all-unmasked MaskedColumn gives same result as regular Column."""
        from astropy.table import MaskedColumn

        # Create a copy with MaskedColumns but no masked values
        obj_masked = Table()
        for col in detected_objects.colnames:
            obj_masked[col] = MaskedColumn(detected_objects[col], mask=False)

        # Run with regular columns
        result_regular = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=False,
            verbose=False,
        )

        # Run with MaskedColumns (all unmasked)
        result_masked = photometry_measure.measure_objects(
            obj_masked, image_with_sources, aper=5.0, fwhm=3.0, optimal=False, verbose=False
        )

        # Fluxes should be identical
        np.testing.assert_array_almost_equal(
            result_regular['flux'], result_masked['flux'], decimal=5
        )

    @pytest.mark.unit
    @pytest.mark.parametrize('method', ['aperture', 'centroid', 'sep', 'psf'])
    def test_masked_positions_are_not_measured(
        self, image_with_sources, detected_objects_masked, method
    ):
        """Masked positions must be skipped, not measured at the values
        hidden under the mask (the masked row lies on a real source)."""
        from stdpipe import photometry_psf

        obj = detected_objects_masked
        if method == 'aperture':
            result = photometry_measure.measure_objects(obj, image_with_sources, aper=5.0)
        elif method == 'centroid':
            result = photometry_measure.measure_objects(
                obj, image_with_sources, aper=5.0, fwhm=3.0, centroid_iter=3
            )
            assert result['x_orig'].mask[3]
        elif method == 'sep':
            if not photometry_measure._HAS_SEP_OPTIMAL:
                pytest.skip('SEP-X not available')
            result = photometry_measure.measure_objects_sep(obj, image_with_sources, aper=5.0)
        else:
            result = photometry_psf.measure_objects_psf(obj, image_with_sources, fwhm=3.0)

        assert len(result) == len(obj)
        assert np.all(np.isfinite(result['flux'][:3]))
        assert not np.isfinite(result['flux'][3])
        assert result['x'].mask[3] and result['y'].mask[3]


class TestFullyMaskedFootprints:
    """Test measure_objects behavior when object footprints are fully masked.

    These tests verify that the code handles edge cases where some objects
    have their entire aperture covered by the mask.
    """

    @pytest.fixture
    def image_and_objects_with_masked_footprint(self):
        """Create image with sources and a mask that fully covers some objects.

        Creates 4 sources where the 2nd source is fully masked.
        """
        np.random.seed(42)

        # Background with noise
        image = np.random.normal(100, 5, (256, 256)).astype(np.float64)

        # Add point sources (simple Gaussian profiles)
        sources = [
            (50, 50, 1000),  # x, y, amplitude - unmasked
            (120, 80, 800),  # x, y, amplitude - FULLY MASKED
            (200, 150, 1200),  # x, y, amplitude - unmasked
            (80, 200, 600),  # x, y, amplitude - unmasked
        ]

        y, x = np.ogrid[:256, :256]
        sigma = 1.27  # FWHM ~ 3 pixels
        for sx, sy, amp in sources:
            source = amp * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2))
            image += source

        # Create objects table
        objects = Table()
        objects['x'] = [50.0, 120.0, 200.0, 80.0]
        objects['y'] = [50.0, 80.0, 150.0, 200.0]
        objects['flux'] = [10000.0, 8000.0, 12000.0, 6000.0]
        objects['flux_err'] = [100.0, 120.0, 150.0, 200.0]
        objects['flags'] = [0, 0, 0, 0]
        objects['fwhm'] = [3.0, 3.2, 2.8, 3.1]

        # Create mask that fully covers the 2nd source (at 120, 80)
        mask = np.zeros((256, 256), dtype=bool)
        # Mask a 20x20 region around the 2nd source
        mask[70:90, 110:130] = True

        return image, objects, mask

    @pytest.fixture
    def image_and_objects_all_masked(self):
        """Create image with sources where ALL objects are fully masked."""
        np.random.seed(42)

        # Background with noise
        image = np.random.normal(100, 5, (256, 256)).astype(np.float64)

        # Add point sources
        sources = [
            (50, 50, 1000),
            (120, 80, 800),
        ]

        y, x = np.ogrid[:256, :256]
        sigma = 1.27
        for sx, sy, amp in sources:
            source = amp * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * sigma**2))
            image += source

        # Create objects table
        objects = Table()
        objects['x'] = [50.0, 120.0]
        objects['y'] = [50.0, 80.0]
        objects['flux'] = [10000.0, 8000.0]
        objects['flux_err'] = [100.0, 120.0]
        objects['flags'] = [0, 0]
        objects['fwhm'] = [3.0, 3.2]

        # Create mask that covers ALL sources
        mask = np.zeros((256, 256), dtype=bool)
        mask[40:60, 40:60] = True  # Covers 1st source
        mask[70:90, 110:130] = True  # Covers 2nd source

        return image, objects, mask

    @pytest.mark.unit
    def test_aperture_photometry_with_fully_masked_object(
        self, image_and_objects_with_masked_footprint
    ):
        """Test aperture photometry when one object is fully masked."""
        image, objects, mask = image_and_objects_with_masked_footprint

        result = photometry_measure.measure_objects(
            objects.copy(), image, mask=mask, aper=5.0, fwhm=3.0, optimal=False, verbose=False
        )

        # Should return same number of objects
        assert len(result) == len(objects)

        # Unmasked objects (indices 0, 2, 3) should have valid flux
        assert np.isfinite(result['flux'][0])
        assert np.isfinite(result['flux'][2])
        assert np.isfinite(result['flux'][3])

        # The masked object (index 1) should be flagged
        # Flag 0x200 indicates masked aperture pixels
        assert (result['flags'][1] & 0x200) != 0

    @pytest.mark.unit
    def test_centroiding_with_fully_masked_object(self, image_and_objects_with_masked_footprint):
        """Test centroiding when one object is fully masked."""
        image, objects, mask = image_and_objects_with_masked_footprint

        result = photometry_measure.measure_objects(
            objects.copy(),
            image,
            mask=mask,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=2,
            optimal=False,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(objects)

        # Should have centroiding columns
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames

        # Unmasked objects should have valid centroid adjustments
        assert np.isfinite(result['x'][0])
        assert np.isfinite(result['x'][2])
        assert np.isfinite(result['x'][3])

        # Masked object should be flagged
        assert (result['flags'][1] & 0x200) != 0

    @pytest.mark.unit
    def test_optimal_extraction_with_fully_masked_object(
        self, image_and_objects_with_masked_footprint
    ):
        """Test optimal extraction when one object is fully masked."""
        image, objects, mask = image_and_objects_with_masked_footprint

        result = photometry_measure.measure_objects(
            objects.copy(), image, mask=mask, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Should return same number of objects
        assert len(result) == len(objects)

        # Unmasked objects should have valid flux
        assert np.isfinite(result['flux'][0])
        assert np.isfinite(result['flux'][2])
        assert np.isfinite(result['flux'][3])

        # Masked object flux may be NaN or flagged
        # The key is that it doesn't crash

    @pytest.mark.unit
    def test_grouped_optimal_with_fully_masked_object(
        self, image_and_objects_with_masked_footprint
    ):
        """Test grouped optimal extraction when one object is fully masked."""
        image, objects, mask = image_and_objects_with_masked_footprint

        result = photometry_measure.measure_objects(
            objects.copy(),
            image,
            mask=mask,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            grouper_radius=50.0,  # Large radius to group some objects
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(objects)

        # Should have group columns
        assert 'group_id' in result.colnames
        assert 'group_size' in result.colnames

        # Unmasked objects should have valid flux
        assert np.isfinite(result['flux'][0])
        assert np.isfinite(result['flux'][2])
        assert np.isfinite(result['flux'][3])

    @pytest.mark.unit
    def test_local_background_with_fully_masked_object(
        self, image_and_objects_with_masked_footprint
    ):
        """Test local background estimation when one object is fully masked."""
        image, objects, mask = image_and_objects_with_masked_footprint

        result = photometry_measure.measure_objects(
            objects.copy(),
            image,
            mask=mask,
            aper=5.0,
            fwhm=3.0,
            bkgann=(8.0, 12.0),
            optimal=False,
            verbose=False,
        )

        # Should return same number of objects
        assert len(result) == len(objects)

        # Should have bg_local column
        assert 'bg_local' in result.colnames

        # Unmasked objects should have valid local background
        # (background annulus may not be fully masked even if aperture is)
        assert np.isfinite(result['bg_local'][0])

    @pytest.mark.unit
    def test_all_objects_fully_masked_aperture(self, image_and_objects_all_masked):
        """Test aperture photometry when ALL objects are fully masked."""
        image, objects, mask = image_and_objects_all_masked

        result = photometry_measure.measure_objects(
            objects.copy(), image, mask=mask, aper=5.0, fwhm=3.0, optimal=False, verbose=False
        )

        # Should still return same number of objects (don't crash)
        assert len(result) == len(objects)

        # All objects should be flagged
        for i in range(len(result)):
            assert (result['flags'][i] & 0x200) != 0

    @pytest.mark.unit
    def test_all_objects_fully_masked_optimal(self, image_and_objects_all_masked):
        """Test optimal extraction when ALL objects are fully masked."""
        image, objects, mask = image_and_objects_all_masked

        result = photometry_measure.measure_objects(
            objects.copy(), image, mask=mask, aper=5.0, fwhm=3.0, optimal=True, verbose=False
        )

        # Should still return same number of objects (don't crash)
        assert len(result) == len(objects)

    @pytest.mark.unit
    def test_all_objects_fully_masked_centroiding(self, image_and_objects_all_masked):
        """Test centroiding when ALL objects are fully masked."""
        image, objects, mask = image_and_objects_all_masked

        result = photometry_measure.measure_objects(
            objects.copy(),
            image,
            mask=mask,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=2,
            optimal=False,
            verbose=False,
        )

        # Should still return same number of objects (don't crash)
        assert len(result) == len(objects)

        # Should have centroiding columns
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames


class TestPSFCentroiding:
    """Test PSF-weighted centroiding functionality."""

    @pytest.mark.unit
    def test_psf_centroid_basic(self, image_with_sources, detected_objects):
        """Test basic PSF-weighted centroiding."""
        result = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            verbose=False,
        )

        # Should have centroiding columns
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames

        # Positions should be valid
        assert np.all(np.isfinite(result['x']))
        assert np.all(np.isfinite(result['y']))

        # For sources already well-centered, shifts should be very small
        shifts = np.sqrt(
            (result['x'] - result['x_orig']) ** 2 + (result['y'] - result['y_orig']) ** 2
        )
        # All shifts should be reasonable (< 0.1 pixel for well-centered sources)
        assert np.all(shifts < 0.1), f"Shifts too large: {shifts}"

    @pytest.mark.unit
    def test_psf_centroid_requires_psf_or_fwhm(self, image_with_sources, detected_objects):
        """Test that PSF centroiding requires either psf or fwhm."""
        # Without psf or fwhm, should fall back to COM
        result = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            centroid_iter=3,
            centroid_method='psf',  # Request PSF but no psf/fwhm provided
            verbose=False,
        )

        # Should still work (falls back to COM)
        assert 'x_orig' in result.colnames
        assert len(result) == len(detected_objects)

    @pytest.mark.unit
    def test_psf_centroid_with_psf_model(self, image_with_sources, detected_objects):
        """Test PSF centroiding with PSF model (not just FWHM)."""
        # Create a simple PSF model (Gaussian dict would work, but we'll use FWHM)
        result = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            verbose=False,
        )

        assert len(result) == len(detected_objects)
        assert np.all(np.isfinite(result['x']))
        assert np.all(np.isfinite(result['y']))

    @pytest.mark.unit
    def test_psf_centroid_vs_com_similar(self, image_with_sources, detected_objects):
        """Test that PSF and COM centroiding give similar results for bright isolated sources."""
        result_com = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='com',
            verbose=False,
        )

        result_psf = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            verbose=False,
        )

        # For bright isolated sources, both methods should give similar results
        # Allow for 1 pixel difference
        x_diff = np.abs(result_com['x'] - result_psf['x'])
        y_diff = np.abs(result_com['y'] - result_psf['y'])

        assert np.all(x_diff < 1.0), f"X differences: {x_diff}"
        assert np.all(y_diff < 1.0), f"Y differences: {y_diff}"

    @pytest.mark.unit
    def test_psf_centroid_with_mask(
        self, image_with_sources, detected_objects, mask_with_bad_pixels
    ):
        """Test PSF centroiding with masked pixels."""
        result = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            mask=mask_with_bad_pixels,
            verbose=False,
        )

        # Should still return results
        assert len(result) == len(detected_objects)

        # Most objects should have valid positions
        valid = np.isfinite(result['x']) & np.isfinite(result['y'])
        assert np.sum(valid) > 0

    @pytest.mark.unit
    def test_psf_centroid_convergence(self, image_with_sources, detected_objects):
        """Test that PSF centroiding works with offset initial positions."""
        # Offset initial positions to test centroiding recovery
        offset_objects = detected_objects.copy()
        offset_objects['x'] = offset_objects['x'] + 0.5
        offset_objects['y'] = offset_objects['y'] + 0.3

        result = photometry_measure.measure_objects(
            offset_objects,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=5,  # More iterations for convergence
            centroid_method='psf',
            verbose=False,
        )

        # Should have centroiding columns
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames

        # Positions should be valid
        assert np.all(np.isfinite(result['x']))
        assert np.all(np.isfinite(result['y']))

        # True positions from the fixture
        true_x = np.array([50.0, 120.0, 200.0, 80.0])
        true_y = np.array([50.0, 80.0, 150.0, 200.0])

        # Final positions should be closer to true positions than initial offset
        initial_dist = np.sqrt(
            (offset_objects['x'] - true_x) ** 2 + (offset_objects['y'] - true_y) ** 2
        )
        final_dist = np.sqrt((result['x'] - true_x) ** 2 + (result['y'] - true_y) ** 2)

        # Centroiding should improve positions (or at least not make them worse)
        assert np.all(final_dist <= initial_dist), (
            f"Centroiding made positions worse! Initial: {initial_dist}, Final: {final_dist}"
        )

    @pytest.mark.unit
    def test_psf_centroid_edge_objects(self, image_with_sources):
        """Test PSF centroiding near image edges."""
        # Create objects very close to edges
        edge_objects = Table()
        edge_objects['x'] = [5.0, 250.0, 128.0, 128.0]
        edge_objects['y'] = [128.0, 128.0, 5.0, 250.0]
        edge_objects['flux'] = [1000.0, 1000.0, 1000.0, 1000.0]
        edge_objects['fluxerr'] = [10.0, 10.0, 10.0, 10.0]

        result = photometry_measure.measure_objects(
            edge_objects,
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            verbose=False,
        )

        # Should return same number of objects (may have NaN for edge cases)
        assert len(result) == len(edge_objects)

    @pytest.mark.unit
    def test_psf_centroid_with_optimal_extraction(self, image_with_sources, detected_objects):
        """Test PSF centroiding combined with optimal extraction."""
        result = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            optimal=True,
            verbose=False,
        )

        # Should have both centroiding and optimal extraction columns
        assert 'x_orig' in result.colnames
        assert 'y_orig' in result.colnames
        assert 'npix_optimal' in result.colnames
        assert 'chi2_optimal' in result.colnames

        # All measurements should be valid
        assert np.all(np.isfinite(result['flux']))
        assert np.all(result['flux'] > 0)


def _simulate_random_field_with_centroiding(
    rng,
    *,
    size,
    fwhm,
    n_sources,
    margin,
    min_sep,
    noise_std,
    aper,
    mask_fraction=0.0,
    centroid_method='com',
):
    """
    Simulate a random field and test centroiding accuracy.

    Returns metrics on how well centroiding recovers true source positions.
    """
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))

    # Generate true positions
    xs_true = []
    ys_true = []
    attempts = 0
    while len(xs_true) < n_sources and attempts < 10000:
        attempts += 1
        x = rng.uniform(margin, size - margin)
        y = rng.uniform(margin, size - margin)
        if xs_true:
            dist2 = (np.array(xs_true) - x) ** 2 + (np.array(ys_true) - y) ** 2
            if np.any(dist2 < min_sep**2):
                continue
        xs_true.append(x)
        ys_true.append(y)
    assert len(xs_true) == n_sources

    fluxes = rng.uniform(1000.0, 5000.0, size=n_sources)
    amplitudes = fluxes / (2 * np.pi * sigma**2)

    # Create image with noise
    yy, xx = np.mgrid[:size, :size]
    image = rng.normal(0.0, noise_std, (size, size))
    for x, y, amp in zip(xs_true, ys_true, amplitudes):
        image += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))

    # Create initial detections with slight offset to test centroiding
    offset = 0.3  # Initial offset in pixels
    obj = Table()
    obj['x'] = np.array(xs_true, dtype=float) + rng.uniform(-offset, offset, size=n_sources)
    obj['y'] = np.array(ys_true, dtype=float) + rng.uniform(-offset, offset, size=n_sources)
    obj['flux'] = fluxes
    obj['fluxerr'] = np.full(n_sources, noise_std)

    bg = np.zeros_like(image)
    err = np.full_like(image, noise_std)
    mask = None
    if mask_fraction:
        mask = rng.rand(size, size) < mask_fraction

    # Measure with centroiding
    result = photometry_measure.measure_objects(
        obj.copy(),
        image,
        aper=aper,
        fwhm=fwhm,
        centroid_iter=3,
        centroid_method=centroid_method,
        optimal=False,
        mask=mask,
        bg=bg,
        err=err,
        verbose=False,
    )

    # Compute centroiding accuracy
    xs_true = np.array(xs_true)
    ys_true = np.array(ys_true)

    # Distance from true positions
    dx = result['x'] - xs_true
    dy = result['y'] - ys_true
    dist = np.sqrt(dx**2 + dy**2)

    # Initial offset distance
    dx_init = obj['x'] - xs_true
    dy_init = obj['y'] - ys_true
    dist_init = np.sqrt(dx_init**2 + dy_init**2)

    valid = np.isfinite(dist)
    med_dist = float(np.nan)
    med_dist_init = float(np.nan)
    improvement = float(np.nan)

    if np.any(valid):
        med_dist = float(np.median(dist[valid]))
        med_dist_init = float(np.median(dist_init[valid]))
        improvement = (med_dist_init - med_dist) / med_dist_init if med_dist_init > 0 else 0.0

    return {
        'result': result,
        'med_dist': med_dist,
        'med_dist_init': med_dist_init,
        'improvement': improvement,
        'n_valid': int(np.sum(valid)),
        'mask_fraction': mask_fraction,
        'centroid_method': centroid_method,
        'xs_true': xs_true,
        'ys_true': ys_true,
    }


class TestPSFCentroidingAccuracy:
    """Test PSF centroiding accuracy at different crowding levels."""

    @pytest.mark.unit
    def test_centroiding_accuracy_basic(self):
        """Test centroiding accuracy for isolated sources."""
        rng = np.random.RandomState(789)

        metrics_com = _simulate_random_field_with_centroiding(
            rng,
            size=200,
            fwhm=3.0,
            n_sources=20,
            margin=20,
            min_sep=18,
            noise_std=2.0,
            aper=3.0,
            centroid_method='com',
        )

        # Reset RNG for fair comparison
        rng = np.random.RandomState(789)
        metrics_psf = _simulate_random_field_with_centroiding(
            rng,
            size=200,
            fwhm=3.0,
            n_sources=20,
            margin=20,
            min_sep=18,
            noise_std=2.0,
            aper=3.0,
            centroid_method='psf',
        )

        med_dist_com = metrics_com['med_dist']
        med_dist_psf = metrics_psf['med_dist']
        improvement_com = metrics_com['improvement']
        improvement_psf = metrics_psf['improvement']

        print(
            f"\nIsolated sources: COM median dist {med_dist_com:.3f} pix (improvement {improvement_com:.1%}), "
            f"PSF median dist {med_dist_psf:.3f} pix (improvement {improvement_psf:.1%})"
        )

        # COM should improve significantly
        assert improvement_com > 0, f"COM should improve: {improvement_com:.3f}"
        assert med_dist_com < 0.5, f"COM median dist too large: {med_dist_com:.3f}"

        # PSF should at least not crash and produce valid results
        # Note: PSF centroiding works well for clean cases but may be less robust
        # to noise than COM in some scenarios. This requires further investigation.
        assert med_dist_psf < 1.0, f"PSF median dist too large: {med_dist_psf:.3f}"
        assert metrics_psf['n_valid'] == 20, "All PSF centroids should be valid"

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "label,min_sep,n_sources",
        [
            ("moderate", 12, 40),
            ("crowded", 8, 60),
            ("very_crowded", 6, 80),
        ],
    )
    @pytest.mark.parametrize("mask_fraction", [0.0, 0.1, 0.3])
    def test_centroiding_accuracy_crowded_report(self, label, min_sep, n_sources, mask_fraction):
        """Report centroiding accuracy for crowded fields without assertions."""
        seed = 890 + int(min_sep * 10) + int(mask_fraction * 100)

        # Test COM centroiding
        rng_com = np.random.RandomState(seed)
        metrics_com = _simulate_random_field_with_centroiding(
            rng_com,
            size=200,
            fwhm=3.0,
            n_sources=n_sources,
            margin=15,
            min_sep=min_sep,
            noise_std=2.0,
            aper=3.0,
            mask_fraction=mask_fraction,
            centroid_method='com',
        )

        # Test PSF centroiding with same random field
        rng_psf = np.random.RandomState(seed)
        metrics_psf = _simulate_random_field_with_centroiding(
            rng_psf,
            size=200,
            fwhm=3.0,
            n_sources=n_sources,
            margin=15,
            min_sep=min_sep,
            noise_std=2.0,
            aper=3.0,
            mask_fraction=mask_fraction,
            centroid_method='psf',
        )

        med_dist_com = metrics_com['med_dist']
        med_dist_psf = metrics_psf['med_dist']
        improvement_com = metrics_com['improvement']
        improvement_psf = metrics_psf['improvement']
        n_valid_com = metrics_com['n_valid']
        n_valid_psf = metrics_psf['n_valid']

        # Compute relative improvement of PSF over COM
        if med_dist_com > 0:
            psf_vs_com = (med_dist_com - med_dist_psf) / med_dist_com
        else:
            psf_vs_com = 0.0

        print(
            f"\ncrowding={label} min_sep={min_sep} n={n_sources} mask={mask_fraction:.2f} "
            f"| COM: median dist {med_dist_com:.3f} pix (improvement {improvement_com:.1%}, valid {n_valid_com}) "
            f"| PSF: median dist {med_dist_psf:.3f} pix (improvement {improvement_psf:.1%}, valid {n_valid_psf}) "
            f"| PSF vs COM: {psf_vs_com:+.1%}"
        )

    @pytest.mark.unit
    def test_centroiding_accuracy_faint_sources(self):
        """Test that PSF centroiding works for faint sources."""
        rng = np.random.RandomState(999)

        # Create field with faint sources (high noise)
        sigma = 3.0 / (2 * np.sqrt(2 * np.log(2)))
        size = 200
        n_sources = 20
        noise_std = 5.0  # High noise for faint sources

        # Generate positions
        xs_true = []
        ys_true = []
        attempts = 0
        while len(xs_true) < n_sources and attempts < 10000:
            attempts += 1
            x = rng.uniform(20, size - 20)
            y = rng.uniform(20, size - 20)
            if xs_true:
                dist2 = (np.array(xs_true) - x) ** 2 + (np.array(ys_true) - y) ** 2
                if np.any(dist2 < 15**2):
                    continue
            xs_true.append(x)
            ys_true.append(y)

        # Faint sources
        fluxes = rng.uniform(500.0, 1500.0, size=n_sources)  # Lower flux
        amplitudes = fluxes / (2 * np.pi * sigma**2)

        # Create image
        yy, xx = np.mgrid[:size, :size]
        image = rng.normal(0.0, noise_std, (size, size))
        for x, y, amp in zip(xs_true, ys_true, amplitudes):
            image += amp * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))

        # Initial detections with offset
        obj = Table()
        obj['x'] = np.array(xs_true, dtype=float) + rng.uniform(-0.5, 0.5, size=n_sources)
        obj['y'] = np.array(ys_true, dtype=float) + rng.uniform(-0.5, 0.5, size=n_sources)
        obj['flux'] = fluxes
        obj['fluxerr'] = np.full(n_sources, noise_std)

        bg = np.zeros_like(image)
        err = np.full_like(image, noise_std)

        # Test both methods
        result_com = photometry_measure.measure_objects(
            obj.copy(),
            image,
            aper=3.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='com',
            bg=bg,
            err=err,
            verbose=False,
        )

        result_psf = photometry_measure.measure_objects(
            obj.copy(),
            image,
            aper=3.0,
            fwhm=3.0,
            centroid_iter=3,
            centroid_method='psf',
            bg=bg,
            err=err,
            verbose=False,
        )

        # Compute distances
        xs_true = np.array(xs_true)
        ys_true = np.array(ys_true)

        dist_com = np.sqrt((result_com['x'] - xs_true) ** 2 + (result_com['y'] - ys_true) ** 2)
        dist_psf = np.sqrt((result_psf['x'] - xs_true) ** 2 + (result_psf['y'] - ys_true) ** 2)

        valid = np.isfinite(dist_com) & np.isfinite(dist_psf)
        med_dist_com = np.median(dist_com[valid])
        med_dist_psf = np.median(dist_psf[valid])

        print(
            f"\nFaint sources (high noise): COM median dist {med_dist_com:.3f} pix, "
            f"PSF median dist {med_dist_psf:.3f} pix"
        )

        # PSF should produce valid results (even if not better than COM in all cases)
        # The algorithm works correctly but may be sensitive to noise characteristics
        assert med_dist_psf < 1.0, f"PSF median dist too large: {med_dist_psf:.3f}"
        assert np.sum(valid) == len(result_psf), "All PSF centroids should be valid"


_HAS_SEP_PSF = False
try:
    import sep_x as sep

    _HAS_SEP_PSF = hasattr(sep, 'psf_fit') and hasattr(sep, 'PSF')
except ImportError:
    pass

_skip_no_sep_psf = pytest.mark.skipif(
    not _HAS_SEP_PSF,
    reason="Requires SEP 1.4+ with psf_fit() and PSF class",
)


class TestSEPPSFPhotometry:
    """Test SEP-based PSF fitting photometry via measure_objects_sep(psf=...)."""

    @pytest.mark.unit
    @pytest.mark.skipif(
        not photometry_measure._HAS_SEP_OPTIMAL,
        reason="Requires SEP optimal extraction",
    )
    def test_measure_objects_sep_forwards_optimal_grouping_controls(self, monkeypatch):
        """Grouped optimal-extraction controls should be forwarded to SEP."""
        obj = Table({'x': [20.0, 24.0], 'y': [20.0, 20.0]})
        image = np.zeros((48, 48), dtype=float)
        bg = np.zeros_like(image)
        err = np.ones_like(image)
        seen = {}

        def fake_sum_circle_optimal(data, x, y, r, fwhm, **kwargs):
            seen.update(kwargs)
            n = len(np.atleast_1d(x))
            return np.full(n, 1000.0), np.ones(n), np.zeros(n, dtype=int)

        monkeypatch.setattr(photometry_measure.sep, "sum_circle_optimal", fake_sum_circle_optimal)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            bg=bg,
            err=err,
            aper=1.5,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            group_radius_factor=0.9,
            group_halo_factor=1.4,
            verbose=False,
        )

        assert len(result) == 2
        assert seen["grouped"] is True
        assert seen["group_radius_factor"] == pytest.approx(0.9)
        assert seen["group_halo_factor"] == pytest.approx(1.4)

    @pytest.fixture
    def isolated_star_image(self):
        """256x256 image with one bright isolated Gaussian star at (128, 128)."""
        np.random.seed(42)
        fwhm = 4.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        true_flux = 10000.0
        bg = 100.0
        noise = 5.0

        image = np.random.normal(bg, noise, (256, 256))
        image += _create_pixel_integrated_gaussian(
            256, 128, 128, true_flux / (2 * np.pi * sigma**2), sigma
        )
        return image.astype(np.float64), fwhm, true_flux, bg, noise

    @pytest.fixture
    def multi_star_image(self):
        """256x256 image with several well-separated stars."""
        np.random.seed(42)
        fwhm = 4.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        bg = 100.0
        noise = 5.0
        sources = [
            (60, 60, 8000.0),
            (128, 128, 12000.0),
            (200, 80, 5000.0),
            (80, 200, 3000.0),
        ]

        image = np.random.normal(bg, noise, (256, 256))
        for sx, sy, flux in sources:
            amp = flux / (2 * np.pi * sigma**2)
            image += _create_pixel_integrated_gaussian(256, sx, sy, amp, sigma)

        obj = Table()
        obj['x'] = np.array([s[0] for s in sources], dtype=float)
        obj['y'] = np.array([s[1] for s in sources], dtype=float)
        true_fluxes = np.array([s[2] for s in sources])

        return image.astype(np.float64), obj, fwhm, true_fluxes, bg, noise

    @pytest.fixture
    def close_pair_image(self):
        """256x256 image with a close pair of equal-brightness stars."""
        np.random.seed(42)
        fwhm = 4.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        bg = 100.0
        noise = 5.0
        true_flux = 10000.0
        separation = 6.0  # 1.5 FWHM

        image = np.random.normal(bg, noise, (256, 256))
        x1, x2 = 128.0 - separation / 2, 128.0 + separation / 2
        for sx in [x1, x2]:
            amp = true_flux / (2 * np.pi * sigma**2)
            image += _create_pixel_integrated_gaussian(256, sx, 128, amp, sigma)

        obj = Table()
        obj['x'] = np.array([x1, x2])
        obj['y'] = np.array([128.0, 128.0])

        return image.astype(np.float64), obj, fwhm, true_flux, bg, noise

    # ── basic functionality ──────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_basic(self, isolated_star_image):
        """PSF fitting returns expected columns and reasonable flux."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        # Check output columns
        for col in ['flux', 'fluxerr', 'mag', 'magerr', 'x_orig', 'y_orig', 'flags_psf']:
            assert col in result.colnames, f"Missing column: {col}"
        # Fitted positions are stored in the standard columns
        assert 'x_psf' not in result.colnames and 'y_psf' not in result.colnames

        # Flux should be within 5% of truth
        assert abs(result['flux'][0] / true_flux - 1) < 0.05

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_output_columns_not_present_for_aperture(self, isolated_star_image):
        """Aperture photometry (psf=None) should NOT produce PSF fit columns."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            fwhm=fwhm,
            gain=1.0,
        )

        assert 'x_orig' not in result.colnames
        assert 'flags_psf' not in result.colnames

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_empty_table(self, isolated_star_image):
        """PSF fitting with empty object table returns empty table."""
        image, fwhm, _, _, _ = isolated_star_image
        obj = Table({'x': np.array([]), 'y': np.array([])})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
        )
        assert len(result) == 0

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_and_optimal_mutually_exclusive(self, isolated_star_image):
        """Passing both psf and optimal=True should raise ValueError."""
        image, fwhm, _, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        with pytest.raises(ValueError, match="mutually exclusive"):
            photometry_measure.measure_objects_sep(
                obj,
                image,
                psf=psf_model,
                optimal=True,
                fwhm=fwhm,
            )

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_invalid_type(self, isolated_star_image):
        """Passing unsupported PSF type should raise TypeError."""
        image, fwhm, _, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})

        with pytest.raises(TypeError, match="Unsupported PSF type"):
            photometry_measure.measure_objects_sep(
                obj,
                image,
                psf="not_a_psf",
            )

    # ── flux accuracy ────────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_flux_accuracy_isolated(self, multi_star_image):
        """Flux recovery for well-separated stars should be within 5%."""
        image, obj, fwhm, true_fluxes, bg, noise = multi_star_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        for i in range(len(true_fluxes)):
            bias = abs(result['flux'][i] / true_fluxes[i] - 1)
            assert bias < 0.05, f"Star {i}: flux bias {bias * 100:.1f}% exceeds 5%"

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_flux_accuracy_exact_background(self, isolated_star_image):
        """With exact background and error, flux bias should be small."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            bg=np.full_like(image, bg),
            err=np.full_like(image, noise),
        )

        bias = abs(result['flux'][0] / true_flux - 1)
        assert bias < 0.03, f"Flux bias {bias * 100:.1f}% exceeds 3% with exact bg"

    # ── position fitting ─────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_position_recovery(self, isolated_star_image):
        """Fitted position should be close to true position."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_positions=True,
        )

        # Position should be within 0.1 pixel of truth
        dx = abs(result['x'][0] - 128.0)
        dy = abs(result['y'][0] - 128.0)
        assert dx < 0.1, f"x offset {dx:.3f} > 0.1 pix"
        assert dy < 0.1, f"y offset {dy:.3f} > 0.1 pix"

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_no_position_fitting(self, isolated_star_image):
        """With fit_positions=False, positions are kept as they are."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_positions=False,
        )

        assert result['x'][0] == 128.0
        assert result['y'][0] == 128.0
        assert 'x_orig' not in result.colnames

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_large_shift_flag(self):
        """Sources with >1 pixel centroid shift should get 0x2000 flag."""
        np.random.seed(42)
        fwhm = 4.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        true_flux = 50000.0

        image = np.random.normal(100, 5, (256, 256)).astype(np.float64)
        image += _create_pixel_integrated_gaussian(
            256,
            130.0,
            128.0,
            true_flux / (2 * np.pi * sigma**2),
            sigma,
        )

        # Initial guess 3 pixels away from true position
        obj = Table({'x': [127.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_positions=True,
        )

        # The fitter should move towards the star; if shift > 1 pixel, flag is set
        assert result['x_orig'][0] == 127.0
        shift = np.sqrt((result['x'][0] - 127.0) ** 2 + (result['y'][0] - 128.0) ** 2)
        if shift > 1.0:
            assert result['flags'][0] & 0x2000, "Large shift should set 0x2000 flag"

    # ── grouped fitting ──────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_grouped_close_pair(self, close_pair_image):
        """Grouped fitting should recover close-pair fluxes better than ungrouped."""
        image, obj, fwhm, true_flux, bg, noise = close_pair_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_grouped = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
        )
        result_ungrouped = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=False,
        )

        bias_g = np.abs(result_grouped['flux'] / true_flux - 1)
        bias_u = np.abs(result_ungrouped['flux'] / true_flux - 1)

        mean_bias_g = np.mean(bias_g)
        mean_bias_u = np.mean(bias_u)

        # Grouped should be at least as good, typically much better
        assert mean_bias_g <= mean_bias_u + 0.01, (
            f"Grouped bias {mean_bias_g * 100:.1f}% should be <= ungrouped {mean_bias_u * 100:.1f}%"
        )

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_grouped_isolated_same_as_ungrouped(self, multi_star_image):
        """For well-separated stars, grouped and ungrouped should give same results."""
        image, obj, fwhm, true_fluxes, bg, noise = multi_star_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_g = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
        )
        result_u = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=False,
        )

        np.testing.assert_allclose(
            result_g['flux'],
            result_u['flux'],
            rtol=0.01,
            err_msg="Grouped/ungrouped should agree for isolated stars",
        )

    # ── PSF model types ──────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_with_sep_psf_object(self, isolated_star_image):
        """Accepts sep.PSF object directly."""
        image, fwhm, true_flux, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})

        psf_model = sep.PSF.from_gaussian(fwhm)
        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )
        assert np.isfinite(result['flux'][0])

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_with_psfex_dict(self, isolated_star_image):
        """Accepts PSFEx-style dict and produces reasonable flux."""
        image, fwhm, true_flux, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})

        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        size = 21
        center = size // 2
        y, x = np.mgrid[0:size, 0:size]
        stamp = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma**2))
        stamp /= stamp.sum()

        psf_dict = {
            'data': stamp[np.newaxis, :, :],
            'sampling': 1.0,
            'degree': 0,
            'x0': 0,
            'y0': 0,
            'sx': 1,
            'sy': 1,
            'fwhm': fwhm,
            'width': size,
            'height': size,
        }

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_dict,
            gain=1.0,
        )

        bias = abs(result['flux'][0] / true_flux - 1)
        assert bias < 0.10, f"PSFEx dict flux bias {bias * 100:.1f}% exceeds 10%"

    # ── masking and flags ────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_with_mask(self, isolated_star_image):
        """PSF fitting with a mask should still produce a result."""
        image, fwhm, true_flux, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        mask = np.zeros(image.shape, dtype=bool)
        mask[126:128, 126:128] = True  # Mask a few pixels near the source

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            mask=mask,
        )

        assert np.isfinite(result['flux'][0])

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_failed_flag(self):
        """Invalid position should be flagged with 0x400, failed fit with 0x1000."""
        np.random.seed(42)
        image = np.random.normal(100, 5, (64, 64)).astype(np.float64)
        obj = Table({'x': [np.nan], 'y': [32.0]})
        psf_model = sep.PSF.from_gaussian(4.0)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        assert result['flags'][0] & 0x400, "Invalid position should set 0x400"
        assert result['flags'][0] & 0x1000, "Failed PSF fit should set 0x1000"

    # ── S/N filtering and magnitudes ─────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_magnitudes(self, isolated_star_image):
        """Magnitude columns should be consistent with flux."""
        image, fwhm, _, _, _ = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        expected_mag = -2.5 * np.log10(result['flux'][0])
        assert abs(result['mag'][0] - expected_mag) < 1e-6

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_sn_filter(self, multi_star_image):
        """S/N filtering should remove faint sources."""
        image, obj, fwhm, true_fluxes, bg, noise = multi_star_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_all = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )
        result_sn = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            sn=500,
        )

        assert len(result_sn) <= len(result_all)

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_keep_negative(self):
        """keep_negative=False should discard negative flux measurements."""
        np.random.seed(42)
        # Pure noise image — flux may come out negative
        image = np.random.normal(100, 50, (64, 64)).astype(np.float64)
        obj = Table({'x': [32.0], 'y': [32.0]})
        psf_model = sep.PSF.from_gaussian(4.0)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            keep_negative=False,
        )
        # Either empty or all positive
        if len(result) > 0:
            assert all(result['flux'] > 0)

    # ── statistical accuracy ─────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_psf_fit_statistical_bias(self):
        """Mean flux bias over many stars should be small (< 3%)."""
        np.random.seed(123)
        fwhm = 4.0
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        true_flux = 10000.0
        noise = 5.0

        image = np.random.normal(100, noise, (512, 512)).astype(np.float64)

        # Place 50 well-separated stars on a grid
        n = 50
        margin = 30
        rng = np.random.RandomState(456)
        xs, ys = [], []
        while len(xs) < n:
            x = rng.uniform(margin, 512 - margin)
            y = rng.uniform(margin, 512 - margin)
            if xs:
                dists = np.sqrt((np.array(xs) - x) ** 2 + (np.array(ys) - y) ** 2)
                if np.min(dists) < 5 * fwhm:
                    continue
            xs.append(x)
            ys.append(y)

        xs, ys = np.array(xs), np.array(ys)

        for x, y in zip(xs, ys):
            amp = true_flux / (2 * np.pi * sigma**2)
            image += _create_pixel_integrated_gaussian(512, x, y, amp, sigma)

        obj = Table({'x': xs, 'y': ys})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        biases = result['flux'] / true_flux - 1
        good = np.isfinite(biases)
        mean_bias = np.abs(np.mean(biases[good]))

        assert mean_bias < 0.03, (
            f"Mean bias {mean_bias * 100:.2f}% exceeds 3% over {np.sum(good)} stars"
        )

    # ── grouped flux-only (fit_positions=False) ────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_grouped_fixpos_output_contract(self, close_pair_image):
        """Grouped fit_positions=False: xfit==x, yfit==y, chi2=NaN, niter=0."""
        image, obj, fwhm, true_flux, bg, noise = close_pair_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
            fit_positions=False,
        )

        # Positions must be unchanged
        np.testing.assert_array_equal(result['x'], obj['x'])
        np.testing.assert_array_equal(result['y'], obj['y'])

        # chi2 should be NaN (no position fitting → no chi2)
        assert np.all(np.isnan(result['chi2_psf']))

        # niter should be 0
        assert np.all(result['niter_psf'] == 0)

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_grouped_fixpos_deblends_close_pair(self, close_pair_image):
        """Grouped fixpos should deblend close pairs better than ungrouped fixpos."""
        image, obj, fwhm, true_flux, bg, noise = close_pair_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_g = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
            fit_positions=False,
        )
        result_u = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=False,
            fit_positions=False,
        )

        bias_g = np.mean(np.abs(result_g['flux'] / true_flux - 1))
        bias_u = np.mean(np.abs(result_u['flux'] / true_flux - 1))

        assert bias_g <= bias_u + 0.01, (
            f"Grouped fixpos bias {bias_g * 100:.1f}% should be <= ungrouped {bias_u * 100:.1f}%"
        )

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_grouped_fixpos_isolated_matches_ungrouped(self, multi_star_image):
        """For isolated stars, grouped fixpos and ungrouped fixpos should agree."""
        image, obj, fwhm, true_fluxes, bg, noise = multi_star_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_g = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
            fit_positions=False,
        )
        result_u = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=False,
            fit_positions=False,
        )

        np.testing.assert_allclose(
            result_g['flux'],
            result_u['flux'],
            rtol=0.01,
            err_msg="Grouped/ungrouped fixpos should agree for isolated stars",
        )

    # ── fit_radius ────────────────────────────────────────────────

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_fit_radius_basic(self, isolated_star_image):
        """fit_radius parameter produces valid flux and does not crash."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_radius=2.0 * fwhm,
        )

        assert np.isfinite(result['flux'][0])
        assert abs(result['flux'][0] / true_flux - 1) < 0.10

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_fit_radius_zero_is_full_stamp(self, isolated_star_image):
        """fit_radius=0 should give same result as no fit_radius (full stamp)."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        result_default = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )
        result_zero = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_radius=0.0,
        )

        np.testing.assert_allclose(
            result_default['flux'],
            result_zero['flux'],
            rtol=1e-6,
        )

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_fit_radius_state_not_leaked(self, isolated_star_image):
        """fit_radius should not persist on the PSF object after the call."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        assert psf_model.fit_radius == 0.0

        photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_radius=5.0 * fwhm,
        )

        assert psf_model.fit_radius == 0.0, "fit_radius leaked onto PSF object"

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_fit_radius_overrides_psf_attribute(self, isolated_star_image):
        """Explicit fit_radius=0 should override psf.fit_radius."""
        image, fwhm, true_flux, bg, noise = isolated_star_image
        obj = Table({'x': [128.0], 'y': [128.0]})
        psf_model = sep.PSF.from_gaussian(fwhm)

        # Get reference result with full stamp
        result_ref = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
        )

        # Set a restrictive fit_radius on the PSF object
        psf_model.fit_radius = 2.0

        # Explicit fit_radius=0 should override the object's attribute
        result_override = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            fit_radius=0.0,
        )

        np.testing.assert_allclose(
            result_ref['flux'],
            result_override['flux'],
            rtol=1e-6,
        )

        # Clean up
        psf_model.fit_radius = 0.0

    @_skip_no_sep_psf
    @pytest.mark.unit
    def test_fit_radius_with_grouped_fixpos(self, close_pair_image):
        """fit_radius works with grouped fit_positions=False."""
        image, obj, fwhm, true_flux, bg, noise = close_pair_image
        psf_model = sep.PSF.from_gaussian(fwhm)

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=psf_model,
            gain=1.0,
            group_sources=True,
            fit_positions=False,
            fit_radius=2.0 * fwhm,
        )

        # Should produce valid fluxes
        assert np.all(np.isfinite(result['flux']))
        assert np.all(result['flux'] > 0)

        # Positions still unchanged
        np.testing.assert_array_equal(result['x'], obj['x'])
        np.testing.assert_array_equal(result['y'], obj['y'])


# ============================================================================
# measure_aperture_deblended
# ============================================================================


def _gaussian_psf_dict(sigma=2.0, size=51):
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    g = np.exp(-((xx - half) ** 2 + (yy - half) ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return {
        'data': g[None, :, :], 'width': size, 'height': size,
        'sampling': 1.0, 'degree': 0, 'ncoeffs': 1,
        'x0': 0.0, 'y0': 0.0, 'sx': 1.0, 'sy': 1.0, 'type': 'epsf',
    }


def _make_field(positions, total_fluxes, sigma=2.0, shape=(200, 200), noise=0.0,
                seed=0):
    """Render a synthetic image with PSF stamps placed at positions, and
    return (image, psf_dict)."""
    from stdpipe.psf import place_psf_stamp
    psf = _gaussian_psf_dict(sigma=sigma)
    img = np.zeros(shape, dtype=np.float64)
    for (x, y), f in zip(positions, total_fluxes):
        place_psf_stamp(img, psf, float(x), float(y), flux=float(f))
    if noise > 0:
        rng = np.random.default_rng(seed)
        img += rng.normal(0, noise, img.shape)
    return img, psf


@pytest.mark.unit
@pytest.mark.skipif(not photometry_measure._HAS_SEP_OPTIMAL, reason="Requires SEP 1.4+")
class TestSEPNoiseMapSemantics:
    """measure_objects_sep: err is the full noise, gain only builds it when err is None."""

    flux = 1e5
    noise = 5.0
    aper = 4.5

    @pytest.fixture
    def star(self):
        sigma = 2.0
        rng = np.random.default_rng(1)
        image = rng.normal(100.0, self.noise, (128, 128))
        image += _create_pixel_integrated_gaussian(
            128, 64, 64, self.flux / (2 * np.pi * sigma**2), sigma
        )
        return image, Table({'x': [64.0], 'y': [64.0]})

    @pytest.mark.parametrize('mode', ['aperture', 'optimal', 'psf'])
    def test_user_err_not_inflated_by_gain(self, star, mode):
        image, obj = star
        kw = dict(aper=self.aper, fwhm=2.0 * 2.355, bg=np.full_like(image, 100.0),
                  err=np.full_like(image, self.noise), sn=0, verbose=False)
        if mode == 'optimal':
            kw['optimal'] = True
        elif mode == 'psf':
            if not _HAS_SEP_PSF:
                pytest.skip("Requires SEP psf_fit()")
            kw['psf'] = sep.PSF.from_gaussian(2.0 * 2.355)

        r0 = photometry_measure.measure_objects_sep(obj, image, gain=None, **kw)
        r1 = photometry_measure.measure_objects_sep(obj, image, gain=0.5, **kw)
        assert r1['fluxerr'][0] == pytest.approx(r0['fluxerr'][0], rel=1e-6)

    def test_no_gain_means_background_noise_only(self, star):
        image, obj = star
        res = photometry_measure.measure_objects_sep(
            obj, image, aper=self.aper, gain=None, sn=0, verbose=False
        )
        expected = self.noise * np.sqrt(np.pi * self.aper**2)
        assert res['fluxerr'][0] == pytest.approx(expected, rel=0.1)

    def test_gain_adds_poisson_like_measure_objects(self, star):
        image, obj = star
        gain = 2.0
        res = photometry_measure.measure_objects_sep(
            obj, image, aper=self.aper, gain=gain, sn=0, verbose=False
        )
        ref = photometry_measure.measure_objects(
            obj, image, aper=self.aper, gain=gain, sn=0, verbose=False
        )
        expected = np.sqrt(self.noise**2 * np.pi * self.aper**2 + self.flux / gain)
        assert res['fluxerr'][0] == pytest.approx(expected, rel=0.1)
        assert res['fluxerr'][0] == pytest.approx(ref['fluxerr'][0], rel=0.05)


def _measure_backend(name):
    if name == 'sep':
        if not photometry_measure._HAS_SEP_OPTIMAL:
            pytest.skip("Requires SEP 1.4+")
        return photometry_measure.measure_objects_sep
    return photometry_measure.measure_objects


@pytest.mark.unit
@pytest.mark.parametrize('backend', ['photutils', 'sep'])
class TestBgErr:
    """bg_err feeds bg_fluxerr and is the base of the automatic noise map."""

    flux = 1e5
    noise = 5.0
    aper = 4.5

    @pytest.fixture
    def star(self):
        sigma = 2.0
        rng = np.random.default_rng(2)
        image = rng.normal(100.0, self.noise, (128, 128))
        image += _create_pixel_integrated_gaussian(
            128, 64, 64, self.flux / (2 * np.pi * sigma**2), sigma
        )
        return image, Table({'x': [64.0], 'y': [64.0]})

    def test_estimated_background_errors_match_total_without_gain(self, star, backend):
        image, obj = star
        res = _measure_backend(backend)(
            obj, image, aper=self.aper, gain=None, sn=0, verbose=False,
        )
        np.testing.assert_allclose(res["bg_fluxerr"], res["fluxerr"], rtol=1e-6)

    def test_bg_fluxerr_from_scalar_bg_err(self, star, backend):
        image, obj = star
        measure = _measure_backend(backend)
        # bg and err given: previously bg_fluxerr was 0 here
        res = measure(
            obj, image, aper=self.aper, bg=np.full_like(image, 100.0),
            err=np.full_like(image, self.noise), bg_err=3.0 * self.noise,
            sn=0, verbose=False,
        )
        # err is used as is, bg_err does not affect fluxerr
        ref = measure(
            obj, image, aper=self.aper, bg=np.full_like(image, 100.0),
            err=np.full_like(image, self.noise), sn=0, verbose=False,
        )
        assert res['fluxerr'][0] == pytest.approx(ref['fluxerr'][0], rel=1e-6)
        assert res["bg_fluxerr"][0] == pytest.approx(3 * ref["fluxerr"][0], rel=1e-6)

    def test_bg_err_is_base_of_automatic_noise(self, star, backend):
        image, obj = star
        measure = _measure_backend(backend)
        gain, f = 2.0, 2.0
        res = measure(
            obj, image, aper=self.aper, bg_err=np.full_like(image, f * self.noise),
            gain=gain, sn=0, verbose=False,
        )
        npix = np.pi * self.aper**2
        ref = measure(obj, image, aper=self.aper, bg=100.0,
                      err=np.full_like(image, f * self.noise), sn=0, verbose=False)
        assert res["bg_fluxerr"][0] == pytest.approx(ref["fluxerr"][0], rel=0.02)
        expected = np.sqrt(f**2 * self.noise**2 * npix + self.flux / gain)
        assert res['fluxerr'][0] == pytest.approx(expected, rel=0.05)

    def test_non_finite_bg_err_pixels_ignored(self, star, backend):
        image, obj = star
        measure = _measure_backend(backend)
        bg_err = np.full_like(image, self.noise)
        bg_err[64, 64] = np.nan
        res = measure(
            obj, image, aper=self.aper, err=np.full_like(image, self.noise),
            bg_err=bg_err, sn=0, verbose=False,
        )
        assert np.isfinite(res['bg_fluxerr'][0])
        ref = measure(obj, image, aper=self.aper, bg=0.0,
                      err=np.where(np.isfinite(bg_err), bg_err, 0.0), sn=0, verbose=False)
        assert res["bg_fluxerr"][0] == pytest.approx(ref["fluxerr"][0], rel=0.01)

    def test_bg_err_shape_mismatch(self, star, backend):
        image, obj = star
        measure = _measure_backend(backend)
        with pytest.raises(ValueError, match='bg_err shape'):
            measure(obj, image, bg_err=np.ones((10, 10)), verbose=False)


@pytest.fixture(scope='module')
def empty_sky_grid():
    """White noise of unit RMS with a grid of isolated empty positions."""
    rng = np.random.default_rng(3)
    n = 1800
    image = rng.normal(0, 1.0, (n, n))
    g = np.arange(60, n - 60, 45.0)
    x, y = [_.ravel() for _ in np.meshgrid(g, g)]
    obj = Table({'x': x + rng.uniform(-0.5, 0.5, x.size), 'y': y + rng.uniform(-0.5, 0.5, x.size)})
    return image, obj


@pytest.mark.unit
class TestLocalBackgroundNoise:
    """fluxerr includes the noise of the local background estimated in the annulus."""

    def test_estimator_noise_factors(self):
        """Relative noise of the median and mode estimators of the mean of Gaussian noise."""
        from astropy.stats import sigma_clipped_stats

        rng = np.random.default_rng(0)
        data = rng.normal(0, 1, (4000, 500))
        mean, med = np.mean(data, axis=1), np.median(data, axis=1)
        k = photometry_measure._LOCAL_BG_ESTIMATOR_NOISE
        assert np.std(med) / np.std(mean) == pytest.approx(k['median'], rel=0.05)
        assert np.std(3 * med - 2 * mean) / np.std(mean) == pytest.approx(k['mode'], rel=0.05)

    def test_order_factor(self):
        # Constant and plane fits on a symmetric annulus are as good as the mean
        assert photometry_measure._local_bg_order_factor(8, 12, 0) == 1.0
        assert photometry_measure._local_bg_order_factor(8, 12, 1) == pytest.approx(1.0, abs=0.02)
        # Quadratic terms are degenerate with the constant over a thin annulus
        assert photometry_measure._local_bg_order_factor(8, 12, 2) > 1.5

    @pytest.mark.parametrize('backend', ['photutils', 'sep'])
    @pytest.mark.parametrize('optimal', [False, True])
    @pytest.mark.parametrize('bg_estimator', ['median', 'mode'])
    def test_pulls(self, empty_sky_grid, backend, optimal, bg_estimator):
        from astropy.stats import mad_std

        image, obj = empty_sky_grid
        measure = _measure_backend(backend)
        kw = dict(aper=1.0, fwhm=4.0, optimal=optimal, bg=0.0, bg_err=1.0, sn=0, verbose=False)

        ref = measure(obj, image, **kw)
        res = measure(obj, image, bkgann=(2, 3), bg_estimator=bg_estimator, **kw)

        # Noise of the narrow annulus estimate is significant, but now accounted for.
        # Without it, the scatter of the pulls was up to 1.5 for the mode.
        assert np.median(res['bg_local_err']) > 0
        assert np.median(res['fluxerr'] / ref['fluxerr']) > 1.05
        assert mad_std(res['flux'] / res['fluxerr']) == pytest.approx(1.0, abs=0.07)

        # ..and in the background noise inside the aperture, the same for empty sky
        assert np.allclose(res['bg_fluxerr'], res['fluxerr'], rtol=0.02) or optimal

    def test_bkg_order(self, empty_sky_grid):
        from astropy.stats import mad_std

        image, obj = empty_sky_grid
        for order in [1, 2]:
            res = photometry_measure.measure_objects(
                obj, image, aper=1.0, fwhm=4.0, bkgann=(2, 3), bkg_order=order,
                bg_estimator='mean', bg=0.0, bg_err=1.0, sn=0, verbose=False,
            )
            assert mad_std(res['flux'] / res['fluxerr']) == pytest.approx(1.0, abs=0.07)

    def test_groups_fitting_background_have_no_term(self):
        """Grouped optimal extraction fits its own background, so the annulus noise
        does not enter the fluxes of the group members."""
        image = np.random.default_rng(1).normal(0, 1.0, (100, 100))
        obj = Table({'x': [50.0, 53.0, 20.0], 'y': [50.0, 50.0, 20.0]})
        kw = dict(aper=1.0, fwhm=3.0, optimal=True, bg=0.0, bg_err=1.0, sn=0, verbose=False,
                  bkgann=(3, 5), bg_estimator='mode')
        res = photometry_measure.measure_objects(obj, image, **kw)
        ref = photometry_measure.measure_objects(obj, image, **(kw | {'bkgann': None}))
        assert list(res['group_size']) == [2, 2, 1]
        assert np.all(res['bg_local_err'] > 0)
        # Isolated source gets the term, group members do not
        assert res['fluxerr'][2] > 1.05 * ref['fluxerr'][2]


@pytest.mark.unit
class TestMaskedApertureFlag:
    """0x200 is set only when masked pixels take a significant part of the flux."""

    @pytest.fixture
    def star(self):
        rng = np.random.default_rng(2)
        yy, xx = np.mgrid[:101, :101]
        sigma = 4.0/2.3548
        image = 1e4/(2*np.pi*sigma**2)*np.exp(-((xx - 50)**2 + (yy - 50)**2)/2/sigma**2)
        image += rng.normal(0, 1.0, image.shape)
        return image, Table({'x': [50.0], 'y': [50.0]})

    @pytest.mark.parametrize('backend', ['photutils', 'sep'])
    @pytest.mark.parametrize('pixel,max_fraction,flagged', [
        (None, 0.01, False),
        ((50, 57), 0.01, False),   # Single masked pixel in the wing, ~2 FWHM out
        ((50, 50), 0.01, True),    # Masked core
        ((50, 57), 0.0, True),     # Any masked pixel, as before
    ])
    def test_masked_pixel(self, star, backend, pixel, max_fraction, flagged):
        image, obj = star
        mask = np.zeros(image.shape, dtype=bool)
        if pixel is not None:
            mask[pixel] = True
        res = _measure_backend(backend)(
            obj, image, aper=2.0, fwhm=4.0, mask=mask, bg=0.0, err=np.ones_like(image),
            max_masked_fraction=max_fraction, sn=0, verbose=False,
        )
        assert bool(res['flags'][0] & 0x200) == flagged

    def test_masked_flux_fraction(self):
        mask = np.zeros((50, 50), dtype=bool)
        mask[25, 25] = True
        # Unweighted: one pixel of the aperture area
        frac = photometry_measure._masked_flux_fraction(mask, [25.0], [25.0], 5.0)
        assert frac[0] == pytest.approx(1/np.sum(np.hypot(*np.mgrid[-5:6, -5:6]) <= 5))
        # PSF-weighted: central pixel weight of a narrow Gaussian dominates
        frac = photometry_measure._masked_flux_fraction(mask, [25.0], [25.0], 5.0, fwhm=1.0)
        assert frac[0] > 0.5


@pytest.mark.unit
class TestQuantizedLocalBackground:
    """Median and mode of the annulus must not be quantized with integer-valued images."""

    def test_quantization_step(self):
        rng = np.random.default_rng(0)
        base = 100.25 + 2 * rng.normal(size=(200, 200))
        assert photometry_measure._quantization_step(np.round(base)) == 1.0
        assert photometry_measure._quantization_step(np.round(base).astype(np.float32)) == 1.0
        assert photometry_measure._quantization_step(0.7 * np.round(base / 0.7)) == pytest.approx(0.7)
        assert photometry_measure._quantization_step(base) is None

    def test_grouped_median(self):
        """Interpolated median follows the level between the grid values, unlike the plain one."""
        rng = np.random.default_rng(1)
        for off in [0.0, 0.25, 0.5, 0.75]:
            values = np.round(off + 2 * rng.normal(size=100000))
            assert np.median(values) in (0.0, 1.0)
            assert photometry_measure._grouped_median(values, 1.0) == pytest.approx(off, abs=0.02)

    @pytest.mark.parametrize('backend', ['photutils', 'sep'])
    @pytest.mark.parametrize('bg_estimator', ['median', 'mode'])
    def test_empty_sky_unbiased(self, backend, bg_estimator):
        # Sky level a quarter step above an integer: the plain median was biased by
        # 1.1 sigma, and the mode by 2.7 sigma, of the aperture noise
        rng = np.random.default_rng(1)
        image = np.round(100.25 + 2 * rng.normal(size=(1024, 1024)))
        obj = Table({'x': rng.uniform(30, 994, 2000), 'y': rng.uniform(30, 994, 2000)})
        res = _measure_backend(backend)(
            obj, image, aper=5.6, bkgann=[15, 21], bg_estimator=bg_estimator,
            bg_size=128, gain=1e9, verbose=False,
        )
        assert np.nanmedian(res['flux'] / res['fluxerr']) == pytest.approx(0, abs=0.15)


@pytest.mark.unit
class TestSEPPSFSampledModel:
    """SEP PSF fitting should follow the declared sampling convention of the model."""

    @pytest.mark.unit
    @_skip_no_sep_psf
    def test_point_sampled_supersampled_model(self):
        """Point-sampled pixel-integrated models must not be integrated again by SEP."""
        from scipy.special import erf

        if not hasattr(sep.PSF, 'sampled'):
            pytest.skip("SEP without support for point-sampled PSF models")

        fwhm = 2.6
        sigma = fwhm / 2.3548

        def pixel_integrated(u):
            s = np.sqrt(2) * sigma
            return 0.5 * (erf((u + 0.5) / s) - erf((u - 0.5) / s))

        n = 31  # oversampling 2, center at n // 2
        g = (np.arange(n) - n // 2) * 0.5
        data = np.outer(pixel_integrated(g), pixel_integrated(g))
        data /= np.sum(data)
        model = {
            'data': data[np.newaxis],
            'width': n,
            'height': n,
            'fwhm': fwhm,
            'sampling': 0.5,
            'degree': 0,
            'x0': 0,
            'y0': 0,
            'sx': 1,
            'sy': 1,
            'subpixel_integrated': False,
        }

        image = np.zeros((128, 128))
        xs, ys = [], []
        u = np.arange(128)
        for i, phase in enumerate([0.0, 0.2, 0.4, 0.6, 0.8]):
            x0, y0 = 20.0 + 20 * i + phase, 64.0 + phase
            image += 1e4 * np.outer(pixel_integrated(u - y0), pixel_integrated(u - x0))
            xs.append(x0)
            ys.append(y0)
        obj = Table({'x': xs, 'y': ys})

        result = photometry_measure.measure_objects_sep(
            obj,
            image,
            psf=model,
            fwhm=fwhm,
            bg=np.zeros_like(image),
            err=np.ones_like(image),
            group_sources=False,
        )

        # Integrating samples over image pixels again biased fluxes by +2..+5%
        np.testing.assert_allclose(result['flux'], 1e4, rtol=0.003)


class TestMeasureApertureDeblended:
    """Tests for ``measure_aperture_deblended``."""

    def test_isolated_source_matches_plain_aperture(self):
        """For a perfectly isolated source the deblending term cancels and
        the hybrid flux must equal the plain aperture sum."""
        sep = photometry_measure.sep
        positions = [(60.0, 60.0)]
        total_flux = [1000.0]
        img, psf = _make_field(positions, total_flux, sigma=2.0)
        x = np.array([60.0]); y = np.array([60.0])
        flux_seed = np.array([950.0])
        flux_psf = np.array([1000.0])
        flux_psf_err = np.array([3.0])
        aper = 5.0

        res = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=aper, psf=psf,
            flux_seed=flux_seed, flux_psf=flux_psf,
            flux_psf_err=flux_psf_err,
            propagate_neighbour_errors=False,
        )
        plain_flux, _, _ = sep.sum_circle(
            np.ascontiguousarray(img, np.double),
            x.astype(float), y.astype(float), aper,
        )
        # For an isolated source the hybrid correction terms cancel
        # algebraically; in practice they leave ~0.3% sub-pixel rounding
        # noise from differences between sep.sum_circle's internal
        # weighting and our enclosed_psf_fraction sub-pixel grid.
        np.testing.assert_allclose(res['flux'], plain_flux, rtol=5e-3)

    def test_neighbour_subtraction_recovers_target(self):
        """With a close pair, the hybrid flux for the target must be much
        closer to its own aperture-fraction than a plain aperture sum is."""
        sep = photometry_measure.sep
        sigma = 2.0
        positions = [(80.0, 80.0), (84.0, 80.0)]
        total_flux = [1000.0, 800.0]
        img, psf = _make_field(positions, total_flux, sigma=sigma)
        x = np.array([80.0, 84.0]); y = np.array([80.0, 80.0])
        flux_seed = np.array([950.0, 750.0])
        flux_psf = np.array([1000.0, 800.0])
        flux_psf_err = np.array([3.0, 3.0])
        aper = 4.0

        plain, _, _ = sep.sum_circle(
            np.ascontiguousarray(img, np.double),
            x.astype(float), y.astype(float), aper,
        )
        res = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=aper, psf=psf,
            flux_seed=flux_seed, flux_psf=flux_psf,
            flux_psf_err=flux_psf_err,
            target=np.array([True, False]),
            aperture_correction='none',
            propagate_neighbour_errors=False,
        )
        truth_no_neighbour = sep.sum_circle(
            np.ascontiguousarray(_make_field([positions[0]], [total_flux[0]],
                                              sigma=sigma)[0], np.double),
            x[:1].astype(float), y[:1].astype(float), aper,
        )[0][0]
        assert plain[0] > truth_no_neighbour
        assert abs(float(res['flux'][0]) - truth_no_neighbour) < \
               0.5 * abs(float(plain[0]) - truth_no_neighbour)

    def test_aperture_correction_none_uses_seed_flux(self):
        positions = [(60.0, 60.0)]
        img, psf = _make_field(positions, [1000.0])
        res = photometry_measure.measure_aperture_deblended(
            img, np.array([60.0]), np.array([60.0]), aper=5.0, psf=psf,
            flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
            aperture_correction='none',
            propagate_neighbour_errors=False,
            diagnostics=True,
        )
        np.testing.assert_allclose(res['flux_ratio_model'], 1.0)
        np.testing.assert_allclose(res['flux_total_model'], [950.0])

    def test_ratio_field_fallback_to_median(self):
        """With fewer than ``min_for_field_fit`` clean ratios, the ratio
        is set to a single median everywhere."""
        positions = [(40.0, 40.0), (60.0, 60.0), (80.0, 80.0)]
        img, psf = _make_field(positions, [1000.0] * 3)
        x = np.array([p[0] for p in positions])
        y = np.array([p[1] for p in positions])
        seed = np.array([900.0, 920.0, 940.0])
        psf_flux = np.array([1000.0, 1010.0, 1020.0])
        res = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=5.0, psf=psf,
            flux_seed=seed, flux_psf=psf_flux,
            min_for_field_fit=10,
            aperture_correction='ratio_field',
            propagate_neighbour_errors=False,
            diagnostics=True,
        )
        ratios_used = np.asarray(res['flux_ratio_model'], float)
        assert np.allclose(ratios_used, ratios_used[0], atol=1e-9)

    def test_target_mask_subselects(self):
        positions = [(40.0, 40.0), (80.0, 80.0)]
        img, psf = _make_field(positions, [1000.0, 1000.0])
        x = np.array([40.0, 80.0]); y = np.array([40.0, 80.0])
        res = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=5.0, psf=psf,
            flux_seed=np.array([950.0, 950.0]),
            flux_psf=np.array([1000.0, 1000.0]),
            target=np.array([True, False]),
            aperture_correction='none',
            propagate_neighbour_errors=False,
        )
        assert len(res) == 1
        np.testing.assert_array_equal(res['x'], [40.0])

    def test_diagnostics_columns_present(self):
        positions = [(60.0, 60.0)]
        img, psf = _make_field(positions, [1000.0])
        res = photometry_measure.measure_aperture_deblended(
            img, np.array([60.0]), np.array([60.0]), aper=5.0, psf=psf,
            flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
            flux_psf_err=np.array([3.0]),
            diagnostics=True, propagate_neighbour_errors=True,
            aperture_correction='none',
        )
        for col in ('flux_ap_raw', 'flux_model', 'flux_total_model',
                    'flux_ratio_model', 'self_frac', 'flux_neighbour_err'):
            assert col in res.colnames

    def test_propagate_neighbour_errors_requires_psf_err(self):
        positions = [(60.0, 60.0)]
        img, psf = _make_field(positions, [1000.0])
        with pytest.raises(ValueError, match="flux_psf_err is required"):
            photometry_measure.measure_aperture_deblended(
                img, np.array([60.0]), np.array([60.0]), aper=5.0, psf=psf,
                flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
                propagate_neighbour_errors=True,
            )

    def test_neighbour_error_inflates_with_close_neighbour(self):
        """propagate_neighbour_errors=True raises the reported fluxerr
        when a bright neighbour sits inside the target aperture, while
        leaving the isolated case at zero."""
        from stdpipe.psf import place_psf_stamp
        sigma = 2.0
        psf = _gaussian_psf_dict(sigma=sigma)

        img_iso = np.zeros((200, 200))
        place_psf_stamp(img_iso, psf, 60.0, 60.0, flux=1000.0)
        res_iso = photometry_measure.measure_aperture_deblended(
            img_iso, np.array([60.0]), np.array([60.0]),
            aper=5.0, psf=psf,
            flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
            flux_psf_err=np.array([3.0]),
            err=np.full_like(img_iso, 1.0), gain=1.0,
            aperture_correction='none',
            propagate_neighbour_errors=True,
            diagnostics=True,
        )
        assert float(res_iso['flux_neighbour_err'][0]) == 0.0

        img_pair = np.zeros((200, 200))
        place_psf_stamp(img_pair, psf, 60.0, 60.0, flux=1000.0)
        place_psf_stamp(img_pair, psf, 63.0, 60.0, flux=2000.0)
        res_pair = photometry_measure.measure_aperture_deblended(
            img_pair,
            np.array([60.0, 63.0]), np.array([60.0, 60.0]),
            aper=5.0, psf=psf,
            flux_seed=np.array([950.0, 1900.0]),
            flux_psf=np.array([1000.0, 2000.0]),
            flux_psf_err=np.array([3.0, 10.0]),
            target=np.array([True, False]),
            err=np.full_like(img_pair, 1.0), gain=1.0,
            aperture_correction='none',
            propagate_neighbour_errors=True,
            diagnostics=True,
        )
        ne = float(res_pair['flux_neighbour_err'][0])
        assert 0.1 < ne < 10.0
        assert float(res_pair['fluxerr'][0]) > float(res_iso['fluxerr'][0])

    def test_input_shape_validation(self):
        positions = [(60.0, 60.0)]
        img, psf = _make_field(positions, [1000.0])
        with pytest.raises(ValueError, match="must all have the same shape"):
            photometry_measure.measure_aperture_deblended(
                img, np.array([60.0, 70.0]), np.array([60.0]),
                aper=5.0, psf=psf,
                flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
                propagate_neighbour_errors=False,
            )

    def test_fwhm_treats_aper_as_multiple(self):
        """When fwhm is given, aper is interpreted as a multiple of FWHM:
        aper=2.5 with fwhm=2.0 (-> 5 px) matches aper=5.0, fwhm=None."""
        positions = [(60.0, 60.0)]
        img, psf = _make_field(positions, [1000.0])
        x = np.array([60.0]); y = np.array([60.0])
        res_a = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=5.0, psf=psf,
            flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
            aperture_correction='none',
            propagate_neighbour_errors=False,
        )
        res_b = photometry_measure.measure_aperture_deblended(
            img, x, y, aper=2.5, fwhm=2.0, psf=psf,
            flux_seed=np.array([950.0]), flux_psf=np.array([1000.0]),
            aperture_correction='none',
            propagate_neighbour_errors=False,
        )
        np.testing.assert_allclose(res_a['flux'], res_b['flux'])


class TestCallableFWHM:
    """Test position-dependent (callable) fwhm in the measurement routines.

    A constant-valued callable must reproduce the equivalent scalar run.
    """

    @staticmethod
    def _constant_map(value=3.0, size=256):
        from stdpipe.photometry import FWHMMap

        return FWHMMap(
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
    def test_aperture_callable_matches_scalar(self, image_with_sources, detected_objects):
        """Aperture photometry with a constant FWHMMap matches the scalar run."""
        res_scalar = photometry_measure.measure_objects(
            detected_objects.copy(), image_with_sources, aper=2.0, fwhm=3.0, verbose=False
        )
        res_map = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=2.0,
            fwhm=self._constant_map(3.0),
            verbose=False,
        )
        np.testing.assert_allclose(res_map['flux'], res_scalar['flux'])

    @pytest.mark.unit
    def test_optimal_ungrouped_callable_matches_scalar(self, image_with_sources, detected_objects):
        """Ungrouped optimal extraction uses the per-source callable width."""
        res_scalar = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=False,
            verbose=False,
        )
        res_map = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=self._constant_map(3.0),
            optimal=True,
            group_sources=False,
            verbose=False,
        )
        np.testing.assert_allclose(res_map['flux'], res_scalar['flux'])

    @pytest.mark.unit
    def test_optimal_grouped_callable_matches_scalar(self, image_with_sources, detected_objects):
        """Grouped optimal extraction evaluates the callable at the group median."""
        res_scalar = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=3.0,
            optimal=True,
            group_sources=True,
            verbose=False,
        )
        res_map = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=self._constant_map(3.0),
            optimal=True,
            group_sources=True,
            verbose=False,
        )
        np.testing.assert_allclose(res_map['flux'], res_scalar['flux'])

    @pytest.mark.unit
    def test_scalar_returning_lambda(self, image_with_sources, detected_objects):
        """A callable returning a bare scalar works in the ungrouped path."""
        res = photometry_measure.measure_objects(
            detected_objects.copy(),
            image_with_sources,
            aper=5.0,
            fwhm=lambda x, y: 3.0,
            optimal=True,
            group_sources=False,
            verbose=False,
        )
        assert np.all(np.isfinite(res['flux']))
        assert np.all(res['flux'] > 0)

    @pytest.mark.unit
    @pytest.mark.skipif(
        not photometry_measure._HAS_SEP_OPTIMAL, reason="Requires SEP 1.4+"
    )
    def test_measure_objects_sep_callable_matches_scalar(
        self, image_with_sources, detected_objects
    ):
        """SEP backend broadcasts per-source callable values for aperture and optimal."""
        for kwargs in [dict(), dict(optimal=True)]:
            res_scalar = photometry_measure.measure_objects_sep(
                detected_objects.copy(),
                image_with_sources,
                aper=2.0,
                fwhm=3.0,
                verbose=False,
                **kwargs,
            )
            res_map = photometry_measure.measure_objects_sep(
                detected_objects.copy(),
                image_with_sources,
                aper=2.0,
                fwhm=self._constant_map(3.0),
                verbose=False,
                **kwargs,
            )
            np.testing.assert_allclose(res_map['flux'], res_scalar['flux'])

    @pytest.mark.unit
    @pytest.mark.skipif(
        not photometry_measure._HAS_SEP_OPTIMAL, reason="Requires SEP 1.4+"
    )
    def test_measure_objects_sep_scalar_returning_lambda(
        self, image_with_sources, detected_objects
    ):
        """A callable returning a bare scalar is broadcast in the SEP backend."""
        res = photometry_measure.measure_objects_sep(
            detected_objects.copy(),
            image_with_sources,
            aper=2.0,
            fwhm=lambda x, y: 3.0,
            verbose=False,
        )
        assert np.all(np.isfinite(res['flux']))


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
