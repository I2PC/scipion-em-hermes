# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * GNU General Public License v3 (GPLv3)
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# ******************************************************************************
""" Tests of the ported ctffind diagnostic: equi-phase averaging and the resolution.

 No Scipion, no micrographs, no ctffind binary: everything here is arithmetic on
 spectra we made ourselves, so it runs under a plain pytest.  The end-to-end tests
 build synthetic Thon rings -- perfect ones, on purpose, because the question is
 whether the machinery recovers a known signal, not whether it survives a bad
 detector.
"""
import unittest

import numpy as np

from hermes.lib.ctfcore import Ctf, PI, rotational_average
from hermes.lib.ctfdiagnose import (equi_phase_average, estimated_resolution,
                                    first_fit_bin_for, half_window_widths,
                                    last_bin_with_good_fit, number_of_bins_for,
                                    rank_sort,
                                    renormalize_1d_spectrum_for_frc,
                                    resolution_from_last_bin,
                                    return_azimuth_to_use_for_1d_plots,
                                    spatial_frequency_axis)

BOX = 512


def make_ctf(defocus_1=20000.0, defocus_2=20000.0, azimuth_degrees=0.0,
             pixel_size=1.4, amplitude_contrast=0.1, additional_phase_shift=0.0):
    """ A 300 kV, Cs 2.7 mm CTF -- the settings ctffind is usually run with."""
    return Ctf(300.0, 2.7, amplitude_contrast, defocus_1, defocus_2,
               azimuth_degrees, 30.0, 5.0, -100.0, pixel_size,
               additional_phase_shift=additional_phase_shift)


def polar(box_size):
    """ The squared spatial frequency and azimuth of every pixel, as ctffind sees them."""
    rows, columns = np.mgrid[0:box_size, 0:box_size]
    j_logi = ((rows - box_size // 2) / box_size).astype(np.float32)
    i_logi = ((columns - box_size // 2) / box_size).astype(np.float32)
    return (j_logi * j_logi + i_logi * i_logi).ravel(), np.arctan2(j_logi, i_logi).ravel()


class TestEquiPhaseAverage(unittest.TestCase):
    """ ``ComputeEquiPhaseAverageOfPowerSpectrum``, ctffind.cpp:2609-2726. """

    def test_a_constant_spectrum_averages_to_that_constant(self):
        # Every populated bin of the curve must be exactly the constant: the value
        # curve and the count curve are built with the same deposits, so any
        # mismatch between them shows up here as a slope.  This is the one
        # round trip that is exact rather than approximate.
        ctf = make_ctf()
        (pre_x, pre_y), (_, post_y) = equi_phase_average(
            np.full((BOX, BOX), 7.5, dtype=np.float32), ctf)
        populated = pre_y > 0.0
        self.assertGreater(populated.sum(), 100)
        np.testing.assert_allclose(pre_y[populated], 7.5, rtol=0.0, atol=1e-5)
        # At this defocus the phase aberration keeps rising to beyond the corner
        # of the box, so nothing is past the turnover and post-max stays empty.
        self.assertEqual(np.count_nonzero(post_y), 0)

    def test_the_curve_recovers_an_amplitude_that_is_linear_in_chi(self):
        # A spectrum that is a known function of chi must come back out of the
        # average as that same function: the deposit splits each pixel between
        # two bins and the read-back recombines them, a triangle filter that is
        # exact for a linear function wherever the pixels cover chi evenly.  That
        # is precisely the coverage the Cs term gives the far half of the
        # spectrum, where chi goes as minus the squared radius and the annulus
        # weight cancels out of the density.
        ctf = make_ctf()
        squared_frequency, azimuth = polar(BOX)
        chi = ctf.phase_shift_given_squared_frequency_and_defocus(
            squared_frequency, ctf.defocus_given_azimuth(azimuth))
        amplitude = 3.0 + 0.02 * chi
        (curve_x, curve_y), _ = equi_phase_average(
            amplitude.astype(np.float32).reshape(BOX, BOX), ctf)

        populated = curve_y > 0.0
        # Judge the interior: the first bins see only the handful of pixels near
        # the origin, and the last ones sit past the corner of the box.
        inside = populated & (curve_x > 0.2 * curve_x[populated].max()) \
            & (curve_x < 0.9 * curve_x[populated].max())
        self.assertGreater(inside.sum(), 100)
        error = np.abs(curve_y[inside] - (3.0 + 0.02 * curve_x[inside]))
        span = float(amplitude.max() - amplitude.min())
        self.assertLess(error.max(), 0.002 * span,
                        "the equi-phase curve does not reproduce a linear "
                        "amplitude: worst error %.4g over a span of %.4g"
                        % (error.max(), span))

    def test_the_turnover_splits_the_spectrum_into_the_two_curves(self):
        # A defocus small enough to put the turnover of chi inside the box, so both
        # curves get pixels; a spectrum that is 0 before it and 1 after must then
        # come out as 0 in one and 1 in the other, exactly.
        ctf = make_ctf(defocus_1=1000.0, defocus_2=1000.0)
        squared_frequency, azimuth = polar(BOX)
        turnover = ctf.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(
            ctf.defocus_given_azimuth(azimuth))
        self.assertGreater(np.count_nonzero(squared_frequency > turnover), 10000)
        self.assertGreater(np.count_nonzero(squared_frequency <= turnover), 10000)

        (pre_x, pre_y), (post_x, post_y) = equi_phase_average(
            (squared_frequency > turnover).astype(np.float32).reshape(BOX, BOX), ctf)
        # Every pixel deposited in pre_max had value 0 and every one in post_max
        # had value 1; a curve that mixes the two up would show it as a value in
        # between.  The pre curve is legitimately all zero here -- it is the mean
        # of nothing but zeros -- so only its axis proves it was built.
        self.assertGreater(pre_x.size, 10)
        self.assertGreater(np.count_nonzero(post_y > 0.0), 10)
        np.testing.assert_allclose(pre_y, 0.0, atol=1e-6)
        np.testing.assert_allclose(post_y[post_y > 0.0], 1.0, atol=1e-6)

    def test_both_curves_end_at_the_phase_aberration_maximum(self):
        # ctffind.cpp:2650-2651: the two axes share their upper bound, which is
        # the maximum of chi, and pre_max starts at the additional phase shift --
        # note that the amplitude contrast term is *not* in that lower bound, so
        # the very first bin of the pre curve is normally empty.
        ctf = make_ctf(additional_phase_shift=0.7)
        (pre_x, pre_y), (post_x, post_y) = equi_phase_average(
            np.ones((BOX, BOX), dtype=np.float32), ctf)
        maximum = float(ctf.return_phase_aberration_maximum())
        self.assertAlmostEqual(pre_x[-1], maximum, delta=1e-3 * maximum)
        self.assertAlmostEqual(post_x[-1], maximum, delta=1e-3 * maximum)
        self.assertAlmostEqual(pre_x[0], 0.7, delta=1e-5)
        self.assertLess(post_x[0], maximum)
        self.assertGreater(pre_x[1] - pre_x[0], 0.0)

    def test_a_ctf_that_never_bends_has_no_equi_phase_average(self):
        # Zero defocus and zero amplitude contrast leave chi identically zero: the
        # axis would have no width, and ctffind divides by its interval.
        ctf = make_ctf(defocus_1=0.0, defocus_2=0.0, amplitude_contrast=0.0)
        from hermes.lib.ctfcore import CtfError
        with self.assertRaises(CtfError):
            equi_phase_average(np.ones((BOX, BOX), dtype=np.float32), ctf)

    def test_overfocus_puts_every_pixel_past_the_turnover(self):
        # ctf.cpp:228-236: a non-positive defocus has no turnover, so the sentinel
        # is zero and every real frequency is "after the maximum".  The post curve
        # then carries the whole spectrum and the pre curve carries nothing.
        ctf = make_ctf(defocus_1=-15000.0, defocus_2=-15000.0)
        (pre_x, pre_y), (post_x, post_y) = equi_phase_average(
            np.full((BOX, BOX), 4.0, dtype=np.float32), ctf)
        self.assertLess(post_x[0], 0.0)
        populated = post_y > 0.0
        self.assertGreater(np.count_nonzero(populated), 100)
        np.testing.assert_allclose(post_y[populated], 4.0, atol=1e-5)
        self.assertLessEqual(np.count_nonzero(pre_y > 0.0), 1)

    def test_a_ctf_without_spherical_aberration_is_refused(self):
        # ctf.cpp:241 answers "where does chi turn over?" with the sentinel
        # 9999.999 when Cs is zero, and the heuristic that sizes the pre-max curve
        # turns that into twenty million points.  ctffind mallocs it; we say no.
        from hermes.lib.ctfcore import CtfError
        ctf = make_ctf()
        ctf.spherical_aberration = np.float32(0.0)
        with self.assertRaises(CtfError):
            equi_phase_average(np.ones((BOX, BOX), dtype=np.float32), ctf)


class TestAzimuthForOneDPlots(unittest.TestCase):
    """ ``ReturnAzimuthToUseFor1DPlots``, ctffind.cpp:2728-2762. """

    def azimuth_for(self, astigmatism_degrees):
        ctf = make_ctf()
        ctf.set_defocus(ctf.defocus_1, ctf.defocus_2,
                        np.float32(astigmatism_degrees / 180.0 * PI))
        return float(return_azimuth_to_use_for_1d_plots(ctf)) / PI * 180.0

    def test_the_mid_defocus_azimuth_is_used_when_it_is_far_enough_from_the_axes(self):
        self.assertAlmostEqual(self.azimuth_for(25.0), 70.0, places=4)
        self.assertAlmostEqual(self.azimuth_for(0.0), 45.0, places=4)

    def test_the_first_clamp_pushes_an_azimuth_off_the_axis(self):
        # 5 degrees from the axis is inside the 10 degree guard band.
        self.assertAlmostEqual(self.azimuth_for(-40.0), 10.0, places=4)
        self.assertAlmostEqual(self.azimuth_for(-50.0), -10.0, places=4)

    def test_the_second_clamp_pushes_an_azimuth_off_the_perpendicular(self):
        # 85 degrees is 5 degrees short of the y axis.
        self.assertAlmostEqual(self.azimuth_for(40.0), 80.0, places=4)
        self.assertAlmostEqual(self.azimuth_for(-130.0), -80.0, places=4)

    def test_an_azimuth_exactly_on_an_axis_goes_negative(self):
        # fmod(90 deg, 90 deg) is 0, and 0 is not greater than 0, so the C takes
        # the negative branch.  Reproduced because it is what the binary does, and
        # the defocus is the same either way.
        self.assertAlmostEqual(self.azimuth_for(45.0), -10.0, places=4)
        self.assertAlmostEqual(self.azimuth_for(-45.0), -10.0, places=4)

    def test_the_clamps_are_decided_by_the_unclamped_distance(self):
        # Both branches test the distance measured before any clamping, so the
        # first clamp cannot walk the azimuth into the second one's range.
        # The returned azimuth is not folded into any range -- an astigmatism of
        # 57.5 degrees gives 102.5 -- which is harmless, because the defocus is
        # periodic in pi.  What matters is the distance to the nearest axis.
        for astigmatism in np.arange(-90.0, 90.0, 2.5):
            used = self.azimuth_for(float(astigmatism))
            distance_to_axis = abs(np.fmod(used + 45.0, 90.0) - 45.0)
            self.assertGreaterEqual(distance_to_axis, 10.0 - 1e-4,
                                    "astigmatism %.1f deg -> %.3f deg is on an axis"
                                    % (astigmatism, used))
            self.assertLessEqual(distance_to_axis, 80.0 + 1e-4,
                                 "astigmatism %.1f deg -> %.3f deg is on an axis"
                                 % (astigmatism, used))

    def test_the_fit_is_evaluated_at_the_mid_defocus_of_the_astigmatism(self):
        astigmatism = make_ctf(defocus_1=24000.0, defocus_2=12000.0, azimuth_degrees=25.0)
        spectrum = np.ones((BOX, BOX), dtype=np.float32)
        _, diagnostics = estimated_resolution(spectrum, astigmatism, 1.4, BOX)

        expected_azimuth = return_azimuth_to_use_for_1d_plots(astigmatism)
        self.assertAlmostEqual(diagnostics["azimuth_for_1d_plots"],
                               float(expected_azimuth), places=6)
        # Half way between the two principal defoci, which is what makes the rings
        # of an astigmatic spectrum line up.
        mean_defocus = 0.5 * (float(astigmatism.defocus_1) + float(astigmatism.defocus_2))
        self.assertAlmostEqual(diagnostics["defocus_for_1d_plots"], mean_defocus,
                               delta=1e-3 * mean_defocus)

        _, squared_frequencies = spatial_frequency_axis(diagnostics["number_of_bins"], BOX)
        np.testing.assert_allclose(diagnostics["rotational_average_astig_fit"],
                                   np.abs(astigmatism.evaluate(squared_frequencies,
                                                              expected_azimuth)),
                                   rtol=1e-6, atol=1e-6)


class TestRankSort(unittest.TestCase):
    """ ``rankSort``, functions.cpp:657-676. """

    def test_equal_values_take_the_lowest_position(self):
        # The running rank only moves when the value changes, so a run of equals
        # inherits the position of the first of them.
        np.testing.assert_array_equal(rank_sort([5.0, 1.0, 1.0, 3.0, 3.0, 3.0]),
                                      [5, 0, 0, 2, 2, 2])

    def test_distinct_values_take_their_sorted_position(self):
        np.testing.assert_array_equal(rank_sort([10.0, 30.0, 20.0]), [0, 2, 1])
        np.testing.assert_array_equal(rank_sort([4.0, 3.0, 2.0, 1.0]), [3, 2, 1, 0])

    def test_a_flat_input_collapses_onto_one_rank(self):
        np.testing.assert_array_equal(rank_sort([2.0, 2.0, 2.0]), [0, 0, 0])


class TestRenormaliseForFrc(unittest.TestCase):
    """ ``Renormalize1DSpectrumForFRC``, ctffind.cpp:2092-2187. """

    @staticmethod
    def profile_with_extrema_every(bin_spacing, number_of_bins):
        # One extremum every `bin_spacing` bins, so the count jumps by exactly one
        # and the renormaliser accepts each interval.
        return np.arange(number_of_bins, dtype=np.float64) // bin_spacing

    def test_a_thon_ringshaped_segment_is_ranked_into_the_unit_interval(self):
        number_of_bins, spacing = 60, 10
        profile = self.profile_with_extrema_every(spacing, number_of_bins)
        # Interval [9, 19]: falling to a zero at bin 13, rising after it.
        average = np.zeros(number_of_bins)
        average[9:14] = np.linspace(1.0, 0.0, 5)
        average[14:19] = np.linspace(0.2, 1.0, 5)
        average[:9] = average[9]
        average[19:] = average[18]
        fit = np.full(number_of_bins, 0.5)
        fit[13] = 0.0  # the unique strict local minimum of the fit in the interval

        out = renormalize_1d_spectrum_for_frc(average.copy(), fit, profile)

        self.assertGreaterEqual(out.min(), -1e-7)
        self.assertLessEqual(out.max(), 1.0 + 1e-7)
        downslope = out[9:14]
        upslope = out[14:19]
        self.assertTrue(np.all(np.diff(downslope) <= 1e-9), downslope)
        self.assertTrue(np.all(np.diff(upslope) >= 1e-9), upslope)
        # The zero of the CTF is ranked last on the downslope and sin(0) puts it
        # exactly at zero -- the assertion ctffind makes against this at :2155.
        self.assertAlmostEqual(out[13], 0.0, places=6)
        self.assertAlmostEqual(out[9], 1.0, places=6)
        # The upslope excludes both ends and shifts its ranks up by one, so it
        # touches neither 0 nor 1.
        self.assertGreater(upslope.min(), 0.0)
        self.assertLess(upslope.max(), 1.0)

    def test_amplitude_is_discarded_and_only_order_survives(self):
        number_of_bins, spacing = 60, 10
        profile = self.profile_with_extrema_every(spacing, number_of_bins)
        shape = np.concatenate([np.linspace(1.0, 0.0, 5), np.linspace(0.2, 1.0, 5)])
        average = np.zeros(number_of_bins)
        average[9:19] = shape
        average[:9] = average[9]
        average[19:] = average[18]
        fit = np.full(number_of_bins, 0.5)
        fit[13] = 0.0

        plain = renormalize_1d_spectrum_for_frc(average.copy(), fit, profile)
        scaled = renormalize_1d_spectrum_for_frc(average * 1000.0 + 7.0, fit, profile)
        # Bins outside an interval that was actually renormalised keep the raw
        # amplitude -- the first nine, and the tail past the last extremum the
        # profile reports.  Within the intervals, only the order survives.
        np.testing.assert_allclose(scaled[9:49], plain[9:49], atol=1e-6)
        self.assertAlmostEqual(plain[9], 1.0)
        self.assertAlmostEqual(scaled[9], 1.0)

    def test_past_the_seventh_extremum_it_falls_back_to_min_max(self):
        number_of_bins, spacing = 100, 10
        profile = self.profile_with_extrema_every(spacing, number_of_bins)
        average = np.linspace(0.0, 1.0, number_of_bins)
        fit = np.full(number_of_bins, 0.5)

        out = renormalize_1d_spectrum_for_frc(average.copy(), fit, profile)
        # [59, 69] is the first interval whose extrema count reaches 7, so from
        # there on the interval is min-max scaled instead of ranked: an exact
        # straight ladder, which sin() of a rank never is.
        for start in (59, 69, 79):
            np.testing.assert_allclose(out[start:start + 10],
                                       np.linspace(0.0, 1.0, 10), atol=1e-6,
                                       err_msg="no min-max fallback at bin %d" % start)
        ranked = out[9:19]
        ladder = np.linspace(ranked[0], ranked[-1], ranked.size)
        self.assertFalse(np.allclose(ranked, ladder, atol=1e-3),
                         "the first intervals were min-max scaled, not ranked")

    def test_a_one_bin_downslope_does_not_become_nan(self):
        # ctffind.cpp:2142 divides the rank by size-1, which is zero when the zero
        # of the CTF sits on the extremum bin itself.  We put it at the bottom of
        # the range instead of producing a NaN.
        number_of_bins, spacing = 60, 10
        profile = self.profile_with_extrema_every(spacing, number_of_bins)
        average = np.zeros(number_of_bins) + np.linspace(1.0, 0.0, number_of_bins)
        fit = np.full(number_of_bins, 0.5)
        fit[9] = -1.0  # a strict local minimum at the extremum bin itself

        out = renormalize_1d_spectrum_for_frc(average.copy(), fit, profile)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertAlmostEqual(out[9], 0.0, places=6)


class TestResolutionCriterion(unittest.TestCase):
    """ ``last_bin_with_good_fit``, ctffind.cpp:1815-1864. """

    NUMBER_OF_BINS = 100

    def frc(self, from_bin, value, before=0.7):
        frc = np.full(self.NUMBER_OF_BINS, before)
        frc[from_bin:] = value
        return frc

    def test_the_bin_where_a_good_correlation_collapses_is_reported(self):
        # Bins 10..13 clear the high threshold, bin 14 falls under the
        # significance threshold: four good bins behind it, which is what "> 3"
        # means once the counters have been incremented after the test.
        self.assertEqual(last_bin_with_good_fit(self.frc(14, 0.0), self.NUMBER_OF_BINS), 14)

    def test_three_good_bins_are_never_enough_to_call_a_collapse(self):
        # The counters lag by one, so at bin 13 only three bins have been counted
        # and the drop is ignored.  Worse, it stays ignored: a dead bin does not
        # increment any counter, so the run never reaches four and the scan runs
        # to the end without an answer at all.
        self.assertEqual(last_bin_with_good_fit(self.frc(13, 0.0), self.NUMBER_OF_BINS), -1)

    def test_a_mediocre_correlation_is_held_to_the_lower_threshold(self):
        # Bins 10..13 clear 0.5 but not 0.66, so the high counter never reaches
        # four and only a fall below 0.1 counts as a collapse: a drop to 0.2 is
        # not one, a drop to 0.05 is.
        def mediocre(tail_from, tail_value):
            frc = np.full(self.NUMBER_OF_BINS, 0.3)
            frc[10:14] = 0.6
            frc[tail_from:] = tail_value
            return frc

        self.assertEqual(last_bin_with_good_fit(mediocre(24, 0.2), self.NUMBER_OF_BINS), -1)
        self.assertEqual(last_bin_with_good_fit(mediocre(24, 0.05), self.NUMBER_OF_BINS), 24)
        # The same 0.4 after a genuinely good run *is* a collapse, because there
        # the high counter is what gates the test.
        good = np.full(self.NUMBER_OF_BINS, 0.7)
        good[14:] = 0.4
        self.assertEqual(last_bin_with_good_fit(good, self.NUMBER_OF_BINS), 14)

    def test_every_bin_above_significance_reports_the_last_bin(self):
        self.assertEqual(last_bin_with_good_fit(np.full(self.NUMBER_OF_BINS, 0.9),
                                                self.NUMBER_OF_BINS),
                         self.NUMBER_OF_BINS - 1)

    def test_no_bin_above_significance_reports_bin_one(self):
        # ... and it does so even after the scan had already stopped, because the
        # special cases run after the loop and overwrite it.
        self.assertEqual(last_bin_with_good_fit(np.full(self.NUMBER_OF_BINS, 0.05),
                                                self.NUMBER_OF_BINS), 1)
        self.assertEqual(last_bin_with_good_fit(self.frc(14, 0.05, before=0.3),
                                                self.NUMBER_OF_BINS), 1)

    def test_a_correlation_that_never_collapses_has_no_last_bin(self):
        # Some bins above significance, but not all, and no drop: the scan ends
        # without ever stopping, and neither special case applies.
        frc = np.full(self.NUMBER_OF_BINS, 0.6)
        frc[10:14] = 0.3
        self.assertEqual(last_bin_with_good_fit(frc, self.NUMBER_OF_BINS), -1)

    def test_no_answer_is_reported_as_a_zero_resolution(self):
        # ctffind would print pixel_size / spatial_frequency[-1] here, i.e. twice
        # the pixel size, as a measurement.
        frequencies, _ = spatial_frequency_axis(number_of_bins_for(BOX), BOX)
        self.assertEqual(resolution_from_last_bin(-1, frequencies, 1.4), 0.0)
        self.assertEqual(resolution_from_last_bin(0, frequencies, 1.4), 0.0)
        self.assertEqual(resolution_from_last_bin(len(frequencies), frequencies, 1.4), 0.0)
        self.assertAlmostEqual(resolution_from_last_bin(10, frequencies, 1.4),
                               1.4 * BOX / 10.0)


class TestWindowAndFirstFitBin(unittest.TestCase):
    """ The FRC window widths and the start of the fitting window. """

    def test_the_first_fit_bin_is_the_smallest_one_inside_the_window(self):
        frequencies, _ = spatial_frequency_axis(number_of_bins_for(BOX), BOX)
        # The C scans downwards and assigns on every hit, so the last write -- the
        # smallest qualifying bin -- is what survives.
        self.assertEqual(first_fit_bin_for(frequencies, 0.0), 0)
        for wanted in (0.02, 0.046875, 0.1, 0.5):
            first = first_fit_bin_for(frequencies, wanted)
            self.assertGreaterEqual(frequencies[first], wanted)
            if first > 0:
                self.assertLess(frequencies[first - 1], wanted)

    def test_the_window_follows_the_extrema_and_is_bounded(self):
        number_of_bins = 363
        profile = np.arange(number_of_bins, dtype=np.float64) // 10
        widths = half_window_widths(number_of_bins, profile)
        self.assertTrue(np.all(widths >= number_of_bins // 40))
        self.assertTrue(np.all(widths <= number_of_bins // 2 - 1))
        # Inside one half-period the width is constant, and it is set from the
        # length of the period that follows.
        self.assertEqual(widths[5], widths[9])
        self.assertEqual(widths[0], widths[1])

    def test_a_profile_that_never_changes_leaves_the_widths_at_zero(self):
        # ctffind.cpp:2222 reads half_window_width[1] before anything has written
        # it and :2225 reads index -1; both get our zeroed array instead of stack
        # garbage, so the widths stay put and the FRC degenerates to one point.
        widths = half_window_widths(100, np.zeros(100))
        np.testing.assert_array_equal(widths, np.zeros(100))


class TestEndToEnd(unittest.TestCase):
    """ The whole chain on synthetic Thon rings. """

    @staticmethod
    def rings(ctf, box_size=BOX, astigmatic=True, envelope=None):
        # Perfect rings, and by default no envelope: |CTF| is a function of chi
        # alone, which is exactly the condition the equi-phase average assumes.
        # An envelope is a function of the radius, so it breaks that assumption
        # and blurs the very effect these tests are about.
        squared_frequency, azimuth = polar(box_size)
        if not astigmatic:
            azimuth = np.zeros_like(azimuth)
        rings = np.abs(ctf.evaluate(squared_frequency, azimuth))
        if envelope is not None:
            rings = rings * envelope
        return rings.astype(np.float32).reshape(box_size, box_size)

    def compare_curves(self, ctf, spectrum):
        """Correlate the equi-phase curve and the plain radial one against the fit."""
        _, diagnostics = estimated_resolution(spectrum, ctf, 1.4, BOX)
        fit = diagnostics["rotational_average_astig_fit"]
        epa = diagnostics["rotational_average_astig"]
        radial, _ = rotational_average(spectrum)
        inside = slice(diagnostics["first_fit_bin"], diagnostics["number_of_bins"])

        def correlation(one, other):
            one = np.asarray(one[inside], dtype=np.float64)
            other = np.asarray(other[inside], dtype=np.float64)
            one, other = one - one.mean(), other - other.mean()
            return float((one * other).sum()
                         / np.sqrt((one * one).sum() * (other * other).sum()))

        return correlation(epa, fit), correlation(radial, fit), epa, radial, fit

    def test_equi_phase_averaging_is_what_makes_an_astigmatic_curve_readable(self):
        # The claim this whole module rests on.  Along a radius an astigmatic
        # spectrum mixes rings of many different defoci, and averaging by radius
        # washes them out; averaging by phase aberration puts each ring back where
        # the fitted CTF has it.  Swept over the astigmatism fraction: with no
        # astigmatism the two are equivalent (and the radial average, which
        # averages over many more pixels per bin, is marginally better), and from
        # a tenth onwards they are not in the same league.
        for fraction in (0.1, 0.25, 0.5, 0.75):
            astigmatic = make_ctf(defocus_1=18000.0 * (1.0 + fraction),
                                  defocus_2=18000.0 * (1.0 - fraction),
                                  azimuth_degrees=25.0)
            epa_r, radial_r, epa, radial, fit = self.compare_curves(
                astigmatic, self.rings(astigmatic))
            context = "astigmatism %.0f%%" % (100 * fraction)
            self.assertGreater(epa_r, 0.95, context + ": EPA %.3f" % epa_r)
            self.assertLess(radial_r, 0.5, context + ": radial %.3f" % radial_r)
            # The radial average has lost most of the modulation the rings have.
            self.assertLess(radial[100:].std(), 0.5 * fit[100:].std(), context)
            self.assertGreater(epa[100:].std(), 0.8 * fit[100:].std(), context)

    def test_equi_phase_averaging_still_wins_under_an_amplitude_envelope(self):
        # A real spectrum decays with radius, which is not a function of chi, so
        # the equi-phase average no longer reproduces the fit exactly.  It still
        # recovers the rings where the radial average finds nothing at all.
        fraction = 0.5
        astigmatic = make_ctf(defocus_1=18000.0 * (1.0 + fraction),
                              defocus_2=18000.0 * (1.0 - fraction),
                              azimuth_degrees=25.0)
        squared_frequency, _ = polar(BOX)
        envelope = np.exp(-squared_frequency / squared_frequency.max() * 2.0)
        epa_r, radial_r, _, _, _ = self.compare_curves(
            astigmatic, self.rings(astigmatic, envelope=envelope))
        self.assertGreater(epa_r, 0.6)
        self.assertLess(radial_r, 0.1)

    def test_rings_that_stop_at_a_known_frequency_report_that_frequency(self):
        ctf = make_ctf()
        squared_frequency, azimuth = polar(BOX)
        cut = 0.16  # reciprocal pixels, i.e. 1.4 / 0.16 = 8.75 Angstroms
        noise = np.random.default_rng(0).random(squared_frequency.shape)
        spectrum = np.where(squared_frequency < cut * cut,
                            np.abs(ctf.evaluate(squared_frequency, azimuth)),
                            noise).astype(np.float32).reshape(BOX, BOX)

        resolution, diagnostics = estimated_resolution(spectrum, ctf, 1.4, BOX)
        self.assertGreater(resolution, 0.0)
        self.assertLess(abs(resolution - 1.4 / cut) / (1.4 / cut), 0.15,
                        "rings stop at %.2f A, reported %.2f A" % (1.4 / cut, resolution))
        self.assertGreater(diagnostics["last_bin_with_good_fit"],
                           diagnostics["first_fit_bin"])

    def test_the_six_avrot_lines_come_out_together(self):
        ctf = make_ctf(defocus_1=22000.0, defocus_2=14000.0, azimuth_degrees=-30.0)
        _, diagnostics = estimated_resolution(self.rings(ctf), ctf, 1.4, BOX)
        number_of_bins = diagnostics["number_of_bins"]
        self.assertEqual(number_of_bins, number_of_bins_for(BOX))
        for line in ("spatial_frequency", "rotational_average", "rotational_average_astig",
                     "rotational_average_astig_fit", "fit_frc", "fit_frc_sigma"):
            self.assertEqual(len(diagnostics[line]), number_of_bins, line)
        # Line 1 is in reciprocal Angstroms, and the frequency axis is k / box.
        self.assertAlmostEqual(diagnostics["spatial_frequency"][10] * 1.4, 10.0 / BOX)
        # Bins before the fitting window correlate perfectly by construction.
        self.assertTrue(np.all(diagnostics["fit_frc"][:diagnostics["first_fit_bin"]] == 1.0))
        self.assertTrue(np.all(diagnostics["fit_frc_sigma"][diagnostics["first_fit_bin"]:] > 0.0))
        self.assertTrue(np.all(np.abs(diagnostics["fit_frc"]) <= 1.0 + 1e-9))

    def test_a_spectrum_with_no_rings_still_returns_something_sane(self):
        ctf = make_ctf()
        noise = np.random.default_rng(1).random((BOX, BOX)).astype(np.float32)
        resolution, diagnostics = estimated_resolution(noise, ctf, 1.4, BOX)
        self.assertTrue(np.isfinite(resolution) and resolution >= 0.0)
        self.assertTrue(np.all(np.isfinite(diagnostics["fit_frc"])))


if __name__ == "__main__":
    unittest.main()
