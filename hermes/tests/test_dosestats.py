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
""" Tests of the arithmetic of the dose analysis.

 No image, no Scipion: this runs with a plain pytest.
"""
import unittest

from hermes.lib.dosestats import (acceptanceInterval, computeStats,
                              dosePerAngstrom2, faultyPercentage,
                              percentageDifference, sampleFrames)


class TestSampleFrames(unittest.TestCase):

    def test_first_and_last_are_always_read(self):
        self.assertEqual(sampleFrames(40, 3), [1, 21, 40])
        self.assertEqual(sampleFrames(10, 4), [1, 4, 7, 10])
        self.assertEqual(sampleFrames(1000, 2), [1, 1000])

    def test_never_more_frames_than_the_movie(self):
        self.assertEqual(sampleFrames(3, 10), [1, 2, 3])
        self.assertEqual(sampleFrames(1, 3), [1])
        # A single frame asked is the first one, not an empty read.
        self.assertEqual(sampleFrames(40, 1), [1])

    def test_no_duplicates_and_sorted(self):
        for nFrames in range(1, 60):
            for k in range(1, 8):
                frames = sampleFrames(nFrames, k)
                self.assertEqual(frames, sorted(set(frames)))
                self.assertTrue(all(1 <= f <= nFrames for f in frames))


class TestDoseConversion(unittest.TestCase):

    def test_area_normalization(self):
        # 100 counts over a pixel of 2 x 2 A2 -> 25 e/A2
        self.assertAlmostEqual(dosePerAngstrom2(100, 2.0), 25.0)
        self.assertAlmostEqual(dosePerAngstrom2(100, 1.0), 100.0)

    def test_without_sampling_rate_there_is_no_dose(self):
        with self.assertRaises(ValueError):
            dosePerAngstrom2(100, 0)


class TestStats(unittest.TestCase):

    def test_stats(self):
        stats = computeStats([2.0, 4.0, 6.0])
        self.assertAlmostEqual(stats['mean'], 4.0)
        self.assertAlmostEqual(stats['min'], 2.0)
        self.assertAlmostEqual(stats['max'], 6.0)
        # numpy gives the population standard deviation.
        self.assertAlmostEqual(stats['std'], (8.0 / 3.0) ** 0.5)

    def test_empty_is_an_error(self):
        with self.assertRaises(ValueError):
            computeStats([])


class TestIntervals(unittest.TestCase):

    def test_acceptance_interval(self):
        lower, upper = acceptanceInterval(10.0, 5)
        self.assertAlmostEqual(lower, 9.5)
        self.assertAlmostEqual(upper, 10.5)

    def test_percentage_difference(self):
        self.assertAlmostEqual(percentageDifference(10.5, 10.0), 5.0)
        self.assertAlmostEqual(percentageDifference(9.5, 10.0), -5.0)

        with self.assertRaises(ValueError):
            percentageDifference(1.0, 0.0)

    def test_faulty_percentage_counts_what_falls_outside(self):
        values = [9.6, 10.0, 10.4, 11.0]
        self.assertAlmostEqual(faultyPercentage(values, 9.5, 10.5), 25.0)
        self.assertAlmostEqual(faultyPercentage([], 9.5, 10.5), 0.0)


if __name__ == '__main__':
    unittest.main()
