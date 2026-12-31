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
""" Unit tests of the alignment core: the math, no movies, no Scipion.

    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
    python -m pytest hermes/tests/test_motioncore.py -q

The pieces are checked against the properties that make them what they are: a
crop that keeps the frequencies it should keep and folds the ones it should
fold, a peak finder whose parabola points at the peak and not away from it, an
alignment that recovers a trajectory it is told in advance. The numbers
MotionCor3 produces on real movies are the province of the protocol tests and
of the harness in /home/coss/devel/motioncorr-dev; this file is where a
regression in the arithmetic itself has to trip.
"""
import unittest

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - jax lives in the plugin's venv
    raise unittest.SkipTest('the alignment core needs jax')

from ..lib.motioncore import (MotionParams, PatchGrid, Plane,
                              alignedSum, alignMovie, badPatches, correctMag,
                              cropFft, despikeShifts, doseWeights, fftAndCrop,
                              frameGroups, interpGroups, makeRelative,
                              peakShifts, smoothShifts, truncateDecimals)


def shiftedFrames(trajectory, dim=256, seed=3, sigma=2.0):
    """ A band-limited speckle movie displaced by `trajectory` ((dx, dy) per
    frame). Band-limited because a real micrograph is one, and because white
    noise correlates into a peak so narrow its parabola fit is a coin toss -
    which would test the fit, not the alignment.
    """
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    ref = gaussian_filter(rng.random((dim, dim)), sigma)
    ref = (ref / ref.std() * 20.0 + 100.0).astype(np.float32)

    freqY = np.fft.fftfreq(dim)[:, None]
    freqX = np.fft.rfftfreq(dim)[None, :]
    refFft = np.fft.rfft2(ref)

    frames = [np.fft.irfft2(
        refFft * np.exp(-2j * np.pi * (freqX * dx + freqY * dy)),
        s=(dim, dim))
        for dx, dy in trajectory]

    return np.stack(frames).astype(np.float32)


class TestPlane(unittest.TestCase):

    def test_xcf_grid(self):
        # The movie of the reference run: the alignment grid is the raw frames
        # Fourier-cropped to about 2048 px, with the rows kept even.
        plane = Plane.xcf((3710, 3838))
        self.assertEqual((plane.ny, plane.nx), (2048, 2119))
        self.assertEqual(plane.ny % 2, 0)
        # A movie smaller than the target is not grown.
        self.assertEqual(Plane.xcf((512, 512)).shape, (512, 512))

    def test_binned_grid_is_even(self):
        plane = Plane.binned((3710, 3838), 2.0)
        self.assertEqual((plane.ny, plane.nx), (1854, 1918))

    def test_binFrom(self):
        # (x, y) px of the raw grid per px of the alignment grid: the x ratio
        # is the one the packed halves are in terms of, the y ratio is plain.
        raw = Plane.fromShape((3710, 3838))
        xcf = Plane.xcf((3710, 3838))
        binX, binY = xcf.binFrom(raw)
        self.assertAlmostEqual(binX, (3838 // 2) / (2119 // 2), places=6)
        self.assertAlmostEqual(binY, 3710 / 2048, places=6)


class TestCropFft(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.fft = jnp.asarray((rng.random((2, 64, 33))
                                + 1j * rng.random((2, 64, 33)))
                               .astype(np.complex64))

    def test_identity_when_sizes_agree(self):
        out = cropFft(self.fft, Plane(ny=64, nx=64))
        np.testing.assert_allclose(np.asarray(out), np.asarray(self.fft),
                                   rtol=1e-6, atol=1e-6)

    def test_rows_are_folded_and_columns_are_sliced(self):
        # The two axes are transform axes of different kinds: the rows carry
        # the negative frequencies at the end and a crop folds them, the
        # columns are the PACKED half of a real transform and a crop of them
        # is a plain slice. Folding the columns too mirrors the spectrum, and
        # a mirrored spectrum is a mirrored image: one axis of every shift
        # measured afterwards comes back with the wrong sign.
        spectrum = np.zeros((1, 64, 33), dtype=np.complex64)
        spectrum[0, 63, 5] = 1.0          # row -1, column +5
        spectrum[0, 20, 30] = 1.0         # row +20, column 30 (above a nx=32
                                          # crop's Nyquist at 17)
        out = cropFft(jnp.asarray(spectrum), Plane(ny=32, nx=32))
        out = np.asarray(out)[0]
        # row 63 (frequency -1) lands on row 31 of the half-height grid, and
        # column 5 is taken as it is: the slice, not the mirror.
        self.assertEqual(out[31, 5], 1.0)
        # the frequency above the cropped Nyquist is zeroed, not mirrored back.
        self.assertEqual(out[20, 15], 0.0)
        self.assertEqual(out[20, 16], 0.0)

    def test_fftAndCrop_equals_separate_calls(self):
        frames = np.random.default_rng(1).random((3, 64, 64)).astype(np.float32)
        planes = (Plane(ny=32, nx=32), Plane(ny=64, nx=64))
        fft = jnp.fft.rfft2(jnp.asarray(frames))
        together = fftAndCrop(frames, *planes)

        for plane, got in zip(planes, together):
            np.testing.assert_allclose(np.asarray(got),
                                       np.asarray(cropFft(fft, plane)),
                                       rtol=1e-5, atol=1e-5)


class TestPeakShifts(unittest.TestCase):

    @staticmethod
    def sea(centreX, centreY, width=4.0, size=128):
        y, x = np.mgrid[0:size, 0:size]
        return np.exp(-((x - centreX) ** 2 + (y - centreY) ** 2)
                      / (2 * width ** 2)).astype(np.float32)

    def test_parabola_points_at_the_peak(self):
        # A Gaussian centred 0.3 px past the maximum sample: the correction
        # must be +0.3, not -0.3. The sign of -b/2a is the whole test; with
        # +b/2a the sub-pixel correction is mirrored, the real-movie agreement
        # hides it inside a px, and the iteration oscillates instead of
        # converging on clean synthetic ones.
        shift = np.asarray(peakShifts(jnp.asarray(self.sea(64.3, 64.0)[None])))[0]
        self.assertAlmostEqual(shift[0], 0.3, places=2)
        self.assertAlmostEqual(shift[1], 0.0, places=2)

    def test_both_axes_at_once(self):
        shift = np.asarray(peakShifts(jnp.asarray(self.sea(63.6, 65.4)[None])))[0]
        self.assertAlmostEqual(shift[0], -0.4, places=2)
        self.assertAlmostEqual(shift[1], 1.4, places=2)

    def test_correction_beyond_one_px_is_thrown_away(self):
        # A peak the window only half contains says nothing about where it is:
        # the correction is dropped, not trusted and not clamped.
        sea = np.zeros((128, 128), dtype=np.float32)
        sea[64, 64] = 1.0
        sea[64, 65] = 0.9  # rising hard: the parabola would run away
        shift = np.asarray(peakShifts(jnp.asarray(sea[None])))[0]
        self.assertLessEqual(abs(shift[0]), 1.0)


class TestShiftTools(unittest.TestCase):

    def test_frameGroups(self):
        self.assertEqual(len(frameGroups(10, 1)), 10)
        groups = frameGroups(10, 4)
        self.assertEqual([start for start, _ in groups], [0, 4, 8])
        self.assertEqual([size for _, size in groups], [4, 4, 2])

    def test_truncateDecimals_goes_toward_zero(self):
        got = np.asarray(truncateDecimals(
            jnp.asarray([[1.239, -1.239], [-0.005, 0.999]])))
        np.testing.assert_allclose(got, [[1.23, -1.23], [-0.0, 0.99]])

    def test_makeRelative_anchors_on_the_reference(self):
        shifts = jnp.asarray([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
        rel = np.asarray(makeRelative(shifts, ref=1))
        np.testing.assert_allclose(rel, [[-2.0, -4.0], [0.0, 0.0], [2.0, 2.0]])

    def test_smooth_keeps_a_ramp(self):
        ramp = jnp.asarray(np.stack([np.arange(10.0), -0.5 * np.arange(10.0)],
                                    axis=-1).astype(np.float32))
        got = np.asarray(smoothShifts(ramp, 0.5))
        np.testing.assert_allclose(got, np.asarray(ramp), atol=1e-5)

    def test_despike_replaces_a_jump(self):
        trajectory = np.zeros((9, 2), dtype=np.float32)
        trajectory[4] = [7.0, -7.0]  # a jump of 7 from BOTH neighbours
        got = np.asarray(despikeShifts(jnp.asarray(trajectory)))
        self.assertLess(abs(got[4, 0]), 1.0)
        np.testing.assert_allclose(got[[0, 1, 2, 3, 5, 6, 7, 8]],
                                   trajectory[[0, 1, 2, 3, 5, 6, 7, 8]])


class TestAlignMovie(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.trajectory = [(0.6 * i, -0.35 * i) for i in range(12)]
        cls.frames = shiftedFrames(cls.trajectory)
        cls.fft = jnp.fft.rfft2(jnp.asarray(cls.frames))
        cls.params = MotionParams(pixelSize=1.0, binFactor=2.0, group=1,
                                  patches=(0, 0), iterations=15)

    def test_recovers_a_known_trajectory(self):
        result = alignMovie(self.fft, (256, 256), self.params)
        shifts = np.asarray(result['shifts'])
        truth = np.array(self.trajectory)
        got = shifts - shifts[0]
        want = truth - truth[0]
        rms = np.sqrt(((got - want) ** 2).mean())
        self.assertLess(rms, 0.3,
                        'trajectory recovered with rms %.4f px' % rms)

    def test_alignedSum_conserves_the_mean_and_sharpens(self):
        result = alignMovie(self.fft, (256, 256), self.params)
        out = Plane.binned((256, 256), 2.0)
        outFft = cropFft(self.fft, out)
        image = np.asarray(alignedSum(outFft, result['shifts'], out,
                                      (256, 256), scaling='mean'))
        # 'mean' is the honest average frame: the drift is 6.6 px over the
        # movie, so the corrected sum carries the sharpness of the reference
        # speckle and the uncorrected one is its blur.
        self.assertAlmostEqual(float(image.mean()),
                               float(self.frames.mean()), delta=1.0)
        unshifted = np.asarray(alignedSum(
            outFft, jnp.zeros_like(result['shifts']), out, (256, 256),
            scaling='mean'))

        def highPass(img):
            return float(np.abs(np.fft.rfft2(img))[:, 1:].mean())

        self.assertGreater(highPass(image), 1.2 * highPass(unshifted))

    def test_split_even_odd_reconstructs_the_sum(self):
        result = alignMovie(self.fft, (256, 256), self.params)
        out = Plane.binned((256, 256), 2.0)
        outFft = cropFft(self.fft, out)
        main, odd, evn = alignedSum(outFft, result['shifts'], out,
                                    (256, 256), scaling='mean', split=True)
        n = self.frames.shape[0]
        nOdd = (n + 1) // 2
        nEvn = n - nOdd
        # With 'mean' (no clamping) the three sums are the same three
        # accumulators scaled by their own counts, so the whole is the two
        # halves recombined: n*main = nOdd*odd + nEvn*evn.
        np.testing.assert_allclose(nOdd * np.asarray(odd)
                                   + nEvn * np.asarray(evn),
                                   n * np.asarray(main), rtol=1e-4,
                                   atol=1e-3)


class TestDoseWeights(unittest.TestCase):

    def setUp(self):
        self.plane = Plane(ny=128, nx=128)
        self.raw = (256, 256)  # a factor two crop of the raw frames

    def test_dc_unweighted_and_late_frames_attenuated_high_k(self):
        w = doseWeights(np.arange(10), 10, self.plane, self.raw, 0.5, 1.0,
                        300.0)
        self.assertEqual(w.shape, (10, self.plane.ny, self.plane.nx // 2 + 1))
        # DC is never weighted
        np.testing.assert_array_equal(w[:, 0, 0], 1.0)
        self.assertTrue((w > 0).all() and (w <= 1.0 + 1e-6).all())
        # high frequency: the last (most damaged) frame weighs less than the
        # first, and the same frame weighs less at high than low frequency
        self.assertLess(w[-1, 0, -1], w[0, 0, -1])
        self.assertLess(w[5, 0, -1], w[5, 0, 5])

    def test_unit_quadrature_sum(self):
        # the set of weights has unit quadrature sum per frequency: the
        # weighted sum keeps the noise of one unweighted frame (DC aside,
        # which the reference leaves unweighted)
        w = doseWeights(np.arange(10), 10, self.plane, self.raw, 1.0, 1.0,
                        300.0)
        s = (w ** 2).sum(axis=0)
        self.assertLess(abs(s[10, 10] - 1.0), 1e-4)
        self.assertLess(abs(s[0, -1] - 1.0), 1e-4)


class TestMagCorrection(unittest.TestCase):

    def test_equal_scales_are_a_noop(self):
        img = np.random.default_rng(3).random((64, 64)).astype(np.float32)
        self.assertIsNone(correctMag(img, 1.0, 1.0, 30.0))

    def test_stretch_longer_along_the_major_axis(self):
        # a horizontal bar, stretched by 2 along the major (horizontal) axis,
        # should double its width and keep its height
        img = np.zeros((128, 128), dtype=np.float32)
        img[60:68, 44:84] = 1.0
        out = correctMag(img, 2.0, 1.0, 0.0)
        self.assertIsNotNone(out)

        def extent(im):
            cols = np.where(im[64, :] > 0.5)[0]
            rows = np.where(im[:, 64] > 0.5)[0]
            return (cols.max() - cols.min(), rows.max() - rows.min())

        inW, inH = extent(img)
        outW, outH = extent(out)
        self.assertGreater(outW, inW)
        self.assertAlmostEqual(outW / inW, 2.0, delta=0.25)
        self.assertAlmostEqual(outH, inH, delta=2.0)


class TestPatchTools(unittest.TestCase):

    def test_patch_grid_centres_are_the_cell_middles(self):
        grid = PatchGrid.of(Plane(ny=512, nx=512), (2, 2))
        np.testing.assert_array_equal(
            grid.centres, [[128, 128], [384, 128], [128, 384], [384, 384]])

    def test_interpGroups_spreads_group_shifts_over_frames(self):
        groups = frameGroups(8, 4)
        groupShifts = jnp.asarray([[0.0, 0.0], [4.0, 2.0]])
        perFrame = np.asarray(interpGroups(groupShifts, groups, 8))
        self.assertEqual(perFrame.shape, (8, 2))
        # The groups sit at the middle of their four frames (1.5 and 5.5):
        # between and beyond them the trajectory is flat or straight, and it
        # never all at once at the end.
        self.assertEqual(perFrame[0, 0], 0.0)
        self.assertEqual(perFrame[7, 0], 4.0)
        # frame 4 sits 2.5 group-middles past the first one, of four: 2.5.
        self.assertAlmostEqual(perFrame[4, 0], 2.5, places=5)

    def test_badPatches_flags_the_moving_one(self):
        grid = PatchGrid.of(Plane(ny=512, nx=512), (2, 2))
        # (frame, patch) shift field: one patch sheared away from three quiet
        # ones; the floor stops the quiet neighbours from condemning a real
        # two-tenths-of-a-pixel measurement, and cannot hide a 3 px jump.
        shifts = np.zeros((1, 4, 2), dtype=np.float32)
        shifts[0, 2] = [3.0, 0.0]
        bad = np.asarray(badPatches(jnp.asarray(shifts), grid))
        self.assertTrue(bad[0, 2])
        self.assertFalse(bad[0, 0] or bad[0, 1] or bad[0, 3])

        quiet = np.full((1, 4, 2), 0.15, dtype=np.float32)
        bad = np.asarray(badPatches(jnp.asarray(quiet), grid))
        self.assertFalse(bad.any())

    def test_patch_overlap_grows_the_patch_keeps_the_centres(self):
        plain = PatchGrid.of(Plane(ny=512, nx=512), (4, 4))
        overlapped = PatchGrid.of(Plane(ny=512, nx=512), (4, 4), overlap=20)
        self.assertEqual(overlapped.patches, plain.patches)
        # a 20% overlap shrinks the tiling step to 0.8 of the patch, so each
        # patch is a quarter bigger per axis (128 -> 160 here)
        self.assertEqual(plain.size, (128, 128))
        self.assertEqual(overlapped.size, (160, 160))
        # the centres stay at the tiling cells' middles wherever the bigger
        # patch still fits; at the frame border it clamps inwards, as the
        # patch cannot hang over the edge
        plainC = dict(enumerate(map(tuple, plain.centres)))
        overC = dict(enumerate(map(tuple, overlapped.centres)))
        for index, centre in plainC.items():
            i, j = index % 4, index // 4
            if 0 < i < 3 and 0 < j < 3:
                self.assertEqual(overC[index], centre)
            else:
                self.assertLessEqual(abs(overC[index][0] - centre[0]), 80)
                self.assertLessEqual(abs(overC[index][1] - centre[1]), 80)
        # and zero overlap reproduces the plain grid exactly
        none = PatchGrid.of(Plane(ny=512, nx=512), (4, 4), overlap=0)
        self.assertEqual(none.size, plain.size)
        np.testing.assert_array_equal(none.centres, plain.centres)


if __name__ == '__main__':
    unittest.main()
