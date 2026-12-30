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
""" The extraction: the arithmetic of hermes/extractcore.py and the binary that
runs it over a block of micrographs.

 The core is checked two ways, and the difference between the two checks is the
 point of having both. Against a reference written straight from the C++ it is
 checked that the port says what the port says; against the xmipp programs
 themselves, when they can be run, that it says what a Scipion user who chose
 the other protocol would have got.

 The programs are not part of this plugin and not every machine that runs the
 tests has them, so that half is skipped unless told where they are:

     export HERMES_XMIPP_BIN=/path/to/xmipp/dist/bin
"""
import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
import warnings

import numpy as np

from ..lib.constants import DT_FLOAT16, DT_FLOAT32
from ..lib.extractcore import (MicrographExtractor, backgroundMask, contrastRange,
                           downsampleFourier, evenBox, firstIndex,
                           invertContrast, lastIndex, normalizeRamp,
                           outlierMask, removeDust, windowPositions,
                           xmippRound)

try:
    import mrcfile
except ImportError:  # pragma: no cover - mrcfile is a dependency
    mrcfile = None


def loadBinary():
    """ The extraction binary is a script, not a module of the package. """
    fn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'bin', 'hermes_extract_particles.py')
    spec = importlib.util.spec_from_file_location('hermes_extract_particles', fn)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def xmippProgram(name):
    """ The path of an xmipp program, or None where there are none. """
    directory = os.environ.get('HERMES_XMIPP_BIN')

    return os.path.join(directory, name) if directory and os.path.exists(
        os.path.join(directory, name)) else None


def micrograph(shape=(96, 120), seed=7):
    """ Something with the shape of a micrograph: a low frequency background,
    an ice-like modulation and noise.
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]

    return (90 + 20 * np.sin(2 * np.pi * cols / 51)
            + 12 * np.cos(2 * np.pi * rows / 67)
            + 6 * np.sin(2 * np.pi * (rows + cols) / 13)
            + rng.normal(0, 5, shape))


# ---------------------------------------------------------------------------
# The conventions
# ---------------------------------------------------------------------------
class TestConventions(unittest.TestCase):

    def testTheWindowOfAnEvenBoxReachesFurtherDownThanUp(self):
        # FIRST_XMIPP_INDEX(20) is -(int)(20/2.0) and the window holds 20 of
        # them, so it runs from -10 to 9 around the centre.
        self.assertEqual(firstIndex(20), -10)
        self.assertEqual(lastIndex(20), 9)
        self.assertEqual(lastIndex(20) - firstIndex(20) + 1, 20)

    def testTheWindowOfAnOddBoxIsCentred(self):
        self.assertEqual(firstIndex(21), -10)
        self.assertEqual(lastIndex(21), 10)

    def testRoundingGoesAwayFromZero(self):
        # ROUND(x) of xmipp_macros.h, whose cast truncates towards zero.
        self.assertEqual(xmippRound(0), 0)
        self.assertEqual(xmippRound(0.5), 1)
        self.assertEqual(xmippRound(0.49), 0)
        self.assertEqual(xmippRound(-0.5), -1)
        self.assertEqual(xmippRound(100.6), 101)

    def testEvenBox(self):
        # xmipp3's getEven.
        self.assertEqual([evenBox(n) for n in (200, 201, 150, 100.5)],
                         [200, 202, 150, 100])


# ---------------------------------------------------------------------------
# Fourier downsampling
# ---------------------------------------------------------------------------
class TestFourierDownsampling(unittest.TestCase):

    def testTheOutputIsTheFloorOfTheInput(self):
        image = micrograph((100, 100))
        self.assertEqual(downsampleFourier(image, 3.0).shape, (33, 33))
        self.assertEqual(downsampleFourier(image, 2.0).shape, (50, 50))
        self.assertEqual(downsampleFourier(image, 2.5).shape, (40, 40))

    def testTheAmplitudesSurvive(self):
        # xmipp normalizes the forward transform by the size of the image and
        # leaves the inverse alone, which is what makes the mean of the
        # downsampled image the mean of the original. numpy does the opposite,
        # so getting this wrong multiplies the image by the sampling factor.
        image = micrograph()
        for step in (2.0, 3.0, 2.5):
            with self.subTest(step=step):
                self.assertAlmostEqual(downsampleFourier(image, step).mean(),
                                       image.mean(), places=6)

    def testNothingAboveTheNewNyquistSurvives(self):
        # The cut is an ideal low-pass, so the frequency that was at the Nyquist
        # of the image is simply not in the image that has half of it: a
        # checkerboard comes out flat. A grating of eight pixels is well inside
        # the band that is kept and must come out a grating of four.
        cols = np.arange(64)[None, :]
        checkerboard = 100 + 30 * np.cos(2 * np.pi * cols / 2)
        coarse = 100 + 30 * np.cos(2 * np.pi * cols / 8)
        np.testing.assert_allclose(downsampleFourier(np.repeat(checkerboard, 64, 0), 2.0),
                                   100.0, atol=1e-6)
        expected = 100.0 + 30.0 * np.cos(2 * np.pi * np.arange(32) / 4)
        np.testing.assert_allclose(downsampleFourier(np.repeat(coarse, 64, 0), 2.0),
                                   np.repeat(expected[None, :], 32, 0), atol=1e-6)

    def testAStepOfOneChangesNothing(self):
        image = micrograph((20, 20))
        np.testing.assert_allclose(downsampleFourier(image, 1.0), image)

    def testAgainstADirectSumOfTheSpectrum(self):
        # The definition, written out: the inverse of the band of the spectrum
        # that fits, with the forward divided by the size of the image. Odd
        # sizes throughout, so that no bin of the output is its own conjugate
        # and the sum is the whole story.
        image = micrograph((15, 15))
        Y = X = 15
        Yp = Xp = 5
        spectrum = np.fft.fft2(image) / (Y * X)
        expected = np.zeros((Yp, Xp))

        for u in range(Y):
            for v in range(X):
                # the wrapped frequencies, and the rectangle the crop keeps
                if min(u, Y - u) > Yp // 2 or min(v, X - v) > Xp // 2:
                    continue

                for k in range(Yp):
                    for l in range(Xp):
                        expected[k, l] += spectrum[u, v] * np.exp(
                            2j * np.pi * (u * k / Yp + v * l / Xp))

        np.testing.assert_allclose(downsampleFourier(image, 3.0),
                                   expected.real, atol=1e-9)

    def testItRefusesToDisappear(self):
        with self.assertRaises(ValueError):
            downsampleFourier(micrograph((10, 10)), 50.0)


# ---------------------------------------------------------------------------
# Dust
# ---------------------------------------------------------------------------
class TestDust(unittest.TestCase):

    def testAnIsolatedSpikeBecomesTheMedianOfItsNeighbours(self):
        image = np.full((21, 21), 100.0)
        image += np.random.default_rng(1).normal(0, 1, image.shape)
        image[10, 10] = 5000.0
        cleaned, repaired = removeDust(image, 5.0)
        self.assertEqual(repaired, 1)
        neighbours = np.delete(image[8:13, 8:13], 6)
        self.assertAlmostEqual(cleaned[10, 10], np.median(neighbours), places=9)
        # and nothing else moved
        self.assertEqual(np.count_nonzero(cleaned != image), 1)

    def testTheOutliersDoNotVote(self):
        # The median of a window that still holds its own spike is the spike, so
        # a repair that let the bad pixels in would repaint the image with
        # itself.
        image = np.full((11, 11), 100.0)
        image[5, 5] = 10000.0
        image[5, 6] = 10000.0
        cleaned, _ = removeDust(image, 5.0)
        self.assertLess(cleaned[5, 5], 200.0)

    def testABlobShrinksInsteadOfBeingSmeared(self):
        # A background of exactly one value has no width at all to measure a
        # deviation against, so the image is given the noise a micrograph has.
        image = np.full((21, 21), 100.0)
        image += np.random.default_rng(2).normal(0, 1, image.shape)
        image[8:13, 8:13] = 9000.0
        cleaned, repaired = removeDust(image, 5.0)
        self.assertEqual(repaired, 25)
        # the middle had no good neighbour to start with and is only reached
        # once the ring around it has come down
        self.assertLess(abs(cleaned[10, 10] - 100.0), 100.0)

    def testTheCriterionIsNotDrawnByTheDustItIsLookingFor(self):
        # The reason for the median absolute deviation: a mountain of spikes
        # moves the mean and widens the standard deviation enough to hide
        # itself, and it cannot move the middle of the distribution.
        clean = micrograph((120, 120))
        dirty = clean.copy()
        rng = np.random.default_rng(3)
        for _ in range(4000):
            dirty[rng.integers(0, 120), rng.integers(0, 120)] = 8000.0
        cleanOnes = outlierMask(dirty, 5.0)
        self.assertGreater(cleanOnes.sum(), 3000)
        self.assertLess(np.median(dirty[cleanOnes == 0]), 200.0)

    def testAFactorOfZeroIsNoFilterAtAll(self):
        image = micrograph((20, 20))
        image[0, 0] = 1e6
        cleaned, repaired = removeDust(image, 0.0)
        self.assertEqual(repaired, 0)
        self.assertEqual(cleaned[0, 0], 1e6)

    def testAFlatImageHasNoOutliers(self):
        image = np.full((10, 10), 42.0)
        self.assertFalse(outlierMask(image, 5.0).any())

    def testAnImageThatIsAllDustIsReportedAndLeft(self):
        # The repair iterates until every bad pixel has a good neighbour, which
        # for an image that is nothing but bad pixels is never; it has to stop
        # and say so rather than spin.
        image = np.random.default_rng(4).random((9, 9))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _, repaired = removeDust(image, 0.01, maxPasses=2)
        self.assertTrue(any('no good neighbour' in str(w.message)
                            for w in caught))

    def testTheRepairIsNotDoingItOnePixelAtATimeForNothing(self):
        # The chunking is the only reason this is fast; a different chunk size
        # may differ in the middle of a blob, but not in what it repairs.
        image = micrograph((80, 80))
        image[20:26, 20:26] = 7000.0
        image[60, 10] = -5000.0
        masks = []

        for chunk in (1, 7, 4096):
            cleaned, repaired = removeDust(image, 5.0, chunk=chunk)
            masks.append(cleaned != image)
            self.assertEqual(repaired, int(masks[-1].sum()))

        # the isolated spike is repaired to the same value whatever the chunk
        np.testing.assert_array_equal(masks[2], masks[0])


# ---------------------------------------------------------------------------
# Ramp normalization
# ---------------------------------------------------------------------------
class TestRamp(unittest.TestCase):

    def testTheBackgroundIsOutsideTheCircle(self):
        mask = backgroundMask((21, 21), 5)
        self.assertFalse(mask[10, 10])          # the centre is particle
        self.assertTrue(mask[10, 15])           # exactly on the radius is background
        self.assertFalse(mask[10, 14])          # one inside it is a particle
        self.assertTrue(mask[0, 0])
        self.assertEqual(int(mask.sum()),
                         int(((np.arange(-10, 11)[:, None] ** 2
                               + np.arange(-10, 11)[None, :] ** 2) >= 25).sum()))

    def testAPlaneIsFittedToTheBackgroundOnly(self):
        # A plane with noise: the fit removes the plane, the residuals of the
        # background are what the scale is set to, and the division leaves the
        # background with a standard deviation of exactly one.
        box = np.zeros((1, 21, 21))
        i, j = np.mgrid[-10:11, -10:11]
        box[0] = 3 * j - 2 * i + 100
        box[0] += np.random.default_rng(6).normal(0.0, 0.5, box[0].shape)
        mask = backgroundMask((21, 21), 8)
        normalized = normalizeRamp(box.copy(), mask)
        self.assertAlmostEqual(normalized[0][mask].mean(), 0.0, places=9)
        self.assertAlmostEqual(normalized[0][mask].std(ddof=1), 1.0, places=9)

    def testAParticleDoesNotSetTheScale(self):
        # The scale of a box is the width of its background: a bright particle
        # in the middle of one must not change it, which it would if the width
        # of the whole box were used.
        mask = backgroundMask((21, 21), 8)
        quiet = np.random.default_rng(5).normal(50.0, 3.0, (1, 21, 21))
        loud = quiet.copy()
        loud[0, 10, 10] += 100000.0
        quietN = normalizeRamp(quiet.copy(), mask)
        loudN = normalizeRamp(loud.copy(), mask)
        np.testing.assert_allclose(quietN[0][mask], loudN[0][mask], atol=1e-6)

    def testABoxWithNoBackgroundIsLeftAlone(self):
        # Nothing to fit a plane to: the box is returned as it came.
        box = np.full((1, 9, 9), 7.0)
        np.testing.assert_array_equal(
            normalizeRamp(box.copy(), np.zeros((9, 9), dtype=bool)), box)

    def testAFlatBoxBecomesZeroAndStaysThere(self):
        # The plane fitted to the background of a flat box is the box itself,
        # so what is left of it is nothing; there is then no width left to
        # divide by either, and the box is not touched after the subtraction.
        box = np.full((1, 21, 21), 3.0)
        np.testing.assert_allclose(
            normalizeRamp(box.copy(), backgroundMask((21, 21), 8)), 0.0,
            atol=1e-9)


# ---------------------------------------------------------------------------
# The cut
# ---------------------------------------------------------------------------
class TestCut(unittest.TestCase):

    def testTheParticleSitsWhereXmippPutsIt(self):
        image = np.zeros((64, 64))
        window = windowPositions([[32, 32]], 20, image.shape)
        self.assertEqual(window.rows[0], 22)
        self.assertEqual(window.cols[0], 22)
        # the box is 20 rows starting at 22, so the coordinate lands on index 10
        self.assertEqual(32 - window.rows[0], -firstIndex(20))

    def testABoxThatDoesNotFitIsDropped(self):
        # (x, y) throughout: the first is well inside, the others each cross
        # one of the four edges.
        window = windowPositions([[32, 32], [5, 5], [60, 32], [32, 60], [59, 32]],
                                 20, (64, 64))
        self.assertEqual(list(window.inside), [True, False, False, False, False])

    def testTheBorderIsExactlyWhereXmippDrawsIt(self):
        # rows [c-10, c+9] must all be inside a 64 row image: c=10 is the first
        # that fits and c=9 is not, and c=53 the last.
        fits = lambda y: bool(windowPositions([[32, y]], 20, (64, 64)).inside[0])
        self.assertTrue(fits(10))
        self.assertFalse(fits(9))
        self.assertTrue(fits(54))
        self.assertFalse(fits(55))

    def testTheInversionIsAReflectionAboutTheWholeImage(self):
        boxes = np.array([[[1.0, 2.0], [3.0, 4.0]]])
        inverted = invertContrast(boxes, 0.0, 4.0)
        np.testing.assert_allclose(inverted, [[[0.75, 0.5], [0.25, 0.0]]])

    def testAFlatMicrographHasNoContrastToInvert(self):
        boxes = np.array([[[1.0, 1.0], [1.0, 1.0]]])
        np.testing.assert_array_equal(invertContrast(boxes, 1.0, 1.0), boxes)

    def testTheContrastRangeIsOfTheWholeMicrograph(self):
        image = micrograph((20, 20))
        self.assertEqual(contrastRange(image),
                         (float(image.min()), float(image.max())))


class TestMicrographExtractor(unittest.TestCase):

    def setUp(self):
        self.image = micrograph((120, 120))
        self.positions = [[60, 60], [30, 30], [100, 100], [3, 3]]

    def extractor(self, **kwargs):
        options = dict(downFactor=1.0, dustFactor=0.0, invert=True,
                       bgRadius=10)
        options.update(kwargs)

        return MicrographExtractor(self.image, self.positions, 20, **options)

    def testTheCoordinatesThatLeaveAreNotParticles(self):
        extractor = self.extractor()
        self.assertEqual(extractor.dropped, 1)
        self.assertEqual(extractor.count, 3)
        self.assertEqual(list(extractor.kept), [0, 1, 2])

    def testTheChunksTogetherAreTheWhole(self):
        whole = np.concatenate([c.boxes for c in self.extractor()])
        small = np.concatenate([c.boxes for c in
                                self.extractor(chunkBytes=20 * 20 * 8 * 2)])
        np.testing.assert_array_equal(whole, small)
        starts = [c.start for c in self.extractor(chunkBytes=20 * 20 * 8 * 2)]
        self.assertEqual(starts, [0, 2])

    def testTheStackIsWhatTheCutAndTheRampSay(self):
        chunk = next(iter(self.extractor(invert=False, normalize=False)))
        np.testing.assert_allclose(chunk.boxes[0], self.image[50:70, 50:70])

    def testTheDustIsRemovedBeforeTheImageIsResampled(self):
        # A spike that survives into the Fourier domain is not removed but
        # spread: the low-pass turns it into a ripple over the whole image, so
        # the order of the two is not a style choice.
        clean = self.image.copy()
        image = clean.copy()
        image[60, 60] = 9000.0
        extractor = MicrographExtractor(image, [[60, 60]], 20, downFactor=2.0,
                                        dustFactor=5.0)
        self.assertEqual(extractor.repaired, 1)
        # the repair replaced the spike by the median of its neighbours, so the
        # image that was resampled is the clean one but for a small neighbourhood
        np.testing.assert_allclose(extractor.image, downsampleFourier(clean, 2.0),
                                   atol=200.0)
        # and left in place, the spike ripples over the whole downsampled image
        ripples = np.abs(downsampleFourier(image, 2.0)
                         - downsampleFourier(clean, 2.0))
        self.assertGreater(ripples.max(), 500.0)

    def testTheLocalAverageIsRecordedInTheUnitsOfTheMicrograph(self):
        # the mean of the box as it was in the micrograph, before the inversion
        # and the normalization: comparable across a dataset, which is what
        # xmipp records
        extractor = self.extractor(invert=True, normalize=False)
        chunk = next(iter(extractor))
        box = self.image[50:70, 50:70]
        self.assertAlmostEqual(chunk.localAverage[0], box.mean(), places=4)

    def testTheParticlesComeOutNormalized(self):
        chunk = next(iter(self.extractor(normalize=True)))
        mask = backgroundMask((20, 20), 10)
        self.assertAlmostEqual(chunk.boxes[0][mask].std(ddof=1), 1.0, places=3)

    def testItRefusesAVolume(self):
        with self.assertRaises(ValueError):
            MicrographExtractor(np.zeros((2, 10, 10)), [[5, 5]], 4)


# ---------------------------------------------------------------------------
# The binary
# ---------------------------------------------------------------------------
@unittest.skipIf(mrcfile is None, 'needs mrcfile')
class TestExtractionBinary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.binary = loadBinary()
        cls.dir = tempfile.mkdtemp(prefix='hermes_extract_')
        cls.micrographs = {}

        for micId in (1, 2):
            image = micrograph((120, 120), seed=micId)
            image[40, 40] = 9000.0
            path = os.path.join(cls.dir, 'mic_%02d.mrc' % micId)

            with mrcfile.new(path, overwrite=True) as mrc:
                mrc.set_data(image.astype(np.float32))

            cls.micrographs[micId] = (path, image)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def runBinary(self, micIds, extraArgs=(), **manifestKwargs):
        outDir = os.path.join(self.dir, 'out')
        stackDir = os.path.join(outDir, 'stacks')
        positions = np.array([[60, 60], [30, 30], [3, 3], [100, 100]],
                             dtype=np.int32)
        coordsFn = os.path.join(self.dir, 'coords.npy')
        np.save(coordsFn, np.tile(positions, (len(micIds), 1)))
        entries = [{'id': micId,
                    'filename': self.micrographs[micId][0],
                    'offset': n * len(positions), 'count': len(positions)}
                   for n, micId in enumerate(micIds)]
        manifestFn = os.path.join(self.dir, 'manifest.json')

        with open(manifestFn, 'w') as f:
            import json
            json.dump(dict({'coordinates': coordsFn, 'micrographs': entries},
                           **manifestKwargs), f)

        code = self.binary.main(['--manifest', manifestFn,
                                 '--output-dir', outDir,
                                 '--stack-dir', stackDir,
                                 '--box-size', '20'] + list(extraArgs))

        return code, outDir, stackDir

    def readStack(self, stackDir, micId):
        with mrcfile.open(os.path.join(stackDir, 'micrograph_%06d.mrcs' % micId)) as mrc:
            return np.array(mrc.data), mrc.data.dtype

    def readResult(self, outDir, micId):
        import json
        with open(os.path.join(outDir, 'micrograph_%06d.json' % micId)) as f:
            return json.load(f)

    def testItExtractsEveryMicrographOfTheBlock(self):
        code, outDir, stackDir = self.runBinary([1, 2], ['--dust', '0'])
        self.assertEqual(code, 0)

        for micId in (1, 2):
            with self.subTest(micrograph=micId):
                result = self.readResult(outDir, micId)
                self.assertIsNone(result['error'])
                # the coordinate at (3,3) does not fit in a box of 20
                self.assertEqual(result['count'], 3)
                self.assertEqual(result['dropped'], 1)
                self.assertEqual(result['kept'], [0, 1, 3])
                self.assertEqual(len(result['localAverage']), 3)
                stack, dtype = self.readStack(stackDir, micId)
                self.assertEqual(stack.shape, (3, 20, 20))
                # half precision is the default: a normalized particle is a
                # number of the order of one, well inside what it can hold
                self.assertEqual(dtype, np.float16)

    def testTheStackIsInTheDataTypeThatWasAskedFor(self):
        for dtype in (DT_FLOAT16, DT_FLOAT32):
            with self.subTest(dtype=dtype):
                code, outDir, stackDir = self.runBinary([1], ['--dtype', dtype,
                                                              '--dust', '0',
                                                              '--overwrite'])
                _, written = self.readStack(stackDir, 1)
                self.assertEqual(written, np.dtype(dtype))
                self.assertEqual(self.readResult(outDir, 1)['dtype'], dtype)

    def testTheDustIsRepairedBeforeTheBoxesAreCut(self):
        code, outDir, stackDir = self.runBinary([1], ['--dust', '5',
                                                      '--overwrite'])
        result = self.readResult(outDir, 1)
        self.assertEqual(result['repaired'], 1)
        # the particle centred on the spike must not contain it any more
        stack, _ = self.readStack(stackDir, 1)
        self.assertLess(np.abs(stack[0]).max(), 50.0)

    def testTheDownsamplingReachesTheBoxAndTheParticles(self):
        # The positions of the manifest are in the pixels of the image the boxes
        # are cut from: the protocol has scaled them. For a micrograph of 120
        # halved to 60, the coordinate at 100 is already past the edge.
        code, outDir, stackDir = self.runBinary([1], ['--down-factor', '2',
                                                      '--dust', '0',
                                                      '--overwrite'])
        result = self.readResult(outDir, 1)
        self.assertEqual(result['shape'], [60, 60])
        self.assertEqual(result['count'], 1)
        stack, _ = self.readStack(stackDir, 1)
        # a stack of one image is a 2d array to the reader, so the count is
        # asked of the json, which is where the block's result is kept
        self.assertEqual(stack.shape[-2:], (20, 20))
        self.assertEqual(result['dropped'], 3)

    def testAMicrographThatCannotBeReadDoesNotTakeTheBlockWithIt(self):
        import json
        entries = [{'id': 7, 'filename': '/nowhere/mic.mrc',
                    'offset': 0, 'count': 1},
                   {'id': 1, 'filename': self.micrographs[1][0],
                    'offset': 1, 'count': 1}]
        coordsFn = os.path.join(self.dir, 'broken_coords.npy')
        np.save(coordsFn, np.array([[3, 3], [60, 60]], dtype=np.int32))
        manifestFn = os.path.join(self.dir, 'broken.json')

        with open(manifestFn, 'w') as f:
            json.dump({'coordinates': coordsFn, 'micrographs': entries}, f)

        outDir = os.path.join(self.dir, 'outBroken')
        code = self.binary.main(['--manifest', manifestFn,
                                 '--output-dir', outDir, '--box-size', '20',
                                 '--dust', '0'])
        self.assertEqual(code, 0)          # the block worked, this one did not
        self.assertIsNotNone(self.readResult(outDir, 7)['error'])
        self.assertIsNone(self.readResult(outDir, 1)['error'])

    def testAMicrographAlreadyExtractedIsNotExtractedAgain(self):
        self.runBinary([1], ['--dust', '0'])
        stackDir = os.path.join(self.dir, 'out', 'stacks')
        stack = os.path.join(stackDir, 'micrograph_000001.mrcs')
        before = os.path.getmtime(stack)
        code, outDir, _ = self.runBinary([1], ['--dust', '0'])
        self.assertEqual(code, 0)
        self.assertEqual(os.path.getmtime(stack), before)

    def runPositions(self, positions, dtype=np.float32, micId=1):
        """ Cut one micrograph at positions of a chosen type, and say where the
        boxes ended up. The protocol writes the array; this writes one like it.
        """
        import json

        outDir = os.path.join(self.dir, 'fractional_out')
        stackDir = os.path.join(outDir, 'stacks')
        coordsFn = os.path.join(self.dir, 'fractional_coords.npy')
        manifestFn = os.path.join(self.dir, 'fractional_manifest.json')
        np.save(coordsFn, np.asarray(positions, dtype=dtype))

        with open(manifestFn, 'w') as f:
            json.dump({'coordinates': coordsFn,
                       'micrographs': [{'id': micId,
                                        'filename': self.micrographs[micId][0],
                                        'offset': 0,
                                        'count': len(positions)}]}, f)

        code = self.binary.main(['--manifest', manifestFn,
                                 '--output-dir', outDir,
                                 '--stack-dir', stackDir,
                                 '--box-size', '20', '--dust', '0',
                                 '--overwrite'])

        return code, self.readStack(stackDir, micId)[0]

    def testAPositionReachesTheCutAsItWasWritten(self):
        """ The manifest is not somewhere to round a position on the way.

        A coordinate arrives whole because the protocol truncated it the way
        xmipp truncates one (Particle_coords::X is an int in the C++), and a
        position with a shift folded into it arrives with its fraction because
        that fraction is where the particle is.
        """
        self.assertEqual(self.binary.entryCoordinates(
            {'coordinates': [[3.7, 4.2]]}, None).tolist(), [[3.7, 4.2]])

        fn = os.path.join(self.dir, 'as_written.npy')
        np.save(fn, np.array([[60.5, 60.25]], dtype=np.float32))
        entry = {'id': 1, 'filename': 'x', 'offset': 0, 'count': 1}
        self.assertEqual(self.binary.entryCoordinates(
            entry, np.load(fn)).tolist(), [[60.5, 60.25]])

    def testAFractionalPositionIsCutWhereItRoundsTo(self):
        """ One rounding, and it is the cut's: xmippRound, away from zero. """
        for fraction in (0.4, 0.49):
            with self.subTest(fraction=fraction):
                _, whole = self.runPositions([[60.0, 60.0]])
                _, below = self.runPositions([[60.0 + fraction, 60.0 + fraction]])
                self.assertTrue(np.array_equal(whole, below),
                                'a position just under the half rounds to the '
                                'same pixel and must cut the same box')

        _, above = self.runPositions([[60.6, 60.6]])
        _, next_ = self.runPositions([[61.0, 61.0]])
        self.assertTrue(np.array_equal(above, next_),
                        'truncating on the way would have cut the box of 60')
        _, whole = self.runPositions([[60.0, 60.0]])
        self.assertFalse(np.array_equal(whole, above))


# ---------------------------------------------------------------------------
# Against the programs themselves
# ---------------------------------------------------------------------------
@unittest.skipUnless(xmippProgram('xmipp_transform_downsample'),
                     'set HERMES_XMIPP_BIN to the xmipp bin directory')
@unittest.skipIf(mrcfile is None, 'needs mrcfile')
class TestAgainstXmipp(unittest.TestCase):
    """ The parity check with the protocol a Scipion user would have run
    instead. Run it after changing anything in extractcore.py.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix='hermes_xmipp_')
        cls.env = dict(os.environ)
        binDir = os.environ['HERMES_XMIPP_BIN']
        cls.env['LD_LIBRARY_PATH'] = os.pathsep.join(
            [os.path.dirname(os.path.dirname(binDir)),
             os.path.dirname(os.path.dirname(os.path.dirname(
                 shutil.which('python') or ''))),
             cls.env.get('LD_LIBRARY_PATH', '')])
        cls.image = micrograph((200, 200))
        cls.step, cls.box, cls.radius = 2.0, 30, 15
        cls.positions = [[50, 50], [100, 70], [80, 120], [3, 3], [99, 99]]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def xmipp(self, program, args):
        fn = xmippProgram(program)
        completed = subprocess.run([fn] + args, env=self.env,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0,
                         '%s %s\n%s' % (program, args, completed.stderr[-800:]))

    def writeMrc(self, name, data):
        path = os.path.join(self.dir, name)

        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.asarray(data, dtype=np.float32))

        return path

    def readMrc(self, path):
        with mrcfile.open(path, permissive=True) as mrc:
            return np.array(mrc.data, dtype=np.float64)

    def testTheFourierDownsampling(self):
        fnIn = self.writeMrc('in.mrc', self.image)
        fnOut = os.path.join(self.dir, 'out.mrc')
        self.xmipp('xmipp_transform_downsample',
                   ['-i', fnIn, '-o', fnOut, '--step', str(self.step),
                    '--method', 'fourier'])
        np.testing.assert_allclose(downsampleFourier(self.image, self.step),
                                   self.readMrc(fnOut), atol=1e-3)

    def testTheCutAndTheInversion(self):
        fnIn = self.writeMrc('cut_in.mrc', self.image)
        fnPos = os.path.join(self.dir, 'pos.star')
        with open(fnPos, 'w') as f:
            f.write('# XMIPP_STAR_1 *\n#\ndata_\nloop_\n _xcoor #1\n'
                    ' _ycoor #2\n')

            for x, y in self.positions:
                f.write('%d %d\n' % (x, y))

        fnOut = os.path.join(self.dir, 'cut.mrcs')
        self.xmipp('xmipp_micrograph_scissor',
                   ['-i', fnIn, '--pos', fnPos, '-o', fnOut,
                    '--Xdim', str(self.box), '--invert'])
        cut = self.readMrc(fnOut)
        mine = MicrographExtractor(self.image, self.positions, self.box,
                                   invert=True, normalize=False)
        kept = np.concatenate([c.boxes for c in mine]).astype(np.float64)
        # the coordinate at (3,3) does not fit a box of 30 and is dropped; the
        # rest come out exactly where xmipp puts them
        self.assertEqual(mine.dropped, 1)
        np.testing.assert_allclose(kept, cut[mine.kept], atol=1e-4)

    def testTheRampNormalization(self):
        fnIn = self.writeMrc('norm_in.mrc', self.image)
        fnPos = os.path.join(self.dir, 'pos2.star')

        with open(fnPos, 'w') as f:
            f.write('# XMIPP_STAR_1 *\n#\ndata_\nloop_\n _xcoor #1\n'
                    ' _ycoor #2\n')

            for x, y in self.positions:
                f.write('%d %d\n' % (x, y))

        fnCut = os.path.join(self.dir, 'cut2.mrcs')
        self.xmipp('xmipp_micrograph_scissor',
                   ['-i', fnIn, '--pos', fnPos, '-o', fnCut,
                    '--Xdim', str(self.box), '--invert'])
        fnNorm = os.path.join(self.dir, 'norm.mrcs')
        self.xmipp('xmipp_transform_normalize',
                   ['-i', fnCut, '-o', fnNorm, '--method', 'Ramp',
                    '--background', 'circle', str(self.radius)])
        mine = MicrographExtractor(self.image, self.positions, self.box,
                                   invert=True, bgRadius=self.radius)
        kept = np.concatenate([c.boxes for c in mine]).astype(np.float64)
        normalized = self.readMrc(fnNorm)[self.extractorKept()]
        np.testing.assert_allclose(kept, normalized, atol=1e-3)

    def extractorKept(self):
        return MicrographExtractor(self.image, self.positions, self.box,
                                   invert=True, normalize=False).kept


if __name__ == '__main__':
    unittest.main()
