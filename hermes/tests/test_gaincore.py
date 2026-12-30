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
""" Tests of the numerical core of the gain estimation.

The reference these tests hold hermes to is a transcription of
xmipp3/src/xmipp/libraries/reconstruction/movie_estimate_gain.cpp with the loops
written the way the C++ writes them: no vectorization, no cleverness, the
upper_bound and the border tests spelled out. If the two disagree, hermes is
wrong (except where the module docstring says it is deliberately not the same).
"""
import json
import unittest

import numpy as np

from hermes.lib import gaincore as gc


def referenceSmooth(hist, weights, axis, singleRef):
    """ constructSmoothHistogramsBy{Column,Row}, loop by loop. """
    length = hist.shape[axis]
    width = len(weights) - 1
    out = np.zeros_like(hist)

    for j in range(length):
        acc = np.zeros(hist.shape[1 - axis])
        sumWeights = 0.0

        for k in range(-width, width + 1):
            if j + k < 0 or j + k >= length:
                continue
            weight = weights[abs(k)]
            sumWeights += weight
            acc = acc + weight * np.take(hist, j + k, axis=axis)

        if axis == 0:
            out[j, :] = acc / sumWeights
        else:
            out[:, j] = acc / sumWeights

    if singleRef:
        out = np.broadcast_to(out.mean(axis=axis, keepdims=True), out.shape)

    return out


def referenceTransform(frame, hist, smooth, gatherAxis):
    """ transformGrayValues{Column,Row}: upper_bound minus one, per pixel. """
    out = np.zeros_like(frame)
    lines = frame.shape[1 - gatherAxis]

    for j in range(lines):
        line = np.take(hist, j, axis=1 - gatherAxis)
        values = np.take(frame, j, axis=1 - gatherAxis)

        for i in range(frame.shape[gatherAxis]):
            idx = int(np.searchsorted(line, values[i], side='right')) - 1
            target = np.take(smooth, j, axis=1 - gatherAxis)

            if gatherAxis == 0:
                out[i, j] = target[idx]
            else:
                out[j, i] = target[idx]

    return out


def referenceTV(img, axis):
    """ computeTVColumns (axis=1) and computeTVRows (axis=0). """
    length = img.shape[axis]

    if length < 2:
        return 0.0

    a = gc._slice(img, axis, slice(0, length - 1))
    b = gc._slice(img, axis, slice(1, length))

    return float(np.abs(a - b).sum() / ((length - 1) * img.shape[1 - axis]))


def referenceFrameIdeal(frame, sigmas, singleRef):
    """ ProgMovieEstimateGain::run, one frame of it. """
    ideals, chosen = [], []

    for direction, gatherAxis, smoothAxis, tvAxis in (
            ('row', 1, 0, 0), ('column', 0, 1, 1)):
        hist = np.sort(frame, axis=gatherAxis)
        best, bestTv = None, None

        for sigma in sigmas:
            _, weights = gc.gaussianWeights(sigma)
            smooth = referenceSmooth(hist, weights, smoothAxis, singleRef)
            ideal = referenceTransform(frame, hist, smooth, gatherAxis)
            tv = referenceTV(ideal, tvAxis)

            if bestTv is None or tv < bestTv:
                best, bestTv = (sigma, ideal), tv

        ideals.append(best[1])
        chosen.append(best[0])

    # The binary accumulates the row transform and the column transform into
    # sumIdeal; the order it adds them in is not part of the result.
    return ideals[0] + ideals[1], chosen[1], chosen[0]


class TestSigmas(unittest.TestCase):
    def testTheListIsTheOneOfTheBinary(self):
        self.assertEqual(gc.sigmaList(3.0, 0.5),
                         [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
        self.assertEqual(gc.sigmaList(1.0, 0.25), [0.0, 0.25, 0.5, 0.75, 1.0])

    def testAFixedSigmaLeavesOneCandidate(self):
        self.assertEqual(gc.sigmaList(3.0, 0.5, fixedSigma=0), [0.0])
        # The C++ picks the entry nearest to what was asked for.
        self.assertEqual(gc.sigmaList(3.0, 0.5, fixedSigma=1.4), [1.5])
        self.assertEqual(gc.sigmaList(3.0, 0.5, fixedSigma=1.2), [1.0])

    def testWeightsAreGaussianAndUnnormalised(self):
        width, weights = gc.gaussianWeights(1.0)

        self.assertEqual(width, 3)  # ceil(3 * sigma)
        self.assertAlmostEqual(weights[0], 1.0)
        self.assertAlmostEqual(weights[1], np.exp(-0.5))
        self.assertEqual(len(weights), width + 1)

    def testZeroSigmaIsNoSmoothingAtAll(self):
        width, weights = gc.gaussianWeights(0)

        self.assertEqual((width, list(weights)), (0, [1.0]))


class TestWeightSums(unittest.TestCase):
    def testBordersGetOnlyTheWeightsThatFit(self):
        _, weights = gc.gaussianWeights(1.0)  # width 3
        sums = gc._weightSums(8, tuple(float(w) for w in weights))

        self.assertAlmostEqual(sums[0], weights[0] + weights[1] + weights[2] +
                               weights[3])
        # In the middle the whole +-width window fits, so a pixel is weighted by
        # the centre weight and by both sides of the rest.
        self.assertAlmostEqual(sums[4], weights[0] + 2 * weights[1:].sum())
        self.assertAlmostEqual(sums[-1], sums[0])

    def testAnImageSmallerThanTheKernelIsStillCounted(self):
        _, weights = gc.gaussianWeights(3.0)  # width 9, kernel of 19

        for length in (1, 3, 5, 19, 20, 64):
            sums = gc._weightSums(length, tuple(float(w) for w in weights))
            expected = [sum(weights[abs(k)] for k in range(-9, 10)
                            if 0 <= j + k < length) for j in range(length)]

            self.assertTrue(np.allclose(sums, expected),
                            'wrong weights at length %d' % length)


class TestRanks(unittest.TestCase):
    def testEveryPixelLandsOnItsPlaceInTheSortedLine(self):
        rng = np.random.default_rng(3)
        frame = rng.normal(size=(9, 11))

        for axis in (0, 1):
            ranks = gc.frameRanks(frame, axis, np)
            hist = np.sort(frame, axis=axis)
            back = np.take_along_axis(hist, ranks, axis)

            # The rank is the position of the pixel in its own sorted line, so
            # gathering the sorted values with it must return the frame itself.
            self.assertTrue(np.allclose(back, frame))

    def testTiesKeepTheOrderOfThePixels(self):
        frame = np.array([[1.0, 5.0], [1.0, 5.0], [1.0, 2.0]])
        ranks = gc.frameRanks(frame, 0, np)

        self.assertEqual(list(ranks[:, 0]), [0, 1, 2])


class TestTransformRanks(unittest.TestCase):
    """ The rank the transform gathers with, on lines with ties. """

    def testWithoutTiesItIsThePlainPosition(self):
        rng = np.random.default_rng(11)
        frame = rng.normal(size=(7, 9))

        for axis in (0, 1):
            hist = np.sort(frame, axis=axis)
            self.assertTrue(np.array_equal(
                gc.transformRanks(frame, hist, axis, np),
                gc.frameRanks(frame, axis, np)))

    def testEveryTiedPixelLandsOnTheLastOccurrence(self):
        # The C++ rule: upper_bound minus one. All three pixels of value 1 take
        # the place of the last of them (rank 2), not three different places.
        frame = np.array([[1.0, 5.0], [1.0, 5.0], [1.0, 2.0]])
        hist = np.sort(frame, axis=0)
        ranks = gc.transformRanks(frame, hist, 0, np)

        self.assertEqual(list(ranks[:, 0]), [2, 2, 2])
        self.assertEqual(list(ranks[:, 1]), [2, 2, 0])

    def testMatchesUpperBoundOnAQuantizedLine(self):
        rng = np.random.default_rng(5)
        # A 16-bit-ish frame: few distinct levels, so almost every pixel is a tie.
        frame = rng.integers(0, 6, size=(40, 37)).astype(np.float64)

        for axis in (0, 1):
            hist = np.sort(frame, axis=axis)
            ranks = gc.transformRanks(frame, hist, axis, np)

            # upper_bound minus one, computed the long way, must agree.
            for j in range(frame.shape[1 - axis]):
                line = np.take(hist, j, axis=1 - axis)
                values = np.take(frame, j, axis=1 - axis)
                expected = np.searchsorted(line, values, side='right') - 1
                got = np.take(ranks, j, axis=1 - axis)

                self.assertTrue(np.array_equal(got, expected),
                                'axis %d, line %d' % (axis, j))


class TestAgainstTheCppReference(unittest.TestCase):
    """ The vectorized core against the loops of the binary. """

    def setUp(self):
        rng = np.random.default_rng(7)
        # No repeated values: ties are exercised on their own, below.
        self.frames = [rng.normal(50.0, 7.0, size=(13, 17)) for _ in range(3)]

    def testOneFrameWithTheSigmaSearched(self):
        sigmas = gc.sigmaList(2.0, 0.5)

        for frame in self.frames:
            for singleRef in (False, True):
                mine, sigmaCol, sigmaRow = gc.frameIdeal(frame, sigmas,
                                                         singleRef, np)
                expected, refCol, refRow = referenceFrameIdeal(frame, sigmas,
                                                               singleRef)

                self.assertTrue(np.allclose(mine, expected, rtol=1e-4),
                                'frame transform differs (singleRef=%s)'
                                % singleRef)
                self.assertEqual(sigmaCol, refCol)
                self.assertEqual(sigmaRow, refRow)

    def testAQuantizedFrameWithTies(self):
        """ A frame of few levels, where almost every pixel is a tie.

        This is the case a 16-bit or masked movie gives. The transform must take
        the C++ upper_bound rank (the last occurrence of a value), or a flat level
        gets a slope invented inside it and the estimate comes out wrong.
        """
        rng = np.random.default_rng(31)
        frame = rng.integers(0, 8, size=(23, 19)).astype(np.float64)
        sigmas = gc.sigmaList(2.0, 0.5)

        for singleRef in (False, True):
            mine, _, _ = gc.frameIdeal(frame, sigmas, singleRef, np)
            expected, _, _ = referenceFrameIdeal(frame, sigmas, singleRef)

            self.assertTrue(np.allclose(mine, expected, rtol=1e-4),
                            'tied frame differs (singleRef=%s)' % singleRef)

    def testTheWholeEstimationAgainstTheLoops(self):
        """ A gain of a movie, end to end: observed sum, ideal sum, quotient. """
        sigmas = gc.sigmaList(1.0, 0.5)
        frames = self.frames

        def openFrames():
            return iter([f.astype(np.float32) for f in frames])

        correction, info = gc.estimateGain(openFrames, sigmas=sigmas,
                                           singleRef=True, iterations=1)

        sumObs = 2.0 * sum(f.astype(np.float32) for f in frames)
        sumIdeal = np.zeros(frames[0].shape)

        for frame in frames:
            ideal, _, _ = referenceFrameIdeal(frame, sigmas, True)
            sumIdeal += ideal

        expected = gc.toCorrection(sumIdeal, sumObs)

        self.assertTrue(np.allclose(correction, expected, rtol=1e-4))
        self.assertAlmostEqual(correction.mean(), 1.0, places=5)
        self.assertEqual(info['frames'], len(frames) * 1)
        self.assertEqual(len(info['iterations']), 1)

    def testAnExternalGainIsDividedOutOfBothSums(self):
        frames = self.frames
        gain = np.linspace(0.8, 1.2, frames[0].size).reshape(frames[0].shape)

        def openFrames():
            return iter([f.astype(np.float32) for f in frames])

        withGain, _ = gc.estimateGain(openFrames, gain=gain,
                                      sigmas=[0.0], singleRef=True)
        # Feeding the same frames already corrected must be the same run.
        corrected = [f / gain for f in frames]

        def openCorrected():
            return iter([f.astype(np.float32) for f in corrected])

        withoutGain, _ = gc.estimateGain(openCorrected, sigmas=[0.0],
                                         singleRef=True)

        self.assertTrue(np.allclose(withGain, withoutGain, rtol=1e-3))

    def testIterationsUseTheCorrectionOfThePreviousOne(self):
        frames = self.frames

        def openFrames():
            return iter([f.astype(np.float32) for f in frames])

        _, one = gc.estimateGain(openFrames, sigmas=[0.0], singleRef=True,
                                 iterations=1)
        _, two = gc.estimateGain(openFrames, sigmas=[0.0], singleRef=True,
                                 iterations=2)

        self.assertEqual(len(one['iterations']), 1)
        self.assertEqual(len(two['iterations']), 2)
        self.assertEqual(two['frames'], 2 * len(frames))


class TestRecoversAGain(unittest.TestCase):
    """ Statistics, not exactness: the estimate has to find the pattern.

    The patterns here vary along one direction only, which is what the method
    assumes: with a single reference histogram, a gain that changes along the
    direction being averaged is indistinguishable from a specimen that changes,
    and the algorithm gives part of it up. That is the assumption the xmipp
    binary spells out as "no image contamination or carbon holes", not a defect
    of this implementation, so it is tested as it is (see
    testTheSecondDirectionDilutesWhatItDidNotSee).
    """

    def setUp(self):
        self.rng = np.random.default_rng(11)
        self.y, self.x, self.nFrames = 128, 128, 40
        self.yy, self.xx = np.mgrid[0:self.y, 0:self.x]

    def _movie(self, gain):
        gain = gc.normalizeGain(gain)
        # iid frames: the assumption of the method, one distribution per line.
        frames = [(self.rng.normal(120.0, 12.0, size=(self.y, self.x)) *
                   gain).astype(np.float32) for _ in range(self.nFrames)]

        return frames, gc.normalizeGain(1.0 / gain)

    def _check(self, gain, label, singleRef=True):
        frames, expected = self._movie(gain)
        correction, _ = gc.estimateGain(lambda: iter(frames),
                                        sigmas=gc.sigmaList(fixedSigma=0),
                                        singleRef=singleRef)
        correlation = np.corrcoef(correction.ravel(), expected.ravel())[0, 1]

        self.assertGreater(correlation, 0.99,
                           '%s: the pattern was not recovered (%.3f)'
                           % (label, correlation))
        # Half of the amplitude, because the pixel receives the correction its
        # columns measured and the one its rows measured and only one of the two
        # can see the pattern (see the class docstring).
        self.assertTrue(0.4 < correction.std() / expected.std() < 0.6,
                        '%s: unexpected amplitude %.3f'
                        % (label, correction.std() / expected.std()))

        return correction, expected

    def testTheColumnsComeBack(self):
        self._check(1.0 + 0.2 * np.sin(self.xx / 9.0), 'columns')

    def testTheRowsComeBack(self):
        self._check(1.0 + 0.2 * np.sin(self.yy / 9.0), 'rows')

    def testTheDirectionThatLooksStraightAtThePatternMeasuresItWhole(self):
        """ The column direction, on its own, against the gain: not half of it,
        but the thing itself. This is the test that says the estimator is right
        rather than merely correlated.
        """
        gain = gc.normalizeGain(1.0 + 0.2 * np.sin(self.xx / 9.0))
        frames, expected = self._movie(gain)
        sumIdeal = None

        for frame in frames:
            _, ideal, _ = gc._directionIdeal(frame, gc.sigmaList(fixedSigma=0),
                                             'column', True, np)
            sumIdeal = ideal if sumIdeal is None else sumIdeal + ideal

        correction = gc.toCorrection(sumIdeal, sum(frames))

        self.assertLess(np.abs(correction / expected - 1).mean(), 0.02)

    def testAPatternWithBothDirectionsIsStillFound(self):
        """ One direction sees what the other is blind to, so the sum of both
        finds a checkerboard too - with less amplitude than the one that looks
        straight at it.
        """
        frames, expected = self._movie(1.0 + 0.2 * np.sin(self.xx / 9.0) *
                                       np.cos(self.yy / 13.0))
        correction, _ = gc.estimateGain(lambda: iter(frames),
                                        sigmas=gc.sigmaList(fixedSigma=0),
                                        singleRef=True)

        self.assertGreater(np.corrcoef(correction.ravel(), expected.ravel())[0, 1],
                           0.7, 'the two directions together did not find the '
                                'pattern they are each blind to on their own')

    def testTheSecondDirectionDilutesWhatItDidNotSee(self):
        """ Documenting the cost of averaging the two directions: a pixel gets
        half of the correction its columns measured and half of what its rows
        measured, and the rows cannot see a pattern that runs along them.
        """
        gain = gc.normalizeGain(1.0 + 0.2 * np.sin(self.xx / 9.0))
        frames, expected = self._movie(gain)
        sigmas = gc.sigmaList(fixedSigma=0)

        correction, _ = gc.estimateGain(lambda: iter(frames), sigmas=sigmas,
                                        singleRef=True)

        self.assertLess(correction.std(), 0.6 * expected.std(),
                        'the amplitude of the correction should be about half '
                        'of the gain it describes, got %.3f vs %.3f'
                        % (correction.std(), expected.std()))

    def testASingleReferenceIsWhatMakesSigmaZeroWork(self):
        """ Without singleRef, sigma=0 maps every pixel onto itself, both
        directions, so the correction of any movie would come out 1.
        """
        frame = self.rng.normal(size=(24, 24)).astype(np.float32)
        ideal, colSigma, rowSigma = gc.frameIdeal(frame, [0.0], False, np)

        # frameIdeal returns the two directions added, as sumIdeal does.
        self.assertTrue(np.allclose(ideal, 2 * frame, rtol=1e-5))
        self.assertEqual((colSigma, rowSigma), (0.0, 0.0))


class TestCorrectionDetails(unittest.TestCase):
    def testPixelsThatNeverCollectedAnythingAreNotInvented(self):
        sumIdeal = np.full((4, 4), 20.0)
        sumObs = np.full((4, 4), 10.0)
        sumObs[0, 0] = 0.0
        sumObs[1, 1] = -1e-9

        correction = gc.toCorrection(sumIdeal, sumObs)
        live = correction[2:, 2:]

        self.assertTrue(np.isfinite(correction).all())
        # The measured pixels keep their ratio, and the two dead ones get the
        # same neutral value (which the normalization to mean 1 then scales, as
        # it scales everything else).
        self.assertTrue(np.allclose(live, live[0, 0]))
        self.assertEqual(correction[0, 0], correction[1, 1])
        self.assertAlmostEqual(correction.mean(), 1.0)

    def testADegenerateCorrectionIsNotWrittenAsGarbage(self):
        correction = gc.toCorrection(np.zeros((3, 3)), np.zeros((3, 3)))

        self.assertTrue(np.allclose(correction, 1.0))

    def testAGainWithZerosIsSafeToDivideBy(self):
        gain = np.array([[1.0, 0.0], [-1e-9, 2.0]])
        clean = gc.sanitizeGain(gain)

        self.assertEqual(list(clean.ravel()), [1.0, 1.0, 1.0, 2.0])
        self.assertTrue(np.allclose(gain, [[1.0, 0.0], [-1e-9, 2.0]]),
                        'sanitizeGain must not modify the array it is given')

    def testNoFrameIsAnErrorAndNotANan(self):
        with self.assertRaises(ValueError):
            gc.estimateGain(lambda: iter([]))

    def testStatsAreReportedForTheSummary(self):
        stats = gc.gainStats(np.arange(100.0).reshape(10, 10))

        self.assertAlmostEqual(stats['mean'], 49.5)
        self.assertEqual(len(stats['percentiles']), 5)
        self.assertEqual(stats['min'], 0.0)
        self.assertEqual(stats['max'], 99.0)


class TestFramesForStep(unittest.TestCase):
    def testEveryNthFrameStartingAtTheFirst(self):
        self.assertEqual(gc.framesForStep(12, 5), [1, 6, 11])
        self.assertEqual(gc.framesForStep(5, 1), [1, 2, 3, 4, 5])
        self.assertEqual(gc.framesForStep(4, 0), [1, 2, 3, 4])
        self.assertEqual(gc.framesForStep(0, 5), [])


class TestOrientation(unittest.TestCase):
    """ The eight candidates, the translation and the inversion. """

    def setUp(self):
        rng = np.random.default_rng(21)
        # Square, as a detector is: a 90 degree rotation of a non square image
        # changes its shape, which is a different test (see below).
        self.estimated = rng.normal(size=(48, 48))

    def _externalFor(self, rotations=0, mirror=False, shift=(0, 0)):
        """ The gain file that has to be found, given what it should become.

        orient() is a mirror and then a rotation, so its inverse unrotates first
        and then mirrors back.
        """
        candidate = np.roll(self.estimated, shift, axis=(0, 1))
        external = np.rot90(candidate, -rotations)

        return np.fliplr(external) if mirror else external

    def _check(self, rotations=0, mirror=False, shift=(0, 0)):
        external = self._externalFor(rotations, mirror, shift)
        oriented, decision = gc.matchOrientation(external, self.estimated)

        self.assertEqual(decision['rotations'], rotations % 4,
                         'rotations of %s' % decision)
        self.assertEqual(decision['mirror'], mirror, 'mirror of %s' % decision)
        self.assertEqual(decision['shift'], shift, 'shift of %s' % decision)
        self.assertFalse(decision['inverted'])
        self.assertTrue(np.allclose(oriented, self.estimated, atol=1e-6),
                        'oriented image of rot=%d mirror=%s shift=%s'
                        % (rotations, mirror, shift))

    def testRotationsAreFound(self):
        for rotations in range(4):
            with self.subTest(rotations=rotations):
                self._check(rotations=rotations)

    def testMirrorIsFound(self):
        self._check(mirror=True)

    def testTranslationIsFound(self):
        self._check(shift=(7, -11))
        # Not exactly half the image: a peak at n/2 is a shift of +n/2 or of
        # -n/2 and the two are the same distance, as in the binary, which keeps
        # the positive one.
        self._check(shift=(-23, 3))

    def testCombinationsAreFound(self):
        self._check(rotations=1, mirror=True, shift=(3, 5))
        self._check(rotations=2, shift=(-6, -6))
        self._check(rotations=3, mirror=True, shift=(0, 13))

    def testAnInvertedGainIsInvertedBack(self):
        # Kept away from zero: inverting a gain that crosses it is not a
        # question a real reference file asks.
        external = -3.0 * (self.estimated + 6.0)
        oriented, decision = gc.matchOrientation(external, self.estimated)

        self.assertTrue(decision['inverted'])
        self.assertLess(decision['correlation'], 0)
        self.assertEqual((decision['rotations'], decision['mirror']), (0, False))
        # -1/(3(x+6)) is an increasing function of x, so the oriented image has
        # to correlate positively with the target again.
        self.assertGreater(np.corrcoef(np.asarray(oriented).ravel(),
                                       self.estimated.ravel())[0, 1], 0.9)

    def testANonSquareExternalIsPlacedOnTheShapeOfTheMovie(self):
        rng = np.random.default_rng(23)
        estimated = rng.normal(size=(32, 48))
        oriented, decision = gc.matchOrientation(rng.normal(size=(20, 30)),
                                                 estimated)

        self.assertEqual(oriented.shape, estimated.shape)
        self.assertEqual(set(decision), {'correlation', 'rotations', 'mirror',
                                         'shift', 'inverted', 'candidates'})

    def testFoldingShiftsHalfTheImage(self):
        self.assertEqual(gc._foldShift(3, 10), 3)
        self.assertEqual(gc._foldShift(8, 10), -2)


class TestOrientationReport(unittest.TestCase):
    """ The table of the eight and the winner, as Xmipp prints them. """

    def setUp(self):
        rng = np.random.default_rng(27)
        self.estimated = rng.normal(size=(40, 40))

    def testEveryCandidateIsMeasured(self):
        external = self._externalFor(rotations=3, mirror=True)
        _, decision = gc.matchOrientation(external, self.estimated)
        candidates = decision['candidates']

        self.assertEqual(len(candidates), 8)
        self.assertEqual({(c['rotations'], c['mirror']) for c in candidates},
                         {(r, m) for m in (False, True) for r in range(4)})

        winner = max(candidates, key=lambda c: abs(c['correlation']))
        self.assertEqual(winner['correlation'], decision['correlation'])
        self.assertEqual((winner['rotations'], winner['mirror']),
                         (decision['rotations'], decision['mirror']))
        # json friendly: the protocol reads the table back from a file
        json.dumps(decision)

    def testTheReportReadsLikeXmipp(self):
        decision = {'correlation': 0.0620601, 'rotations': 3, 'mirror': True,
                    'shift': (0, 0), 'inverted': False,
                    'candidates': [
                        {'correlation': 0.002726, 'rotations': 0,
                         'mirror': False},
                        {'correlation': 0.0620601, 'rotations': 3,
                         'mirror': True}]}
        report = gc.orientationReport(decision)

        self.assertEqual(report.splitlines()[:2],
                         ['Estimating best orientation',
                          'Rotation     Horizontal mirror Correlation'])
        self.assertIn('0            0                 0.002726', report)
        self.assertIn('270          1                 0.062060', report)
        self.assertIn('Best correlation: 0.062060', report)
        self.assertIn('Rotation angle: 270', report)
        self.assertIn('Horizontal mirror: True', report)

    def testTheReportSurvivesAnOlderJson(self):
        # A decision written before the table existed still gets its winner.
        report = gc.orientationReport({'correlation': -0.5, 'rotations': 1,
                                       'mirror': False, 'inverted': True})

        self.assertNotIn('Rotation     Horizontal mirror', report)
        self.assertIn('Rotation angle: 90', report)
        self.assertIn('Horizontal mirror: False', report)

    def _externalFor(self, rotations=0, mirror=False):
        candidate = np.rot90(self.estimated, -rotations)

        return np.fliplr(candidate) if mirror else candidate


class TestInvertAndNormalize(unittest.TestCase):
    def testInversionIsOneOverTheValue(self):
        gain = np.array([[0.5, 2.0], [1.0, 4.0]])

        self.assertTrue(np.allclose(gc.invertArray(gain), [[2, 0.5], [1, 0.25]]))

    def testZerosTakeTheMedianOfTheirNeighbours(self):
        gain = np.ones((5, 5))
        gain[2, 2] = 0.0
        gain[0, 0] = 0.0
        inverted = gc.invertArray(gain)

        self.assertTrue(np.isfinite(inverted).all())
        self.assertAlmostEqual(inverted[2, 2], 1.0)

    def testAnAllZeroGainDoesNotDivideByZero(self):
        inverted = gc.invertArray(np.zeros((4, 4)))

        self.assertTrue(np.isfinite(inverted).all())

    def testNormalizationIsMeanOne(self):
        gain = gc.normalizeGain(np.full((3, 3), 4.0))

        self.assertTrue(np.allclose(gain, 1.0))
        self.assertTrue(np.allclose(gc.normalizeGain(np.zeros((3, 3))), 0.0))

    def testNormalizingDoesNotTouchTheArgument(self):
        gain = np.full((2, 2), 3.0)
        gc.normalizeGain(gain)

        self.assertTrue(np.allclose(gain, 3.0))


class TestBackends(unittest.TestCase):
    def testCpuIsChosenWithoutImportingAnything(self):
        backend = gc.selectBackend(gc.DEVICE_CPU)

        self.assertIs(backend.xp, np)
        self.assertFalse(backend.isGpu)
        self.assertIn('cpu', backend.describe())

    def testWithoutJaxTheGpuRequestFallsBackToNumpy(self):
        # On a machine with jax installed this test is vacuous, and that is the
        # honest thing to say about it: what it must never do is fail.
        if gc.jaxIsInstalled():
            self.skipTest('jax is installed here, the fallback is not taken')

        backend = gc.selectBackend(gc.DEVICE_GPU)

        self.assertIs(backend.xp, np)
        self.assertFalse(backend.isGpu)
        self.assertIn('jax is not installed', backend.reason)

    def testTheCoreRunsOnWhateverBackEndItIsGiven(self):
        """ The numpy path is exercised everywhere; this pins the interface:
        every function of the estimation takes the module and uses no numpy
        specific call that jax does not have.
        """
        class CountingNumpy:
            """ numpy, but counting the calls, to see that xp is really used. """
            def __init__(self):
                self.calls = []

            def __getattr__(self, name):
                self.calls.append(name)

                return getattr(np, name)

        xp = CountingNumpy()
        frame = np.random.default_rng(1).normal(size=(8, 8)).astype(np.float32)
        gc.frameIdeal(frame, [0.0, 1.0], True, xp)

        for expected in ('argsort', 'sort', 'take_along_axis', 'concatenate',
                         'mean', 'abs', 'broadcast_to'):
            self.assertIn(expected, xp.calls,
                          'frameIdeal did not go through xp.%s' % expected)


if __name__ == '__main__':
    unittest.main()
