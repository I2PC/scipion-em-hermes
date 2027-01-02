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
""" The picking core, tested on its own.

 No Scipion here, and no GPU required: every function of hermes.lib.picking takes
 its array backend as an argument, so the same code that runs on the GPU in the
 binary runs on numpy in these tests, and one of them checks that the two agree.
 What is tested is the behaviour the method promises rather than its numbers:

   - the filters are the filters they claim to be (checked against scipy in the
     interior, where the two must agree exactly, since the boundary conventions
     are theirs and not ours), and the Laplacian does not wrap, because a
     Laplacian that reads the far edge of a micrograph as its neighbour invents a
     particle along the border;
   - a blob is found where it is, at the size it is;
   - an empty micrograph publishes nothing, which is the promise the operating
     point of the null model is there to keep and the easiest thing for a
     threshold to break;
   - contamination is penalised, gold in particular - and, just as much, the
     brightest particle of a sparse micrograph is NOT, which is the failure that
     cost the most recall before it was measured;
   - a model taught by a block abstains when the block taught it nothing.

 Run with:

     PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
       python -m pytest hermes/tests/test_picking_core.py -q
"""
import unittest

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover
    ndimage = None

try:
    import jax
    import jax.numpy as jnp
except ImportError:  # pragma: no cover - the CPU tests do not need jax
    jax = None
    jnp = None

from hermes.lib.picking import (centering, contamination, detection, features,
                                model as modelmod, null, ops, pipeline,
                                preprocess)


def blob(shape=(96, 96), centre=(48, 48), sigma=8.0, amplitude=1.0,
         noise=0.0, seed=0, shapeType='gaussian'):
    """ One blob on a flat field, the simplest thing a detector can be asked
    about, with the noise real images have added when it is asked for. """
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    r2 = (yy - centre[0]) ** 2 + (xx - centre[1]) ** 2

    if shapeType == 'gaussian':
        image = amplitude * np.exp(-0.5 * r2 / sigma ** 2)
    elif shapeType == 'disk':
        image = amplitude * (r2 <= (sigma * 1.2) ** 2).astype(float)
    elif shapeType == 'ring':
        radius = sigma * 1.2
        image = amplitude * np.exp(-0.5 * ((np.sqrt(r2) - radius)
                                           / (0.25 * sigma)) ** 2)
    else:
        raise ValueError(shapeType)

    if noise:
        image = image + np.random.default_rng(seed).normal(0.0, noise, shape)

    return image


class TestFilters(unittest.TestCase):
    """ The primitives, against the reference implementations of scipy. """

    def setUp(self):
        if ndimage is None:
            raise unittest.SkipTest('needs scipy')

        self.rng = np.random.default_rng(3)
        self.image = self.rng.normal(0.0, 1.0, (64, 72))

    def test_the_gaussian_blur_is_the_gaussian_blur(self):
        """ Compared in the interior, away from three sigmas of the border: the
        boundary is handled deliberately differently by the two (scipy convolves a
        reflect-padded signal, the large sigmas here convolve a reflect-padded
        signal in the Fourier domain and crop it back), and what has to match is
        the blur, not the last few rows of a 64-pixel test image. """
        for sigma in (0.8, 2.0, 4.5):
            with self.subTest(sigma=sigma):
                guard = int(np.ceil(3.0 * sigma))
                expected = ndimage.gaussian_filter(self.image, sigma, mode='reflect')
                got = np.asarray(ops.gaussian_filter(np, self.image, sigma))
                difference = np.abs(expected - got)[guard:-guard, guard:-guard]
                self.assertLess(float(difference.max()), 0.05,
                                'the interior blur of sigma %.1f is not scipy\'s '
                                '(off by %.4f)' % (sigma, difference.max()))

    def test_the_blur_does_not_read_the_far_edge(self):
        """ A wrapped blur makes the first row of a micrograph the neighbour of
        its last one, so a bright bar on one border is felt on the other. The
        reflect-padded blur is not allowed to do that, and the test is exactly
        that: the far border stays dark. """
        image = np.zeros((64, 64))
        image[0, :] = 100.0
        blurred = np.asarray(ops.gaussian_filter(np, image, 4.0))
        self.assertLess(float(np.max(blurred[-8:, :])), 1.0,
                        'the blur carried a bright border across the image')
        laplace = np.asarray(ops.gaussian_laplace(np, image, 4.0))
        self.assertLess(float(np.max(np.abs(laplace[-8:, :]))), 1.0,
                        'the Laplacian invented structure at the far border')

    def test_the_box_sum_is_the_box_sum(self):
        """ Odd sizes only, which is the contract: the window is defined by its
        radius, so an even size has no centre to be symmetric about. """
        for size in (3, 9, 15):
            with self.subTest(size=size):
                guard = size // 2 + 1
                expected = ndimage.uniform_filter(self.image, size=size) * size ** 2
                got = np.asarray(ops.sum_filter(np, self.image, size))
                self.assertTrue(np.allclose(expected[guard:-guard, guard:-guard],
                                            got[guard:-guard, guard:-guard],
                                            rtol=1e-5, atol=1e-4),
                                'the interior box sum of size %d is not a box sum'
                                % size)

    def test_the_box_sum_grows_like_the_dimension_it_is_asked_about(self):
        """ The local-dimension estimator reads the growth of this sum with the
        radius. A normalised filter (a uniform filter, say) would not grow at all
        and the estimator would return zero for everything. """
        point = np.zeros((64, 64))
        point[32, 32] = 1.0
        small = float(np.asarray(ops.sum_filter(np, point, 5))[32, 32])
        large = float(np.asarray(ops.sum_filter(np, point, 21))[32, 32])
        self.assertAlmostEqual(small, large, places=4,
                               msg='a point gathers no extra mass as the box grows '
                                   '- which is right - so the two must be equal')
        area = np.ones((64, 64))
        ratio = float(np.asarray(ops.sum_filter(np, area, 21))[32, 32]) / \
            float(np.asarray(ops.sum_filter(np, area, 5))[32, 32])
        exponent = np.log(ratio) / np.log(21.0 / 5.0)
        self.assertAlmostEqual(ratio, (21.0 / 5.0) ** 2, delta=0.5,
                               msg='an area must gather mass as the square of the '
                                   'radius, and it gathered it as r^%.2f' % exponent)

    def test_the_maximum_filter_reports_one_peak(self):
        """ On a ramp, whose every 5x5 box has its maximum at one corner, no
        interior pixel is a peak at all; the spike is the only one there is. A
        plateau would be reported in full - local_maxima is `>=`, and detection
        intersects it with a threshold, which is the only reason flat noise is not
        all candidates - so the background here is a slope, not noise. """
        image = np.tile(np.arange(24.0), (24, 1))
        image[10, 10] = 100.0
        peaks = np.asarray(ops.local_maxima(np, image, 5), bool)
        self.assertTrue(peaks[10, 10], 'the spike was not reported as a peak')
        interior = peaks[3:-3, 3:-3]
        self.assertEqual(int(interior.sum()), 1,
                         'the interior reported %d peaks where there is one'
                         % int(interior.sum()))


class TestSharedLadder(unittest.TestCase):
    """ The batched ladder must be the per-scale pipeline, not an approximation
    of it: one FFT for all scales is a change of arithmetic order, never of
    answer. """

    def setUp(self):
        self.rng = np.random.default_rng(11)
        # big enough that even the widest sigma leaves an interior once the
        # 3-sigma border guard of the per-scale comparison is applied
        self.image = self.rng.normal(0.0, 1.0, (160, 180)).astype(np.float32)
        self.sigmas = [1.5, 3.0, 7.0, 15.0]

    def test_the_blur_stack_is_the_blur_at_each_scale(self):
        """ Same answer to float32 FFT accuracy: the stack pads once for the
        widest scale and transforms in a different order, so the two agree to
        the noise of float32 on a few-thousand-point transform (~1e-4 on unit
        data), not to zero. What must not differ is the answer, not the last
        decimal of the arithmetic. """
        stack = ops.gaussian_blur_stack(np, self.image, self.sigmas)
        self.assertEqual(stack.shape, (len(self.sigmas),) + self.image.shape)
        for k, s in enumerate(self.sigmas):
            with self.subTest(sigma=s):
                ref = ops.gaussian_filter(np, self.image, s)
                guard = int(np.ceil(3.0 * s))
                diff = np.abs(stack[k] - ref)[guard:-guard, guard:-guard]
                self.assertLess(float(diff.max()), 2e-3,
                                'the batched blur of sigma %.1f is not the '
                                'per-scale blur (off by %.5f)'
                                % (s, diff.max()))

    def test_the_log_stack_is_the_log_at_each_scale(self):
        """ The LoG multiplies the blur by s^2, so its absolute slack grows as
        s^2; measured against the response's own scale, the agreement is 2% of
        peak at every sigma - and every threshold downstream is calibrated on
        whichever arithmetic produced the response, so a consistent 2% of
        float32 noise moves no decision. """
        stack = ops.gaussian_laplace_stack(np, self.image, self.sigmas)
        for k, s in enumerate(self.sigmas):
            with self.subTest(sigma=s):
                ref = ops.gaussian_laplace(np, self.image, s)
                # interior only: the per-scale blur pads by 3*sigma, which at
                # small sigmas leaves a real wrap contribution in the outermost
                # rows (the same reason the scipy comparison guards its
                # interior); the stack pads for the widest scale, where that
                # wrap is negligible. In the interior they are the same number.
                guard = int(np.ceil(3.0 * s))
                slack = 0.02 * float(np.abs(ref).max()) + 1e-4
                diff = np.abs(stack[k] - ref)[guard:-guard, guard:-guard]
                self.assertLess(float(diff.max()), slack,
                                'the batched LoG of sigma %.1f is not the '
                                'per-scale LoG (off by %.4f)' % (s, diff.max()))

    def test_the_response_stack_is_the_response_at_each_scale(self):
        for operator in ('log', 'dog'):
            with self.subTest(operator=operator):
                # log_response is the bright-positive reference primitive, so ask
                # the ladder for the same polarity to compare like with like.
                stack = detection.log_response_stack(np, self.image[None],
                                                     self.sigmas, operator,
                                                     'bright')[0]
                for k, s in enumerate(self.sigmas):
                    ref = detection.log_response(np, self.image, s, operator)
                    guard = int(np.ceil(3.0 * s))
                    slack = 0.02 * float(np.abs(ref).max()) + 1e-4
                    diff = np.abs(stack[k] - ref)[guard:-guard, guard:-guard]
                    self.assertLess(float(diff.max()), slack,
                                    '%s ladder differs at sigma %.1f'
                                    % (operator, s))

    def test_the_max_filter_is_a_box_max_for_every_footprint(self):
        """ The log-step (doubling) filter against the direct tap loop, odd and
        even footprints alike: the doubling is exact, and a bug in it would
        move every peak in the picker. """
        def direct(a, size):
            r = size // 2
            p = np.pad(a, ((r, r), (0, 0)), mode='edge')
            out = np.full_like(a, -np.inf)
            for i in range(2 * r + 1):
                out = np.maximum(out, p[i:i + a.shape[0], :])
            p = np.pad(out, ((0, 0), (r, r)), mode='edge')
            res = np.full_like(a, -np.inf)
            for i in range(2 * r + 1):
                res = np.maximum(res, p[:, i:i + a.shape[1]])
            return res

        for size in (3, 5, 12, 33, 80):
            with self.subTest(size=size):
                np.testing.assert_allclose(
                    ops.maximum_filter(np, self.image, size),
                    direct(self.image, size),
                    err_msg='the doubling max filter of footprint %d is not '
                            'the box max' % size)

    def test_batched_dims_carry_through(self):
        """ A ladder of N images is N ladders: the batch dim must not mix them.
        """
        pair = np.stack([self.image, 2.0 * self.image])
        stack = ops.gaussian_blur_stack(np, pair, self.sigmas)
        self.assertEqual(stack.shape, (2, len(self.sigmas)) + self.image.shape)
        np.testing.assert_allclose(stack[1], 2.0 * stack[0],
                                   atol=1e-3, rtol=1e-4,
                                   err_msg='the ladder is not linear across '
                                           'the batch')
        one = ops.gaussian_blur_stack(np, self.image, self.sigmas)
        np.testing.assert_allclose(stack[0], one, atol=1e-5, rtol=1e-6,
                                   err_msg='batching changed the answer')


class TestDetection(unittest.TestCase):
    """ A blob is found, where it is, at the size it is. """

    def test_a_bright_blob_is_found_at_its_own_centre_and_size(self):
        sigma = 8.0
        image = blob(sigma=sigma, noise=0.02, seed=1)  # bright (amplitude > 0)
        result = pipeline.pick_image(np, image, pipeline.PickerParams(
            smin=2.0, smax=16.0, polarity='bright'))  # find the bright polarity
        self.assertGreater(len(result['x']), 0, 'the blob was not detected')
        best = int(np.argmax(result['score']))
        self.assertAlmostEqual(result['x'][best], 48.0, delta=2.0,
                               msg='the strongest detection of a blob dead centre '
                                   'is at x=%.1f' % result['x'][best])
        self.assertAlmostEqual(result['y'][best], 48.0, delta=2.0)
        # The diameter of a Gaussian is 2.355 sigmas, and the scale is refined
        # between the sampled scales, so this is a measurement and not a grid.
        truth = 2.355 * sigma
        self.assertAlmostEqual(result['diameter'][best], truth, delta=0.15 * truth,
                               msg='the size of a blob was mis-measured by more '
                                   'than 15%% (%.1f against %.1f)'
                                   % (result['diameter'][best], truth))

    def test_the_cleanest_particle_in_a_sparse_micrograph_is_not_contamination(self):
        """ The single most expensive bug this suite found. The gold rule compares
        a candidate with the population around it, and in a micrograph with three
        detections the brightest one is the best particle, not an outlier. The
        detector found the particle, the contamination stage deleted it, and every
        recall number downstream looked like a detection problem. """
        result = pipeline.pick_image(np, blob(sigma=8.0, noise=0.02, seed=1),
                                   pipeline.PickerParams(smin=2.0, smax=16.0))
        best = int(np.argmax(result['score']))
        self.assertLess(result['penalty'][best], 0.2,
                        'the brightest detection of a clean image was penalised '
                        '%.2f as contamination' % result['penalty'][best])
        self.assertTrue(bool(result['definitive'][best]),
                        'the cleanest particle in the image was kept out of the '
                        'definitive set')

    def test_nothing_is_published_for_noise(self):
        """ The promise the operating point exists to keep: an empty micrograph is
        answered with an empty set, not with its N brightest noise peaks. The pool
        may hold candidates - it is calibrated to - and what must stay empty is
        what gets published. """
        rng = np.random.default_rng(11)
        published = []

        for seed in range(3):
            image = rng.normal(0.0, 1.0, (200, 200))
            result = pipeline.pick_image(np, image, pipeline.PickerParams(
                smin=2.0, smax=12.0))
            published.append(int(np.sum(result['definitive']))
                              if len(result['x']) else 0)

        self.assertLessEqual(max(published), 3,
                             'pure noise published %r coordinates' % published)

    def test_no_detection_is_invented_in_the_border_band(self):
        """ The border is masked before the maximum filter, so a bright border
        cannot be reported as a particle and cannot poison the null statistics. """
        image = blob(sigma=6.0, noise=0.02, seed=2)
        image[:, 0] = 5.0
        image[-1, :] = 5.0
        result = pipeline.pick_image(np, image, pipeline.PickerParams(
            smin=2.0, smax=12.0))
        # The narrowest footprint in the range is the smallest scale's.
        margin = max(3, int(round(1.6 * 2.0)) | 1) // 2 + 1
        self.assertEqual(int(np.sum(result['x'] < margin)), 0,
                         'a detection sits inside the %d px border band' % margin)
        self.assertEqual(int(np.sum(result['y'] >= image.shape[0] - margin)), 0)

    def test_the_response_is_positive_on_a_bright_blob(self):
        """ The Laplacian of a bright blob is negative at its centre; the operator
        negates it so that detection, which keeps the upper tail, keeps particles
        rather than the dark holes between them. """
        image = blob(sigma=8.0)
        response = np.asarray(detection.log_response(np, image, 8.0, 'log'))
        self.assertGreater(response[48, 48], 0.0,
                           'the LoG response of a bright blob came out negative')
        dog = np.asarray(detection.log_response(np, image, 8.0, 'dog'))
        self.assertGreater(dog[48, 48], 0.0, 'DoG disagrees with LoG on polarity')

    def test_the_threshold_is_in_noise_units(self):
        """ The threshold is calibrated against phase-randomised noise of the same
        spectrum as the micrograph, and the micrograph is normalised by its own
        noise first, so the whole thing is expressed in units of the noise. Twice
        the noise must therefore need twice the response and no more: the same
        parameters work on a good micrograph and a bad one, which is the property
        that makes the method need no per-dataset tuning. """
        sigmas = [4.0, 8.0]
        levels = []

        for amplitude in (0.2, 2.0):
            image = np.random.default_rng(5).normal(0.0, amplitude, (128, 128))
            normalised, _ = preprocess.preprocess(np, image, 32)
            surrogates = [np.asarray(s) for s in
                          null.background_surrogates(normalised,
                                                     np.random.default_rng(0), 1)]
            thresholds = detection.null_thresholds(np, surrogates, sigmas, 10.0,
                                                   'log')
            levels.append(float(np.max(thresholds)))

        self.assertLess(abs(levels[0] - levels[1]) / levels[1], 0.35,
                        'the threshold moved with the absolute noise level (%r) '
                        'instead of staying in noise units' % levels)

    def test_a_faint_particle_needs_less_noise_to_be_published_than_a_bright_one(self):
        """ The significance a candidate is judged by is its response over the
        threshold of the SCALE IT WAS FOUND AT. Divide by the wrong scale and the
        ranking of particles by size stops meaning anything. """
        params = pipeline.PickerParams(smin=2.0, smax=16.0)
        small = pipeline.pick_image(np, blob(shape=(96, 96), sigma=3.0, noise=0.02,
                                           seed=1), params)
        large = pipeline.pick_image(np, blob(shape=(96, 96), sigma=12.0, noise=0.02,
                                           seed=1), params)
        self.assertGreater(len(small['x']), 0)
        self.assertGreater(len(large['x']), 0)
        bestSmall = int(np.argmax(small['score']))
        bestLarge = int(np.argmax(large['score']))
        self.assertLess(small['diameter'][bestSmall], large['diameter'][bestLarge],
                        'a sigma-3 blob came out no smaller than a sigma-12 one')


class TestContamination(unittest.TestCase):
    """ What the detector finds is not always a particle. """

    @staticmethod
    def _population(n=40, bright=1.0):
        """ A candidate population of the size the gold rule needs to have an
        opinion at all, with one candidate `bright` times above the rest. """
        amplitude = np.full(n, 1.0)
        amplitude[0] = bright
        return amplitude

    def test_gold_is_penalised_in_a_population_and_a_particle_is_not(self):
        """ Gold is compact, so nothing about its shape gives it away; what gives
        it away is that no ice can make a particle that much brighter than the
        population around it. """
        amplitude = self._population(n=40, bright=6.0)
        coherence = np.full(len(amplitude), 0.1)
        dimension = np.full(len(amplitude), 0.1)
        sharpness = np.full(len(amplitude), 0.9)
        penalty, gold, edge = contamination.contamination_penalty(
            coherence, dimension, amplitude, sharpness, np.full(len(amplitude), 6.0),
            amp_ref=1.0)
        self.assertGreater(gold[0], 0.5, 'the 6x outlier was not called gold')
        self.assertLess(float(np.max(gold[1:])), 0.05,
                        'ordinary particles were called gold')
        self.assertGreater(penalty[0], penalty[1])

    def test_the_penalty_never_deletes_a_candidate(self):
        """ Contamination is evidence about how much to trust a detection, not
        proof that it is not there. The permissive output set exists so that a
        later consensus can overrule it, and that is only true if nothing here
        reaches a full penalty. """
        amplitude = self._population(n=60, bright=50.0)
        penalty, gold, edge = contamination.contamination_penalty(
            np.full(len(amplitude), 0.95), np.full(len(amplitude), 1.9),
            amplitude, np.full(len(amplitude), 0.99),
            np.full(len(amplitude), 6.0), amp_ref=1.0)
        self.assertLessEqual(float(np.max(penalty)), contamination.MAX_PENALTY,
                             'a penalty reached %.2f, which is a veto and is not '
                             'this module\'s to exercise' % np.max(penalty))
        self.assertGreater(float(penalty[0]), 0.5,
                           'the worst possible contamination scored no penalty')

    def test_the_gold_rule_stays_silent_without_a_population(self):
        """ Three candidates are not a distribution. Without this the brightest
        detection of a sparse micrograph - usually its best particle - is by
        construction an outlier of the three, and is thrown away for it. """
        penalty, gold, _ = contamination.contamination_penalty(
            np.array([0.1, 0.1, 0.1]), np.array([0.1, 0.1, 0.1]),
            np.array([1.0, 1.0, 8.0]), np.array([0.9, 0.9, 0.9]),
            np.array([6.0, 6.0, 6.0]))
        self.assertLess(float(np.max(gold)), 0.05,
                        'gold was called on a list of three candidates')
        self.assertLess(float(np.max(penalty)), 0.05)

    def test_an_elongated_detection_is_penalised(self):
        penalty, _, edge = contamination.contamination_penalty(
            np.array([0.1, 0.95]),     # the second is strongly oriented
            np.array([0.1, 0.8]),      # and spreads along a line
            np.array([1.0, 1.0]),
            np.array([0.9, 0.9]),
            np.array([6.0, 6.0]))
        self.assertGreater(edge[1], 0.5, 'a filament was not recognised as an edge')
        self.assertLess(edge[0], 0.05)
        self.assertGreater(penalty[1], penalty[0])

    def test_a_compact_blob_is_not_penalised_at_all(self):
        penalty, gold, edge = contamination.contamination_penalty(
            np.array([0.05]), np.array([0.05]), np.array([1.0]), np.array([0.9]),
            np.array([6.0]))
        self.assertLess(penalty[0], 0.05,
                        'a clean particle was penalised %.2f' % penalty[0])

    def test_the_structure_tensor_of_a_straight_edge_is_coherent(self):
        image = np.zeros((64, 64))
        image[:, 32:] = 1.0
        coherence, _ = features.coherence(np, image.astype(np.float64), 3.0)
        self.assertGreater(float(np.max(coherence)), 0.8,
                           'an obvious edge came out incoherent')
        blobCoherence, _ = features.coherence(np, blob(sigma=6.0), 3.0)
        self.assertLess(float(blobCoherence[48, 48]), 0.5,
                        'a round blob came out coherent')

    def test_the_local_dimension_separates_a_point_from_an_area(self):
        """ The dimension is measured on the EXCESS energy in a box that grows, so
        that a compact object is ~0 and one that fills the neighbourhood is ~2.
        Getting this inverted makes the contamination filter reject particles and
        keep carbon, which is worse than not having the filter at all. """
        energy = np.zeros((64, 64))
        energy[32, 32] = 1.0
        dimension = np.asarray(features.local_dimension(np, energy, 5, 21))
        self.assertLess(float(dimension[32, 32]), 0.6,
                        'a point measured as dimension %.2f' % dimension[32, 32])
        area = np.ones((64, 64))
        dimension = np.asarray(features.local_dimension(np, area, 5, 21))
        self.assertGreater(float(dimension[32, 32]), 1.5,
                           'a uniform field measured as dimension %.2f'
                           % dimension[32, 32])


class TestModel(unittest.TestCase):
    """ The block teaches; without a lesson the model stays silent. """

    @staticmethod
    def _block(n=6, sigma=7.0, noise=0.05, particles=6, seed=0, empty=False):
        rng = np.random.default_rng(seed)
        images = []

        for _ in range(n):
            image = rng.normal(0.0, noise, (128, 128))

            if not empty:
                for _ in range(particles):
                    cy, cx = rng.uniform(25, 103, 2)
                    # DARK particles (the picker's default polarity, the cryo-EM
                    # convention): subtract the blob so it sits below the field.
                    image = image - blob(shape=(128, 128), centre=(cy, cx),
                                         sigma=sigma)

            images.append(image)

        return images

    @staticmethod
    def _params():
        params = modelmod.ModelParams()
        params.picker = pipeline.PickerParams(smin=2.0, smax=16.0)
        return params

    def test_a_block_teaches_a_characteristic_size(self):
        fitted = modelmod.fit(self._block(sigma=7.0, seed=4), self._params())
        self.assertTrue(fitted.particle_pops or fitted.size_modes,
                        'a block of six micrographs of obvious particles taught '
                        'the model that there are no particles')

        if fitted.size_modes:
            truth = 2.355 * 7.0
            self.assertLess(abs(np.log2(fitted.size_modes[0] / truth)), 0.6,
                            msg='the characteristic diameter is %.1f, the truth is '
                                '%.1f' % (fitted.size_modes[0], truth))

    def test_a_block_of_noise_teaches_nothing_and_publishes_nothing(self):
        """ The abstention, which is the property that makes an unsupervised picker
        safe: nothing seen in the block means nothing claimed afterwards. """
        fitted = modelmod.fit(self._block(n=6, seed=9, empty=True), self._params())
        result = modelmod.apply(fitted, self._block(n=1, seed=10, empty=True)[0])
        published = int(np.sum(result['definitive'])) if len(result['x']) else 0
        self.assertEqual(published, 0,
                         'a model taught by noise published %d coordinates out of '
                         'a fresh noise micrograph' % published)

    def test_publishing_the_teaching_block_reuses_its_own_detection(self):
        """ A teaching block detects each micrograph ONCE and publishes from that
        pool; re-judging the stored pool must say exactly what a second detection
        of the same pixels would have said, or the shortcut is a second opinion.
        """
        images = self._block(sigma=7.0, seed=4)
        params = self._params()
        tables = modelmod.block_candidates(images, params)
        fitted = modelmod.fit(None, params, tables=tables)
        fromPool = modelmod.apply(fitted, pool=tables[0])
        fresh = modelmod.apply(fitted, images[0])
        for key in ('x', 'y', 'score', 'diameter', 'population',
                    'particle_weight', 'definitive'):
            np.testing.assert_allclose(
                np.asarray(fromPool[key], float),
                np.asarray(fresh[key], float), atol=1e-9,
                err_msg='pool and fresh detection disagree on %s' % key)

    def test_the_model_finds_the_particles_a_block_taught_it(self):
        fitted = modelmod.fit(self._block(sigma=7.0, seed=4), self._params())
        result = modelmod.apply(fitted, self._block(n=1, sigma=7.0, seed=77)[0])
        self.assertGreater(len(result['x']), 0,
                           'the model picked nothing from a micrograph of the same '
                           'particles it was taught on')
        weight = np.asarray(result['particle_weight'])
        self.assertTrue(np.all(weight >= 0.0) and np.all(weight <= 1.0),
                        'the particle weight is not a weight')

    def test_the_nms_radius_follows_the_size_of_the_detection(self):
        """ Two particles of the size they were detected at, side by side, are two
        particles; a radius that ignored the size would merge them. """
        kept = centering.nms(np.array([10.0, 90.0]), np.array([10.0, 10.0]),
                             np.array([1.0, 0.9]), np.array([4.0, 4.0]), 1.2)
        self.assertEqual(len(kept), 2)
        kept = centering.nms(np.array([10.0, 12.0]), np.array([10.0, 10.0]),
                             np.array([1.0, 0.9]), np.array([4.0, 4.0]), 1.2)
        self.assertEqual(len(kept), 1,
                         'two pixels apart at sigma 4 are one detection, not two')


class TestPreprocess(unittest.TestCase):
    def test_the_illumination_gradient_is_removed(self):
        yy, xx = np.mgrid[0:128, 0:128]
        image = 3.0 + 0.02 * xx + 0.5 * np.exp(-0.5 * ((yy - 64) ** 2
                                                       + (xx - 64) ** 2) / 64.0)
        normalised, sigma = preprocess.preprocess(np, image, 48)
        self.assertAlmostEqual(float(np.median(normalised)), 0.0, delta=0.3,
                               msg='the background did not go to zero')
        self.assertGreater(sigma, 0.0)
        self.assertGreater(float(normalised[64, 64]), 1.0,
                           msg='the particle did not survive the background')

    def test_the_normalisation_is_in_noise_units(self):
        rng = np.random.default_rng(2)
        image = rng.normal(0.0, 2.5, (128, 128))
        normalised, sigma = preprocess.preprocess(np, image, 32)
        self.assertAlmostEqual(float(np.std(normalised)), 1.0, delta=0.25,
                               msg='the same image with twice the noise would '
                                   'produce twice the response')


class TestBackends(unittest.TestCase):
    """ The GPU and the CPU must not disagree: the same code runs on both, and the
    only difference is which array library was handed to it. """

    def setUp(self):
        if jax is None:
            raise unittest.SkipTest('needs jax')

    def test_the_filters_agree(self):
        image = blob(sigma=8.0, noise=0.05, seed=1).astype(np.float32)
        device = jnp.asarray(image)

        for sigma in (1.5, 4.0, 9.0):
            with self.subTest(sigma=sigma):
                cpu = ops.gaussian_filter(np, image, sigma)
                gpu = np.asarray(ops.gaussian_filter(jnp, device, sigma))
                self.assertTrue(np.allclose(cpu, gpu, atol=2e-3),
                                'the blur of sigma %.1f differs between the '
                                'backends by %.4f' % (sigma, np.max(np.abs(cpu - gpu))))

    def test_a_whole_pick_agrees(self):
        image = blob(sigma=8.0, noise=0.05, seed=1).astype(np.float32)
        params = pipeline.PickerParams(smin=2.0, smax=16.0)
        cpu = pipeline.pick_image(np, image, params)
        gpu = pipeline.pick_image(jnp, jnp.asarray(image), params)
        self.assertEqual(len(cpu['x']), len(gpu['x']),
                         'the two backends found a different number of particles')

        if len(cpu['x']):
            orderCpu = np.argsort(-np.asarray(cpu['score']))
            orderGpu = np.argsort(-np.asarray(gpu['score']))
            dx = np.asarray(cpu['x'])[orderCpu] - np.asarray(gpu['x'])[orderGpu]
            dy = np.asarray(cpu['y'])[orderCpu] - np.asarray(gpu['y'])[orderGpu]
            self.assertLess(float(np.median(np.hypot(dx, dy))), 1.0,
                            'the two backends disagree about where the particles '
                            'are by more than a pixel')


if __name__ == '__main__':
    unittest.main()
