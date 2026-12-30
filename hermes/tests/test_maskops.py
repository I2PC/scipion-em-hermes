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
""" The operations a mask is made of, checked one by one over an array.

    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
      /home/coss/.hermes/apitest/bin/python -m pytest hermes/tests/test_maskops.py -q

 These are the functions hermes/bin/hermes_create_mask.py calls in a row to turn
 a volume, or a shape, into a mask. They are tested here as what they are -
 array in, array out - so that a bug in one of them is found where it is, and
 the integration test can stay where it is: over the whole run.
"""
import os
import tempfile
import unittest

import numpy as np

from hermes.lib import maskops as m
from hermes.lib.imageio import readVolume, writeVolume

SIZE = 48


def sphereMask(radius):
    return m.geometricalMask(m.SPHERE, SIZE, radius=radius)


def boxWithIslands():
    """ A 10 cubed block in the middle and two voxels of noise far from it. """
    mask = np.zeros((32, 32, 32))
    mask[10:20, 10:20, 10:20] = 1.0
    mask[2, 2, 2] = 1.0
    mask[3, 3, 3] = 1.0

    return mask


class TestShapes(unittest.TestCase):
    def testSphereVolume(self):
        """ The number of voxels a sphere of radius r holds is four pi r cubed over 3. """
        for radius in (10, 15, 20):
            with self.subTest(radius=radius):
                mask = sphereMask(radius)
                self.assertAlmostEqual(mask.sum() / (4.0 / 3.0 * np.pi * radius ** 3), 1.0,
                                       places=1)

    def testBoxIsExact(self):
        mask = m.geometricalMask(m.BOX, SIZE, boxSize=10)
        self.assertEqual(mask.sum(), 1000)

    def testCrownAndCylinder(self):
        self.assertAlmostEqual(
            m.geometricalMask(m.CROWN, SIZE, innerRadius=10, outerRadius=15).sum()
            / (4.0 / 3.0 * np.pi * (15 ** 3 - 10 ** 3)), 1.0, places=1)
        self.assertAlmostEqual(
            m.geometricalMask(m.CYLINDER, SIZE, radius=8, height=12).sum()
            / (np.pi * 8 ** 2 * 12), 1.0, places=1)

    def testGaussian(self):
        mask = m.geometricalMask(m.GAUSSIAN, SIZE, sigma=5)
        # the peak sits between voxels (the middle of the box), so the highest
        # voxel is a hair below one
        self.assertGreater(mask.max(), 0.98)
        # it falls off with the distance from the middle and is gone at the wall
        self.assertGreater(mask[24, 24, 24], mask[24, 24, 32])
        self.assertGreater(mask[24, 24, 32], mask[24, 24, 45])
        self.assertLess(mask[24, 24, 47], 0.05)
        with self.assertRaises(ValueError):
            m.geometricalMask(m.GAUSSIAN, SIZE, sigma=0)

    def testRaisedCosine(self):
        mask = m.geometricalMask(m.RAISED_COSINE, SIZE, innerRadius=10, outerRadius=20)
        self.assertAlmostEqual(mask[24, 24, 24], 1.0)      # inside
        self.assertAlmostEqual(mask[24, 24, 34], 0.99, places=1)
        self.assertTrue(0.3 < mask[24, 24, 39] < 0.7)      # in its own border
        self.assertAlmostEqual(mask[24, 24, 45], 0.0)      # outside
        # it falls through its border once and nowhere else: it does not rise again
        self.assertTrue((mask[24, 24, 34:] <= mask[24, 24, 34] + 1e-9).all())
        with self.assertRaises(ValueError):
            m.geometricalMask(m.RAISED_COSINE, SIZE, innerRadius=20, outerRadius=10)

    def testRaisedCrown(self):
        mask = m.geometricalMask(m.RAISED_CROWN, SIZE, innerRadius=10,
                                 outerRadius=20, borderDecay=3)
        self.assertAlmostEqual(mask[24, 24, 24], 0.0)      # inside the hole
        self.assertAlmostEqual(mask[24, 24, 39], 1.0, places=1)  # the body
        self.assertAlmostEqual(mask[24, 24, 47], 0.0)      # outside
        self.assertLess(mask[24, 24, 44], 0.5)             # falling over the border

    def testCenter(self):
        mask = m.geometricalMask(m.SPHERE, SIZE, radius=5, center=(10, 20, 30))
        # the centre is (x, y, z) as asked for, which are columns, rows, slices
        centre = np.array(np.nonzero(mask)).mean(axis=1)  # (z, y, x) of the array
        self.assertTrue(np.array_equal(np.round(centre), [30, 20, 10]))

    def testSize(self):
        for shape in m.SHAPE_NAMES:
            with self.subTest(shape=shape):
                self.assertEqual(
                    m.geometricalMask(m.SHAPE_NAMES.index(shape), SIZE).shape,
                    (SIZE, SIZE, SIZE))
        with self.assertRaises(ValueError):
            m.geometricalMask(m.SPHERE, 1)
        with self.assertRaises(ValueError):
            m.geometricalMask(99, SIZE)


class TestVolumeToMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.volume = rng.normal(0.0, 0.1, (32, 32, 32))
        cls.volume[8:24, 8:24, 8:24] += 1.0

    def testThreshold(self):
        self.assertEqual(m.thresholdMask(self.volume, 0.5).sum(), 16 ** 3)

    def testOtsuFindsTheTwoPopulations(self):
        threshold = m.otsuThreshold(self.volume)
        self.assertTrue(0.3 < threshold < 0.7)
        self.assertAlmostEqual(m.thresholdMask(self.volume, threshold).sum(),
                               16 ** 3, delta=64)

    def testVoxelsOfMassMatchesXmipp(self):
        """ The mass to voxels is the arithmetic xmipp's volume_segment does:
        mass times the density of a protein over the cubic sampling rate. """
        self.assertEqual(m.voxelsOfMass(300e3, 1.5), round(300e3 * 1.207 / 1.5 ** 3))
        self.assertEqual(m.voxelsOfMass(1000, 1.0, unit='aminoacids'),
                         round(1000 * 110 * 1.207))

    def testMaskByVoxels(self):
        mask = m.maskByVoxels(self.volume, 1000)
        self.assertEqual(mask.sum(), 1000)
        self.assertEqual(m.maskByVoxels(self.volume, self.volume.size).sum(),
                         self.volume.size)
        self.assertEqual(m.maskByVoxels(self.volume, 0).sum(), 0)

    def testCombine(self):
        a = m.thresholdMask(self.volume, 0.5)
        b = np.zeros_like(a)
        b[12:20, 12:20, 12:20] = 1.0
        self.assertEqual(m.combineMasks(a, b, m.AND).sum(), 8 ** 3)
        self.assertEqual(m.combineMasks(a, b, m.OR).sum(), 16 ** 3)
        self.assertEqual(m.combineMasks(a, b, m.AND_NOT).sum(), 16 ** 3 - 8 ** 3)
        # the second is inside the first, so where the first is off the second is
        # always off too: OR_NOT of the two is everything
        self.assertEqual(m.combineMasks(a, b, m.OR_NOT).sum(), a.size)
        with self.assertRaises(ValueError):
            m.combineMasks(a, b, 9)

    def testLowPass(self):
        mask = np.zeros((16, 16, 16))
        mask[4:12, 4:12, 4:12] = 1.0
        filtered = m.lowPassFilter(mask, 20.0, 1.5)
        self.assertLess(filtered.max(), mask.max())
        self.assertEqual(m.lowPassFilter(mask, -1).max(), 1.0)


class TestComponents(unittest.TestCase):
    def testRemoveSmall(self):
        mask = boxWithIslands()
        result = m.removeSmallComponents(mask, 50)
        self.assertEqual(result.sum(), 1000)
        self.assertEqual(result[2, 2, 2], 0.0)
        self.assertEqual(m.removeSmallComponents(mask, 1).sum(), mask.sum())

    def testKeepLargest(self):
        mask = boxWithIslands()
        result = m.keepLargestComponent(mask)
        self.assertEqual(result.sum(), 1000)
        self.assertEqual(m.keepLargestComponent(np.zeros((4, 4, 4))).sum(), 0)

    def testIsBinary(self):
        self.assertTrue(m.isBinary(boxWithIslands()))
        self.assertFalse(m.isBinary(m.smoothMask(boxWithIslands(), 2)))


class TestMorphology(unittest.TestCase):
    def testDilateAndErode(self):
        mask = boxWithIslands()
        self.assertEqual(m.erode(mask, 2).sum(), 6 ** 3)
        grown = m.dilate(mask, 2)
        self.assertGreater(grown.sum(), mask.sum())
        # dilating what was eroded by the same ball does not get back to the
        # original: erosion loses the corners
        self.assertNotEqual(m.dilate(m.erode(mask, 2), 2).sum(), mask.sum())

    def testEmptyAndFull(self):
        empty, full = np.zeros((16, 16, 16)), np.ones((16, 16, 16))
        for operation in m.MORPHOLOGY_NAMES:
            with self.subTest(operation=operation):
                self.assertEqual(m.morphology(empty, m.MORPHOLOGY_NAMES.index(operation),
                                              2).sum(), 0)
                self.assertEqual(m.morphology(full, m.MORPHOLOGY_NAMES.index(operation),
                                              2).sum(), full.size)
        self.assertEqual(m.softEdge(empty, 3).sum(), 0)
        self.assertEqual(m.smoothMask(empty, 2).sum(), 0)

    def testClosingFillsTheHole(self):
        block = np.zeros((32, 32, 32))
        block[10:20, 10:20, 10:20] = 1.0
        block[14:16, 14:16, 14:16] = 0.0
        closed = m.morphology(block, m.CLOSING, 2)
        self.assertEqual(closed[14, 14, 14], 1.0)  # the hole is filled
        self.assertGreater(closed.sum(), 900)      # and the block is still there

    def testOpeningRemovesTheBridges(self):
        bridge = np.zeros((32, 32, 32))
        bridge[10:20, 15:17, 15:17] = 1.0
        bridge[15:17, 10:20, 15:17] = 1.0
        self.assertEqual(m.morphology(bridge, m.OPENING, 2).sum(), 0)

    def testDilateAndErodeArePublic(self):
        mask = boxWithIslands()
        self.assertEqual(m.dilate(mask, 1).sum(), m.morphology(mask, m.DILATION, 1).sum())
        self.assertEqual(m.erode(mask, 1).sum(), m.morphology(mask, m.EROSION, 1).sum())
        with self.assertRaises(ValueError):
            m.morphology(mask, 9)


class TestEdgeAndInversion(unittest.TestCase):
    def testInvert(self):
        mask = boxWithIslands()
        inverted = m.invertMask(mask)
        self.assertEqual(inverted.sum(), mask.size - mask.sum())
        self.assertTrue(np.array_equal(inverted, 1.0 - mask))

    def testSmoothStaysInItsRange(self):
        smoothed = m.smoothMask(boxWithIslands(), 2.0)
        self.assertGreaterEqual(smoothed.min(), 0.0)
        self.assertLessEqual(smoothed.max(), 1.0)
        self.assertTrue(np.array_equal(m.smoothMask(boxWithIslands(), 0),
                                       boxWithIslands()))

    def testSoftEdgeFallsOverItsWidth(self):
        mask = np.zeros((32, 32, 32))
        mask[10:22, 10:22, 10:22] = 1.0
        edge = m.softEdge(mask, 3)
        self.assertEqual(edge[15, 15, 21], 1.0)    # inside, on the border
        self.assertAlmostEqual(edge[15, 15, 22], 0.75, places=2)  # one out
        self.assertAlmostEqual(edge[15, 15, 23], 0.25, places=2)  # two out
        self.assertEqual(edge[15, 15, 24], 0.0)    # a full width out
        self.assertGreater(edge[15, 15, 22], edge[15, 15, 23])


class TestSymmetrizeAndPipeline(unittest.TestCase):
    def testBinaryStaysBinary(self):
        mask = np.zeros((32, 32, 32))
        mask[10:20, 12:20, 12:20] = 1.0
        result = m.symmetrize(mask, 'c4')
        self.assertTrue(m.isBinary(result))

    def testNoPostProcessingIsTheMask(self):
        mask = boxWithIslands()
        self.assertTrue(np.array_equal(m.postProcessMask(mask), mask))

    def testPostProcessingOrder(self):
        """ The order the operations are applied in is what the numbers mean. """
        mask = boxWithIslands()
        result = m.postProcessMask(mask, removeSmall=50, keepLargest=True,
                                   morphologicalOperation=m.DILATION, elementSize=1,
                                   extend=1, edge=2, sigma=1.0, invert=True)
        # the two voxels of noise are gone, the block grew and was softened, and
        # the inversion - last of all - made it the space around what it was:
        # zero where the particle was, one toward the walls of the box
        self.assertLess(result.min(), 0.5)
        self.assertGreater(result.sum(), mask.sum() * 2)

    def testOutputDtype(self):
        self.assertEqual(m.outputDtype(boxWithIslands()), m.BINARY_DTYPE)
        self.assertEqual(m.outputDtype(m.smoothMask(boxWithIslands(), 2)), m.SOFT_DTYPE)


class TestWriting(unittest.TestCase):
    def testRoundTripKeepsTheSamplingRate(self):
        mask = m.postProcessMask(boxWithIslands(), edge=2)
        path = os.path.join(tempfile.mkdtemp(prefix='hermes_mask_'), 'mask.mrc')

        try:
            writeVolume(path, mask, samplingRate=1.37, dtype=m.outputDtype(mask))
            back = readVolume(path)
            self.assertEqual(back.shape, mask.shape)
            self.assertLess(np.abs(back - mask).max(), 1e-3)

            import mrcfile
            with mrcfile.open(path) as mrc:
                self.assertAlmostEqual(float(mrc.voxel_size.x), 1.37, places=6)
        finally:
            if os.path.exists(path):
                os.unlink(path)

    def testBinaryIsWrittenNarrow(self):
        """ A mask of ones and zeros is written as bytes and read back as ones. """
        mask = boxWithIslands()
        path = os.path.join(tempfile.mkdtemp(prefix='hermes_mask_'), 'mask.mrc')

        try:
            writeVolume(path, mask, dtype=m.outputDtype(mask))
            # a byte per voxel and its header: a quarter of what float32 would be
            self.assertLess(os.path.getsize(path), 1024 + mask.size + 64)
            self.assertLess(os.path.getsize(path), (1024 + 4 * mask.size) // 3)
            self.assertTrue(np.array_equal(readVolume(path), mask))
        finally:
            if os.path.exists(path):
                os.unlink(path)


if __name__ == '__main__':
    unittest.main()
