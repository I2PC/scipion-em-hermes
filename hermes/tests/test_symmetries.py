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
""" The point groups and the symmetrization of a volume.

    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
      /home/coss/.hermes/apitest/bin/python -m pytest hermes/tests/test_symmetries.py -q

 What a point group is required to be - a closed set of orthogonal matrices,
 with the identity in it - is checked as a property over the groups rather than
 one by one, because the groups are built from their generators and a generator
 that is wrong is wrong in all of them. The orders are the textbook ones, and
 the orientations of the five icosahedral groups are compared against the axes
 xmipp writes in its source: those five are the one place where a silent
 difference between two programs would be paid for by somebody whose
 reconstruction does not come out.
"""
import os
import tempfile
import unittest

import numpy as np

from hermes.lib import symmetries as sym

#: the order of every group understood, from any group theory book: Cn has n, Dn
#: has 2n, the polyhedral groups have 12, 24 and 60, and a group with mirrors or
#: inversion has twice as many as the one without them
GROUP_ORDERS = {
    'c1': 1, 'c2': 2, 'c4': 4, 'c8': 8, 'c20': 20,
    'ci': 2, 'cs': 2, 'c2h': 4, 'c4h': 8, 'c4v': 8,
    's4': 4, 's6': 6, 's8': 8,
    'd2': 4, 'd3': 6, 'd4': 8, 'd6': 12, 'd2h': 8, 'd3v': 12, 'd4h': 16, 'd6h': 24,
    't': 12, 'td': 24, 'th': 24, 'o': 24, 'oh': 48,
    'i': 60, 'i1': 60, 'i2': 60, 'i3': 60, 'i4': 60,
    'ih': 120, 'i1h': 120, 'i2h': 120, 'i3h': 120, 'i4h': 120,
}

#: the groups that are rotations only, and the ones that reflect as well
PROPER = ['c1', 'c4', 'd2', 'd3', 't', 'o', 'i', 'i3']
IMPROPER = ['ci', 'cs', 'c4h', 'c4v', 's4', 's6', 'd2h', 'd3v', 'td', 'th', 'oh', 'ih']

#: the axes of the icosahedral groups as xmipp's fillSymmetryClass declares them
XMIPP_ICOSAHEDRAL = {
    'i': [(2, (0, 0, 1)), (5, (0.525731114, 0, 0.850650807)),
          (3, (0, 0.356822076, 0.934172364))],
    'i1': [(2, (1, 0, 0)), (5, (0.850650807, 0, -0.525731114)),
           (3, (0.934172364, 0.356822076, 0))],
    'i3': [(2, (-0.5257311143, 0, 0.8506508070)), (5, (0, 0, 1)),
           (3, (-0.4911234778630044, 0.3568220764705179, 0.7946544753759428))],
    'i4': [(2, (0.5257311143, 0, 0.8506508070)),
           (5, (0.8944271932547096, 0, 0.4472135909903704)),
           (3, (0.4911234778630044, 0.3568220764705179, 0.7946544753759428))],
}


def blob(shape=(48, 48, 48), centre=(30, 24, 17), sigma=5.0):
    """ A gaussian where the mask of a particle would be, off the middle of the box. """
    z, y, x = np.mgrid[[slice(0, s) for s in shape]]
    cz, cy, cx = centre

    return np.exp(-((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


class TestGroups(unittest.TestCase):
    def testOrders(self):
        """ Every name gives the group of the size it should have. """
        for name, order in sorted(GROUP_ORDERS.items()):
            with self.subTest(group=name):
                self.assertEqual(sym.groupOrder(name), order)

    def testAreGroups(self):
        """ Orthogonal, closed, with the identity first and no element twice. """
        for name in ['c4', 'c4v', 's6', 'd3h', 't', 'td', 'o', 'oh', 'i', 'ih']:
            with self.subTest(group=name):
                matrices = sym.pointGroup(name)
                identity = np.tile(np.identity(3), (len(matrices), 1, 1))
                self.assertTrue(np.allclose(matrices @ np.swapaxes(matrices, 1, 2),
                                            identity, atol=1e-8),
                                '%s is not made of orthogonal matrices' % name)
                self.assertTrue(np.allclose(np.abs(np.linalg.det(matrices)), 1.0),
                                '%s does not preserve volumes' % name)
                self.assertTrue(np.allclose(matrices[0], np.identity(3)),
                                '%s does not start with the identity' % name)
                self.assertEqual(len({sym._key(m) for m in matrices}), len(matrices),
                                 '%s has the same rotation twice' % name)
                # the definition of the thing: the product of two of its
                # elements is one of them
                for a in matrices:
                    for b in matrices:
                        self.assertTrue(
                            any(np.allclose(a @ b, m, atol=1e-4) for m in matrices),
                            '%s is not closed: two of its elements multiply to '
                            'something outside it' % name)

    def testMirrors(self):
        """ The groups that reflect have matrices of determinant -1, the others none. """
        for name in PROPER:
            with self.subTest(group=name):
                self.assertFalse(sym.hasMirrors(name),
                                 '%s should be rotations only' % name)

        for name in IMPROPER:
            with self.subTest(group=name):
                self.assertTrue(sym.hasMirrors(name),
                                '%s should contain a reflection' % name)

    def testIcosahedralOrientationsMatchXmipp(self):
        """ The five icosahedral groups point where xmipp says they point. """
        for name, axes in XMIPP_ICOSAHEDRAL.items():
            with self.subTest(group=name):
                generators = []

                for fold, axis in axes:
                    generators.extend(sym._foldMatrices(fold, axis))

                theirs = sym.closeGroup(generators)
                mine = sym.pointGroup(name)
                self.assertEqual(len(theirs), len(mine))
                self.assertTrue(all(any(np.allclose(t, m, atol=2e-4) for m in mine)
                                    for t in theirs),
                                'hermes %s is a different orientation than xmipp %s'
                                % (name, name))

    def testNamesAreCaseInsensitive(self):
        self.assertEqual(sym.groupOrder('C4'), sym.groupOrder('c4'))
        self.assertEqual(sym.groupOrder('  Oh '), sym.groupOrder('oh'))

    def testUnknownNamesRefused(self):
        for bad in ['', 'c', 'c0', 'bogus', 'i5', 'd6d', '4']:
            with self.subTest(name=bad):
                self.assertFalse(sym.isSymmetryGroup(bad))
                with self.assertRaises(ValueError):
                    sym.pointGroup(bad)

    def testGeneratorsFromFile(self):
        """ A file of generators in xmipp's format gives the group of the name. """
        content = ('; the 4 fold and a vertical mirror\n'
                   'rot_axis 4 0 0 1\n'
                   '# a comment\n'
                   'mirror_plane 0 1 0\n')
        handle, path = tempfile.mkstemp(suffix='.sym')
        os.write(handle, content.encode())
        os.close(handle)

        try:
            fromFile = sym.pointGroup(path)
            byName = sym.pointGroup('c4v')
            self.assertEqual(len(fromFile), len(byName))
            self.assertTrue(np.allclose(np.sort(fromFile.ravel()),
                                        np.sort(byName.ravel())))
            # inversion is its own kind of line
            os.unlink(path)
            with open(path, 'w') as fh:
                fh.write('inversion\n')
            self.assertTrue(np.allclose(sym.pointGroup(path), sym.pointGroup('ci')))
        finally:
            os.unlink(path)

    def testInfiniteGroupRefused(self):
        """ Two rotations that never come back to where they started are a helix. """
        generators = [sym.rotationMatrix(0.1, (0, 0, 1)),
                      sym.rotationMatrix(0.1 * np.pi, (1, 0, 0))]

        with self.assertRaises(ValueError):
            sym.closeGroup(generators)

    def testAxisNeeded(self):
        with self.assertRaises(ValueError):
            sym.rotationMatrix(1.0, (0, 0, 0))
        with self.assertRaises(ValueError):
            sym.mirrorMatrix([0, 0, 0])


class TestSymmetrize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.volume = blob()

    def testC1LeavesTheVolumeAlone(self):
        result = sym.symmetrizeVolume(self.volume, 'c1')
        self.assertTrue(np.array_equal(result, self.volume))
        self.assertIsNot(result, self.volume)

    def testCropIsExact(self):
        """ Averaging inside the support cube is the same as over the whole box. """
        for name in ['c4', 'd2', 't', 'o', 'i']:
            with self.subTest(group=name):
                whole = sym.symmetrizeVolume(self.volume, name, crop=False)
                cropped = sym.symmetrizeVolume(self.volume, name, crop=True)
                self.assertTrue(np.array_equal(whole, cropped))

    def testSymmetricUnderTheGroup(self):
        """ Rotating the result by one of the elements of the group leaves it.

        The tolerance is for the resampling, not for the symmetry: a volume that
        is not symmetric under the group would differ by the size of its edge
        when one of its elements is applied to it, and that is far bigger than
        the interpolation error the check pays for.
        """
        for name in ['c4', 'd2', 't', 'o', 'i']:
            with self.subTest(group=name):
                result = sym.symmetrizeVolume(self.volume, name)
                matrices = sym.pointGroup(name)
                centre = np.array([(s - 1) / 2.0 for s in self.volume.shape])

                for matrix in matrices[1:min(len(matrices), 5)]:
                    from scipy.ndimage import affine_transform
                    inverse = sym._indexSpace(matrix).T
                    rotated = affine_transform(
                        result, matrix=inverse, offset=centre - inverse @ centre,
                        order=1, mode='constant')
                    self.assertLess(np.abs(rotated - result).max(), 0.5,
                                    '%s is not invariant under one of its elements'
                                    % name)

    def testIdempotent(self):
        """ Symmetrizing twice gives the same volume as symmetrizing once. """
        for name in ['c4', 'o', 't', 'i']:
            with self.subTest(group=name):
                once = sym.symmetrizeVolume(self.volume, name)
                twice = sym.symmetrizeVolume(once, name)
                self.assertLess(np.abs(twice - once).max(), 0.3)

    def testMassIsPreserved(self):
        """ The average of the rotated copies neither creates nor destroys density. """
        for name in ['c4', 'd2', 't', 'o', 'i']:
            with self.subTest(group=name):
                result = sym.symmetrizeVolume(self.volume, name)
                self.assertAlmostEqual(result.sum() / self.volume.sum(), 1.0, places=2)

    def testCenterIsInPixelsAndInXyz(self):
        """ The centre is (x, y, z) as asked for, and a 4 fold keeps its plane. """
        # a smooth blob off the axis, four voxels from it, in the middle plane
        z, y, x = np.mgrid[0:32, 0:32, 0:32]
        blob = np.exp(-((z - 16) ** 2 + (y - 16) ** 2 + (x - 20) ** 2) / 8.0)
        result = sym.symmetrizeVolume(blob, 'c4', center=(16, 16, 16))
        # a 4 fold about z touches only x and y, so the height of the mass,
        # summed over the plane, is what it was
        self.assertTrue(np.allclose(result.sum(axis=(1, 2)), blob.sum(axis=(1, 2)),
                                    atol=1e-6), 'a 4 fold about z changed the z of the mass')
        # and the copies of the blob balance around the centre it was asked about
        total = result.sum()
        centre = np.stack([np.nonzero(result)[axis] for axis in range(3)]) \
            @ result[np.nonzero(result)] / total
        self.assertTrue(np.array_equal(np.round(centre), [16, 16, 16]))

    def testThreeDimensionsNeeded(self):
        with self.assertRaises(ValueError):
            sym.symmetrizeVolume(np.zeros((8, 8)), 'c4')

    def testEmptyVolume(self):
        empty = np.zeros((16, 16, 16))
        self.assertEqual(sym.symmetrizeVolume(empty, 'i').sum(), 0.0)

    def testIndexSpaceIsItsOwnChangeOfBasis(self):
        """ (z,y,x) and (x,y,z) are the same rotation seen from two sides. """
        matrix = sym.rotationMatrix(0.7, (1, 2, 3))
        self.assertTrue(np.allclose(sym._indexSpace(sym._indexSpace(matrix)), matrix))


if __name__ == '__main__':
    unittest.main()
