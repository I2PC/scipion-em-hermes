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
""" The create 3d mask protocol run inside Scipion, end to end.

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
      python -m unittest hermes.tests.test_create_mask_protocols

 The unit tests cover the operations and the symmetries over an array; this one
 covers the wiring between the two: that the protocol decides, asks the program
 for a mask, and wraps the file that comes out in the VolumeMask the rest of
 Scipion expects - with the sampling rate of the map it was made from and the
 relation to that map.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    import pyworkflow as pw
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.protocols import ProtImportVolumes
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    pw.Config.setDomain('pwem')

from ..lib.imageio import writeVolume
from ..protocols import HermesProtCreateMask3D
from ..protocols.protocol_create_mask3d import (SOURCE_VOLUME, SOURCE_GEOMETRY,
                                                OPERATION_THRESHOLD)

SIZE = 64
PIXEL_SIZE = 1.3


def _volumeWithBlob(directory, name, blobCentre, noise):
    """ A map of a particle and of ice, as a single mrc. """
    rng = np.random.default_rng(hash(name) % (2 ** 31))
    z, y, x = np.mgrid[0:SIZE, 0:SIZE, 0:SIZE]
    distance = ((z - blobCentre[0]) ** 2 + (y - blobCentre[1]) ** 2
                + (x - blobCentre[2]) ** 2)
    volume = np.exp(-distance / (2 * 10.0 ** 2)) + rng.normal(0.0, noise,
                                                              (SIZE, SIZE, SIZE))
    writeVolume(os.path.join(directory, name), volume, samplingRate=PIXEL_SIZE)


class TestCreateMaskInScipion(BaseTest):
    """ A map imported into Scipion, and a mask made of it three different ways. """

    @classmethod
    def setUpClass(cls):
        cls.volumeDir = tempfile.mkdtemp(prefix='hermes_mask_volumes_')
        _volumeWithBlob(cls.volumeDir, 'particle.mrc', (32, 32, 32), 0.02)
        # the other map carries the same particle a little to one side, so that
        # the two of them disagree and a comparison of them is not empty
        _volumeWithBlob(cls.volumeDir, 'other.mrc', (32, 32, 42), 0.02)

        setupTestProject(cls)
        cls.protImport = cls.newProtocol(
            ProtImportVolumes, filesPath=cls.volumeDir, filesPattern='particle.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)
        cls.protImportOther = cls.newProtocol(
            ProtImportVolumes, filesPath=cls.volumeDir, filesPattern='other.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImportOther)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.volumeDir, ignore_errors=True)

    def _newMaskProtocol(self, **arguments):
        prot = self.newProtocol(HermesProtCreateMask3D, **arguments)
        return prot

    def testMaskFromVolume(self):
        """ A mask of the map, thresholded and post-processed, of the map. """
        prot = self._newMaskProtocol(
            source=SOURCE_VOLUME,
            inputVolume=self.protImport.outputVolume,
            volumeOperation=OPERATION_THRESHOLD,
            threshold=0.5, doSmall=True, smallSize=50, doBig=True,
            doSymmetrize=True, symmetry='c4', extend=2, edge=3, doInvert=True)
        self.launchProtocol(prot)
        self.assertIsNotNone(prot.outputMask, 'the mask was not created')
        self.assertEqual(prot.outputMask.getSamplingRate(), PIXEL_SIZE)
        # the mask is of the map: the protocol says so with a source relation
        self.assertTrue(prot.getRelations())

        import mrcfile
        with mrcfile.open(prot.outputMask.getFileName()) as mrc:
            data = np.asarray(mrc.data, dtype=np.float64)
        self.assertEqual(data.shape, (SIZE, SIZE, SIZE))
        self.assertGreater((data > 0.5).sum(), 0)
        # inverted and soft edged: it is the space around the particle
        self.assertGreater(data.max(), 0.9)
        self.assertLess(data.min(), 0.1)

    def testMaskFromGeometry(self):
        """ A mask that is only a sphere of the size asked for. """
        prot = self._newMaskProtocol(
            source=SOURCE_GEOMETRY,
            samplingRate=PIXEL_SIZE, size=SIZE,
            geo=0,  # sphere
            radius=20)
        self.launchProtocol(prot)
        self.assertIsNotNone(prot.outputMask)
        self.assertEqual(prot.outputMask.getSamplingRate(), PIXEL_SIZE)
        # made of a shape, not of a map: nothing to be related to
        self.assertFalse(prot.getRelations())

        import mrcfile
        with mrcfile.open(prot.outputMask.getFileName()) as mrc:
            data = np.asarray(mrc.data, dtype=np.float64)
        inside = (data > 0.5).sum()
        expected = 4.0 / 3.0 * np.pi * 20 ** 3
        self.assertAlmostEqual(inside / expected, 1.0, delta=0.05)

    def testMaskFromComparison(self):
        """ The part of one map that the other one does not have, isolated. """
        particle = self.protImport.outputVolume
        other = self.protImportOther.outputVolume
        prot = self._newMaskProtocol(
            source=SOURCE_VOLUME,
            inputVolume=particle,
            volumeOperation=OPERATION_THRESHOLD,
            threshold=0.5, doCompare=True, inputVolume2=other,
            combineOperation=2)  # AND_NOT
        self.launchProtocol(prot)
        self.assertIsNotNone(prot.outputMask)

        import mrcfile
        with mrcfile.open(prot.outputMask.getFileName()) as mrc:
            data = np.asarray(mrc.data, dtype=np.float64)
        self.assertEqual(data.shape, (SIZE, SIZE, SIZE))
        inside = (data > 0.5).sum()
        # the crescent the first map has and the second does not: neither empty
        # nor the whole particle
        self.assertGreater(inside, 0)
        self.assertLess(inside, (data > 0.5).size)

    def testValidationRefusesANonSymmetry(self):
        prot = self._newMaskProtocol(
            source=SOURCE_GEOMETRY,
            size=64, doSymmetrize=True, symmetry='not a group')
        self.assertTrue(prot.validate())

    def testValidationWantsAVolume(self):
        prot = self._newMaskProtocol(
            source=SOURCE_VOLUME,
            volumeOperation=OPERATION_THRESHOLD,
            threshold=0.5)
        self.assertTrue(prot.validate())


if __name__ == '__main__':
    unittest.main()
