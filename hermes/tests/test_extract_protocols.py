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
""" Extraction tested inside Scipion: the protocol is launched by the executor,
 the pixels are read by the hermes program in another process, and what comes
 out is a set of particles of the project.

 The micrographs are synthetic and the coordinates are placed by this file, so
 what must come out is known before running: of the five coordinates of each
 micrograph, two do not leave room for the box and are dropped, and three
 become particles.

 One of the tests is the streaming itself. The extraction is launched while the
 coordinates set is still empty and open, and the test adds the coordinates of
 each micrograph as it goes, which is what a picker does. The particles of the
 first micrographs have to be in the output set before the last micrograph has
 been picked - not after the protocol has finished, which is what a protocol
 that only looked at its input at the end would have done.

 Run with (the environment of a Scipion installation is needed, see
 hermes/tests/test_protocols.py for why each variable is there):

     PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
     SCIPION_HOME=/home/coss/scipionweb/scipion_home \
     PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
       python -m unittest hermes.tests.test_extract_protocols
"""
import json
import os
from os.path import exists, getsize
import shutil
import tempfile
import time
import unittest

import numpy as np

try:
    import mrcfile
except ImportError:  # pragma: no cover - mrcfile is a dependency
    mrcfile = None

try:
    import pyworkflow as pw
    from pyworkflow.object import Set
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import Coordinate, SetOfCoordinates, SetOfParticles
    from pwem.protocols import ProtImportMicrographs
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and without
    # one it cannot even be created. The Scipion command line configures the
    # domain from the installation; a plugin run straight through pytest has
    # none, so here is the one this deployment uses anyway - SCIPION_DOMAIN in
    # scipion.conf says pwem, and pwem is what defines SetOfCoordinates.
    pw.Config.setDomain('pwem')

from ..lib.constants import ATTR_LOCAL_AVERAGE, EXTRACT_DIR
from ..protocols import HermesProtExtractParticles

SHAPE = (96, 120)  # rows, cols of the synthetic micrographs
PIXEL_SIZE = 1.35
BOX = 20
N_MICS = 3
#: x, y in micrograph pixels. The last two do not leave room for a box of BOX
#: inside a micrograph of SHAPE, and are the ones that must be dropped.
POSITIONS = [(60, 48), (30, 20), (110, 48), (5, 5), (115, 48)]
KEPT = 3
DROPPED = 2
#: row, col of the dust spike: inside the box of the first coordinate, so that
#: the particle is there to be spoiled by it.
DUST = (40, 60)
DUST_VALUE = 3000.0
#: seconds the streaming test takes to release one micrograph's coordinates
PICK_INTERVAL = 3.0


def writeMicrograph(path, seed=7):
    """ A background with ice modulation, noise and one spike of dust. """
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    image = (100.0 + 20.0 * np.sin(2 * np.pi * cols / 40.0)
             + 10.0 * np.cos(2 * np.pi * rows / 33.0)
             + rng.normal(0.0, 3.0, SHAPE))
    image[DUST[0], DUST[1]] = DUST_VALUE

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(image.astype(np.float32))
        mrc.voxel_size = PIXEL_SIZE


class TestExtractParticles(BaseTest):

    @classmethod
    def setUpClass(cls):
        if mrcfile is None:
            raise unittest.SkipTest('needs mrcfile')

        cls.micDir = tempfile.mkdtemp(prefix='hermes_extract_')

        for number in range(1, N_MICS + 1):
            writeMicrograph(os.path.join(cls.micDir, 'mic_%03d.mrc' % number),
                            seed=7 + number)

        setupTestProject(cls)

        cls.protImport = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.micDir,
            filesPattern='mic_*.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)
        cls.setCounter = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    # ------------------------------ FIXTURES ---------------------------------
    @classmethod
    def makeCoordinates(cls, positions=POSITIONS, streamOpen=False):
        """ A set of coordinates of the imported micrographs, in the project.

        There is no picking protocol here: a real picker would make the number
        of particles that must come out unknown, and it cannot be asked to
        deliver one micrograph at a time on a schedule. The set is registered
        as an output of the import protocol, which is what gives it a place in
        the project database and lets a protocol point at it.
        """
        cls.setCounter += 1
        fn = cls.protImport._getPath('coordinates_%02d.sqlite' % cls.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = cls.protImport.outputMicrographs
        coords = SetOfCoordinates(filename=fn, indexes=['_micId'])
        coords.setBoxSize(BOX)
        coords.setMicrographs(mics)
        coords.setStreamState(Set.STREAM_OPEN if streamOpen
                              else Set.STREAM_CLOSED)
        cls.appendCoordinates(coords, mics, positions)
        coords.write()

        setattr(cls.protImport, 'outputCoordinates%02d' % cls.setCounter,
                coords)
        cls.proj.mapper.store(cls.protImport)
        cls.proj.mapper.commit()

        return coords

    @staticmethod
    def appendCoordinates(coords, mics, positions):
        """ Put the given positions on every one of the micrographs. """
        coords.enableAppend()

        for mic in mics:
            for x, y in positions:
                coordinate = Coordinate(x=x, y=y)
                coordinate.setMicrograph(mic)
                coords.append(coordinate)

    def runExtraction(self, coords, **kwargs):
        params = {'inputCoordinates': coords,
                  'boxSize': BOX,
                  'micrographsPerBlock': 2,
                  'numberOfThreads': 4,
                  'streamingSleepOnWait': 1}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtExtractParticles, **params)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('extraction failed: %s' % prot.getStatusMessage())

        return prot

    # ------------------------------- TESTS -----------------------------------
    def test_extracts_the_particles(self):
        coords = self.makeCoordinates()
        prot = self.runExtraction(coords)
        particles = prot.outputParticles
        reports = self.reports(prot)

        self.assertEqual(len(reports), N_MICS)
        self.assertEqual(particles.getSize(), KEPT * N_MICS,
                         'the %d coordinates per micrograph that do not fit '
                         'must be dropped, not blanked' % DROPPED)
        self.assertEqual(sum(r['dropped'] for r in reports),
                         DROPPED * N_MICS)
        # One spike per micrograph, and the criterion is allowed to find more
        # than that in the noise it does not have to.
        self.assertGreaterEqual(sum(r['repaired'] for r in reports), N_MICS)
        self.assertAlmostEqual(particles.getSamplingRate(), PIXEL_SIZE,
                               places=6)
        self.assertFalse(particles.isStreamOpen(),
                         'the output must close with the input')

        particle = particles.getFirstItem()
        self.assertIsNotNone(particle.getMicId())
        # 1-based index inside the stack of its micrograph.
        self.assertIn(particle.getLocation()[0], range(1, KEPT + 1))
        self.assertTrue(os.path.isabs(particle.getLocation()[1]))
        self.assertIsNotNone(particle.getAttributeValue(ATTR_LOCAL_AVERAGE))

        # The stack of every micrograph exists and holds the boxes it claims.
        for micId in {p.getMicId() for p in particles}:
            stack = [p.getLocation()[1] for p in particles
                     if p.getMicId() == micId][0]
            with mrcfile.open(stack) as mrc:
                self.assertEqual(mrc.data.shape[-2:], (BOX, BOX))

    def test_stacks_are_half_precision_by_default(self):
        prot = self.runExtraction(self.makeCoordinates())
        stack = prot.outputParticles.getFirstItem().getLocation()[1]

        with mrcfile.open(stack) as mrc:
            self.assertEqual(mrc.data.dtype, np.float16)

    def test_float32_when_asked(self):
        prot = self.runExtraction(self.makeCoordinates(), outputDataType=1)
        stack = prot.outputParticles.getFirstItem().getLocation()[1]

        with mrcfile.open(stack) as mrc:
            self.assertEqual(mrc.data.dtype, np.float32)

    def test_default_box_comes_from_the_coordinates(self):
        """ -1 means the box of the coordinates times 1.5, rounded to an even
        number - and a bigger box drops more coordinates.
        """
        prot = self.runExtraction(self.makeCoordinates(), boxSize=-1)

        # (110, 48) fits in a box of 20 and stops fitting in one of 30.
        self.assertEqual(prot.outputParticles.getSize(), 2 * N_MICS)
        stack = prot.outputParticles.getFirstItem().getLocation()[1]

        with mrcfile.open(stack) as mrc:
            self.assertEqual(mrc.data.shape[-2:], (30, 30))

    def test_downsampling(self):
        prot = self.runExtraction(self.makeCoordinates(), doDownsample=True,
                                  downFactor=2.0)
        particles = prot.outputParticles

        # The coordinates are divided by two as well, so the same three still
        # fit; the box is half as many pixels of a micrograph half as wide.
        self.assertAlmostEqual(particles.getSamplingRate(),
                               PIXEL_SIZE * 2.0, places=6)
        self.assertEqual(particles.getSize(), KEPT * N_MICS)

        stack = particles.getFirstItem().getLocation()[1]

        with mrcfile.open(stack) as mrc:
            self.assertEqual(mrc.data.shape[-2:], (BOX // 2, BOX // 2))

    def test_dust_can_be_left_alone(self):
        prot = self.runExtraction(self.makeCoordinates(), doRemoveDust=False)

        self.assertEqual(sum(r['repaired'] for r in self.reports(prot)), 0,
                         'the spike is still in the micrograph and nothing '
                         'was to be done about it')
        self.assertEqual(prot.outputParticles.getSize(), KEPT * N_MICS)

    def test_streams_while_the_coordinates_arrive(self):
        """ The extraction runs while the picking has not happened yet.

        The set is open and empty when the protocol is launched, and the
        coordinates of each micrograph appear PICK_INTERVAL seconds apart. The
        output is read from outside while that goes on: seeing particles before
        the last micrograph is picked is the whole point of streaming, and a
        protocol that waited for its input would report nothing until the end.
        """
        coords = self.makeCoordinates(positions=[], streamOpen=True)
        # Cloned because the iteration of a set refills one object on every
        # row: a list built out of it would be three copies of the last
        # micrograph, and every coordinate would then belong to it.
        mics = [mic.clone() for mic in self.protImport.outputMicrographs]
        prot = self.newProtocol(HermesProtExtractParticles,
                                inputCoordinates=coords,
                                boxSize=BOX,
                                micrographsPerBlock=1,
                                numberOfThreads=4,
                                streamingSleepOnWait=1)
        # Straight to the project: BaseTest.launchProtocol only returns once
        # the protocol has finished, and finishing is exactly what must not
        # have happened yet for this test to mean anything.
        self.proj.launchProtocol(prot, wait=False)

        published = []

        for mic in mics:
            self.appendCoordinates(coords, [mic], POSITIONS)
            coords.write()

            for _ in range(int(PICK_INTERVAL * 2)):
                time.sleep(0.5)
                published.append(self.publishedSize(prot))

        coords.setStreamState(Set.STREAM_CLOSED)
        coords.write()
        prot = self.waitProtocol(prot)

        self.assertTrue(prot.isFinished(),
                        'the protocol did not finish: %s'
                        % prot.getStatusMessage())
        self.assertEqual(prot.outputParticles.getSize(), KEPT * N_MICS)
        self.assertFalse(prot.outputParticles.isStreamOpen())
        self.assertGreater(max(published), 0,
                           'nothing was published while the coordinates were '
                           'still arriving: the extraction waited for its '
                           'input instead of following it')
        self.assertLess(max(published), KEPT * N_MICS,
                        'every particle was already there before the last '
                        'micrograph was picked')

    # ------------------------------ HELPERS ----------------------------------
    def reports(self, prot):
        """ What the program said about each micrograph, read from the run.

        The counters of the protocol are state of the process that ran it and
        not attributes of its outputs, so a reader - the test, or the user -
        meets them in the reports the program leaves behind.
        """
        directory = prot._getExtraPath(EXTRACT_DIR)

        if not os.path.isdir(directory):
            return []

        return [json.load(open(os.path.join(directory, name)))
                for name in sorted(os.listdir(directory))
                if name.startswith('micrograph_') and name.endswith('.json')]

    def publishedSize(self, prot):
        """ How many particles the run has published so far, read from outside
        it the way another protocol would read them.
        """
        fn = prot._getPath('particles.sqlite')

        if not (exists(fn) and getsize(fn) > 0):
            return 0

        try:
            particles = SetOfParticles(filename=fn)
        except Exception:
            return 0

        try:
            return particles.getSize()
        finally:
            particles.close()

    def waitProtocol(self, prot, timeout=240):
        deadline = time.time() + timeout

        while time.time() < deadline:
            # From the run's own database: the project caches what it has read
            # and the run is another process, so a plain getProtocol would
            # keep handing back the protocol as it was when it started.
            self.proj._updateProtocol(prot)

            if prot.isFinished() or prot.isFailed():
                return prot

            time.sleep(1)

        self.fail('the protocol was still running after %d s' % timeout)


if __name__ == '__main__':
    unittest.main()
