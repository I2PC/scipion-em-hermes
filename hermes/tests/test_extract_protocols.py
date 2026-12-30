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
    from pyworkflow.object import Pointer, Set
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.constants import ALIGN_2D, ALIGN_3D
    from pwem.objects import (CTFModel, Coordinate, Particle, SetOfCTF,
                              SetOfCoordinates, SetOfParticles, Transform)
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
from ..lib.extractcore import firstIndex, xmippRound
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

    @classmethod
    def makeCTF(cls, empty=False):
        """ A set of CTF models of the imported micrographs, in the project.

        The CTF parameters belong to the micrographs - one model per
        micrograph - which is why a particle finds the contrast transfer of
        the image it was cut from through its micrograph and not through
        itself. The set is registered as an output of the import protocol, the
        same way the coordinates are, which is what gives it a place in the
        project database and lets a protocol point at it.
        """
        cls.setCounter += 1
        fn = cls.protImport._getPath('ctf_%02d.sqlite' % cls.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = cls.protImport.outputMicrographs
        ctfSet = SetOfCTF(filename=fn)

        if not empty:
            ctfSet.enableAppend()

            for index, mic in enumerate(mics):
                ctf = CTFModel()
                ctf.setMicrograph(mic)
                # A different defocus on every micrograph, so that a test can
                # tell the CTF of the micrograph a particle was cut from from
                # any other one's, rather than being satisfied by any CTF at
                # all.
                ctf.setDefocusU(50.0 + index)
                ctf.setDefocusV(55.0 + index)
                ctfSet.append(ctf)

        ctfSet.setStreamState(Set.STREAM_CLOSED)
        ctfSet.write()

        setattr(cls.protImport, 'outputCTF%02d' % cls.setCounter, ctfSet)
        cls.proj.mapper.store(cls.protImport)
        cls.proj.mapper.commit()

        return ctfSet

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

    def test_output_declares_the_ctf_when_given(self):
        """ With a set of CTF models, every particle carries the CTF of the
        micrograph it was cut from, the set says it has CTF, and the CTF is a
        declared source of the output - which is how a protocol downstream, or
        the CTF viewer, reads the contrast transfer of a particle.
        """
        ctfSet = self.makeCTF()
        # Iterating a set reuses one object per row, so the models are read out
        # of it once, as copies, to be compared against afterwards.
        byMic = {c.getMicrograph().getObjId(): c.clone() for c in ctfSet}
        prot = self.runExtraction(self.makeCoordinates(), inputCTF=ctfSet)
        particles = prot.outputParticles

        self.assertTrue(particles.hasCTF(),
                        'the set was given the CTF, so it must say it has '
                        'them')
        self.assertTrue(prot.getRelations(),
                        'the CTF is a declared source of the output')
        self.assertTrue(particles.getFirstItem().hasCTF(),
                        'a set that declares a CTF its particles do not carry '
                        'shows no CTF column at all: the columns a set is made '
                        'of are decided by what its items hold')

        for particle in particles:
            own = byMic[particle.getMicId()]
            particleCtf = particle.getCTF()

            self.assertAlmostEqual(particleCtf.getDefocusU(),
                                   own.getDefocusU(),
                                   msg='the particle must carry the defocus of '
                                       'the micrograph it was cut from, not of '
                                       'another one')
            self.assertAlmostEqual(particleCtf.getDefocusV(),
                                   own.getDefocusV())
            # The CTF is anchored to a micrograph, which is the second of the
            # two columns an xmipp particle has and a hermes one did not. Its
            # own id is not among what comes back out of the database - a
            # nested object has no row of its own - so the particle is the one
            # asked which micrograph it came from.
            self.assertIsNotNone(particleCtf.getMicrograph(),
                                 'the CTF of a particle belongs to a '
                                 'micrograph')

        # The input is read, not used: a model that came out of the run changed
        # is a model that was handed to the particles as it was being filled in.
        for ctf in ctfSet:
            self.assertAlmostEqual(ctf.getDefocusU(),
                                   byMic[ctf.getMicrograph().getObjId()]
                                   .getDefocusU())

    def test_output_has_no_ctf_by_default(self):
        """ The CTF is optional: with none given the particles carry no CTF
        information and the run is exactly what it was before.
        """
        prot = self.runExtraction(self.makeCoordinates())
        particles = prot.outputParticles

        self.assertFalse(particles.hasCTF(),
                         'with no CTF given the particles carry none')
        self.assertFalse(particles.getFirstItem().hasCTF(),
                         'and nothing is smuggled into the items either')

    def test_it_refuses_an_empty_ctf_set(self):
        """ An empty set of CTF models would make the particles declare a CTF
        they do not have, which is worse than no CTF at all.
        """
        prot = self.newProtocol(HermesProtExtractParticles,
                                inputCoordinates=self.makeCoordinates(),
                                inputCTF=self.makeCTF(empty=True),
                                boxSize=BOX)
        self.assertTrue(prot.validate(),
                        'the run has to be refused, not left to declare a CTF '
                        'that is not there')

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


# ---------------------------------------------------------------------------
# Extracting from particles
# ---------------------------------------------------------------------------
#: row, col in micrograph pixels of the particle planted in the micrographs of
#: this class: the one position every box here is cut around, and the argmax of
#: the box that comes out.
BLOB = (48, 60)
BLOB_SIGMA = 3.5
#: (x, y) of the coordinate and (dx, dy) of the shift, in micrograph pixels.
#: The first particle is where its box was cut; the other two have since moved
#: by more than half a pixel, which is what makes the two answers - apply the
#: shifts or keep them - give different boxes. All of them are even, so that the
#: same numbers mean the same thing in the pixels of a set sampled twice as
#: coarse.
SHIFTS = [(60, 48, 0.0, 0.0),
          (54, 48, 6.4, 0.0),
          (60, 52, 0.0, -4.3)]


def writeBlobMicrograph(path, seed=7):
    """ The background of the other class with a particle in it.

    No dust and no contrast inversion either: the point of these micrographs is
    that the brightest pixel of a box says where it was cut, and a repair would
    take the particle away before the box was ever cut.
    """
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    image = (100.0 + 20.0 * np.sin(2 * np.pi * cols / 40.0)
             + 10.0 * np.cos(2 * np.pi * rows / 33.0)
             + rng.normal(0.0, 3.0, SHAPE))
    image += 400.0 * np.exp(-(((rows - BLOB[0]) ** 2
                               + (cols - BLOB[1]) ** 2)
                              / (2 * BLOB_SIGMA ** 2)))

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(image.astype(np.float32))
        mrc.voxel_size = PIXEL_SIZE


class TestReextractParticles(BaseTest):
    """ The same boxes cut again. The input is a set of particles, and where a
    box is cut follows from its coordinate, from its shift, or from both.
    """

    @classmethod
    def setUpClass(cls):
        if mrcfile is None:
            raise unittest.SkipTest('needs mrcfile')

        cls.micDir = tempfile.mkdtemp(prefix='hermes_reextract_')

        for number in range(1, N_MICS + 1):
            writeBlobMicrograph(os.path.join(cls.micDir,
                                             'mic_%03d.mrc' % number),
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

        # A stack for the input particles to live in. A set of images declares
        # the edge of its particles by reading the file of the first of them, so
        # the file has to exist - even though these boxes are exactly the ones
        # being cut again, and nothing will read them a second time.
        cls.stackFn = os.path.join(cls.micDir, 'input_stack.mrcs')

        with mrcfile.new(cls.stackFn, overwrite=True) as mrc:
            mrc.set_data(np.zeros((len(SHIFTS), BOX, BOX), dtype=np.float32))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    # ------------------------------ FIXTURES ---------------------------------
    @classmethod
    def makeParticles(cls, sampling=PIXEL_SIZE, alignment=ALIGN_2D,
                      coordinates=True):
        """ A set of particles over the imported micrographs: each one carries
        the coordinate its box was cut at, the shift that has been refined on it
        since, and the pixels all of that is measured in.

        `sampling` is the point of the whole fixture - a set that came out of an
        extraction with a downsampling has coordinates in its own coarse pixels,
        and the micrographs they are cut from again are finer - and `coordinates`
        is the chain of pointers a real set has: particles to coordinates to
        micrographs, which is the only way this protocol learns what to read.
        """
        cls.setCounter += 1
        fn = cls.protImport._getPath('particles_%02d.sqlite' % cls.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = cls.protImport.outputMicrographs
        scale = PIXEL_SIZE / sampling  # micrograph pixels into pixels of the set
        parts = SetOfParticles(filename=fn)
        parts.setSamplingRate(sampling)
        parts.setAlignment(alignment)
        parts.setStreamState(Set.STREAM_CLOSED)

        if coordinates:
            coordsName = 'outputCoordinates%02d' % cls.setCounter
            coords = SetOfCoordinates(
                filename=cls.protImport._getPath('coords_%02d.sqlite'
                                                 % cls.setCounter),
                indexes=['_micId'])
            coords.setBoxSize(BOX)
            coords.setMicrographs(mics)
            coords.setStreamState(Set.STREAM_CLOSED)
            coords.enableAppend()

            for mic in mics:
                for x, y, _, _ in SHIFTS:
                    coordinate = Coordinate(x=int(round(x * scale)),
                                            y=int(round(y * scale)))
                    coordinate.setMicrograph(mic)
                    coords.append(coordinate)

            coords.write()
            # The pointer has to be the one that says "the output of that
            # protocol", as a protocol would make it, and not one to the object:
            # a set written to a file cannot carry a direct reference to another,
            # and the chain particles -> coordinates -> micrographs is exactly
            # what the extraction reads to know what to cut.
            setattr(cls.protImport, coordsName, coords)
            parts.setCoordinates(Pointer(value=cls.protImport,
                                         extended=coordsName))

        parts.enableAppend()

        for mic in mics:
            for index, (x, y, dx, dy) in enumerate(SHIFTS):
                particle = Particle()
                particle.setLocation(index + 1, cls.stackFn)
                coordinate = Coordinate()
                coordinate.setMicrograph(mic)
                coordinate.setX(int(round(x * scale)))
                coordinate.setY(int(round(y * scale)))
                particle.setCoordinate(coordinate)
                particle.setMicId(mic.getObjId())
                transform = Transform()
                transform.setShifts(dx * scale, dy * scale, 0.0)
                particle.setTransform(transform)
                parts.append(particle)

        parts.write()
        setattr(cls.protImport, 'outputParticles%02d' % cls.setCounter, parts)
        cls.proj.mapper.store(cls.protImport)
        cls.proj.mapper.commit()

        return parts

    def runExtraction(self, particles, **kwargs):
        params = {'inputCoordinates': particles,
                  'boxSize': BOX,
                  'doRemoveDust': False,
                  'doInvert': False,
                  'micrographsPerBlock': 2,
                  'numberOfThreads': 4,
                  'streamingSleepOnWait': 1}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtExtractParticles, **params)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('the extraction of the particles failed: %s'
                      % prot.getStatusMessage())

        return prot

    # ------------------------------ MEASUREMENT ------------------------------
    def centres(self, particles):
        """ Where inside each box the planted particle is, by item id.

        The brightest pixel of a box cut around the particle is its centre; a box
        cut somewhere else has the particle off it by exactly that much.
        """
        centres = {}

        for particle in particles:
            index, stack = particle.getLocation()

            with mrcfile.open(stack) as mrc:
                data = np.array(mrc.data)

            box = data[index - 1] if data.ndim == 3 else data
            centres[particle.getObjId()] = tuple(
                int(v) for v in np.unravel_index(np.argmax(box), box.shape))

            # The box has to be big enough for the answer to mean anything.
            self.assertGreater(box.shape[-1], 4)

        return centres

    def expectedCentres(self, inputSet, boxSize, sampling, applyShifts):
        """ Where the planted particle must be inside each output box.

        Written from what the input set itself declares about every particle -
        its coordinate, its shift, the pixels of both - and from nothing else:
        the position the box is cut at is their sum when the shifts are applied
        and the coordinate when they are not, and the particle then sits inside
        the box as far from its centre as the cut was from the particle.
        """
        scale = PIXEL_SIZE / sampling
        blob = (int(BLOB[0] * scale), int(BLOB[1] * scale))
        centres = {}

        for particle in inputSet:
            x, y = particle.getCoordinate().getPosition()

            if applyShifts:
                dx, dy, _ = particle.getTransform().getShifts()
                cut = (xmippRound(x + dx), xmippRound(y + dy))
            else:
                cut = (x, y)

            centres[particle.getObjId()] = (blob[0] - cut[1] - firstIndex(boxSize),
                                            blob[1] - cut[0] - firstIndex(boxSize))

        return centres

    # -------------------------------- TESTS ----------------------------------
    def test_cut_at_the_coordinates_and_keep_the_shifts(self):
        """ The default: the same particles, different pixels. """
        particles = self.makeParticles()
        prot = self.runExtraction(particles)
        output = prot.outputParticles

        self.assertEqual(output.getSize(), len(SHIFTS) * N_MICS)
        self.assertEqual(self.centres(output),
                         self.expectedCentres(particles, BOX,
                                              prot.getOutputSampling(), False))
        self.assertAlmostEqual(output.getSamplingRate(), PIXEL_SIZE, places=6)
        self.assertEqual(output.getAlignment(), ALIGN_2D,
                         'the particles kept their angles, so the set still '
                         'has an alignment to declare')

        self.assertEqual({p.getObjId() for p in output},
                         {p.getObjId() for p in particles},
                         'an output particle carries the number the input knows '
                         'it by, so that a protocol downstream can find the one '
                         'it was made from')

        # Cloned because the iteration of a set refills one object on every row:
        # a dict built out of it would be nine references to the last particle.
        byId = {p.getObjId(): p.clone() for p in output}
        # The second particle of the first micrograph: coordinate 54, shift 6.4.
        particle = byId[2]
        self.assertEqual(particle.getCoordinate().getPosition(), (54, 48))
        self.assertAlmostEqual(particle.getTransform().getShifts()[0], 6.4,
                               places=6)
        self.assertTrue(prot.getRelations(),
                        'the output is a transform of the input set')

    def test_cut_at_the_coordinate_plus_the_shift(self):
        particles = self.makeParticles()
        prot = self.runExtraction(particles, applyShifts=True)
        output = prot.outputParticles

        self.assertEqual(self.centres(output),
                         self.expectedCentres(particles, BOX,
                                              prot.getOutputSampling(), True))
        # Every box is now centred on the particle that was planted there, which
        # is the whole point and is not what the box of the coordinate was.
        self.assertEqual(set(self.centres(output).values()),
                         {(-firstIndex(BOX), -firstIndex(BOX))})

    def test_the_coordinate_and_the_shift_still_add_up(self):
        """ Applying a shift moves the box to the nearest pixel of the
        micrograph and leaves the rest of it in the particle, so that the
        coordinate and the shift go on saying where the particle is and the next
        extraction can do the same again without losing anything on the way.
        """
        prot = self.runExtraction(self.makeParticles(), applyShifts=True)
        byId = {p.getObjId(): p.clone() for p in prot.outputParticles}

        for mic in range(N_MICS):
            # The second particle of every micrograph: coordinate 54 and a shift
            # of 6.4, which is 0.4 of a pixel more than the box can be moved by.
            particle = byId[mic * len(SHIFTS) + 2]
            x, y = particle.getCoordinate().getPosition()
            dx, dy, _ = particle.getTransform().getShifts()

            self.assertEqual((x, y), (60, 48))
            self.assertAlmostEqual(dx, 0.4, places=6)
            self.assertAlmostEqual(dy, 0.0, places=6)
            self.assertAlmostEqual(x + dx, 60.4, places=6)

    def test_the_pixels_of_the_input_are_its_own(self):
        """ A set sampled twice as coarse as the micrographs says where its
        particles are in its own pixels, and they have to be read back in the
        finer ones: the boxes land on the same particle all the same.
        """
        particles = self.makeParticles(sampling=PIXEL_SIZE * 2)
        prot = self.runExtraction(particles, applyShifts=True,
                                  doDownsample=True, downFactor=2.0)
        output = prot.outputParticles

        self.assertAlmostEqual(prot.getOutputSampling(), PIXEL_SIZE * 2,
                               places=6)
        self.assertEqual(self.centres(output),
                         self.expectedCentres(particles, prot.getExtractBoxSize(),
                                              prot.getOutputSampling(), True))

    def test_minus_one_is_the_box_the_particles_have(self):
        """ The edge of the output is the edge of the input, as a physical size:
        a set of coarse particles re-cut on coarse pixels keeps its edge in
        pixels, and a set of coarse particles re-cut on fine ones doubles it.
        """
        prot = self.runExtraction(self.makeParticles(), boxSize=-1)
        index, stack = prot.outputParticles.getFirstItem().getLocation()

        with mrcfile.open(stack) as mrc:
            data = np.array(mrc.data)

        self.assertEqual(data.shape[-2:], (BOX, BOX))

        coarse = self.runExtraction(self.makeParticles(sampling=PIXEL_SIZE * 2),
                                    boxSize=-1, doDownsample=True,
                                    downFactor=2.0)
        self.assertEqual(coarse.getExtractBoxSize(), BOX,
                         'the same physical box, in the pixels of the output')
        self.assertAlmostEqual(coarse.getOutputSampling(), PIXEL_SIZE * 2,
                               places=6)

    def test_it_refuses_particles_without_micrographs(self):
        """ A set of particles that does not point at the coordinates it came
        from has nothing to say about which images to cut, and guessing would
        mean cutting boxes out of someone else's micrographs.
        """
        prot = self.newProtocol(HermesProtExtractParticles,
                                inputCoordinates=self.makeParticles(
                                    coordinates=False),
                                boxSize=BOX)
        self.assertTrue(prot.validate(),
                        'the run has to be refused, not left to find out')

    def test_it_refuses_shifts_it_cannot_interpret(self):
        """ A shift is a distance in pixels of something, and a set aligned in
        3D does not say what that something is.
        """
        prot = self.newProtocol(HermesProtExtractParticles,
                                inputCoordinates=self.makeParticles(
                                    alignment=ALIGN_3D),
                                boxSize=BOX, applyShifts=True)
        self.assertTrue(prot.validate())


if __name__ == '__main__':
    unittest.main()
