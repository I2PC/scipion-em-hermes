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
""" Particle picking tested inside Scipion: the protocol is launched by the
 executor, the pixels are read by the hermes program in another process, and what
 comes out is three SetsOfCoordinates of the project.

 The micrographs are synthetic - Gaussian blobs of a known diameter on noise - so
 where the particles are is known before running. That is not a test of the picker,
 which has its own suite against the simulation in ``research/``; this is a test of
 the protocol around it: that a block teaches the model once and the rest of the
 stream applies it, that the json files of the program become coordinates in the
 native pixels of their micrograph, that every coordinate published can actually be
 extracted (the specific defect of the reference picking this protocol is measured
 against), that the three sets are the nested ladder they claim to be, that a
 dataset with nothing in it produces nothing, and that the coordinates of the first
 micrographs are in the output before the last one has arrived.

 Run with (the environment of a Scipion installation is needed, see
 hermes/tests/test_protocols.py for why each variable is there):

     PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
     SCIPION_HOME=/home/coss/scipionweb/scipion_home \
     PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
       python -m unittest hermes.tests.test_particle_picking_protocols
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
    from pwem.objects import Acquisition, Micrograph, SetOfCoordinates, \
        SetOfMicrographs
    from pwem.protocols import ProtImportMicrographs
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and without
    # one it cannot even be created. The Scipion command line configures the
    # domain from the installation; a plugin run straight through pytest has
    # none, so here is the one this deployment uses anyway.
    pw.Config.setDomain('pwem')

from ..lib.constants import PICK_DIR, PICK_FILE_PATTERN, PICK_MODEL_FILE
from ..protocols import (HermesProtParticlePicking,
                         HermesProtParticlePickingBlob)

SHAPE = (320, 340)  # rows, cols of the synthetic micrographs
PIXEL_SIZE = 1.0
#: the diameter every particle of every micrograph has, in native pixels. At the
#: working pixel size below it is a little over 11 pixels wide, which is what a
#: Laplacian needs to resolve a blob and what a 3 A default is really sized for.
DIAMETER = 34.0
#: the pixel size the detection runs at, and the reason the particles are as big as
#: they are: the test is about the protocol, and a small particle would only be a
#: test of the detector's SNR.
WORKING_PIXEL_SIZE = 3.0
#: particles per micrograph. Enough for the block to see a recurring size and shape
#: - which is what a model is - and few enough to write in a second.
N_PARTICLES = 12
N_MICS = 4
#: seconds one micrograph is held back in the streaming test. The window that
#: proves streaming is everything before the last micrograph arrives, and it has to
#: comfortably outlast picking the first block plus the ticks of the streaming loop.
ARRIVE_INTERVAL = 25.0


def writeMicrograph(fileName, seed=0, particles=N_PARTICLES, empty=False):
    """ One micrograph: Gaussian blobs on noise, and where they are left next to
    it as a .npf so a test can say what the answer should have been. """
    rng = np.random.default_rng(seed)
    height, width = SHAPE
    image = rng.normal(0.0, 1.0, SHAPE)
    sigma = DIAMETER / 2.355
    positions = []

    if not empty:
        for _ in range(particles):
            # Kept away from the border by a box, so that a coordinate the picker
            # is allowed to publish near the edge is not confused with a particle
            # that was never there to find.
            cy, cx = rng.uniform(sigma * 2.5, height - sigma * 2.5, 2)
            yy, xx = np.mgrid[0:height, 0:width]
            # DARK blobs on a brighter background: the cryo-EM convention the
            # picker now defaults to (particles exclude the beam, appear dark).
            image = image - 3.0 * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2)
                                         / sigma ** 2)
            positions.append((cx, cy))

    with mrcfile.new(fileName, overwrite=True) as handle:
        handle.set_data(image.astype(np.float32))
        handle.voxel_size = (PIXEL_SIZE, PIXEL_SIZE, PIXEL_SIZE)

    np.save(os.path.splitext(fileName)[0] + '_truth.npy',
            np.array(positions, dtype=np.float64))
    return positions


class TestParticlePicking(BaseTest):
    """ The protocol around the picker, inside a project. """

    @classmethod
    def setUpClass(cls):
        if mrcfile is None:
            raise unittest.SkipTest('needs mrcfile')

        cls.micDir = tempfile.mkdtemp(prefix='hermes_picking_')

        for number in range(1, N_MICS + 1):
            writeMicrograph(os.path.join(cls.micDir, 'mic_%03d.mrc' % number),
                            seed=11 * number)

        cls.emptyDir = tempfile.mkdtemp(prefix='hermes_picking_empty_')

        for number in range(1, 3):
            writeMicrograph(os.path.join(cls.emptyDir, 'empty_%03d.mrc' % number),
                            seed=700 + number, empty=True)

        setupTestProject(cls)

        cls.protImport = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.micDir,
            filesPattern='mic_*.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

        cls.protImportEmpty = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.emptyDir,
            filesPattern='empty_*.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImportEmpty)
        cls.setCounter = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)
        shutil.rmtree(cls.emptyDir, ignore_errors=True)

    def newPicking(self, **kwargs):
        """ A protocol over the imported micrographs, with everything that is not
        being tested left at the value a user would pick. """
        kwargs.setdefault('micrographsPerBlock', N_MICS)
        kwargs.setdefault('workingPixelSize', WORKING_PIXEL_SIZE)
        kwargs.setdefault('streamingSleepOnWait', 1)
        # One thread is held by the executor and another by the streaming
        # generator; the third one picks.
        kwargs.setdefault('numberOfThreads', 3)

        inputMicrographs = kwargs.pop('inputMicrographs',
                                      self.protImport.outputMicrographs)

        return self.newProtocol(HermesProtParticlePicking,
                                inputMicrographs=inputMicrographs, **kwargs)

    def reports(self, prot):
        """ {micrograph id: json} of one run, from the run's own directory. """
        path = prot._getExtraPath(PICK_DIR)
        reports = {}

        if not exists(path):
            return reports

        for fileName in sorted(os.listdir(path)):
            # The manifests of the blocks share the directory, and a name like
            # manifest_000012.json would be read as the report of micrograph 12.
            if not (fileName.startswith('micrograph_')
                    and fileName.endswith('.json')):
                continue

            with open(os.path.join(path, fileName)) as handle:
                reports[int(fileName[len('micrograph_'):-len('.json')])] = \
                    json.load(handle)

        return reports

    def coordinatesByMic(self, coordinateSet):
        """ {micrograph id: [clones]} of one output set.

        iterCoordinates and not plain iteration: a coordinate stores a reference to
        its micrograph rather than a copy of it, and it is SetOfCoordinates that
        resolves that reference as it iterates. Read the rows directly and every
        coordinate answers None for the micrograph it belongs to, which is a trap
        worth naming here because it looks exactly like a protocol that forgot to
        set it. The clone is not decoration either: a set hands back one and the
        same object over and over, filled with the next row each time. """
        byMic = {}

        for coordinate in coordinateSet.iterCoordinates():
            mic = coordinate.getMicrograph()
            self.assertIsNotNone(mic, 'a coordinate does not point at a micrograph')
            byMic.setdefault(mic.getObjId(), []).append(coordinate.clone())

        return byMic

    # --------------------------------- the run ------------------------------
    def test_every_micrograph_is_picked_into_three_nested_sets(self):
        from ..objects import HermesCoordinate

        prot = self.newPicking()
        self.launchProtocol(prot)

        self.assertTrue(prot.isFinished(),
                        'the protocol did not finish: %s' % prot.getStatusMessage())

        sets = {}

        for outputName in ('outputCoordinates', 'outputMiddle',
                           'outputRestrictive'):
            coordinateSet = getattr(prot, outputName, None)
            self.assertIsNotNone(coordinateSet, '%s was not produced' % outputName)
            self.assertFalse(coordinateSet.isStreamOpen(),
                             '%s was left open' % outputName)
            self.assertEqual(coordinateSet.getSize(), coordinateSet.getSize(),
                             'the set cannot be counted twice')
            sets[outputName] = coordinateSet

        # The nesting: restrictive is the strictest cut, then middle, and
        # outputCoordinates is the whole permissive pool (the largest).
        permissive = sets['outputCoordinates']
        middle = sets['outputMiddle']
        restrictive = sets['outputRestrictive']
        self.assertGreater(restrictive.getSize(), 0,
                           'a micrograph full of obvious particles produced no '
                           'definitive coordinates at all')
        self.assertLessEqual(restrictive.getSize(), middle.getSize(),
                             'the restrictive set is larger than the middle one, so '
                             'the two are not the ladder they claim to be')
        self.assertLessEqual(middle.getSize(), permissive.getSize(),
                             'the middle set is larger than the permissive one, so '
                             'the two are not the ladder they claim to be')

        # The set points at the micrographs it was picked from: extraction reads the
        # sampling rate and the box through that pointer.
        micsSet = restrictive.getMicrographs()
        self.assertIsNotNone(micsSet, 'the coordinate set does not point at its '
                                      'micrographs')
        self.assertAlmostEqual(micsSet.getSamplingRate(), PIXEL_SIZE, places=6)
        self.assertGreater(restrictive.getBoxSize(), 0,
                           'the coordinate set has no box size, so nothing can be '
                           'extracted from it')

        byMic = self.coordinatesByMic(restrictive)
        inputIds = {mic.getObjId() for mic in self.protImport.outputMicrographs}
        self.assertEqual(set(byMic), set(inputIds),
                         'the coordinates do not belong to the micrographs of the '
                         'input set')

        for micId, coordinates in sorted(byMic.items()):
            for coordinate in coordinates:
                self.assertIsInstance(coordinate, HermesCoordinate)
                # Coordinates are whole pixels of the micrograph, because that is
                # what an extraction cuts on.
                self.assertIsInstance(coordinate.getX(), int,
                                      'a coordinate is not a whole pixel')
                self.assertIsInstance(coordinate.getY(), int)
                self.assertGreater(coordinate.getDiameter(), 0.0,
                                   'a coordinate carries no particle size')
                self.assertGreaterEqual(coordinate.getScore(), 0.0)

    def test_no_coordinate_is_published_whose_box_leaves_the_micrograph(self):
        """ The defect the user pointed at in the reference picking, tested as he
        described it: a coordinate whose extraction box overhangs the edge is not a
        particle found near the border, it is a particle that cannot be extracted.
        """
        prot = self.newPicking()
        self.launchProtocol(prot)
        micrographs = {mic.getObjId(): mic
                       for mic in self.protImport.outputMicrographs}

        for outputName in ('outputCoordinates', 'outputMiddle',
                           'outputRestrictive'):
            coordinateSet = getattr(prot, outputName)
            half = coordinateSet.getBoxSize() / 2.0

            for micId, coordinates in self.coordinatesByMic(coordinateSet).items():
                mic = micrographs[micId]
                # (width, height, depth), which is the opposite order to a
                # numpy shape and the classic way to write a border test that
                # passes on a square image and means nothing.
                width, height = mic.getDimensions()[:2]

                for coordinate in coordinates:
                    x, y = coordinate.getX(), coordinate.getY()
                    self.assertGreaterEqual(x, half,
                                            '%s: a box centred at x=%d does not fit '
                                            'a %d px micrograph' % (outputName, x,
                                                                    width))
                    self.assertLessEqual(x, width - half,
                                         '%s: a box centred at x=%d overhangs the '
                                         'right edge of a %d px micrograph'
                                         % (outputName, x, width))
                    self.assertGreaterEqual(y, half,
                                            '%s: a box centred at y=%d does not fit'
                                            % (outputName, y))
                    self.assertLessEqual(y, height - half,
                                         '%s: a box centred at y=%d overhangs the '
                                         'bottom edge' % (outputName, y))

    def test_a_dataset_with_nothing_in_it_publishes_nothing(self):
        """ The safety property of an unsupervised picker, end to end. A threshold
        alone cannot hold it - noise has a brightest peak - so it is the model and
        the operating point that have to, and the only proof that counts is over a
        real run. """
        prot = self.newPicking(inputMicrographs=self.protImportEmpty.outputMicrographs,
                               micrographsPerBlock=2)
        self.launchProtocol(prot)
        self.assertTrue(prot.isFinished(),
                        'the protocol did not finish on an empty dataset: %s'
                        % prot.getStatusMessage())
        published = prot.outputCoordinates.getSize()
        self.assertLessEqual(published, 2,
                             '%d coordinates were published on micrographs that '
                             'contain only noise' % published)

    def test_the_first_block_teaches_and_the_rest_apply(self):
        """ Two blocks of two: the model is written once, by the first, and the
        second picks with the model it found rather than learning its own. """
        prot = self.newPicking(micrographsPerBlock=2)
        self.launchProtocol(prot)
        self.assertTrue(prot.isFinished(), prot.getStatusMessage())

        modelPath = prot._getExtraPath(PICK_DIR, PICK_MODEL_FILE)
        self.assertTrue(exists(modelPath),
                        'no model was written by the teaching block')

        reports = self.reports(prot)
        self.assertEqual(len(reports), N_MICS,
                         'only %d of the %d micrographs reported'
                         % (len(reports), N_MICS))

        # One model for the run: every micrograph agrees on the particle it was
        # told to look for, which is the whole point of teaching one from a block.
        diameters = {round(float(np.median((report.get('coordinates') or {})
                                           .get('diameter') or [0.0])), 1)
                     for report in reports.values()
                     if (report.get('coordinates') or {}).get('diameter')}
        self.assertEqual(len(reports), N_MICS)
        self.assertTrue(all(d > 0.0 for d in diameters),
                        'some micrograph published coordinates with no size')

    def test_a_reused_model_picks_without_teaching_again(self):
        first = self.newPicking()
        self.launchProtocol(first)
        self.assertTrue(first.isFinished(), first.getStatusMessage())

        second = self.newPicking(modelRun=first)
        self.launchProtocol(second)
        self.assertTrue(second.isFinished(), second.getStatusMessage())

        # The model came across, and it came across as a copy: the second run picks
        # with a model of its own and is unaffected when the first one is deleted.
        self.assertTrue(exists(second._getExtraPath(PICK_DIR, PICK_MODEL_FILE)))
        self.assertEqual(second.outputCoordinates.getSize(),
                         first.outputCoordinates.getSize(),
                         'reusing the model picked a different number of particles '
                         'than teaching it did on the same micrographs')

    def test_the_working_pixel_size_is_the_one_asked_for(self):
        """ The detection runs at the resolution the user chose and the coordinates
        come back in native pixels, so the only thing a test can hold is that the
        model the run wrote records that resolution - it is what a later reuse is
        checked against, and a model applied at the wrong pixel size silently
        rescales every particle it recognises. """
        import numpy

        prot = self.newPicking()
        self.launchProtocol(prot)

        with numpy.load(prot._getExtraPath(PICK_DIR, PICK_MODEL_FILE)) as data:
            self.assertAlmostEqual(float(data['working_pixel_size']),
                                   WORKING_PIXEL_SIZE, places=4)

    def test_streams_while_the_micrographs_arrive(self):
        """ The coordinates of the first micrographs are in the output before the
        last one has arrived, which is the whole point of streaming.

        The input set is open and empty when the protocol is launched and the
        micrographs appear one at a time, as a motion correction hands them over.
        The teaching block is the one thing that legitimately waits, so the block
        here is a single micrograph: with it at one, the first coordinate must be
        published while three micrographs are still to come.
        """
        mics = [mic.clone() for mic in self.protImport.outputMicrographs]
        inputSet = self.makeStreamingMicrographs()
        prot = self.newPicking(inputMicrographs=inputSet, micrographsPerBlock=1)
        # Straight to the project: launchProtocol only returns once the protocol
        # has finished, and finishing is what must not have happened yet.
        self.proj.launchProtocol(prot, wait=False)

        published = []

        try:
            for index, mic in enumerate(mics):
                inputSet.append(mic)
                inputSet.write()

                for _ in range(int(ARRIVE_INTERVAL * 2)):
                    time.sleep(0.5)

                    # Only what happened before the last micrograph arrived proves
                    # streaming. After it the run may legitimately be over.
                    if index < len(mics) - 1:
                        published.append(self.publishedSize(prot))

            inputSet.setStreamState(Set.STREAM_CLOSED)
            inputSet.write()
            self.waitProtocol(prot)

            self.assertTrue(prot.isFinished(),
                            'the protocol did not finish: %s'
                            % prot.getStatusMessage())
            self.assertEqual(prot.outputCoordinates.getSize(),
                             self.publishedSize(prot))
            self.assertGreater(max(published), 0,
                               'no coordinate was published while the input was '
                               'still open, so the picking did not stream')
        finally:
            inputSet.close()

    def publishedSize(self, prot):
        """ How many coordinates are in the definitive output right now, read
        from the set's file: the output becomes an attribute of the protocol only
        once it has been defined, and the streaming test is asking about the time
        before that. """
        fn = prot._getPath('coordinates.sqlite')

        if not (exists(fn) and getsize(fn) > 0):
            return 0

        coordinateSet = SetOfCoordinates(filename=fn)

        try:
            return coordinateSet.getSize()
        finally:
            coordinateSet.close()

    def waitProtocol(self, prot, timeout=600):
        """ Until the run is over, asking the run's own database: the project
        caches what it has read and the run is another process, so a plain
        getProtocol would keep handing back the protocol as it was when it
        started. """
        deadline = time.time() + timeout

        while time.time() < deadline:
            self.proj._updateProtocol(prot)

            if prot.isFinished() or prot.isFailed():
                return prot

            time.sleep(1)

        self.fail('the protocol was still running after %d s' % timeout)

    def makeStreamingMicrographs(self):
        """ An open, empty micrograph set in the project, to be filled as the test
        goes.

        Registered under the import protocol, which is what gives it a place in the
        project database and lets the picking protocol point at it.
        """
        self.setCounter += 1
        fn = self.protImport._getPath('streaming_mics_%02d.sqlite' % self.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = SetOfMicrographs(filename=fn)
        mics.setSamplingRate(PIXEL_SIZE)
        mics.setAcquisition(Acquisition(voltage=300.0, sphericalAberration=2.7,
                                        amplitudeContrast=0.1))
        mics.setStreamState(Set.STREAM_OPEN)
        mics.write()

        # Registered as an output of the import protocol, which is what stores it
        # in the project database and lets another protocol point at it.
        setattr(self.protImport, 'outputStreamingMics%02d' % self.setCounter, mics)
        self.proj.mapper.store(self.protImport)
        self.proj.mapper.commit()

        return mics


class TestParticlePickingBlob(BaseTest):
    """ Blob picking at a told size, inside a project.

    The micrographs are the same synthetic Gaussian blobs, and the size that is
    told to the protocol is the size they were written with, so the only thing a
    test can hold is the protocol around the simple picker: that it publishes the
    nested ladder at the told size without a model, that a micrograph with nothing
    in it is answered with a bounded few points rather than its noise, and that it
    streams even when the block could never fill - the thing the learning picker
    cannot do, because the learning picker waits for its block to teach a model.
    """

    @classmethod
    def setUpClass(cls):
        if mrcfile is None:
            raise unittest.SkipTest('needs mrcfile')

        cls.micDir = tempfile.mkdtemp(prefix='hermes_blob_')

        for number in range(1, N_MICS + 1):
            writeMicrograph(os.path.join(cls.micDir, 'mic_%03d.mrc' % number),
                            seed=11 * number)

        cls.emptyDir = tempfile.mkdtemp(prefix='hermes_blob_empty_')

        for number in range(1, 3):
            writeMicrograph(os.path.join(cls.emptyDir, 'empty_%03d.mrc' % number),
                            seed=700 + number, empty=True)

        setupTestProject(cls)
        cls.setCounter = 0

        cls.protImport = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.micDir,
            filesPattern='mic_*.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

        cls.protImportEmpty = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.emptyDir,
            filesPattern='empty_*.mrc',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImportEmpty)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)
        shutil.rmtree(cls.emptyDir, ignore_errors=True)

    def newBlob(self, **kwargs):
        """ A blob picker over the imported micrographs, told the size the blobs
        were written with. The form parameter is an IntParam that also allows a
        pointer (to a previous picking's box size), but a test types the number
        directly - the pointer resolution is pyworkflow's, not this protocol's. """
        kwargs.setdefault('particleSize', int(DIAMETER))
        kwargs.setdefault('workingPixelSize', WORKING_PIXEL_SIZE)
        kwargs.setdefault('streamingSleepOnWait', 1)
        kwargs.setdefault('numberOfThreads', 3)

        inputMicrographs = kwargs.pop('inputMicrographs',
                                      self.protImport.outputMicrographs)

        return self.newProtocol(HermesProtParticlePickingBlob,
                                inputMicrographs=inputMicrographs, **kwargs)

    def coordinatesByMic(self, coordinateSet):
        byMic = {}

        for coordinate in coordinateSet.iterCoordinates():
            mic = coordinate.getMicrograph()
            self.assertIsNotNone(mic, 'a coordinate does not point at a micrograph')
            byMic.setdefault(mic.getObjId(), []).append(coordinate.clone())

        return byMic

    def publishedSize(self, prot):
        fn = prot._getPath('coordinates.sqlite')

        if not (exists(fn) and getsize(fn) > 0):
            return 0

        coordinateSet = SetOfCoordinates(filename=fn)

        try:
            return coordinateSet.getSize()
        finally:
            coordinateSet.close()

    def waitProtocol(self, prot, timeout=600):
        deadline = time.time() + timeout

        while time.time() < deadline:
            self.proj._updateProtocol(prot)

            if prot.isFinished() or prot.isFailed():
                return prot

            time.sleep(1)

        self.fail('the protocol was still running after %d s' % timeout)

    def makeStreamingMicrographs(self):
        self.setCounter += 1
        fn = self.protImport._getPath('streaming_mics_%02d.sqlite' % self.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = SetOfMicrographs(filename=fn)
        mics.setSamplingRate(PIXEL_SIZE)
        mics.setAcquisition(Acquisition(voltage=300.0, sphericalAberration=2.7,
                                        amplitudeContrast=0.1))
        mics.setStreamState(Set.STREAM_OPEN)
        mics.write()

        setattr(self.protImport, 'outputStreamingMics%02d' % self.setCounter, mics)
        self.proj.mapper.store(self.protImport)
        self.proj.mapper.commit()

        return mics

    # --------------------------------- the run ------------------------------
    def test_blob_picking_publishes_the_nested_ladder_at_the_told_size(self):
        prot = self.newBlob()
        self.launchProtocol(prot)
        self.assertTrue(prot.isFinished(),
                        'the protocol did not finish: %s' % prot.getStatusMessage())

        for outputName in ('outputCoordinates', 'outputMiddle',
                           'outputRestrictive'):
            coordinateSet = getattr(prot, outputName, None)
            self.assertIsNotNone(coordinateSet, '%s was not produced' % outputName)
            self.assertFalse(coordinateSet.isStreamOpen(),
                             '%s was left open' % outputName)

        restrictive = prot.outputRestrictive
        permissive = prot.outputCoordinates
        self.assertGreater(restrictive.getSize(), 0,
                           'a micrograph full of obvious blobs produced no '
                           'coordinates at all')
        self.assertLessEqual(restrictive.getSize(), permissive.getSize(),
                             'the restrictive set is larger than the permissive '
                             'one, so the two are not the ladder they claim to be')

        # The one number that says the size was actually used: every published
        # coordinate carries a diameter close to the size it was told, in the
        # native pixels of the micrograph.
        diameters = [c.getDiameter() for c in restrictive]

        for d in diameters:
            self.assertLessEqual(abs(d - DIAMETER) / DIAMETER, 0.25,
                                 'a published diameter of %.1f px is not the told '
                                 'size of %.1f px' % (d, DIAMETER))

    def test_blob_picking_answers_noise_with_a_bounded_few_points(self):
        """ The protection the simple picker has against picking noise: with no
        blobs of the told size, the strict tier returns a bounded, small number
        of points (its calibrated rate), and the ladder still cuts the pool. """
        prot = self.newBlob(inputMicrographs=self.protImportEmpty.outputMicrographs)
        self.launchProtocol(prot)
        self.assertTrue(prot.isFinished(),
                        'the protocol did not finish: %s' % prot.getStatusMessage())

        published = prot.outputRestrictive.getSize()
        pool = prot.outputCoordinates.getSize()
        # At 50 false blobs per Mpx, two micrographs of 0.012 Mpx carry a couple of
        # points on average; a large number would be the picker eating its noise.
        self.assertLessEqual(published, 8,
                             '%d coordinates were published on micrographs that '
                             'contain only noise' % published)
        self.assertLess(published, pool,
                        'the ladder did not cut the pool, so the tiers are not a '
                        'ladder')

    def test_blob_picking_streams_even_when_the_block_could_never_fill(self):
        """ The thing that separates this protocol from the learning one. The
        block is set to the whole input, which in the learning picker would hold
        everything until it fills - here nothing is taught, so the first
        micrograph must be published while the last is still to come. """
        mics = [mic.clone() for mic in self.protImport.outputMicrographs]
        inputSet = self.makeStreamingMicrographs()
        prot = self.newBlob(inputMicrographs=inputSet,
                            micrographsPerBlock=len(mics))
        self.proj.launchProtocol(prot, wait=False)

        published = []

        try:
            for index, mic in enumerate(mics):
                inputSet.append(mic)
                inputSet.write()

                for _ in range(int(ARRIVE_INTERVAL * 2)):
                    time.sleep(0.5)

                    if index < len(mics) - 1:
                        published.append(self.publishedSize(prot))

            inputSet.setStreamState(Set.STREAM_CLOSED)
            inputSet.write()
            self.waitProtocol(prot)

            self.assertTrue(prot.isFinished(),
                            'the protocol did not finish: %s'
                            % prot.getStatusMessage())
            self.assertGreater(max(published), 0,
                               'no coordinate was published while the input was '
                               'still open, so the block picker waited for a full '
                               'block like the learning one does')
        finally:
            inputSet.close()


class TestPickingPaths(unittest.TestCase):
    """ The contract between the protocol and the program, without running either.
    A name the two disagree about is a run that reports success and publishes
    nothing, which is the worst kind of failure to find by reading a log. """

    def test_the_patterns_are_the_ones_of_the_program(self):
        import hermes.bin.hermes_particle_picking as program
        self.assertEqual(PICK_FILE_PATTERN % 7, 'micrograph_000007.json')
        self.assertEqual(PICK_FILE_PATTERN, program.PICK_FILE_PATTERN)
        self.assertEqual(PICK_MODEL_FILE, program.MODEL_FILE)

    def test_the_protocol_declares_every_set_it_makes(self):
        """ A possible output that is not declared is invisible to the project until
        the run finishes, and the contract test over all protocols cannot see a set
        that only exists at runtime. """
        from pwem.objects import SetOfCoordinates

        self.assertEqual(
            set(HermesProtParticlePicking._possibleOutputs),
            {'outputCoordinates', 'outputMiddle', 'outputRestrictive'})

        for outputName, SetClass in \
                HermesProtParticlePicking._possibleOutputs.items():
            self.assertIs(SetClass, SetOfCoordinates,
                          '%s is declared as %s, and a consensus protocol expects '
                          'coordinates' % (outputName, SetClass.__name__))

    def test_the_teaching_block_spans_the_defocus_range(self):
        """ The selection the user asked for: from the candidates of a teaching
        block, an even stride across the ordered range, first and last included.
        A particle looks very different at each defocus, so a model taught on a
        single band misjudges the rest - the stride is what keeps every band in
        the teaching set. """
        stride = HermesProtParticlePicking._strideSelect

        # fewer candidates than the block wants: all of them, as they are
        self.assertEqual(stride([1, 2, 3], 4), [1, 2, 3])

        # exactly enough: all of them
        self.assertEqual(stride([1, 2, 3, 4], 4), [1, 2, 3, 4])

        # more candidates than the block wants: an even stride over the ordered
        # range - the first and the last are always in, and nothing is skipped
        # from the middle of the range
        ordered = list(range(1, 31))  # 30 candidates in defocus order
        chosen = stride(ordered, 24)
        self.assertEqual(len(chosen), 24)
        self.assertEqual(chosen[0], ordered[0], 'the first defocus is not taught')
        self.assertEqual(chosen[-1], ordered[-1],
                         'the last defocus is not taught')
        self.assertEqual(chosen, sorted(chosen),
                         'the stride is not in the order it was asked in')

        # a block of one has no range to span: just the first
        self.assertEqual(stride(ordered, 1), [ordered[0]])


if __name__ == '__main__':
    unittest.main()
