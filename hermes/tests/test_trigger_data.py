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
""" The trigger data protocol, tested at two levels.

 The logic - when an output is released, when it is a streaming set and when
 it is a closed one, how a Continue takes back what was published, how the
 stop signal goes between two runs - is tested with fakes: a fake input that
 can open and close its stream at will, and fake outputs that record what they
 are told. A real set of images in a real project is used for the three output
 modes, where what must come out is known before running.

 Run with the environment of a Scipion installation for the integration part;
 see hermes/tests/test_protocols.py for why each variable is there.
"""
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

try:
    import pyworkflow as pw
    from pyworkflow.object import Set
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import SetOfMovies
    from pwem.protocols import ProtImportMovies
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and without
    # one it cannot even be created. The Scipion command line configures the
    # domain from the installation; a plugin run straight through pytest has
    # none, so here is the one this deployment uses anyway - SCIPION_DOMAIN in
    # scipion.conf says pwem, and pwem is what defines SetOfMovies.
    pw.Config.setDomain('pwem')

from ..protocols import HermesProtTriggerData
from .test_dose_analysis import writeMovie

N_MOVIES = 5


# ------------------------------ FAKE OBJECTS ---------------------------------
class _FakeImage:
    def __init__(self, objId, creation='2026-09-17 08:00:00'):
        self._objId = objId
        self._creation = creation

    def clone(self):
        return _FakeImage(self._objId, self._creation)

    def getObjId(self):
        return self._objId

    def getObjCreation(self):
        return self._creation


class _FakeInputSet:
    def __init__(self, items, streamClosed=False):
        self._items = list(items)
        self._streamClosed = streamClosed
        self.closed = False
        self.whereCalls = []

    def loadAllProperties(self):
        pass

    def getUniqueValues(self, field, where=None):
        if field != 'id':
            raise AssertionError('Unexpected field: %s' % field)
        self.whereCalls.append(where)
        ids = sorted(item.getObjId() for item in self._items)

        if where:
            threshold = int(where.split('>')[1].strip())
            ids = [itemId for itemId in ids if itemId > threshold]

        return ids

    def iterItems(self, orderBy='id', direction='ASC', where=None, limit=None):
        items = sorted(self._items, key=lambda item: item.getObjId())

        if where and where.startswith('id IN'):
            idsStr = where[where.index('(') + 1:where.index(')')]
            wantedIds = {int(itemId.strip()) for itemId in idsStr.split(',')
                         if itemId.strip()}
            items = [item for item in items
                     if item.getObjId() in wantedIds]

        if direction == 'DESC':
            items = list(reversed(items))
        if limit is not None and limit > 0:
            items = items[:limit]

        return iter(items)

    def isStreamClosed(self):
        return self._streamClosed

    def close(self):
        self.closed = True


class _FakeOutputSet:
    STREAM_OPEN = Set.STREAM_OPEN

    def __init__(self, filename=None):
        self.ids = {1}
        self.appended = []
        self.streamState = None

    def loadAllProperties(self):
        pass

    def enableAppend(self):
        pass

    def setStreamState(self, state):
        self.streamState = state

    def copyInfo(self, inputs):
        pass

    def getSize(self):
        return len(self.ids)

    def getIdSet(self):
        return set(self.ids)

    def append(self, image):
        self.ids.add(image.getObjId())
        self.appended.append(image.getObjId())


class _RefreshRequiredTriggerOutput:
    """ An output that refuses to give its ids before it has been refreshed. """

    def __init__(self, ids):
        self.ids = set(ids)
        self.loaded = False

    def loadAllProperties(self):
        self.loaded = True

    def getIdSet(self):
        if not self.loaded:
            raise AssertionError(
                'A persisted output must be refreshed before reading its ids.')
        return set(self.ids)


# ------------------------------ LOGIC TESTS ----------------------------------
class TestTriggerData(BaseTest):
    """ The logic of the protocol, with a fake input that can open and close
    its stream at will and fake outputs that record what they are told.
    """

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def _newProtocol(self, **kwargs):
        params = {'outputSize': 2, 'allImages': True, 'splitImages': False,
                  'delay': 4}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtTriggerData, **params)
        prot.images = []
        prot.splitedImages = []
        prot.outputCount = 0
        prot.finished = False

        return prot

    def testNewInputIsFoundByTheWatermarkAndNotByTheFile(self):
        prot = self._newProtocol()
        image1 = _FakeImage(1)
        image2 = _FakeImage(2)
        inputSet = _FakeInputSet([image1, image2])

        prot.images = [image1]
        prot.inputImages = SimpleNamespace(get=lambda: inputSet)
        prot._fillingOutput = lambda: None

        # The input must be found by the id watermark, and never by looking
        # at the modification time of the file that backs the set.
        with patch('hermes.protocols.protocol_trigger_data.os.path.getmtime',
                   side_effect=AssertionError(
                       'The streaming input must not depend on the mtime of '
                       'the set file.')):
            prot._checkNewInput()

        self.assertEqual([2], [image.getObjId() for image in prot.newImages])
        self.assertEqual([1, 2], [image.getObjId()
                                  for image in prot.images])
        self.assertIn('id > 0', inputSet.whereCalls)
        # The input is the set of the pointer itself, shared with the
        # project: closing it on every poll would detach its mapper for
        # everyone else and force a reopen on the next one.
        self.assertFalse(inputSet.closed)

    def testLoadOutputSetSkipsAlreadyPersistedIds(self):
        prot = self._newProtocol()
        prot.inputImages = SimpleNamespace(get=lambda: object())
        prot.getOutputName = lambda: 'outputParticles'
        prot._create_FakeOutputSet = lambda *args: _FakeOutputSet()

        outputSet = prot._loadOutputSet(_FakeOutputSet, 'outputParticles',
                                        [_FakeImage(1), _FakeImage(2)])

        self.assertEqual({1, 2}, outputSet.getIdSet())
        self.assertEqual([2], outputSet.appended)

    def testLoadOutputSetReusesTheLogicalOutputWithoutABackingFile(self):
        # An output that Scipion already knows about (the attribute is set)
        # is reused directly, without depending on any backing file.
        prot = self._newProtocol()
        prot.inputImages = SimpleNamespace(get=lambda: object())
        prot.getOutputName = lambda: 'outputParticles'

        existingOutputSet = _FakeOutputSet()
        existingOutputSet.ids = {1, 2}
        prot.outputParticles = existingOutputSet

        outputSet = prot._loadOutputSet(_FakeOutputSet, 'outputParticles',
                                        [_FakeImage(2), _FakeImage(3)])

        self.assertIs(existingOutputSet, outputSet)
        self.assertEqual({1, 2, 3}, outputSet.getIdSet())
        self.assertEqual([3], outputSet.appended)

    def testStaticOutputIsRepublishedWhenSqliteAlreadyExists(self):
        prot = self._newProtocol(allImages=False, outputSize=1)
        prot.images = [_FakeImage(1)]
        prot.allImages.set(False)
        prot.outputSize.set(1)
        prot.getImagesType = lambda letters='default': (
            'particles' if letters == 'lower' else 'Particles')
        prot.getOutputName = lambda: 'outputParticles'
        prot.getImagesClass = lambda: _FakeOutputSet
        prot._getPath = lambda name: name

        outputSet = object()
        prot._loadOutputSet = lambda *args, **kwargs: outputSet
        updates = []
        prot._updateOutputSet = lambda name, output, streamMode: \
            updates.append((name, output, streamMode))

        prot._fillingOutput()

        self.assertEqual([('outputParticles', outputSet, Set.STREAM_CLOSED)],
                         updates)

    def testResumeRestoresOutputCountAndSkipsPersistedIdsInSplitMode(self):
        # On a Continue, the batch counter (which names the next batch) must
        # be rebuilt from how many batch outputs already exist, not left at
        # 0, which would recreate the first batch over the first.
        prot = self._newProtocol(splitImages=True)
        prot.getOutputName = lambda: 'outputParticles'
        prot.outputParticles1 = _FakeOutputSet()
        prot.outputParticles1.ids = {1, 2}
        prot.outputParticles2 = _FakeOutputSet()
        prot.outputParticles2.ids = {3, 4}

        prot._restoreStreamingState()

        self.assertEqual(2, prot.outputCount)
        self.assertEqual({1, 2, 3, 4},
                         {image.getObjId() for image in prot.images})
        self.assertEqual([], prot.splitedImages)

    def testResumeRestoresPersistedIdsInFullStreamingMode(self):
        prot = self._newProtocol(splitImages=False)
        prot.getOutputName = lambda: 'outputParticles'
        prot.outputParticles = _FakeOutputSet()
        prot.outputParticles.ids = {1, 2}

        prot._restoreStreamingState()

        self.assertEqual(0, prot.outputCount)
        self.assertEqual({1, 2},
                         {image.getObjId() for image in prot.images})

    def testStreamingStateIsRestoredOnlyWhenContinued(self):
        prot = self._newProtocol()
        prot.getOutputName = lambda: 'outputParticles'
        prot.outputParticles = _FakeOutputSet()
        prot.outputParticles.ids = {1, 2}
        prot.isContinued = lambda: True
        prot.setImagesClass = lambda: None
        prot.setImagesType = lambda: None

        prot._prepareStreamingGenerator()

        self.assertEqual({1, 2},
                         {image.getObjId() for image in prot.images})

    def testStreamingStateIsNotRestoredOnAFreshRun(self):
        prot = self._newProtocol()
        prot.getOutputName = lambda: 'outputParticles'
        prot.outputParticles = _FakeOutputSet()
        prot.outputParticles.ids = {1, 2}
        prot.isContinued = lambda: False
        prot.setImagesClass = lambda: None
        prot.setImagesType = lambda: None

        prot._prepareStreamingGenerator()

        self.assertEqual([], prot.images)
        self.assertEqual(0, prot.outputCount)

    def testTheStopSignalIsSentOnce(self):
        # The signal is a marker that the minimum has been reached, not a
        # heartbeat: it must be written once and not on every poll after.
        prot = self._newProtocol(outputSize=2)
        prot.images = [_FakeImage(1), _FakeImage(2)]
        prot.streamClosed = False
        prot.triggerSignal.set(True)
        prot.stopWait = Mock()

        prot._checkNewOutput()
        prot._checkNewOutput()

        prot.stopWait.assert_called_once()
        self.assertFalse(prot.finished)

    def testAStopSignalClosesTheStream(self):
        prot = self._newProtocol()
        prot.images = [_FakeImage(1), _FakeImage(2)]
        prot.streamClosed = False
        prot.triggerWait.set(True)
        prot.waitingHasFinished = lambda: True
        # The finishing filling of the output, stubbed out: this test is
        # about the stream state, not about the output.
        prot.getImagesClass = lambda: _FakeOutputSet
        prot._loadOutputSet = lambda *args: _FakeOutputSet()
        prot._updateOutputSet = Mock()

        prot._checkNewOutput()

        self.assertTrue(prot.finished)

    def testStepsGeneratorStopsImmediatelyWhenAlreadyFinished(self):
        # The executor performs one last check after it has already found no
        # pending steps; a finished generator must not poll the input again.
        prot = self.newProtocol(HermesProtTriggerData)
        prot.finished = True
        prot._prepareStreamingGenerator = Mock()
        prot._checkNewInput = Mock()
        prot._checkNewOutput = Mock()
        prot._insertFunctionStep = Mock(return_value=1)
        prot.createOutputStep = Mock()

        prot.stepsGeneratorStep()

        prot._checkNewInput.assert_not_called()
        prot._checkNewOutput.assert_not_called()
        prot._insertFunctionStep.assert_called_once()

    def testResumeRefreshesThePersistedOutputBeforeRestoringItsIds(self):
        prot = self.newProtocol(HermesProtTriggerData, outputSize=2,
                                allImages=True, splitImages=False, delay=4)
        prot.getOutputName = lambda: 'outputParticles'
        prot.outputParticles = _RefreshRequiredTriggerOutput({1, 2})

        persistedIds, batchCount = prot._getPersistedOutputs()

        self.assertTrue(prot.outputParticles.loaded)
        self.assertEqual({1, 2}, persistedIds)
        self.assertEqual(0, batchCount)

    def testPossibleOutputsFollowTheConnectedInput(self):
        prot = self._newProtocol()

        # Before an input is connected there is nothing to promise, and the
        # protocol says so instead of inventing an output.
        self.assertIsNone(prot._possibleOutputs)

        movies = SetOfMovies()
        prot.inputImages = SimpleNamespace(get=lambda: movies)

        # The trigger copies its input: the name and the class of the output
        # belong to the input.
        self.assertEqual({'outputMovies': SetOfMovies}, prot._possibleOutputs)

        # In split mode the output is numbered in batches, and the first is
        # the only one certain to exist.
        prot.splitImages.set(True)
        self.assertEqual({'outputMovies1': SetOfMovies}, prot._possibleOutputs)


# --------------------------- INTEGRATION TESTS -------------------------------
class TestTriggerDataInScipion(BaseTest):
    """ The three output modes with a real set of images in a real project.

    The input is already closed when the protocol starts, which is the
    deterministic half of streaming: whatever the mode, the output must come
    out as the mode says, and closed.
    """

    @classmethod
    def setUpClass(cls):
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_trigger_')

        for number in range(1, N_MOVIES + 1):
            value = 400 if number > 3 else 100
            writeMovie(cls.movieDir + '/movie_%03d.mrcs' % number, nFrames=2,
                       value=value)

        setupTestProject(cls)
        cls.protImport = cls.newProtocol(
            ProtImportMovies,
            filesPath=cls.movieDir,
            filesPattern='movie_*.mrcs',
            samplingRate=1.3)
        cls.launchProtocol(cls.protImport)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def _runTrigger(self, **kwargs):
        params = {'inputImages': self.protImport.outputMovies, 'delay': 4}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtTriggerData, **params)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('trigger data failed: %s' % prot.getStatusMessage())

        return prot

    def testStaticOutputReleasesAClosedSubsetAndFinishes(self):
        prot = self._runTrigger(outputSize=3, allImages=False)

        self.assertTrue(prot.isFinished())
        self.assertEqual(prot.outputMovies.getSize(), 3)
        self.assertFalse(prot.outputMovies.isStreamOpen(),
                         'the static output is a closed set')

    def testFullStreamingReleasesEverything(self):
        prot = self._runTrigger(outputSize=2, allImages=True)

        self.assertTrue(prot.isFinished())
        self.assertEqual(prot.outputMovies.getSize(), N_MOVIES)
        self.assertFalse(prot.outputMovies.isStreamOpen(),
                         'the output closes when the input is closed')

    def testBatchModeReleasesClosedBatches(self):
        prot = self._runTrigger(outputSize=2, allImages=True,
                                splitImages=True)

        self.assertTrue(prot.isFinished())
        self.assertEqual(prot.outputMovies1.getSize(), 2)
        self.assertEqual(prot.outputMovies2.getSize(), 2)
        self.assertEqual(prot.outputMovies3.getSize(), 1)
        for name in ('outputMovies1', 'outputMovies2', 'outputMovies3'):
            self.assertFalse(getattr(prot, name).isStreamOpen(),
                             'a batch is a closed set')

        # The batches partition the input: every movie in exactly one.
        seen = set()

        for name in ('outputMovies1', 'outputMovies2', 'outputMovies3'):
            seen.update(movie.getObjId()
                        for movie in getattr(prot, name))

        self.assertEqual(len(seen), N_MOVIES)


if __name__ == '__main__':
    unittest.main()
