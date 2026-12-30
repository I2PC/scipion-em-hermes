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
""" Of the protocol's helpers that do not need a protocol running.

 Only the naming of the manifest is checked here, and only because it used to
 be the batch written out in full: the batches are as large as the user dares
 to make them, and a file name has 255 bytes.
"""
import importlib.util
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

try:
    from ..protocols import HermesProtMovieDoseAnalysis, protocol_movie_dose_analysis as protocolModule
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

NAME_LIMIT = 255


def loadDoseBinary():
    """ The dose binary is a script, not a module of the package. """
    fn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      'bin', 'hermes_dose_analysis.py')
    spec = importlib.util.spec_from_file_location('hermes_dose_analysis', fn)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class Movie:
    def __init__(self, path):
        self._path = path

    def getFileName(self):
        return self._path

    def getSamplingRate(self):
        return 1.3

    def getNumberOfFrames(self):
        return 20


class Movies:
    def getItem(self, key, movieId):
        return Movie('/data/movie_%06d.mrcs' % movieId)

    def close(self):
        pass


class ManifestWriter:
    """ Just what _writeManifest asks of the protocol. """

    def __init__(self, tmpDir):
        self.tmpDir = tmpDir
        self.samplingRate = 1.3
        # the manifest reads the input under the protocol's lock, as the
        # streaming loop reads the same set from another thread
        self._lock = threading.RLock()

    def _openInputSet(self):
        return Movies()

    def _getTmpPath(self, name):
        return os.path.join(self.tmpDir, name)

    def error(self, message):
        pass

    def warning(self, message):
        pass


class TestManifestName(unittest.TestCase):

    def setUp(self):
        self.tmpDir = tempfile.mkdtemp(prefix='hermes_manifest_')

    def tearDown(self):
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def name(self, movieIds):
        fn = HermesProtMovieDoseAnalysis._writeManifest(
            ManifestWriter(self.tmpDir), movieIds)
        self.assertIsNotNone(fn, 'the batch was written, it has a name')

        return fn

    def test_a_batch_of_a_thousand_movies_has_a_name(self):
        # The name used to be the ids joined by underscores, which is longer
        # than a file name may be long well before a thousand of them.
        fn = self.name(list(range(1, 1001)))
        self.assertTrue(os.path.exists(fn), 'the file was actually created')
        self.assertLessEqual(len(os.path.basename(fn).encode()), NAME_LIMIT)

    def test_the_same_batch_is_always_the_same_manifest(self):
        first = self.name([4, 5, 6, 7])
        self.assertEqual(os.path.basename(first),
                         os.path.basename(self.name([7, 5, 4, 6])))

    def test_different_batches_do_not_share_a_manifest(self):
        self.assertNotEqual(os.path.basename(self.name([1, 2, 3])),
                            os.path.basename(self.name([1, 2, 4])))


class _Reader:
    """ What planMovie asks of the reader. """

    name = 'fake'
    eerFrames = 40

    def __init__(self, nFrames):
        self._nFrames = nFrames

    def numberOfFrames(self, path):
        return self._nFrames


class TestEerFrameClamp(unittest.TestCase):
    """ An EER is read in groups of eerFrames: a sample spread over more
    frames than that would land in groups that do not exist and fail the
    whole movie. """

    def setUp(self):
        self.binary = loadDoseBinary()

    def plan(self, entry, nFrames, framesPerMovie=3):
        return self.binary.planMovie(entry, _Reader(nFrames), [],
                                     framesPerMovie)

    @staticmethod
    def entry(filename, nFrames):
        return {'id': 1, 'filename': filename, 'samplingRate': 1.0,
                'nFrames': nFrames}

    def test_an_eer_is_not_sampled_past_the_groups_it_is_read_in(self):
        # 80 logical frames, read in groups of 40: the sample must stay in
        # the first 40, or the frames it asks for would not exist.
        plan = self.plan(self.entry('movie.eer', 80), 80)

        self.assertEqual(plan.nFrames, 40)
        self.assertLessEqual(max(plan.request.frames), 40)
        self.assertEqual(plan.request.frames[0], 1)

    def test_an_eer_that_has_fewer_frames_than_the_groups_is_left_alone(self):
        plan = self.plan(self.entry('movie.eer', 20), 20)

        self.assertEqual(plan.nFrames, 20)
        self.assertLessEqual(max(plan.request.frames), 20)

    def test_a_plain_movie_is_not_clamped(self):
        plan = self.plan(self.entry('movie.mrcs', 80), 80)

        self.assertEqual(plan.nFrames, 80)
        self.assertEqual(plan.request.frames[-1], 80)

    def test_the_clamp_applies_when_the_header_gives_the_count(self):
        # The manifest did not know the number of frames (nFrames 0): it
        # comes from the reader, and is clamped the same way.
        plan = self.plan(self.entry('movie.eer', 0), 80)

        self.assertEqual(plan.nFrames, 40)


class _Param:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


class _BatchHarness:
    """ Just what doseAnalysisStep asks of the protocol, with a runJob that
    can die. """

    def __init__(self, tmpDir, runJobError=None):
        self._tmpDir = tmpDir
        self.runJobError = runJobError
        self.failedIds = set()
        self._lock = threading.RLock()
        self.samplingRate = 1.3
        self.framesPerMovie = _Param(3)
        self.nFrames = _Param(40)
        self.workers = _Param(2)
        self.memoryBudget = _Param(512)
        self.extraParams = _Param('')
        self.messages = []
        self.runJobCalls = 0

    def info(self, message):
        self.messages.append(('info', message))

    def error(self, message):
        self.messages.append(('error', message))

    def warning(self, message):
        self.messages.append(('warning', message))

    def _getDosePath(self):
        return self._tmpDir

    def _getDoseResultPath(self, movieId):
        return os.path.join(self._tmpDir, 'movie_%06d.json' % movieId)

    def _getTmpPath(self, name):
        return os.path.join(self._tmpDir, name)

    def _openInputSet(self):
        return Movies()

    def _writeManifest(self, movieIds):
        return protocolModule.HermesProtMovieDoseAnalysis._writeManifest(
            self, movieIds)

    def runJob(self, program, args, env=None):
        self.runJobCalls += 1

        if self.runJobError is not None:
            raise self.runJobError


class TestDoseBatchFailure(unittest.TestCase):
    """ When the dose program dies, its json files never come: the batch is
    marked not measurable so the protocol can finish, and the step still
    fails. """

    def setUp(self):
        self.tmpDir = tempfile.mkdtemp(prefix='hermes_batch_')

    def tearDown(self):
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def runStep(self, harness):
        with mock.patch.object(protocolModule.Plugin, 'getProgram',
                               return_value=('/usr/bin/python3',
                                             'hermes_dose_analysis.py')), \
             mock.patch.object(protocolModule.Plugin, 'getEnviron',
                               return_value={}):
            protocolModule.HermesProtMovieDoseAnalysis.doseAnalysisStep(
                harness, [7, 8])

    def test_the_batch_is_marked_not_measurable(self):
        harness = _BatchHarness(self.tmpDir,
                                runJobError=RuntimeError('the program died'))

        with self.assertRaises(RuntimeError):
            self.runStep(harness)

        # Both movies of the batch, and only them: a Continue sees no json
        # for them, measures them again, and the protocol, whose finished
        # state counts them as not measurable, can finish instead of waiting
        # forever for a step that will not run.
        self.assertEqual(harness.failedIds, {7, 8})
        self.assertTrue(any(level == 'error'
                            for level, _ in harness.messages))

    def test_a_successful_batch_marks_nothing(self):
        harness = _BatchHarness(self.tmpDir)

        self.runStep(harness)

        self.assertEqual(harness.runJobCalls, 1)
        self.assertEqual(harness.failedIds, set())


if __name__ == '__main__':
    unittest.main()
