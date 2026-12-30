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
""" Of the gain protocol's helpers that do not need a protocol running.

 The ones worth pinning down without Scipion: how the GPU ids reach the command
 line (the whole point of the GPU parameters), which movies are the ones a gain
 is measured from, how the outcome of the setup step is read, and how a dead
 batch of the program is accounted for.
"""
import importlib.util
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

try:
    import pyworkflow.protocol.constants as cons  # as the protocol does
    from ..lib.constants import (GAIN_FILE_PATTERN, GAIN_SETUP_FILE,
                             GAIN_STATS_PATTERN)
    from ..protocols import (protocol_movie_gain as protocolModule,
                             HermesProtMovieGain)
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')


class _Param:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value


class _GainHarness:
    """ Just what the estimation steps ask of the protocol.

    Like the dose harness, the methods that are under test are the protocol's
    own, called with the harness as their object: the test is about what they
    do with the state, not about a copy of them.
    """

    def __init__(self, tmpDir, runJobError=None, gpuList='0,1',
                 useGpu=True):
        self._tmpDir = tmpDir
        self.runJobError = runJobError
        self.runJobCalls = []
        self.messages = []
        self.failedIds = set()
        self._lock = threading.RLock()
        self.samplingRate = 1.3
        self.useGpu = _Param(useGpu)
        self.gpuList = _Param(gpuList)
        self.frameStep = _Param(5)
        self.iterations = _Param(1)
        self.maxSigma = _Param(3.0)
        self.sigmaStep = _Param(0.5)
        self.estimateSigma = _Param(False)
        self.singleRef = _Param(True)
        self.nFrames = _Param(40)
        self.workers = _Param(2)
        self.memoryBudget = _Param(512)
        self.extraParams = _Param('')

    # ------------------------------------------------------------------ logging
    def info(self, message):
        self.messages.append(('info', message))

    def error(self, message):
        self.messages.append(('error', message))

    def warning(self, message):
        self.messages.append(('warning', message))

    # --------------------------------------------------------------- the tested
    def _deviceArgs(self):
        return protocolModule.HermesProtMovieGain._deviceArgs(self)

    def _gpuIds(self):
        return protocolModule.HermesProtMovieGain._gpuIds(self)

    def _runEstimation(self, movieIds, outputDir, gainImage, failedIds,
                       noSigma=False, markFailed=True):
        return protocolModule.HermesProtMovieGain._runEstimation(
            self, movieIds, outputDir, gainImage, failedIds,
            noSigma=noSigma, markFailed=markFailed)

    # --------------------------------------------------------------- runJob
    def runJob(self, program, args, env=None):
        self.runJobCalls.append((program, args))

        if self.runJobError is not None:
            raise self.runJobError

    # --------------------------------------------------------------- manifest
    def _getTmpPath(self, name):
        return os.path.join(self._tmpDir, name)

    def _openInputSet(self):
        raise NotImplementedError

    def _writeManifest(self, movieIds, outputDir, gainImage):
        fn = os.path.join(self._tmpDir, 'manifest.json')

        with open(fn, 'w') as f:
            json.dump({'movieIds': movieIds, 'outputDir': outputDir,
                       'gainImage': gainImage}, f)

        return fn


class _WithCleanup(unittest.TestCase):

    def setUp(self):
        self.tmpDir = tempfile.mkdtemp(prefix='hermes_gain_')

    def tearDown(self):
        shutil.rmtree(self.tmpDir, ignore_errors=True)


class TestDeviceArgs(_WithCleanup):
    """ The GPU ids have to reach the program: pyworkflow expands %(GPU)s into
    the ids of the step, and only if the placeholder is in the command line. """

    def args(self, useGpu=True, gpuList='0,1'):
        harness = _GainHarness(self.tmpDir, useGpu=useGpu, gpuList=gpuList)

        return harness._deviceArgs()

    def test_a_gpu_is_asked_and_the_ids_go_last(self):
        args = self.args()

        # Last on purpose: the expansion is a space separated list, and a
        # trailing argument of its own would be swallowed into the ids.
        self.assertTrue(args.rstrip().endswith('%(GPU)s'), args)
        self.assertIn('--device gpu', args)
        self.assertIn('--gpus', args)

    def test_no_card_was_asked_by_name_so_the_program_chooses(self):
        self.assertEqual(self.args(gpuList=''), ' --device auto')

    def test_without_gpu_the_program_runs_on_the_cpu(self):
        self.assertEqual(self.args(useGpu=False), ' --device cpu')

    def test_gpu_list_of_ranges(self):
        self.assertEqual(self.args(gpuList='0-3').split('--gpus ')[-1],
                         '%(GPU)s')
        harness = _GainHarness(self.tmpDir, gpuList='0-3')
        self.assertEqual(harness._gpuIds(), [0, 1, 2, 3])

    def test_gpu_list_of_commas(self):
        harness = _GainHarness(self.tmpDir, gpuList='2, 4')

        self.assertEqual(harness._gpuIds(), [2, 4])

    def test_an_unreadable_gpu_list_is_empty_not_an_exception(self):
        harness = _GainHarness(self.tmpDir, gpuList='')

        self.assertEqual(harness._gpuIds(), [])


class _Step:
    def __init__(self, status):
        self._status = status

    def getStatus(self):
        return self._status


class _OutcomeHarness(_GainHarness):
    """ Just what _gainOutcome asks of the protocol.

    The steps are reached exactly as pyworkflow exposes them - through
    getSteps(), and numbered from one, because _insertFunctionStep answers with
    the length of the list once its own step is already in it. A harness that
    invents an attribute called steps and numbers the steps from zero is a
    harness that passes while every real run dies on the first pass, which is
    what this one did once.
    """

    def __init__(self, tmpDir, prepareStatus=None, gainSetup=None, setupJson=None,
                 eligible=(), closed=True, discovered=True,
                 needsFinalGain=True):
        super().__init__(tmpDir)
        self.gainSetup = gainSetup
        self._prepareStepId = 1 if prepareStatus is not None else None
        self._steps = [_Step(prepareStatus)] if prepareStatus is not None else []
        self.insertedIds = set(eligible)
        self.streamClosed = closed
        self._discoveryDone = discovered
        self._needsFinalGainFlag = needsFinalGain

        if setupJson is not None:
            with open(self._getGainSetupPath(), 'w') as f:
                json.dump(setupJson, f)

    def getSteps(self):
        return self._steps

    def _getStep(self, stepId):
        # the protocol's own, so the one based numbering it has to honour is the
        # one under test here and not a second copy of it
        return protocolModule.HermesProtMovieGain._getStep(self, stepId)

    def _eligibleIds(self):
        return set(self.insertedIds)

    def _needsFinalGain(self):
        return self._needsFinalGainFlag

    def _getGainSetupPath(self):
        return os.path.join(self._tmpDir, GAIN_SETUP_FILE)

    def _readJson(self, path):
        # the real one, so a path that is not there is answered the way the
        # protocol answers it and not by the harness
        return protocolModule.HermesProtMovieGain._readJson(self, path)

    def _gainOutcome(self):
        return protocolModule.HermesProtMovieGain._gainOutcome(self)


class TestGainOutcome(_WithCleanup):
    """ The outcome of the setup step: None while it may still write its json,
    then the json, then "over" when a killed step left no evidence behind. """

    def make(self, **kwargs):
        return _OutcomeHarness(self.tmpDir, **kwargs)

    def test_a_running_step_is_still_to_be_credited(self):
        self.assertIsNone(self.make(prepareStatus=cons.STATUS_RUNNING)
                          ._gainOutcome())

    def test_a_finished_step_yields_its_json(self):
        setup = {'finalGain': '/data/finalGain.mrc'}
        self.assertEqual(self.make(prepareStatus=cons.STATUS_FINISHED,
                                   gainSetup=setup)._gainOutcome(), setup)

    def test_a_step_the_collector_has_not_gotten_to_yet_is_not_no_gain(self):
        # the generator runs on its own thread and the collector on a timer: if
        # the outcome were taken from what the collector had read so far, the
        # window between the step ending and the collector noticing would say the
        # run has no gain, and the residual would be dropped for all the movies
        setup = {'finalGain': '/data/finalGain.mrc'}
        self.assertEqual(self.make(prepareStatus=cons.STATUS_FINISHED,
                                   setupJson=setup)._gainOutcome(), setup)

    def test_a_step_that_failed_still_reports_what_it_wrote(self):
        # the step writes its json even when it fails, so a failure is a result
        # with an error in it and not the absence of one
        written = {'error': 'no movie to estimate from'}
        self.assertEqual(self.make(prepareStatus=cons.STATUS_ABORTED,
                                   setupJson=written)._gainOutcome(), written)

    def test_a_killed_step_is_over_with_nothing_to_show(self):
        self.assertEqual(self.make(prepareStatus=cons.STATUS_ABORTED)._gainOutcome(),
                         'over')

    def test_a_step_index_without_a_step_is_not_a_crash(self):
        harness = self.make(prepareStatus=cons.STATUS_RUNNING)
        harness._steps = []  # a list shorter than the index it was given

        self.assertEqual(harness._gainOutcome(), 'over')

    def test_a_step_that_was_never_inserted_on_a_closed_set_is_over(self):
        self.assertEqual(self.make(closed=True, discovered=True)._gainOutcome(),
                         'over')

    def test_a_step_that_was_never_inserted_on_an_open_set_is_nothing(self):
        self.assertIsNone(self.make(eligible=(1,), closed=False)._gainOutcome())


class TestDoGainProcess(_WithCleanup):

    def ids(self, movieId, movieStep=250):
        harness = _GainHarness(self.tmpDir)
        harness.movieStep = _Param(movieStep)

        return protocolModule.HermesProtMovieGain.doGainProcess(harness,
                                                                movieId)

    def test_every_movieStepThMovieStartingAtTheFirst(self):
        for movieId in (1, 251, 501):
            self.assertTrue(self.ids(movieId), movieId)

    def test_the_others_are_not(self):
        for movieId in (2, 250, 252):
            self.assertFalse(self.ids(movieId), movieId)

    def test_a_stepOfOne_is_every_movie(self):
        self.assertTrue(self.ids(7, movieStep=1))


class TestGainBatchFailure(_WithCleanup):
    """ When the gain program dies, its jsons will never come: the batch is
    marked not estimable so the protocol can finish, and the step still fails. """

    def setUp(self):
        super().setUp()
        self.gainsDir = os.path.join(self.tmpDir, 'gains')
        self.residualDir = os.path.join(self.tmpDir, 'residualGains')

    def runEstimation(self, harness, movieIds, outputDir, gainImage=None):
        with mock.patch.object(protocolModule.Plugin, 'getProgram',
                               return_value=('/usr/bin/python3',
                                              'hermes_movie_gain.py')), \
             mock.patch.object(protocolModule.Plugin, 'getEnviron',
                               return_value={}):
            harness._runEstimation(movieIds, outputDir, gainImage,
                                   harness.failedIds)

    def test_a_dead_batch_is_marked_not_estimable(self):
        harness = _GainHarness(self.tmpDir,
                               runJobError=RuntimeError('the program died'))

        with self.assertRaises(RuntimeError):
            self.runEstimation(harness, [7, 8], self.gainsDir)

        # Both movies of the batch, and only them: a Continue sees no json for
        # them, estimates them again, and the protocol, whose finished state
        # counts them as not estimable, can finish instead of waiting forever
        # for a step that will not run.
        self.assertEqual(harness.failedIds, {7, 8})
        self.assertTrue(any(level == 'error'
                            for level, _ in harness.messages))

    def test_the_residual_batch_is_marked_the_same_way(self):
        harness = _GainHarness(self.tmpDir,
                               runJobError=RuntimeError('the program died'))

        with self.assertRaises(RuntimeError):
            self.runEstimation(harness, [9], self.residualDir,
                               gainImage='/some/gain.mrc')

        self.assertEqual(harness.failedIds, {9})

    def test_a_successful_batch_marks_nothing(self):
        harness = _GainHarness(self.tmpDir)

        self.runEstimation(harness, [3], self.gainsDir)

        self.assertEqual(len(harness.runJobCalls), 1)
        self.assertEqual(harness.failedIds, set())

    def test_the_command_carries_the_sigma_of_the_protocol(self):
        harness = _GainHarness(self.tmpDir)

        self.runEstimation(harness, [3], self.gainsDir,
                           gainImage='/some/gain.mrc')
        _, args = harness.runJobCalls[0]

        # The protocol asks for the plain estimation the xmipp plugin does.
        self.assertIn(' --sigma 0', args)
        self.assertNotIn('--no-single-ref', args)

        # The batch carries the gain to correct with, when there is one.
        manifest = json.load(open(os.path.join(self.tmpDir, 'manifest.json')))
        self.assertEqual(manifest['gainImage'], '/some/gain.mrc')

    def test_searching_sigma_drops_the_fixed_one(self):
        harness = _GainHarness(self.tmpDir)
        harness.estimateSigma = _Param(True)

        self.runEstimation(harness, [3], self.gainsDir)
        _, args = harness.runJobCalls[0]

        self.assertNotIn(' --sigma 0', args)
        self.assertIn('--max-sigma', args)

    def test_the_command_is_complete_for_the_reader(self):
        harness = _GainHarness(self.tmpDir)

        self.runEstimation(harness, [3], self.gainsDir)
        _, args = harness.runJobCalls[0]

        for expected in ('estimate', '--manifest', '--output-dir',
                         '--frame-step 5', '--iterations 1',
                         '--reader vitrio', '--eer-frames 40', '--workers 2',
                         '--memory-budget-mb 512'):
            self.assertIn(expected, args, args)

    def test_a_movie_with_a_result_is_not_run_again(self):
        from ..lib.constants import GAIN_STATS_PATTERN

        harness = _GainHarness(self.tmpDir)
        os.makedirs(self.gainsDir)
        with open(os.path.join(self.gainsDir, GAIN_STATS_PATTERN % 3), 'w') as f:
            f.write('{}')

        # A result is the program's evidence that a movie is done, so the step
        # does not even launch the program for it.
        self.runEstimation(harness, [3], self.gainsDir)

        self.assertEqual(len(harness.runJobCalls), 0)


class _SetupGainHarness(_GainHarness):
    """ Just what _ensureSetupGain asks of the protocol. """

    def __init__(self, tmpDir, eligible=(1, 2, 3)):
        super().__init__(tmpDir)
        self._eligible = set(eligible)
        self.estimated = []

    def _getExtraPath(self, *names):
        return os.path.join(self._tmpDir, 'extra', *names)

    def _getGainsPath(self):
        return protocolModule.HermesProtMovieGain._getGainsPath(self)

    def _getSetupPath(self):
        return protocolModule.HermesProtMovieGain._getSetupPath(self)

    def _eligibleIds(self):
        return set(self._eligible)

    def _readJson(self, path):
        return protocolModule.HermesProtMovieGain._readJson(self, path)

    def _measuredGain(self):
        return protocolModule.HermesProtMovieGain._measuredGain(self)

    def _ensureSetupGain(self):
        return protocolModule.HermesProtMovieGain._ensureSetupGain(self)

    def _runEstimation(self, movieIds, outputDir, gainImage, failedIds, **kwargs):
        self.estimated.append(list(movieIds))

    def markMeasured(self, movieId, error=None, image=True):
        os.makedirs(self._getGainsPath(), exist_ok=True)

        if image:
            with open(os.path.join(self._getGainsPath(),
                                   GAIN_FILE_PATTERN % movieId), 'w') as f:
                f.write('mrc')

        with open(os.path.join(self._getGainsPath(),
                               GAIN_STATS_PATTERN % movieId), 'w') as f:
            json.dump({'error': error} if error else {}, f)


class TestSetupGainSource(_WithCleanup):
    """ Which gain the gain of the run is established from.

    The step that settles the orientation of an external reference used to
    estimate a gain of its own always. With the default movies per gain the first
    movie is eligible for estimation anyway, so the run measured the same movie
    twice - into two folders, on the same card, one step after the other - and
    the second measurement was the slower half of the first step.
    """

    def test_a_gain_the_set_already_has_is_the_one_used(self):
        harness = _SetupGainHarness(self.tmpDir)
        harness.markMeasured(1)

        self.assertEqual(harness._ensureSetupGain(),
                         os.path.join(harness._getGainsPath(),
                                      GAIN_FILE_PATTERN % 1))
        self.assertEqual(harness.estimated, [])

    def test_the_lowest_movie_with_a_gain_is_the_one_borrowed(self):
        harness = _SetupGainHarness(self.tmpDir, eligible=(1, 2, 3))
        harness.markMeasured(3)
        harness.markMeasured(2)

        movieId, _ = harness._measuredGain()

        self.assertEqual(movieId, 2)

    def test_a_gain_that_failed_is_not_borrowed(self):
        harness = _SetupGainHarness(self.tmpDir)
        harness.markMeasured(1, error='the program died')

        self.assertEqual(harness._measuredGain(), (None, None))
        # nothing to borrow, so the private estimate is still made
        harness._ensureSetupGain()
        self.assertEqual(harness.estimated, [[1]])

    def test_a_result_without_its_image_is_not_borrowed(self):
        # the half result a kill in the middle of a write leaves behind is not a
        # gain, whatever its json says
        harness = _SetupGainHarness(self.tmpDir)
        harness.markMeasured(1, image=False)

        self.assertEqual(harness._measuredGain(), (None, None))

    def test_without_any_eligible_movie_there_is_nothing_to_borrow(self):
        harness = _SetupGainHarness(self.tmpDir, eligible=())

        self.assertIsNone(harness._ensureSetupGain())


class _FinishedHarness(_GainHarness):
    """ Just what _updateFinishedState asks of the protocol. """

    def __init__(self, tmpDir, estimated=(), residual=(), residualFailed=(),
                 residualInserted=(), gainSetup=None):
        super().__init__(tmpDir)
        self.inputSize = 1
        self.insertedIds = {1}
        self.publishedMovies = {1}
        self.streamClosed = True
        self._discoveryDone = True
        self.finished = False
        self.gainSetup = gainSetup if gainSetup is not None else {'source': 'estimated'}
        self.estimated = dict(estimated)
        self.estimatedFailed = set()
        self.residual = dict(residual)
        self.residualFailed = set(residualFailed)
        self._residualInserted = set(residualInserted)
        self.estimateGain = _Param(True)
        self.estimateResidualGain = _Param(True)
        self.closed = []

    def _closeOutputSet(self):
        self.closed.append(True)

    def getInputGain(self):
        # these runs estimate the gain of the run; there is no external one
        return None

    def _eligibleIds(self):
        return set(self.insertedIds)

    def _needsFinalGain(self):
        return protocolModule.HermesProtMovieGain._needsFinalGain(self)

    def _residualRequested(self):
        return protocolModule.HermesProtMovieGain._residualRequested(self)

    def _pendingGainIds(self):
        return protocolModule.HermesProtMovieGain._pendingGainIds(self)

    def _pendingResidualIds(self):
        return protocolModule.HermesProtMovieGain._pendingResidualIds(self)

    def _outstanding(self):
        return protocolModule.HermesProtMovieGain._outstanding(self)

    def _updateFinishedState(self):
        return protocolModule.HermesProtMovieGain._updateFinishedState(self)


class TestFinishedState(_WithCleanup):
    """ When the run is over.

    The collector decides the run is over when nothing is outstanding, and the
    generator stops when it is: that is the moment the outputs are closed. The
    state that used to get it wrong was a residual step that had been inserted
    but not yet finished - it is neither pending nor done, and the run was
    declared over while the step was still writing its result, so the output
    set was closed and finalized nine seconds before the result arrived.
    """

    def make(self, **kwargs):
        return _FinishedHarness(self.tmpDir, **kwargs)

    def test_a_running_residual_step_keeps_the_run_open(self):
        # the step for movie 1 is inserted and running: no result yet
        harness = self.make(residualInserted=(1,))

        self.assertIn('1 movie(s) with the residual pending',
                      harness._outstanding())
        harness._updateFinishedState()

        self.assertFalse(harness.finished)
        self.assertEqual(harness.closed, [])

    def test_a_collected_residual_closes_the_run(self):
        harness = self.make(estimated={1: {'mean': 1.0}},
                            residual={1: {'mean': 1.0}},
                            residualInserted=(1,))

        harness._updateFinishedState()

        self.assertTrue(harness.finished)
        self.assertEqual(harness.closed, [True])

    def test_a_failed_residual_closes_the_run(self):
        harness = self.make(estimated={1: {'mean': 1.0}},
                            residualFailed=(1,), residualInserted=(1,))

        harness._updateFinishedState()

        self.assertTrue(harness.finished)

    def test_a_gain_step_that_is_still_running_keeps_the_run_open(self):
        # the gain has always counted a running batch as outstanding; pin it so
        # the two sides do not drift apart again
        harness = self.make(estimated=())

        self.assertIn('1 movie(s) being estimated', harness._outstanding())
        harness._updateFinishedState()

        self.assertFalse(harness.finished)


if __name__ == '__main__':
    unittest.main()
