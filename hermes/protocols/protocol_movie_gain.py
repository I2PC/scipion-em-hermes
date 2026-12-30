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
""" Gain estimation of a set of movies.

 A detector does not answer the same way in every pixel, and the file that
 describes how it does - the gain image - is sometimes missing, sometimes wrong,
 and quite often turned by ninety degrees or inverted with respect to what the
 movies expect. This protocol looks at the movies themselves and answers the
 three questions a facility has about that file:

 * what would the gain look like if it were measured from this data;
 * in which orientation does the gain reference I was given have to be read;
 * what is left of the gain pattern once the reference has been applied.

 It is a diagnostic protocol: it does not correct the movies, it associates the
 best gain it could establish with the output set so that movie alignment
 downstream uses it.

 Design, which is what makes it different from the xmipp protocol it derives
 from:

 * No pixel is read inside a step. Everything that touches an image is done by
   hermes/bin/hermes_movie_gain.py, launched with runJob, which leaves one mrc
   and one json per movie in the run directory. The protocol reads the jsons.
 * The arithmetic runs on jax when there is a GPU and on numpy when there is
   not (see hermes/gaincore.py). The GPU parameters below are what pyworkflow
   uses to decide which card the step gets; the program is told which one it is
   through the %(GPU)s placeholder of its command line, and it is the program -
   not this protocol - that puts it into CUDA_VISIBLE_DEVICES before jax is
   imported.
 * It streams: the movies arrive, they are published with the gain of the run,
   and the estimation is done for the periodic movie the movie step asks for.
 * The orientation of the external gain is decided once, in a step of its own,
   from a private estimate of the first movie. That estimate is not published:
   it is measured with the smoothing fixed, to answer a question about
   orientation, and mixing it with the estimated gains of the set would put two
   different measurements in one set.
"""
import hashlib
import json
import os
from os.path import exists

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import Set
import pyworkflow.protocol.constants as cons
import pyworkflow.protocol.params as params
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import GPU_LIST, USE_GPU
from pyworkflow.utils import (Message, getListFromRangeString, makePath,
                              yellowStr)

from pwem.objects import Image, SetOfImages, SetOfMovies
from pwem.protocols import EMProtocol

from .. import Plugin
from ..lib.attributes import setAttribute
from ..lib.constants import (ATTR_GAIN_BACKEND, ATTR_GAIN_MAX, ATTR_GAIN_MEAN,
                         ATTR_GAIN_MIN, ATTR_GAIN_STD, DEFAULT_EER_FRAMES,
                         DEFAULT_FRAME_STEP, DEFAULT_GAIN_BATCH_SIZE,
                         DEFAULT_GAIN_ITERATIONS, DEFAULT_MAX_SIGMA,
                         DEFAULT_MEMORY_BUDGET_MB, DEFAULT_MOVIE_STEP,
                         DEFAULT_SIGMA_STEP, DEFAULT_WORKERS, FINAL_GAIN_FILE,
                         GAIN_DIR, GAIN_FILE_PATTERN, GAIN_PLOT,
                         GAIN_SETUP_FILE, GAIN_STATS_PATTERN, ORIENTED_GAIN_FILE,
                         READERS, READER_VITRIO, RESIDUAL_DIR)
from ..lib.gaincore import jaxIsInstalled, orientationReport
from ..lib.plots import plotGainDispersion
from ..lib.streaming_base import HermesStreamingBase

GAIN_SCRIPT = 'hermes_movie_gain.py'

OUTPUT_ESTIMATED_GAINS = 'estimatedGains'
OUTPUT_ORIENTED_GAINS = 'orientedGain'
OUTPUT_RESIDUAL_GAINS = 'residualGains'
OUTPUT_MOVIES = 'outputMovies'

#: where the private estimate of the first movie lives. Apart from the published
#: gains so that it cannot collide with them: the setup step and the estimation
#: steps run at the same time, and two processes writing one file is a result
#: that depends on the order they happened to finish in.
SETUP_DIR = 'setup'

#: statuses of a step that may still do something, used to ask whether the
#: setup step is still going to write its json.
_STEP_IS_LIVE = (cons.STATUS_NEW, cons.STATUS_SCHEDULED, cons.STATUS_RUNNING,
                 cons.STATUS_LAUNCHED, cons.STATUS_WAITING)


def _abs(path):
    """ Absolute path, for the program.

    It is another process, and the run directory of a protocol is usually known
    relative to the project; the two agree because the child is launched with
    the project as its directory, which is what makes the relative movie file
    names of the manifest readable at all.
    """

    return os.path.abspath(path) if path else path


class HermesProtMovieGain(HermesStreamingBase, ProtStreamingBase, EMProtocol):
    """ Estimate the gain image of a camera from its movies, find the
    orientation of an external gain reference, and measure what a gain
    correction leaves behind.

    ## Which movies are estimated

    A gain is a property of the detector, not of the movie, so the protocol does
    not estimate one per movie: the **movie step** picks every n-th movie of the
    set (every 250th by default). Bringing that number down is how a facility
    watches the gain along an acquisition; it costs one estimation per movie
    picked, and each of them reads the sampled frames of a whole movie.

    ## GPU

    The estimation is matrix arithmetic over the frames - sorting, gathering and
    averaging histograms of 4k x 4k images - and it is quick on a card. **Use
    GPU** asks pyworkflow for one; **GPU devices** is which physical ones it may
    use, as a list ("0", "0,1", "0-3"). Without jax installed, or without a card
    the program can open, the same code runs on numpy in the CPU and says so in
    the log and in the result of every movie: the answer is the same, the
    afternoon is longer.
    """
    _label = 'hermes - movie gain'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_MOVIES: SetOfMovies,
                        OUTPUT_ESTIMATED_GAINS: SetOfImages,
                        OUTPUT_ORIENTED_GAINS: SetOfImages,
                        OUTPUT_RESIDUAL_GAINS: SetOfImages}

    stepsExecutionMode = cons.STEPS_PARALLEL
    #: how many gains between two refreshes of the plot
    PLOT_UPDATE_INTERVAL = 5

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that has to survive a Continue is either a
        # file the program left behind or an item of an output set, and is
        # rebuilt from there by _initialize().
        self.insertedIds = set()
        self._discoveryDone = False
        #: highest input id the watermark discovery has already seen; a
        #: Continue leaves it at zero on purpose, so the first poll rereads
        #: the whole id list - one cheap query - and finds the movies a
        #: previous run discovered but never accounted for, which live
        #: below any watermark a partial run could have left.
        self._lastInputId = 0
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.samplingRate = None
        self.estimated = {}
        self.estimatedFailed = set()
        self.residual = {}
        self.residualFailed = set()
        self.publishedMovies = set()
        self.publishedEstimated = set()
        self.publishedResidual = set()
        self.publishedOriented = False
        self.gainSetup = None
        self._prepareStepId = None
        self._residualInserted = set()
        self._lastPlotCount = 0

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label=Message.LABEL_INPUT)

        eerCondition = ('bool(inputMovies) and '
                        'next(iter(inputMovies.getFiles())).endswith(".eer")')

        form.addParam('inputMovies', params.PointerParam,
                      pointerClass='SetOfMovies', important=True,
                      label=Message.LABEL_INPUT_MOVS,
                      help='Select the movies to analyze. A gain reference may '
                           'be associated with the set (it is given at import '
                           'time); the protocol uses it to estimate its '
                           'orientation and to measure the residual gain.')
        form.addParam('estimateGain', params.BooleanParam, default=True,
                      label='Estimate movie gains',
                      help='Measure the gain of the selected movies from the '
                           'movies themselves. This is the measurement every '
                           'other number of the protocol is compared against.')
        form.addParam('estimateOrientation', params.BooleanParam, default=True,
                      label='Estimate the external gain orientation',
                      help='Search which rotation, mirror and translation make '
                           'the gain reference of the acquisition agree with '
                           'the gain measured from the movies. A reference '
                           'file with the right content and the wrong '
                           'orientation is one of the commonest sources of '
                           'fixed pattern artifacts.')
        form.addParam('estimateResidualGain', params.BooleanParam, default=True,
                      label='Estimate the residual gain',
                      help='Measure the gain pattern that survives after '
                           'correcting the movies with the reference. It should '
                           'be flat: structure in it means the reference is '
                           'wrong, misoriented or out of date.')
        form.addParam('normalizeGain', params.BooleanParam, default=True,
                      label='Normalize the gain to mean 1',
                      help='Divide the gain that ends up associated with the '
                           'movies by its own mean, so that correcting with it '
                           'does not brighten or dim the whole movie.')
        form.addParam(USE_GPU, params.BooleanParam, default=True,
                      label='Use GPU',
                      help='Run the estimation on a graphics card with jax. '
                           'When jax is not installed or no card can be '
                           'opened, the estimation falls back to numpy on the '
                           'CPU and reports it; the result does not change.')
        form.addParam(GPU_LIST, params.StringParam, default='0',
                      label='GPU devices',
                      help='Which physical GPUs this run may use, as a list of '
                           'ids: "0", "0,1" or a range "0-3". Each estimation '
                           'step is given one of them, and the steps that '
                           'cannot get a free card wait for one.')
        form.addParam('frameStep', params.IntParam, default=DEFAULT_FRAME_STEP,
                      validators=[params.Positive],
                      label='Frame step', expertLevel=cons.LEVEL_ADVANCED,
                      help='Every this number of frames of the movie takes '
                           'part in the estimation. The method gains little '
                           'from the last frames of a movie and a lot from the '
                           'first ones, where the specimen has not yet '
                           'moved.')
        form.addParam('movieStep', params.IntParam, default=DEFAULT_MOVIE_STEP,
                      validators=[params.Positive],
                      label='Movie step', expertLevel=cons.LEVEL_ADVANCED,
                      help='Every this number of movies of the set is '
                           'estimated (movie 1, then 1 + movieStep, ...). '
                           'Lower it to watch the gain along the acquisition.')
        form.addParam('estimateSigma', params.BooleanParam, default=False,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Estimate the sigma parameter',
                      help='Search the width of the histogram smoothing that '
                           'makes the transformed image the smoothest, instead '
                           'of taking no smoothing at all. Slower: the image '
                           'is transformed once per width and per frame.')
        form.addParam('maxSigma', params.FloatParam, default=DEFAULT_MAX_SIGMA,
                      validators=[params.Positive],
                      label='Maximum sigma', expertLevel=cons.LEVEL_ADVANCED,
                      help='Widest smoothing tried when sigma is searched, in '
                           'neighbouring columns (or rows).')
        form.addParam('sigmaStep', params.FloatParam, default=DEFAULT_SIGMA_STEP,
                      validators=[params.Positive],
                      label='Sigma step', expertLevel=cons.LEVEL_ADVANCED,
                      help='Distance between the widths tried when sigma is '
                           'searched.')
        form.addParam('singleRef', params.BooleanParam, default=True,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='One reference histogram for the whole image',
                      help='Assume every column and every row of the detector '
                           'sees the same intensity distribution. It is the '
                           'strongest assumption of the method and the one '
                           'that makes it work on a single movie: it is '
                           'wrong when the field of view has structure (holes '
                           'in the grid, contamination), and then the '
                           'estimation should be done without it.')
        form.addParam('iterations', params.IntParam,
                      default=DEFAULT_GAIN_ITERATIONS,
                      validators=[params.Positive],
                      label='Iterations', expertLevel=cons.LEVEL_ADVANCED,
                      help='Estimate the correction, apply it, estimate again. '
                           'Each iteration reads the movie again unless the '
                           'frames fit in memory.')
        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_GAIN_BATCH_SIZE,
                      validators=[params.Positive],
                      label='Movies per program call',
                      expertLevel=cons.LEVEL_ADVANCED,
                      help='Movies handed to one call of the gain program. '
                           'Starting the program and opening the GPU costs a '
                           'few seconds, so a batch of a few movies amortizes '
                           'it; memory bounds it at one movie at a time.')
        form.addParam('nFrames', params.IntParam, default=DEFAULT_EER_FRAMES,
                      label='Number of EER frames', condition=eerCondition,
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      help='EER movies store subframes, grouped into this '
                           'number of fractions before being read.')
        form.addParam('workers', params.IntParam, default=DEFAULT_WORKERS,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive], label='IO threads',
                      help='Threads the reader of the program uses to go '
                           'through the frames of a movie.')
        form.addParam('memoryBudget', params.IntParam,
                      default=DEFAULT_MEMORY_BUDGET_MB,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Memory per movie (MB)',
                      help='The sampled frames of a movie are kept in memory '
                           'while they fit in this many megabytes; beyond it '
                           'the movie is read again on every iteration.')
        form.addParam('extraParams', params.StringParam, default='',
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Additional program parameters',
                      help='Passed verbatim to the gain program.')

        self._defineStreamingParams(form)

        form.addParallelSection(threads=4, mpi=1)

    # --------------------------- STEPS functions -----------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, in a step of its own thread. """
        self._initialize()

        while True:
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the run
            # hangs for good with nothing left to do.
            if self._streamingMustStop():
                break

            newIds = self._discoverNewIds()

            if newIds:
                self._insertGainSteps(newIds)

            # Both read what the collector writes from the executor's
            # thread (the outcome of the setup, the residuals accounted
            # so far) and the input set through the shared connection.
            with self._lock:
                self._insertPrepareStep()
                self._insertResidualSteps()

            if self.finished:
                break

            with self._lock:
                outstanding = self._outstanding()

            if outstanding:
                # The generic heartbeat would say "waiting for new input",
                # which is a lie once the input is closed: say what is
                # outstanding instead.
                self.info('Waiting: %s.' % ', '.join(outstanding))

            if self.streamClosed:
                # Nothing is being waited for from outside any more: what is
                # left is the steps of this run, and the streaming interval
                # measures how often to look for input that cannot arrive. A
                # closed set is therefore polled on a short tick - otherwise
                # every step that finishes costs the run another full interval
                # before the next one is even inserted.
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def prepareGainStep(self):
        """ Decide which gain the movies are corrected with.

        The whole of it happens in the program: an estimate of the first movie
        (unless one is already published), the orientation search against the
        reference of the acquisition, and the normalization. What comes back is
        one json saying which file to use and why, and it is written whether the
        step succeeded or not - the protocol waits on that file, and a step that
        fails without leaving it behind would leave the run waiting forever.
        """
        setup = {'source': None, 'finalGain': None, 'normalized': False,
                 'orientation': None, 'error': None}
        error = None

        try:
            estimatedFn = self._ensureSetupGain()
            externalFn = self.getInputGain()
            orientedFn = None

            if externalFn and self.estimateOrientation.get():
                if estimatedFn is None:
                    self.warning('The gain reference cannot be oriented: no '
                                 'movie could be estimated to compare it '
                                 'against. Using it as it is.')
                else:
                    orientedFn = self._getOrientedGainPath()
                    program, script = Plugin.getProgram(GAIN_SCRIPT)
                    statsFn = self._getExtraPath('orientedGain.json')
                    self.runJob(
                        program,
                        '"%s" match --estimated "%s" --external "%s" '
                        '--output "%s" --stats "%s"'
                        % (script, _abs(estimatedFn), _abs(externalFn),
                           _abs(orientedFn), _abs(statsFn)),
                        env=Plugin.getEnviron())
                    setup['orientation'] = self._readJson(statsFn)

                    if setup['orientation']:
                        # The table of the eight candidates and the winner, in
                        # the words of xmipp_movie_gain_orient, so the log of
                        # the run says what it decided and how sure it was.
                        self.info(orientationReport(setup['orientation']))

            source = orientedFn or externalFn or estimatedFn

            if source is None:
                raise Exception('no gain could be established: the movies have '
                                'no reference and none could be estimated '
                                'from them')

            setup['source'] = ('oriented' if orientedFn else
                               'external' if externalFn else 'estimated')

            if self.normalizeGain.get():
                program, script = Plugin.getProgram(GAIN_SCRIPT)
                finalFn = self._getFinalGainPath()
                self.runJob(program,
                            '"%s" normalize --input "%s" --output "%s"'
                            % (script, _abs(source), _abs(finalFn)),
                            env=Plugin.getEnviron())
                setup['normalized'] = True
            else:
                finalFn = source

            setup['finalGain'] = _abs(finalFn)
            self.info('Gain of the run: %s (%s%s).'
                      % (setup['source'],
                         'normalized, ' if setup['normalized'] else '',
                         self._describeOrientation(setup['orientation'])))
        except Exception as e:
            setup['error'] = '%s: %s' % (type(e).__name__, e)
            error = setup['error']
            self.error('The gain of the run could not be established: %s. The '
                       'movies are published without it and the residual gain '
                       'is skipped; Continue tries again.' % error)
        finally:
            self._writeJson(self._getGainSetupPath(), setup)

        if error:
            raise Exception(error)

    def gainBatchStep(self, movieIds):
        """ Estimate the gain of a batch of movies. """
        self._runEstimation(movieIds, self._getGainsPath(), None,
                            self.estimatedFailed)

    def residualBatchStep(self, movieIds):
        """ Estimate what is left after applying the gain of the run. """
        self._runEstimation(movieIds, self._getResidualPath(),
                            self.gainSetup['finalGain'], self.residualFailed)

    def closeOutputStep(self):
        """ Last step: close the outputs, and fail if nothing was achieved. """
        for outputName in self._outputsOfTheRun():
            if not hasattr(self, outputName):
                self._updateOutputSet(outputName,
                                      self._createOutputSet(outputName),
                                      Set.STREAM_CLOSED)

        if self.inputSize and not self.estimated and not self.publishedOriented:
            raise Exception('No gain could be estimated for any of the %d '
                            'movie(s), see the errors above. Continue tries '
                            'them again.' % self.inputSize)

        self._updateGainPlot(force=True)
        self._closeOutputSet()

    # ------------------------ STREAMING functions ----------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in one thread: the only place
        where the outputs are written.

        Under the protocol's lock, because the streaming loop reads the same
        input set and the same accounting from its own thread, and one sqlite
        connection cannot serve two threads at the same time.
        """
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ What the run needs from the input set, plus the state of a previous
        run on Continue.
        """
        makePath(self._getGainsPath())
        makePath(self._getResidualPath())
        makePath(self._getSetupPath())

        inputMovies = self.inputMovies.get()
        self.samplingRate = inputMovies.getSamplingRate()

        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        """ The input movies, reread from where they are.

        The set of the pointer itself, through the machinery of the common
        streaming base: a set rebuilt from its file name alone cannot resolve
        the ids its pointers hold. It is not closed by the callers, and the
        reads go under the protocol's lock.
        """
        return self._loadLogicalSet(self.inputMovies)

    def _discoverNewIds(self):
        """ Movie ids of the input set no step exists for yet.

        A watermark query, not a scan: the cost of a poll is the new movies,
        not the dataset. Once the producer has closed, the ids still seen are
        reconciled against the size the set declares, so rows that became
        visible late are still found - and a set that declares more than it
        will ever show fails the run after a while instead of waiting for
        them forever.
        """
        if self._discoveryDone:
            # The set was already found closed and consistent, and a closed
            # set does not open again; the stream state was left saying so.
            return []

        with self._lock:
            movies = self._openInputSet()
            producerClosed = movies.isStreamClosed()

            newIds, self._lastInputId = self._discoverIdsAfter(
                movies, self._lastInputId)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                movies, newIds, self.insertedIds, producerClosed)
            newIds = [i for i in newIds if i not in self.insertedIds]
            self.inputSize = movies.getSize()
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent:
                self._discoveryDone = True

            # Not closed until the closed set has shown everything it
            # declared: what is still missing may still be on its way.
            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _insertGainSteps(self, newIds):
        """ One step per batch of movies to estimate, none of them depending on
        another: the estimation of a movie is independent of the rest, and the
        only thing they share is the GPU, which the executor hands out.
        """
        eligible = [i for i in newIds if self.doGainProcess(i)]

        if not (eligible and self.estimateGain.get()):
            return

        batchSize = max(1, self.batchSize.get())

        for start in range(0, len(eligible), batchSize):
            batch = sorted(eligible[start:start + batchSize])
            self._insertFunctionStep(self.gainBatchStep, batch,
                                     prerequisites=[],
                                     needsGPU=self.usesGpu())

        self.info('Inserted %d estimation step(s) for %d new movie(s).'
                  % (int(np.ceil(len(eligible) / float(batchSize))),
                     len(eligible)))

    def _insertPrepareStep(self):
        """ Once, as soon as there is a movie to publish.

        A movie (whether or not it is the one a gain is measured from) is enough
        to want a gain of the run: the external reference, if there is one, is
        settled by this step even when no movie is eligible for estimation.
        """
        if self._prepareStepId is not None or not self._needsFinalGain():
            return

        if not self.insertedIds:
            return

        self._prepareStepId = self._insertFunctionStep(
            self.prepareGainStep, prerequisites=[],
            needsGPU=self.usesGpu())

    def _insertResidualSteps(self):
        """ Gated on the gain of the run: the residual is measured against it.

        No step depends on another here. The setup step is waited for by not
        inserting anything until its json is there, which has the advantage that
        a setup that failed cannot leave a batch of aborted steps behind - and a
        batch of aborted steps is a run that never finishes.
        """
        if not self._residualRequested():
            return

        outcome = self._gainOutcome()

        if outcome is None:
            return

        if not isinstance(outcome, dict) or not outcome.get('finalGain'):
            pending = self._eligibleIds() - self.residual.keys() \
                - self.residualFailed - self._residualInserted

            if pending:
                self.warning('The residual gain cannot be measured: the run '
                             'has no gain to correct with. %d movie(s) are '
                             'left out of it.' % len(pending))
                self.residualFailed.update(pending)

            return

        done = (self.residual.keys() | self.residualFailed
                | self._residualInserted)
        pending = [i for i in sorted(self._eligibleIds()) if i not in done]
        batchSize = max(1, self.batchSize.get())

        for start in range(0, len(pending), batchSize):
            batch = sorted(pending[start:start + batchSize])
            self._insertFunctionStep(self.residualBatchStep, batch,
                                     prerequisites=[],
                                     needsGPU=self.usesGpu())
            self._residualInserted.update(batch)

        if pending:
            self.info('Inserted %d residual gain step(s) for %d movie(s).'
                      % (int(np.ceil(len(pending) / float(batchSize))),
                         len(pending)))

    # --------------------------- RESULT COLLECTION ---------------------------
    def _collectResults(self):
        """ Read what the program has left behind since the last check, and
        publish whatever it allows to publish. """
        # The steps may be producing results before the generator thread has
        # got to _initialize, and an output image wants to know its sampling
        # rate.
        if self.samplingRate is None:
            self.samplingRate = self.inputMovies.get().getSamplingRate()

        if self.gainSetup is None and self._needsFinalGain():
            self.gainSetup = self._readJson(self._getGainSetupPath())

        self._collectOneSet(self._getGainsPath(), self.estimated,
                            self.estimatedFailed)
        self._collectOneSet(self._getResidualPath(), self.residual,
                            self.residualFailed)

        self._publishEstimatedGains()
        self._publishResidualGains()
        self._publishOrientedGain()
        self._publishMovies()
        self._updateGainPlot()

    def _collectOneSet(self, directory, done, failed):
        """ Take in the jsons of the movies that are not accounted for. """
        if not os.path.isdir(directory):
            return

        for movieId in sorted(self._eligibleIds()):
            if movieId in done or movieId in failed:
                continue

            result = self._readJson(os.path.join(directory,
                                                 GAIN_STATS_PATTERN % movieId))

            if result is None:
                continue

            if result.get('error'):
                failed.add(movieId)
                self.error('The gain of movie %d could not be estimated: %s'
                           % (movieId, result['error']))
                continue

            imageFn = os.path.join(directory, GAIN_FILE_PATTERN % movieId)

            if not exists(imageFn):
                # The program writes the image before the result: a result
                # without its image is a death in the middle of a write, not a
                # movie being estimated. Discard the half result so that a
                # Continue rediscoveres the movie and estimates it again, and
                # mark it so this run can finish in the meantime.
                failed.add(movieId)
                self.error('The gain image of movie %d is missing even though '
                           'its result is there; the half result is discarded '
                           'and the movie is left out. Continue estimates it '
                           'again.' % movieId)

                try:
                    os.remove(os.path.join(directory,
                                           GAIN_STATS_PATTERN % movieId))
                except OSError:
                    pass

                continue

            done[movieId] = result

    def _updateFinishedState(self):
        """ Done when the input is closed and nothing is outstanding. """
        if self.finished or not self.streamClosed:
            return

        outstanding = self._outstanding()

        if outstanding:
            return

        self.finished = True
        self.info('Gain analysis of %d movie(s) finished: %d gains estimated, '
                  '%d residual, %d movie(s) published, gain of the run from '
                  'the %s.'
                  % (self.inputSize, len(self.estimated), len(self.residual),
                     len(self.publishedMovies),
                     (self.gainSetup or {}).get('source', 'nothing')))
        self._closeOutputSet()

    def _outstanding(self):
        """ What is still missing for the run to be over, in words. """
        outstanding = []

        if not self._discoveryDone:
            outstanding.append('discovering the movies of the input set')

        # Only while a step is actually going to produce it: with no movie to
        # publish there is no gain of the run to wait for.
        if self._needsFinalGain() and self.gainSetup is None and self.insertedIds:
            outstanding.append('establishing the gain of the run')

        pendingGain = self._pendingGainIds()

        if pendingGain:
            outstanding.append('%d movie(s) being estimated' % len(pendingGain))

        pendingResidual = self._pendingResidualIds()

        if pendingResidual:
            outstanding.append('%d movie(s) with the residual pending'
                               % len(pendingResidual))

        pendingPublish = self.insertedIds - self.publishedMovies

        if pendingPublish:
            outstanding.append('%d movie(s) waiting to be published'
                               % len(pendingPublish))

        return outstanding

    def _pendingGainIds(self):
        if not self.estimateGain.get():
            return set()

        return self._eligibleIds() - self.estimated.keys() - self.estimatedFailed

    def _pendingResidualIds(self):
        """ Residuals not yet accounted for: not collected and not failed.

        A step that has been inserted but is still running counts here until its
        result is in, which is how the gain above already behaves. Subtracting
        _residualInserted instead made the run look finished the moment a step
        was inserted, while the step was still writing its result: the outputs
        were closed nine seconds before the last one of them arrived.
        _insertResidualSteps keeps its own not-yet-inserted check, so a movie
        still gets one step and only one.
        """
        if not self._residualRequested():
            return set()

        return self._eligibleIds() - self.residual.keys() - self.residualFailed

    # --------------------------- OUTPUT functions ----------------------------
    def _publishEstimatedGains(self):
        self._publishGains(OUTPUT_ESTIMATED_GAINS, self.estimated,
                           self.publishedEstimated, self._getGainImage)

    def _publishResidualGains(self):
        self._publishGains(OUTPUT_RESIDUAL_GAINS, self.residual,
                           self.publishedResidual, self._getResidualImage)

    def _publishGains(self, outputName, results, published, pathFor):
        toPublish = [i for i in sorted(results) if i not in published]

        if not toPublish:
            return

        images = []

        for movieId in toPublish:
            result = results[movieId]
            image = Image()
            image.setObjId(movieId)
            image.setSamplingRate(self.samplingRate)
            image.setFileName(pathFor(movieId))

            for label, key in ((ATTR_GAIN_MEAN, 'mean'), (ATTR_GAIN_STD, 'std'),
                               (ATTR_GAIN_MIN, 'min'), (ATTR_GAIN_MAX, 'max'),
                               (ATTR_GAIN_BACKEND, 'backend')):
                setAttribute(image, label, result.get(key))

            images.append(image)
            published.add(movieId)

        self._appendOutputStream(outputName, images, self.inputMovies)

    def _publishOrientedGain(self):
        """ The oriented reference is one image, published once. """
        if self.publishedOriented or not self.gainSetup \
                or self.gainSetup.get('error') or not self.gainSetup.get('orientation'):
            return

        image = Image()
        image.setObjId(1)
        image.setSamplingRate(self.samplingRate)
        image.setFileName(self._getOrientedGainPath())
        setAttribute(image, ATTR_GAIN_BACKEND, 'orientation search')

        self._appendOutputStream(OUTPUT_ORIENTED_GAINS, [image],
                                 self.inputMovies)
        self.publishedOriented = True

    def _publishMovies(self):
        """ The movies are not modified by this protocol: they are published
        with the gain of the run attached to their set, which is what a movie
        alignment downstream reads. They cannot go out before that gain is
        settled, or the set would carry no gain and no later append would fix
        the ones already written.
        """
        if self._needsFinalGain() and self.gainSetup is None:
            return

        toPublish = sorted(self.insertedIds - self.publishedMovies)

        if not toPublish:
            return

        # Read under the lock (one connection, several threads), and with
        # the acquisition of the set on the items that lack it.
        with self._lock:
            movies = self._loadLogicalSetItemsByIds(self._openInputSet(),
                                                    toPublish)

        published = {movie.getObjId() for movie in movies}

        for movieId in toPublish:
            if movieId not in published:
                self.error('Movie %d is no longer in the input set; it is '
                           'left out of the outputs.' % movieId)
                self.publishedMovies.add(movieId)

        self._appendOutputStream(OUTPUT_MOVIES, movies, self.inputMovies)

        with self._lock:
            self.publishedMovies.update(m.getObjId() for m in movies)

    def _outputsOfTheRun(self):
        """ Which sets this configuration is expected to produce. """
        outputs = [OUTPUT_MOVIES]

        if self.estimateGain.get():
            outputs.append(OUTPUT_ESTIMATED_GAINS)

        if self._residualRequested():
            outputs.append(OUTPUT_RESIDUAL_GAINS)

        return outputs

    def _outputSetFile(self, outputName):
        return {'outputMovies': 'movies.sqlite',
                'estimatedGains': 'estimatedGains.sqlite',
                'orientedGain': 'orientedGain.sqlite',
                'residualGains': 'residualGains.sqlite'}[outputName]

    def _createOutputSet(self, outputName):
        """ A fresh output set, described by the input one. """
        outputClass = self._possibleOutputs[outputName]
        outputSet = outputClass(filename=self._getPath(self._outputSetFile(outputName)))
        outputSet.copyInfo(self.inputMovies.get())

        if outputName == OUTPUT_MOVIES:
            finalGain = self._finalGainFn()

            if finalGain:
                outputSet.setGain(finalGain)

        outputSet.setStreamState(Set.STREAM_OPEN)
        outputSet.write()

        return outputSet

    # The live output sets, their definition and their appends come from
    # HermesStreamingBase (_getOutputStream / _appendOutputStream), every
    # one of them related to the input movies.

    def _hasActiveStreamingWork(self):
        """ Anything the run is still waiting for is progress, so the
        terminal stall detector of the base stays out of the way while the
        outstanding list has entries.
        """
        return bool(self._outstanding())

    # ------------------------------ PLOTS ------------------------------------
    def _updateGainPlot(self, force=False):
        """ Dispersion of the estimated gains along the acquisition: the QC
        picture of this protocol. """
        count = len(self.estimated)

        if count <= self._lastPlotCount:
            return

        if not force and not self.finished and \
                count - self._lastPlotCount < self.PLOT_UPDATE_INTERVAL:
            return

        ids = sorted(self.estimated)
        stds = [self.estimated[i].get('std') or 0.0 for i in ids]
        residualIds = sorted(self.residual)
        residualStd = [self.residual[i].get('std') or 0.0 for i in residualIds]
        plotGainDispersion(self.getGainPlot(), ids, stds, residualIds,
                           residualStd)
        self._lastPlotCount = count

    def getGainPlot(self):
        return self._getExtraPath(GAIN_PLOT)

    # --------------------------- UTILS functions -----------------------------
    def getInputGain(self):
        """ Gain reference associated with the input movies, if any. """
        return self.inputMovies.get().getGain()

    def doGainProcess(self, movieId):
        """ Every movieStep-th movie, counting from the first. """

        return (int(movieId) - 1) % self.movieStep.get() == 0

    def _eligibleIds(self):
        """ A snapshot under the lock: the generator thread grows
        insertedIds while a step or the collector asks for the eligible
        ones, and a set may not be iterated while it changes.
        """
        with self._lock:
            return {i for i in self.insertedIds if self.doGainProcess(i)}

    def _needsFinalGain(self):
        """ Whether a gain has to be established for the output movies. """

        return bool(self.getInputGain()) or self.estimateGain.get()

    def _needsEstimatedGain(self):
        """ Whether the run has to measure a gain to know what to do. """

        return (self.estimateGain.get()
                or (self.estimateOrientation.get() and self.getInputGain()))

    def _residualRequested(self):
        return self.estimateResidualGain.get()

    def _gainOutcome(self):
        """ None while the setup step may still write its json, then the json
        itself, or "over" when the step ended without one (it was killed, which
        is the only way a step can leave no evidence behind).
        """
        if not self._needsFinalGain():
            return {}

        if self.gainSetup is not None:
            return self.gainSetup

        if self._prepareStepId is None:
            # No step was ever inserted: either the input has no movie to
            # publish (an empty set, which is a result and not a wait), or the
            # generator has not discovered one yet.
            if self.streamClosed and self._discoveryDone \
                    and not self.insertedIds:
                return 'over'

            return None

        step = self._getStep(self._prepareStepId)

        if step is not None and step.getStatus() in _STEP_IS_LIVE:
            return None

        # The step is over, so the json is asked for directly instead of waited
        # for: the collector reads it on a timer of its own and this runs on the
        # thread of the generator, and in the moment between the step ending and
        # the collector noticing there is nothing to conclude about the gain of
        # the run. The file is the truth either way, and the step writes it even
        # when it is failing.
        outcome = self._readJson(self._getGainSetupPath())

        return outcome or 'over'

    def _getStep(self, stepId):
        """ The step behind an index, None when there is no such index.

        _insertFunctionStep answers with the index of the step it created, and
        pyworkflow numbers the steps from one (the index is set to the length of
        the list once the step is already in it), hence the one along. getSteps()
        is the accessor; a protocol has no attribute steps.
        """
        steps = self.getSteps()

        return steps[stepId - 1] if 0 < stepId <= len(steps) else None

    def _finalGainFn(self):
        return (self.gainSetup or {}).get('finalGain')

    def _measuredGain(self):
        """ (movie id, gain image) of the first gain already measured, () if none.

        On disk, not in what the collector has published: this is called from a
        step, which may be running beside the batches it wants to borrow from.
        """
        path = self._getGainsPath()

        for movieId in sorted(self._eligibleIds()):
            imageFn = os.path.join(path, GAIN_FILE_PATTERN % movieId)
            statsFn = os.path.join(path, GAIN_STATS_PATTERN % movieId)

            if not (exists(imageFn) and exists(statsFn)):
                continue

            if not (self._readJson(statsFn) or {}).get('error'):
                return movieId, imageFn

        return None, None

    def _ensureSetupGain(self):
        """ A gain of the set to settle the orientation against.

        What a batch has already measured is preferred, and only when there is
        none is one estimated here. With the default movies per gain the first
        movie is eligible, so without looking the step that establishes the gain
        of the run measures again - into another folder, on the same card, right
        after the batch that measured it - the very movie it could have read.
        """
        movieId, measured = self._measuredGain()

        if measured:
            self.info('Using the gain already estimated for movie %d as the '
                      'reference of the run.' % movieId)

            return measured

        movieId = min(self._eligibleIds(), default=None)

        if movieId is None:
            return None

        resultFn = os.path.join(self._getSetupPath(),
                                GAIN_STATS_PATTERN % movieId)
        imageFn = os.path.join(self._getSetupPath(),
                               GAIN_FILE_PATTERN % movieId)

        if not exists(resultFn):
            # Fixed sigma: this estimate is a ruler to measure an orientation
            # with, not a result of the set, and the search would only make the
            # first step of the run wait longer. A batch that searched the sigma
            # is just as good a ruler, which is why the one above is borrowed
            # whatever it was estimated with.
            self._runEstimation([movieId], self._getSetupPath(), None, set(),
                                noSigma=True, markFailed=False)

        return imageFn if exists(imageFn) else None

    def _runEstimation(self, movieIds, outputDir, gainImage, failedIds,
                       noSigma=False, markFailed=True):
        """ One call of the gain program over a batch of movies. """
        pending = [i for i in movieIds
                   if not exists(os.path.join(outputDir,
                                              GAIN_STATS_PATTERN % i))]

        if not pending:
            self.info('Skipping %d movie(s), already estimated.' % len(movieIds))

            return

        manifestFn = self._writeManifest(pending, outputDir, gainImage)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(GAIN_SCRIPT)
        sigma = ' --sigma 0' if (noSigma or not self.estimateSigma.get()) else ''
        singleRef = '' if self.singleRef.get() else ' --no-single-ref'
        # Absolute paths: the run directory may be given relative to the
        # project, and the program is another process.
        args = ('"%s" estimate --manifest "%s" --output-dir "%s" '
                '--frame-step %d --iterations %d --max-sigma %.3f '
                '--sigma-step %.3f%s%s --reader %s --eer-frames %d '
                '--workers %d --memory-budget-mb %d %s%s'
                % (script, os.path.abspath(manifestFn),
                   os.path.abspath(outputDir), self.frameStep.get(),
                   self.iterations.get(), self.maxSigma.get(),
                   self.sigmaStep.get(), sigma, singleRef, READER_VITRIO,
                   self.nFrames.get(), self.workers.get(),
                   self.memoryBudget.get(), self.extraParams.get(),
                   self._deviceArgs()))

        self.info('Estimating %d movie(s) with the %s reader.'
                  % (len(pending), READER_VITRIO))

        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception:
            # The program died and its jsons will never come: unless the batch
            # is declared impossible the protocol could never finish, and the
            # Continue that would estimate these movies again is only reachable
            # once it has. The step still fails, so the run shows why.
            self.error('The gain program of %d movie(s) failed; they are marked '
                       'as not estimable so the protocol can finish, and '
                       'Continue estimates them again.' % len(pending))

            if markFailed:
                with self._lock:
                    failedIds.update(pending)

            raise

    def _deviceArgs(self):
        """ The device part of the command line, and nothing else.

        "%(GPU)s" is a placeholder pyworkflow replaces with the GPU ids assigned
        to the step (see process.buildRunCommand), and it only does so when the
        placeholder is there and the step got a card. It therefore goes last:
        the replacement is a list separated by spaces, and anything written
        after it would be taken as another id.
        """
        if not self.useGpu.get():
            return ' --device cpu'

        if self._gpuIds():
            return ' --device gpu --gpus %(GPU)s'

        # No card was asked for by name: let the program take the one jax
        # finds, which is the same thing the scheduler would have given.
        return ' --device auto'

    def _gpuIds(self):
        """ The GPU devices of the protocol, as numbers; empty if unusable. """
        try:
            return getListFromRangeString(self.gpuList.get() or '')
        except (ValueError, AttributeError):
            return []

    def _writeManifest(self, movieIds, outputDir, gainImage):
        """ Describe the batch for the program. Metadata only.

        The input is read under the protocol's lock, and only the reading:
        the streaming loop and the publishing read the same set from other
        threads, and one sqlite connection cannot serve two of them at the
        same time. The file is written outside it.
        """
        entries = []

        with self._lock:
            movies = self._openInputSet()

            for movieId in movieIds:
                movie = movies.getItem('id', movieId)

                if movie is None:
                    self.error('Movie %d disappeared from the input set.'
                               % movieId)
                    continue

                entries.append({'id': movieId,
                                'filename': movie.getFileName(),
                                'nFrames': movie.getNumberOfFrames() or 0,
                                'gainImage': gainImage})

        if not entries:
            self.warning('No movie of this batch is left in the input set.')

            return None

        # Named after the batch and not written out as it is: the same movies
        # give the same file, so a Continue finds the manifest it already wrote.
        digest = hashlib.sha256(
            repr((sorted(movieIds), gainImage)).encode()).hexdigest()[:12]
        manifestFn = self._getTmpPath('gainManifest_%d_%s.json'
                                      % (min(movieIds), digest))

        with open(manifestFn, 'w') as f:
            json.dump(entries, f, indent=1)

        return manifestFn

    def _writeJson(self, path, content):
        with open(path, 'w') as f:
            json.dump(content, f, indent=1, sort_keys=True)

        return path

    def _readJson(self, path):
        if not exists(path):
            return None

        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            self.error('Could not read %s: %s' % (path, e))

            return None

    def _getGainsPath(self):
        return self._getExtraPath(GAIN_DIR)

    def _getResidualPath(self):
        return self._getExtraPath(RESIDUAL_DIR)

    def _getSetupPath(self):
        return self._getExtraPath(SETUP_DIR)

    def _getGainImage(self, movieId):
        return os.path.join(self._getGainsPath(), GAIN_FILE_PATTERN % movieId)

    def _getResidualImage(self, movieId):
        return os.path.join(self._getResidualPath(),
                            GAIN_FILE_PATTERN % movieId)

    def _getOrientedGainPath(self):
        return self._getExtraPath(ORIENTED_GAIN_FILE)

    def _getFinalGainPath(self):
        return self._getExtraPath(FINAL_GAIN_FILE)

    def _getGainSetupPath(self):
        return self._getExtraPath(GAIN_SETUP_FILE)

    def _describeOrientation(self, orientation):
        if not orientation:
            return 'no orientation searched'

        return ('%d degrees counterclockwise%s%s, correlation %.4f'
                % (90 * orientation['rotations'],
                   ', mirrored' if orientation['mirror'] else '',
                   ', inverted' if orientation['inverted'] else '',
                   orientation['correlation']))

    def _restoreState(self):
        """ Take back what a previous run achieved.

        The jsons of the program hold the measurements, the output sets hold who
        was published; together they describe the run completely, so a Continue
        neither estimates a movie twice nor forgets a movie it already sent.
        """
        self._collectOneSet(self._getGainsPath(), self.estimated,
                            self.estimatedFailed)
        self._collectOneSet(self._getResidualPath(), self.residual,
                            self.residualFailed)
        self.gainSetup = self._readJson(self._getGainSetupPath())

        for outputName, ids in ((OUTPUT_MOVIES, self.publishedMovies),
                                (OUTPUT_ESTIMATED_GAINS, self.publishedEstimated),
                                (OUTPUT_RESIDUAL_GAINS, self.publishedResidual)):
            # The live attribute first, the file of the run if the output
            # never became one (HermesStreamingBase._getPersistedOutputIds).
            ids.update(self._getPersistedOutputIds(
                outputName, self._possibleOutputs[outputName],
                self._getPath(self._outputSetFile(outputName))))

        self.publishedOriented = bool(self.publishedOriented or
                                      getattr(self, OUTPUT_ORIENTED_GAINS, None))
        self._residualInserted = set(self.residual) | self.residualFailed
        self.insertedIds = (self.publishedMovies | self.estimated.keys()
                            | self.estimatedFailed | self.residual.keys()
                            | self.residualFailed)

        if self.insertedIds:
            self.info('Resuming: %d gain(s) estimated, %d residual, %d '
                      'movie(s) published.'
                      % (len(self.estimated), len(self.residual),
                         len(self.publishedMovies)))

    # --------------------------- INFO functions ------------------------------
    def _validate(self):
        errors = []

        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 threads: one is held by '
                          'the streaming generator and another by the '
                          'executor, the rest estimate movies.')

        if not self.estimateGain.get() and not self.estimateOrientation.get() \
                and not self.estimateResidualGain.get():
            errors.append('Nothing is asked for: enable at least one of the '
                          'three estimations.')

        if self.estimateOrientation.get() and not self.getInputGain():
            errors.append('Estimating the orientation of the gain reference '
                          'needs one to orient: associate a gain image with '
                          'the movies at import time.')

        if self.estimateResidualGain.get() and not self.estimateGain.get() \
                and not self.getInputGain():
            errors.append('The residual gain is what remains after correcting '
                          'with a gain: associate one with the movies or let '
                          'the protocol estimate it.')

        if self.useGpu.get() and not self._gpuIds():
            errors.append('The GPU list "%s" holds no device. Give the ids '
                          '("0", "0,1", "0-3") or run on the CPU.'
                          % self.gpuList.get())

        if not self.inputMovies.get():
            return errors

        firstMovie = self.inputMovies.get().getFirstItem()

        if firstMovie is not None and not exists(firstMovie.getFileName()):
            errors.append('The movie files do not exist. Input movies are '
                          'usually symbolic links: check that they are not '
                          'broken if the project was moved.')

        return errors

    def _summary(self):
        summary = []

        if self.gainSetup and self.gainSetup.get('error'):
            summary.append(yellowStr('The gain of the run could not be '
                                     'established: %s'
                                     % self.gainSetup['error']))
        elif self._finalGainFn():
            summary.append('Gain of the run: %s%s (%s).'
                           % (self.gainSetup['source'],
                              ', normalized to mean 1'
                              if self.gainSetup['normalized'] else '',
                              self._describeOrientation(
                                  self.gainSetup['orientation'])))

        if self.estimated:
            stds = [self.estimated[i]['std'] for i in sorted(self.estimated)
                    if self.estimated[i].get('std') is not None]
            backends = {self.estimated[i].get('backend')
                        for i in self.estimated}
            summary.append('Estimated %d gain(s) from every %d-th frame of '
                           'every %d-th movie, on %s. Dispersion of the gain '
                           'images: mean %.4f, maximum %.4f.'
                           % (len(self.estimated), self.frameStep.get(),
                              self.movieStep.get(), ' / '.join(sorted(backends)),
                              float(np.mean(stds)), float(np.max(stds))))

        if self.estimatedFailed:
            summary.append(yellowStr('%d movie(s) could not be estimated, see '
                                     'the errors.' % len(self.estimatedFailed)))

        if self.residual:
            stds = [self.residual[i]['std'] for i in sorted(self.residual)]
            summary.append('Residual gain after the correction: dispersion '
                           'mean %.4f, maximum %.4f (the lower, the better the '
                           'gain reference fits these movies).'
                           % (float(np.mean(stds)), float(np.max(stds))))

        if not summary:
            summary.append('Nothing estimated yet.')

        return summary

    def _methods(self):
        return ['The gain of %d movie(s) was estimated from every %d-th frame '
                'of the movies with %s, reading them with %s; the gain of the '
                'run comes from the %s%s.'
                % (len(self.estimated) or len(self.residual),
                   self.frameStep.get(), 'the hermes gain program',
                   READER_VITRIO, (self.gainSetup or {}).get('source', 'nothing'),
                   ', normalized to mean 1'
                   if (self.gainSetup or {}).get('normalized') else '')]
