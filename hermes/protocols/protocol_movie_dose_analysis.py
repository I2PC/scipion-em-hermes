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
""" Dose analysis of a set of movies.

 Estimates, for every movie, the mean dose per A2 from a few of its frames,
 compares it with a global reference dose and splits the movies into an
 accepted and a discarded set. It is a quality control step: it detects dose
 inconsistencies and wrongly recorded acquisition metadata, it does not align
 nor correct anything.

 Design of this protocol, which is what makes it different from the xmipp
 version it is derived from:

 * No pixel is ever read inside a step. The frames are read by
   hermes/bin/hermes_dose_analysis.py, launched with runJob, which leaves one
   small json per movie in the run directory.
 * The binary is called with a BATCH of movies, of the size given by the user,
   instead of one movie per step. A batch is read by vitrio in a single
   asynchronous call, which is where the speed comes from: the cost of opening
   a movie is paid once per batch instead of once per three frames.
 * It streams: new movies arriving in the input set are measured in new
   batches, and the outputs stay open until the input closes.
"""
import hashlib
import json
import os
from os.path import exists, getsize

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import Set
import pyworkflow.protocol.constants as cons
import pyworkflow.protocol.params as params
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.utils import Message, makePath, yellowStr

from pwem.objects import SetOfMovies
from pwem.protocols import EMProtocol

from .. import Plugin
from ..lib.attributes import setAttribute
from ..lib.constants import (ATTR_DIFF_DOSE, ATTR_GLOBAL_DOSE, ATTR_MAX_DOSE,
                         ATTR_MEAN_DOSE, ATTR_MIN_DOSE, ATTR_STD_DOSE,
                         ATTR_USING_EXPERIMENTAL, DEFAULT_BATCH_SIZE,
                         DEFAULT_EER_FRAMES, DEFAULT_FRAMES_PER_MOVIE,
                         DEFAULT_MEMORY_BUDGET_MB, DEFAULT_N_SAMPLES,
                         DEFAULT_PERCENTAGE_THRESHOLD, DEFAULT_PERCENTAGE_WINDOW,
                         DEFAULT_WORKERS, DEFAULT_WINDOW, DOSE_DIR,
                         DOSE_DIFF_PLOT, DOSE_FILE_PATTERN, DOSE_PLOT,
                         READER_VITRIO, WARNING_FILE)
from ..lib.dosestats import (acceptanceInterval, faultyPercentage,
                         percentageDifference)
from ..lib.plots import plotDoseAnalysis, plotDoseAnalysisDiff
from ..lib.streaming_base import HermesStreamingBase

DOSE_SCRIPT = 'hermes_dose_analysis.py'
OUTPUT_MOVIES = 'outputMovies'
OUTPUT_MOVIES_DISCARDED = 'outputMoviesDiscarded'
#: metadata dose and experimental dose are taken as agreeing below this
#: percentage difference, and the metadata one is then kept as reference.
DOSE_AGREEMENT_THRESHOLD = 2


class HermesProtMovieDoseAnalysis(HermesStreamingBase, ProtStreamingBase,
                                  EMProtocol):
    """ Analyze the electron dose of a set of movies in batches and separate
    the ones whose dose is inconsistent with the rest of the dataset.

    The input movies may be a static or a streaming set. The protocol estimates
    a global reference dose - the one of the acquisition metadata when it agrees
    with what was measured, the experimental median otherwise - and accepts the
    movies whose measured dose falls within a +-percentage window of it.

    ## Movies per batch

    **Movies per batch** is how many movies are handed to a single call of the
    binary. A large batch amortizes the cost of opening the files and lets the
    reader overlap the IO of the movies, so it is the parameter to grow when
    the analysis is slow; it is bounded by the memory the frames in flight
    occupy, not by correctness. Small batches react faster in streaming, where
    a movie has to wait for its batch to be complete before being measured.

    ## Reading the frames

    The frames are read by vitrio, in one asynchronous call per batch; it is a
    dependency of the plugin, not a choice of the user.
    """
    _label = 'hermes - movie dose analysis'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_MOVIES: SetOfMovies,
                        OUTPUT_MOVIES_DISCARDED: SetOfMovies}

    stepsExecutionMode = cons.STEPS_PARALLEL
    #: how many movies between two refreshes of the plots
    PLOT_UPDATE_INTERVAL = 50

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that must survive a Continue is either in
        # the per-movie json files or in the output sets, and is rebuilt from
        # there by _initialize().
        self.insertedIds = set()
        self._discoveryDone = False
        #: highest input id the watermark discovery has already seen; a
        #: Continue leaves it at zero on purpose, so the first poll rereads
        #: the whole id list - one cheap query - and finds the movies a
        #: previous run discovered but never measured, which live below any
        #: watermark a partial run could have left.
        self._lastInputId = 0
        self.measuredIds = set()
        self.failedIds = set()
        self.acceptedIds = set()
        self.discardedIds = set()
        self.stats = {}
        self.meanDoseById = {}
        self.temporalDoses = []
        self._windowFedIds = set()
        self.differences = []
        self.differenceIds = []
        self.usingExperimental = False
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.dosePerFrame = None
        self._lastPlotCount = 0

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label=Message.LABEL_INPUT)

        eerCondition = ('bool(inputMovies) and '
                        'next(iter(inputMovies.getFiles())).endswith(".eer")')

        form.addParam('inputMovies', params.PointerParam,
                      pointerClass='SetOfMovies', important=True,
                      label=Message.LABEL_INPUT_MOVS,
                      help='Select the movies to analyze. The set may still be '
                           'growing: movies are analyzed as they arrive.')
        form.addParam('batchSize', params.IntParam, default=DEFAULT_BATCH_SIZE,
                      validators=[params.Positive], important=True,
                      label='Movies per batch',
                      expertLevel=cons.LEVEL_ADVANCED,
                      help='Number of movies handed to the dose analysis '
                           'program in one call. Larger batches amortize the '
                           'cost of opening the files and let the reader '
                           'overlap their IO, so they are faster; the limit is '
                           'the memory of the frames in flight. Small batches '
                           'answer sooner in streaming, since a movie is only '
                           'measured once its batch is complete.')
        form.addParam('framesPerMovie', params.IntParam,
                      default=DEFAULT_FRAMES_PER_MOVIE,
                      validators=[params.Positive],
                      label='Frames sampled per movie',
                      help='Frames read from each movie, evenly spread and '
                           'always including the first and the last. Three is '
                           'enough to see a dose that changes during the '
                           'acquisition; more only costs IO.')
        form.addParam('nFrames', params.IntParam, default=DEFAULT_EER_FRAMES,
                      label='Number of EER frames',
                      condition=eerCondition,
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      help='EER movies store subframes, which are grouped into '
                           'this number of frames before being read. Ignored '
                           'for other formats.')
        form.addParam('workers', params.IntParam, default=DEFAULT_WORKERS,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='IO threads per batch',
                      help='Threads the reader uses to go through the batch.')
        form.addParam('memoryBudget', params.IntParam,
                      default=DEFAULT_MEMORY_BUDGET_MB,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Memory per batch (MB)',
                      help='Frames of a batch are read in chunks of at most '
                           'this many megabytes. Raise it on a machine with '
                           'memory to spare, lower it if the analysis of large '
                           'batches of big movies is killed.')
        form.addParam('percentageThreshold', params.FloatParam,
                      default=DEFAULT_PERCENTAGE_THRESHOLD,
                      label='Maximum percentage difference (%)',
                      help='A movie is accepted while its measured dose stays '
                           'within this percentage of the global reference '
                           'dose.')
        form.addParam('nSamples', params.IntParam, default=DEFAULT_N_SAMPLES,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Samples to estimate the median dose',
                      help='How many movies are measured before the global '
                           'reference dose is established. A larger number '
                           'gives a steadier reference but delays the outputs, '
                           'which is only relevant in streaming.')
        form.addParam('window', params.IntParam, default=DEFAULT_WINDOW,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Window step (movies)',
                      help='Every this number of movies the fraction of them '
                           'outside the accepted interval is evaluated, to '
                           'tell a persistent dose anomaly from a single bad '
                           'movie.')
        form.addParam('percentageWindow', params.FloatParam,
                      default=DEFAULT_PERCENTAGE_WINDOW,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Maximum faulty percentage (%)',
                      help='Above this percentage of faulty movies in a window '
                           'a warning is written: the dose problem is probably '
                           'not an isolated one.')
        form.addParam('extraParams', params.StringParam, default='',
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Additional program parameters',
                      help='Passed verbatim to the dose analysis program.')

        self._defineStreamingParams(form)
        form.addParallelSection(threads=4, mpi=1)

    # --------------------------- STEPS functions -----------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers movies, hands them to the binary in batches and keeps going
        while the input set is open; it only leaves when every movie of the
        input has been measured and published, which is what lets the last step
        close the outputs.
        """
        self._initialize()

        while True:
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the run
            # hangs for good with nothing left to do.
            if self._streamingMustStop():
                break

            newIds = self._discoverNewIds()

            if newIds:
                self._insertBatchSteps(newIds)

            if self.finished:
                break

            if self.streamClosed:
                # The generic heartbeat would say "waiting for new input",
                # which is a lie once the input is closed: say what is
                # actually outstanding.
                self.info('Input closed: %d movie(s) still being measured, '
                          '%d waiting to be published.'
                          % (len(self.insertedIds) - len(self.measuredIds)
                             - len(self.failedIds),
                             len(self.measuredIds) - len(self.acceptedIds)
                             - len(self.discardedIds)))

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def doseAnalysisStep(self, movieIds):
        """ Measure one batch: the only place pixels are read, and they are
        read by another process.
        """
        pending = [i for i in movieIds
                   if not exists(self._getDoseResultPath(i))]

        if not pending:
            self.info('Skipping batch of %d movie(s), already measured.'
                      % len(movieIds))
            return

        manifestFn = self._writeManifest(pending)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(DOSE_SCRIPT)
        # Absolute paths: the run directory of the protocol may be given
        # relative to the project, and the program is another process.
        args = '"%s" --manifest "%s" --output-dir "%s" --reader %s ' \
               '--frames-per-movie %d --eer-frames %d --workers %d ' \
               '--memory-budget-mb %d %s' \
               % (script, os.path.abspath(manifestFn),
                  os.path.abspath(self._getDosePath()), READER_VITRIO,
                  self.framesPerMovie.get(), self.nFrames.get(),
                  self.workers.get(), self.memoryBudget.get(),
                  self.extraParams.get())

        self.info('Analyzing %d movie(s) with the %s reader.'
                  % (len(pending), READER_VITRIO))
        # The program reports the movies it could not measure in its json
        # files, so a non zero status is not expected here; when it happens the
        # movies simply stay unmeasured and Continue picks them up again.
        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception:
            # The program died (a crash, a full disk, a killed process) and
            # its json files will never come: unless the batch is marked
            # not measurable the protocol could never finish, and the
            # Continue that would measure these movies again is only
            # reachable once it has. The step still fails, so the run shows
            # why; Continue rebuilds its state from the json files, which
            # do not exist for these ids, and measures them again.
            self.error('The dose program of %d movie(s) failed; they are '
                       'marked as not measurable so the protocol can '
                       'finish, and Continue measures them again.'
                       % len(pending))

            with self._lock:
                self.failedIds.update(pending)

            raise

    def closeOutputStep(self):
        """ Last step: close the outputs and fail if nothing could be measured.
        """
        # An empty discarded set is a valid result, but the viewer expects both
        # outputs to exist.
        for outputName in (OUTPUT_MOVIES, OUTPUT_MOVIES_DISCARDED):
            if not hasattr(self, outputName):
                self._updateOutputSet(outputName, self._createOutputSet(outputName),
                                      Set.STREAM_CLOSED)

        if self.inputSize and not (self.acceptedIds or self.discardedIds):
            raise Exception('The dose could not be measured for any of the %d '
                            'movies, see the errors above. Continue analyzes '
                            'them again.' % self.inputSize)

        self._updateDosePlots(force=True)
        self._closeOutputSet()

    # ------------------------ STREAMING functions ----------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in a single thread: this is the
        only place where the outputs are written, so the batches finishing out
        of order cannot race on them.

        Under the protocol's lock, because the streaming loop discovers new
        movies on the input through the same sqlite connection, and one
        connection cannot serve two threads at the same time.
        """
        # First let the base persist the steps the generator has just added.
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ Gather what the analysis needs from the input set, and take back
        the state of a previous run on Continue.
        """
        makePath(self._getDosePath())

        inputMovies = self.inputMovies.get()
        self.samplingRate = inputMovies.getSamplingRate()
        self.framesRange = inputMovies.getFramesRange()

        dosePerFrame = inputMovies.getAcquisition().getDosePerFrame()

        if dosePerFrame:
            self.dosePerFrame = dosePerFrame
        else:
            self.usingExperimental = True

        # _runSteps forces MODE_RESUME while executing, so the mode the user
        # asked for is kept in _originalRunMode: only a real Continue should
        # adopt the results of the previous run.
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
        """ Movie ids of the input set that no step has been created for yet.

        A watermark query, not a scan: the cost of a poll is the new movies,
        not the dataset. Once the producer has closed, the ids still seen are
        reconciled against the size the set declares, so rows that became
        visible late are still found - and a set that declares more than it
        will ever show fails the run after a while instead of waiting for
        them forever.
        """
        with self._lock:
            if self._discoveryDone:
                # The set was found closed and consistent, and a closed set
                # does not open again; the stream state was left saying so.
                return []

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

    def _insertBatchSteps(self, newIds):
        """ One step per batch of movies, all independent of each other. """
        batchSize = max(1, self.batchSize.get())

        for start in range(0, len(newIds), batchSize):
            batch = sorted(newIds[start:start + batchSize])
            self._insertFunctionStep(self.doseAnalysisStep, batch,
                                     prerequisites=[], needsGPU=False)

        self.info('Inserted %d batch step(s) for %d new movie(s).'
                  % (int(np.ceil(len(newIds) / float(batchSize))), len(newIds)))

    def _collectResults(self):
        """ Read the json files the binary has left behind since the last
        check, and publish whatever they allow to publish.
        """
        newIds = [i for i in sorted(self.insertedIds)
                  if i not in self.measuredIds and i not in self.failedIds
                  and exists(self._getDoseResultPath(i))]

        for movieId in newIds:
            result = self._readDoseResult(movieId)

            if result is None:
                self.failedIds.add(movieId)
                self.error('The dose result of movie %d is unreadable; it is '
                           'left out and Continue measures it again.'
                           % movieId)
                continue

            if result.get('error'):
                self.failedIds.add(movieId)
                self.error('The dose of movie %d could not be measured: %s'
                           % (movieId, result['error']))
                continue

            self.stats[movieId] = result
            self.meanDoseById[movieId] = float(result['mean'])
            self.measuredIds.add(movieId)

        if not self.measuredIds:
            return

        self._ensureGlobalDose()

        if not hasattr(self, 'mu'):
            self.info('Waiting for %d measured movies to set the reference '
                      'dose (%d available).'
                      % (self.nSamples.get(), len(self.meanDoseById)))
            return

        self._feedDoseWindow()
        self._publishResults()
        self._updateDosePlots()

    def _updateFinishedState(self):
        """ Done when the input is closed and every movie of it has been
        accepted, discarded or declared impossible to measure.
        """
        handled = (len(self.acceptedIds) + len(self.discardedIds)
                   + len(self.failedIds))
        wasFinished = self.finished
        self.finished = bool(self.streamClosed and handled >= self.inputSize)

        if self.finished and not wasFinished:
            self.info('All %d input movie(s) analyzed: %d accepted, %d '
                      'discarded, %d not measured.'
                      % (self.inputSize, len(self.acceptedIds),
                         len(self.discardedIds), len(self.failedIds)))
            # The last published batch may have been written while the stream
            # was still considered open.
            self._closeOutputSet()

    # --------------------------- OUTPUT functions ----------------------------
    def _ensureGlobalDose(self):
        """ Establish the reference dose once enough movies are measured. """
        if hasattr(self, 'mu') or not self.meanDoseById:
            return

        enough = len(self.meanDoseById) >= self.nSamples.get()
        complete = self.streamClosed and self._allMeasured()

        if not (enough or complete):
            return

        samples = [self.meanDoseById[i]
                   for i in sorted(self.meanDoseById)[:self.nSamples.get()]]
        experimental = float(np.median(samples))

        if self.dosePerFrame:
            difference = abs(percentageDifference(experimental,
                                                  self.dosePerFrame))

            if difference < DOSE_AGREEMENT_THRESHOLD:
                self.mu = float(self.dosePerFrame)
            else:
                self.mu = experimental
                self.usingExperimental = True
                self.info('The dose per frame of the metadata (%.4f e/A2) '
                          'differs %.2f%% from the measured one (%.4f e/A2), '
                          'using the measured one as reference.'
                          % (self.dosePerFrame, difference, experimental))
        else:
            self.mu = experimental

        self.info('Global dose per frame: %.4f e/A2.' % self.mu)

    def _feedDoseWindow(self):
        """ Follow the dose in acquisition order, movie by movie.

        A full window recomputes the reference when it is the experimental one,
        and warns when too many movies of the window are outside the accepted
        interval: a persistent anomaly is a beam or a metadata problem, not a
        bad movie.
        """
        window = self.window.get()
        lower, upper = self.getLimitIntervals()

        for movieId in sorted(self.meanDoseById):
            if movieId in self._windowFedIds:
                continue

            self._windowFedIds.add(movieId)
            self.temporalDoses.append(self.meanDoseById[movieId])

            if len(self.temporalDoses) % window:
                continue

            if self.usingExperimental:
                self.mu = float(np.median(self.temporalDoses))
                lower, upper = self.getLimitIntervals()
                self.info('Reference dose updated to %.4f e/A2.' % self.mu)

            faulty = faultyPercentage(self.temporalDoses[-window:], lower, upper)
            self.info('Faulty percentage of the last %d movie(s): %.2f%%.'
                      % (window, faulty))

            if faulty > self.percentageWindow.get():
                message = ('%.2f%% of the movies of a window of %d are outside '
                           'the accepted dose interval, above the %.2f%% '
                           'allowed. The dose anomaly is probably not an '
                           'isolated one.'
                           % (faulty, window, self.percentageWindow.get()))
                self.warning(message)

                with open(self._getExtraPath(WARNING_FILE), 'a') as f:
                    f.write(message + '\n')

    def _publishResults(self):
        """ Classify the measured movies that are not published yet. """
        lower, upper = self.getLimitIntervals()
        toPublish = [i for i in sorted(self.meanDoseById)
                     if i not in self.acceptedIds and i not in self.discardedIds]

        if not toPublish:
            return

        # Read under the lock (one connection, several threads), and with
        # the acquisition of the set on the items that lack it: a movie
        # published without it would carry no dose per frame downstream.
        with self._lock:
            movies = self._loadLogicalSetItemsByIds(self._openInputSet(),
                                                    toPublish)

        published = {movie.getObjId() for movie in movies}

        for movieId in toPublish:
            if movieId not in published:
                self.error('Movie %d is no longer in the input set; it is '
                           'left out of the outputs.' % movieId)

        accepted, discarded = [], []

        for movie in movies:
            movieId = movie.getObjId()
            movie.setFramesRange(self.framesRange)
            stats = self.stats[movieId]
            difference = percentageDifference(stats['mean'], self.mu)

            setAttribute(movie, ATTR_MEAN_DOSE, stats['mean'])
            setAttribute(movie, ATTR_STD_DOSE, stats['std'])
            setAttribute(movie, ATTR_MIN_DOSE, stats['min'])
            setAttribute(movie, ATTR_MAX_DOSE, stats['max'])
            setAttribute(movie, ATTR_DIFF_DOSE, difference)
            setAttribute(movie, ATTR_GLOBAL_DOSE, self.mu)
            setAttribute(movie, ATTR_USING_EXPERIMENTAL,
                         self.usingExperimental)

            self.differences.append(difference)
            self.differenceIds.append(movieId)

            if lower <= stats['mean'] <= upper:
                accepted.append(movie)
            else:
                discarded.append(movie)

        self._appendOutputStream(OUTPUT_MOVIES, accepted, self.inputMovies)
        self._appendOutputStream(OUTPUT_MOVIES_DISCARDED, discarded,
                                 self.inputMovies)

        with self._lock:
            self.acceptedIds.update(m.getObjId() for m in accepted)
            self.discardedIds.update(m.getObjId() for m in discarded)

        self.info('Published %d accepted and %d discarded movie(s); acceptance '
                  'interval (%.4f, %.4f) e/A2 around %.4f.'
                  % (len(accepted), len(discarded), lower, upper, self.mu))

    def _outputSetFile(self, outputName):
        return ('moviesDiscarded.sqlite'
                if outputName == OUTPUT_MOVIES_DISCARDED else 'movies.sqlite')

    def _createOutputSet(self, outputName):
        """ A fresh output set, described by the input one. """
        movies = SetOfMovies(filename=self._getPath(self._outputSetFile(outputName)))
        movies.copyInfo(self.inputMovies.get())
        movies.setStreamState(Set.STREAM_OPEN)
        # Write the properties right away: an sqlite without them would be
        # visible to the project in the meantime.
        movies.write()

        return movies

    # The live output sets, their definition and their appends come from
    # HermesStreamingBase (_getOutputStream / _appendOutputStream); the
    # movies are not modified, they are judged, so both outputs are related
    # to the input: a CTF computed on one extends to the other.
    # _updateOutputSet is only used for the empty outputs left behind when
    # nothing could be measured.

    def _hasActiveStreamingWork(self):
        """ A batch still measuring or a measurement still waiting to be
        published is progress, so the terminal stall detector of the base
        stays out of the way while either exists.
        """
        measuring = self.insertedIds - self.measuredIds - self.failedIds
        waiting = self.measuredIds - self.acceptedIds - self.discardedIds

        return bool(measuring or waiting)

    # ------------------------------ PLOTS ------------------------------------
    def _updateDosePlots(self, force=False):
        """ The plots are cheap (a few thousand points), but not free. """
        doneCount = len(self.acceptedIds) + len(self.discardedIds)

        if doneCount <= self._lastPlotCount:
            return

        if not force and not self.finished and \
                doneCount - self._lastPlotCount < self.PLOT_UPDATE_INTERVAL:
            return

        ids = sorted(self.meanDoseById)
        lower, upper = self.getLimitIntervals()
        plotDoseAnalysis(self.getDosePlot(),
                         [self.meanDoseById[i] for i in ids],
                         getattr(self, 'mu', None), lower, upper, ids)
        plotDoseAnalysisDiff(self.getDoseDiffPlot(), self.differences,
                             self.percentageThreshold.get(), self.differenceIds)
        self._lastPlotCount = doneCount

    def getDosePlot(self):
        return self._getExtraPath(DOSE_PLOT)

    def getDoseDiffPlot(self):
        return self._getExtraPath(DOSE_DIFF_PLOT)

    # --------------------------- UTILS functions -----------------------------
    def _getDosePath(self):
        return self._getExtraPath(DOSE_DIR)

    def _getDoseResultPath(self, movieId):
        return os.path.join(self._getDosePath(), DOSE_FILE_PATTERN % movieId)

    def _readDoseResult(self, movieId):
        try:
            with open(self._getDoseResultPath(movieId)) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            self.error('Could not read the dose result of movie %d: %s'
                       % (movieId, e))

            return None

    def _writeManifest(self, movieIds):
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
                                'samplingRate': movie.getSamplingRate()
                                or self.samplingRate,
                                'nFrames': movie.getNumberOfFrames() or 0})

        if not entries:
            self.warning('No movie of this batch is left in the input set.')

            return None

        # Named after the batch, not written out as it: a file name may hold 255
        # bytes, which a batch of a few hundred movies spelled out in full does
        # not. The digest keeps the name short and, being of the ids, the same
        # batch the same file - so a Continue finds the manifest it already wrote.
        digest = hashlib.sha256(repr(sorted(movieIds)).encode()).hexdigest()[:12]
        manifestFn = self._getTmpPath('manifest_%d_%s.json'
                                      % (min(movieIds), digest))

        with open(manifestFn, 'w') as f:
            json.dump(entries, f, indent=1)

        return manifestFn

    def getLimitIntervals(self):
        """ The accepted dose interval around the reference dose. """
        if not hasattr(self, 'mu'):
            return None, None

        return acceptanceInterval(self.mu, self.percentageThreshold.get())

    def _allMeasured(self):
        return (len(self.measuredIds) + len(self.failedIds)
                >= len(self.insertedIds))

    def _restoreState(self):
        """ Take back the measurements of a previous run.

        The json files hold the measurements, the output sets who was accepted
        and who was not; together they describe the run completely, so a
        Continue neither measures a movie twice nor forgets a decision.
        """
        for fileName in os.listdir(self._getDosePath()) \
                if os.path.isdir(self._getDosePath()) else []:
            if not fileName.startswith('movie_') or not fileName.endswith('.json'):
                continue

            movieId = int(fileName[len('movie_'):-len('.json')])
            result = self._readDoseResult(movieId)

            if result is None or result.get('error'):
                self.failedIds.add(movieId)
            else:
                self.stats[movieId] = result
                self.meanDoseById[movieId] = float(result['mean'])
                self.measuredIds.add(movieId)

        for outputName, ids in ((OUTPUT_MOVIES, self.acceptedIds),
                                (OUTPUT_MOVIES_DISCARDED, self.discardedIds)):
            # The live attribute first: the outputs of a project kept in a
            # database never existed as files, and a Continue that did not
            # take back who was published would append them a second time.
            movies = getattr(self, outputName, None)
            fromFile = False

            if movies is None:
                fn = self._getPath(self._outputSetFile(outputName))

                if not (exists(fn) and getsize(fn) > 0):
                    continue

                movies = SetOfMovies(filename=fn)
                movies.loadAllProperties()
                fromFile = True

            try:
                for movie in movies:
                    ids.add(movie.getObjId())
                    globalDose = movie.getAttributeValue(ATTR_GLOBAL_DOSE)
                    usingExperimental = movie.getAttributeValue(
                        ATTR_USING_EXPERIMENTAL)

                    if globalDose is not None:
                        self.mu = float(globalDose)

                    if usingExperimental is not None:
                        self.usingExperimental = bool(usingExperimental)

                    difference = movie.getAttributeValue(ATTR_DIFF_DOSE)

                    if difference is not None:
                        self.differences.append(float(difference))
                        self.differenceIds.append(movie.getObjId())
            finally:
                # Only what this function opened; the live attribute stays
                # connected for the appends that follow.
                if fromFile:
                    movies.close()

        self.insertedIds = self.measuredIds | self.failedIds \
            | self.acceptedIds | self.discardedIds
        self._windowFedIds = set(self.meanDoseById)
        self.temporalDoses = [self.meanDoseById[i]
                              for i in sorted(self.meanDoseById)]

        if self.insertedIds:
            self.info('Resuming: %d movie(s) already measured, %d published.'
                      % (len(self.measuredIds),
                         len(self.acceptedIds) + len(self.discardedIds)))

    # --------------------------- INFO functions ------------------------------
    def _validate(self):
        errors = []

        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 threads: one is held by '
                          'the streaming generator and another by the '
                          'executor, the rest process batches.')

        if self.inputMovies.get() is None:
            return errors

        firstMovie = self.inputMovies.get().getFirstItem()

        if firstMovie is not None and not exists(firstMovie.getFileName()):
            errors.append('The movie files do not exist. Input movies are '
                          'usually symbolic links: check that they are not '
                          'broken if the project was moved.')

        return errors

    def _summary(self):
        if not self.meanDoseById:
            return ['No movie measured yet.']

        lower, upper = self.getLimitIntervals()
        summary = ['Measured %d of %d movie(s) with %d frame(s) each, %d per '
                   'batch.'
                   % (len(self.meanDoseById), self.inputSize,
                      self.framesPerMovie.get(), self.batchSize.get())]

        if hasattr(self, 'mu'):
            summary.append('Global dose per frame: *%.4f e/A2* (%s), accepting '
                           'a %.1f%% difference: (%.4f, %.4f).'
                           % (self.mu,
                              'measured, the metadata one did not agree'
                              if self.usingExperimental else 'from the '
                                                             'acquisition metadata',
                              self.percentageThreshold.get(), lower, upper))
        else:
            summary.append('The reference dose is not established yet: %d of '
                           'the %d movies needed are measured.'
                           % (len(self.meanDoseById), self.nSamples.get()))

        summary.append('Accepted: %d movie(s), discarded: %d, not measured: %d.'
                       % (len(self.acceptedIds), len(self.discardedIds),
                          len(self.failedIds)))

        if exists(self._getExtraPath(WARNING_FILE)):
            summary.append(yellowStr('There are warnings about the dose of '
                                     'whole windows, see %s.' % WARNING_FILE))

        return summary

    def _methods(self):
        return ['The dose of %d movie(s) was estimated from %d frames of each '
                'one, read with %s in batches of %d movie(s).'
                % (len(self.meanDoseById), self.framesPerMovie.get(),
                   READER_VITRIO, self.batchSize.get())]
