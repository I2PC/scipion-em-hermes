# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * Unit of Bioinformatics (IIBO)
# * Centro de Biología Estructural "Eladio Viñuela Duque" (CIBER, CSIC)
# *
# * This file is part of Scipion:
# *      Copyright (C) 2026, 2027 Centre for Biological Computationing (CBC)
# *
# * Scipion is free software: you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation, either version 3 of the License, or
# * (at your option) any later version.
# *
# * Scipion is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with Scipion.  If not, see <https://www.gnu.org/licenses/>.
# *
# ******************************************************************************
""" Movie maxshift: the movies whose alignment moved too far do not reach
the micrographs.

The logic is xmipp's movie maxshift, ported as-is: an alignment protocol
stores, on every movie it has aligned, the shift of every frame from the
first one, and this protocol reads those shifts - it never aligns anything
and never reads a pixel - and separates the movies that moved too far.

Two measured numbers come out of the trajectory, both in Angstroms (the
shifts are in pixels, the set's sampling rate converts):

* the largest single step between two consecutive frames: a sudden jump -
  a charging event, a stage hit, a bad frame - that no smooth correction
  follows;
* the total travel: the length of the whole path the specimen took across
  the movie, sum of the steps. A movie may take no single big step and
  still wander a great deal.

And four ways of combining them (xmipp's rejection types):

* by frame: reject when the largest step is above the maximum frame shift;
* by whole movie: reject when the total travel is above the maximum movie
  shift;
* by frame and movie: reject only when both are above;
* by frame or movie (the default): reject when either is above.

The movie's decision goes with it: the micrographs the alignment protocol
produced (the summed, and the dose-weighted ones when there is a set of
those) are split too, by the movie's id, into their accepted and
discarded pairs, so the downstream can continue from micrographs as
usual. A movie the alignment left without shifts (or with none) has no
measured motion and passes.

Like the rest of the plugin the protocol is streaming, and it works in
blocks: the movies that arrive are judged in batches, one step per batch,
and published as they are judged, while the alignment that feeds it is
still running. The verdict of every movie is a small json next to the
run, so a Continue judges only what is left.
"""
import json
import os

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import Set
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED, \
    MODE_RESUME
import pyworkflow.protocol.params as params
from pyworkflow.utils import makePath
from pwem.objects import SetOfMicrographs, SetOfMovies
from pwem.protocols import ProtMicrographs

from ..lib.constants import DEFAULT_BATCH_SIZE
from ..lib.streaming_base import HermesStreamingBase

OUTPUT_MOVIES = 'outputMovies'
OUTPUT_MICS = 'outputMicrographs'
OUTPUT_MICS_DW = 'outputMicrographsDoseWeighted'
OUTPUT_MOVIES_DISCARDED = 'outputMoviesDiscarded'
OUTPUT_MICS_DISCARDED = 'outputMicrographsDiscarded'
OUTPUT_MICS_DW_DISCARDED = 'outputMicrographsDoseWeightedDiscarded'

#: Where the per-movie verdicts live, under the extra directory of the run.
MAXSHIFT_DIR = 'maxshift'
VERDICT_FILE_PATTERN = 'verdict_%06d.json'

#: The rejection types, in xmipp's order.
REJ_FRAME = 0
REJ_MOVIE = 1
REJ_AND = 2
REJ_OR = 3
REJ_TYPES = ['by frame', 'by whole movie', 'by frame and movie',
             'by frame or movie']


def motion_numbers(shiftX, shiftY, samplingRate):
    """ The two measured numbers of an alignment trajectory, in Angstroms.

    The largest step between two consecutive frames (a sudden jump) and
    the total travel (the length of the whole path the specimen took),
    each as (max, sum) of the step magnitudes times the sampling rate.
    (None, None) when fewer than two frames carry a shift: with one frame
    there is no step, and the judge then lets the movie pass.
    """
    x = np.asarray(list(shiftX), dtype=np.float64)
    y = np.asarray(list(shiftY), dtype=np.float64)
    n = min(x.size, y.size)

    if n < 2:
        return None, None

    steps = np.hypot(np.diff(x[:n]), np.diff(y[:n])) * float(samplingRate)
    return float(steps.max()), float(steps.sum())


def judge_movie(shiftX, shiftY, samplingRate, rejType, maxFrameShift,
                maxMovieShift):
    """ Why this movie's alignment does not deserve to pass, as a list of
    (criterion, message) - empty when it does - and the two measured
    numbers (None when there is no trajectory to measure).

    The rule is xmipp's: a movie passes without anything to measure
    (no alignment, or a single frame: nothing moved that the alignment
    could see). With a trajectory, the frame condition is the largest
    step over the maximum frame shift, the movie condition is the total
    travel over the maximum movie shift, and how the two are combined is
    the rejection type itself.
    """
    xlist = list(shiftX) if shiftX is not None else []
    ylist = list(shiftY) if shiftY is not None else []

    if not xlist or not ylist:
        return [], None, None

    maxFrame, totalPath = motion_numbers(xlist, ylist, samplingRate)

    if maxFrame is None:
        return [], None, None

    frameUsed = rejType in (REJ_FRAME, REJ_AND, REJ_OR)
    movieUsed = rejType in (REJ_MOVIE, REJ_AND, REJ_OR)
    frameViolated = frameUsed and maxFrame > maxFrameShift
    movieViolated = movieUsed and totalPath > maxMovieShift

    if rejType == REJ_AND:
        rejected = frameViolated and movieViolated
    else:
        rejected = frameViolated or movieViolated

    if not rejected:
        return [], maxFrame, totalPath

    reasons = []

    if frameViolated:
        reasons.append(('frame',
                        'the largest step between two frames is %.1f A, '
                        'above the %.1f A allowed' % (maxFrame,
                                                      maxFrameShift)))

    if movieViolated:
        reasons.append(('movie',
                        'the total travel is %.1f A, above the %.1f A '
                        'allowed' % (totalPath, maxMovieShift)))

    return reasons, maxFrame, totalPath


class HermesProtMovieMaxShift(HermesStreamingBase, ProtStreamingBase,
                              ProtMicrographs):
    """ Split a set of aligned movies (and the micrographs of the
    alignment) into accepted and discarded, as the movies arrive. """
    _label = 'hermes - movie maxshift'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_MOVIES: SetOfMovies,
                        OUTPUT_MICS: SetOfMicrographs,
                        OUTPUT_MICS_DW: SetOfMicrographs,
                        OUTPUT_MOVIES_DISCARDED: SetOfMovies,
                        OUTPUT_MICS_DISCARDED: SetOfMicrographs,
                        OUTPUT_MICS_DW_DISCARDED: SetOfMicrographs}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state; everything that must survive a Continue is in the
        # verdict json files and in the output sets, and is rebuilt from
        # there by _initialize.
        self.insertedIds = set()
        self.decidedIds = set()
        self.publishedIds = set()
        self.failedIds = set()
        self.verdicts = {}
        self._discoveryDone = False
        self._lastMovieId = 0
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.decidedCount = 0
        self.discardedCount = 0
        self._lastOutstanding = None
        # The micrographs of the alignment that made the input movies:
        # the parent's sets, found once, their watermarks, and the ids
        # seen so far in each (by the movie's id), so the decision of a
        # movie goes with its micrograph.
        self._parentMicSets = {}
        self._parentMicMaps = {}
        self._parentMicWatermarks = {}

    # ------------------------------ FORM ------------------------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputMovies', params.PointerParam, important=True,
                      pointerClass='SetOfMovies',
                      label='Input movies',
                      help='A set of previously aligned movies: the '
                           'protocol reads the shifts the alignment '
                           'stored on each movie, and never a pixel. They '
                           'may still be arriving: this protocol is '
                           'streaming.')
        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_BATCH_SIZE,
                      validators=[params.Positive],
                      expertLevel=LEVEL_ADVANCED,
                      label='Movies per batch',
                      help='Movies judged in one step. Judging is cheap, '
                           'so this only sets how often the verdicts are '
                           'published.')

        form.addSection(label='Rejection')
        form.addParam('rejType', params.EnumParam, choices=REJ_TYPES,
                      default=REJ_OR,
                      label='Rejection type',
                      help='How the two measured numbers decide: the '
                           'largest step between two consecutive frames, '
                           'and the total travel across the movie. *By '
                           'frame* rejects the sudden jumps; *by whole '
                           'movie* the accumulated drift; *by frame and '
                           'movie* only what violates both; *by frame or '
                           'movie* (the default) anything that violates '
                           'one of the two.')
        form.addParam('maxFrameShift', params.FloatParam, default=10.0,
                      condition='rejType==%d or rejType==%d or '
                                'rejType==%d' % (REJ_FRAME, REJ_AND,
                                                 REJ_OR),
                      validators=[params.Positive],
                      label='Max. frame shift (A)',
                      help='The largest drift allowed between two '
                           'consecutive frames. A step beyond it is a '
                           'jump no smooth correction follows: a '
                           'charging event, a stage hit, a bad frame.')
        form.addParam('maxMovieShift', params.FloatParam, default=45.0,
                      condition='rejType==%d or rejType==%d or '
                                'rejType==%d' % (REJ_MOVIE, REJ_AND,
                                                 REJ_OR),
                      validators=[params.Positive],
                      label='Max. movie shift (A)',
                      help='The largest total travel allowed across the '
                           'movie: the length of the whole path the '
                           'specimen took. A movie may take no single big '
                           'step and still wander a great deal.')

        self._defineStreamingParams(form)

        # The streaming generator is itself a step (pyworkflow's
        # resumableStepGeneratorStep), so it holds an execution node for
        # the whole run: two nodes are needed, one for it and one for the
        # batches, which is three Scipion threads (the third is the
        # process itself).
        form.addParallelSection(threads=3, mpi=0)

    def _validate(self):
        errors = []

        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 Scipion threads (in '
                          'the Parallelization section): one is held by '
                          'the streaming generator for the whole run, '
                          'another by the batches, and the process itself '
                          'keeps one.')
        inputMovies = self.inputMovies.get()

        if inputMovies is None or inputMovies.getSize() == 0:
            errors.append('The _Input Movies_ must not be empty.')
        elif not inputMovies.getSamplingRate():
            errors.append('The _Input Movies_ carry no sampling rate, and '
                          'the shifts cannot be converted to Angstroms.')
        elif not inputMovies.getFirstItem().hasAlignment():
            errors.append('The _Input Movies_ must come from an '
                          'alignment protocol: the first movie carries '
                          'no shifts to judge.')
        elif self.maxFrameShift.get() <= 0.0:
            errors.append('The maximum frame shift must be positive.')
        elif self.maxMovieShift.get() <= 0.0:
            errors.append('The maximum movie shift must be positive.')

        return errors

    # ------------------------------ STEPS -----------------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop: discover movies, judge them in batches,
        and leave only when every movie that arrived has a published
        verdict. """
        self._initialize()

        while True:
            if self._streamingMustStop():
                break

            self._refreshParentMics()
            newIds = self._discoverNewIds()

            if newIds:
                self._insertBatchSteps(newIds)

            if self.finished:
                break

            outstanding = (len(self.insertedIds) - len(self.decidedIds)
                           - len(self.failedIds),
                           len(self.decidedIds) - len(self.publishedIds))

            if outstanding != self._lastOutstanding:
                self._lastOutstanding = outstanding
                self.info('Waiting: %d movie(s) being judged, %d waiting '
                          'to be published.' % outstanding)

            if self.streamClosed:
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def maxShiftStep(self, movieIds):
        """ Judge one batch: the verdict of each movie becomes a json. """
        pending = [movieId for movieId in movieIds
                   if not os.path.exists(self._getVerdictPath(movieId))]

        if not pending:
            self.info('Skipping batch of %d movie(s), already judged.'
                      % len(movieIds))
            return

        with self._lock:
            movieSet = self._openInputSet()
            samplingRate = self.samplingRate

            for movieId in pending:
                # A clone, because a set hands back one and the same
                # object over and over, filled with the next row each
                # time.
                movie = movieSet.getItem('id', movieId)
                movie = movie.clone() if movie is not None else None

                if movie is None:
                    self._writeVerdict(movieId, {
                        'id': int(movieId), 'error': 'the movie is no '
                        'longer in the input set'})
                    continue

                alignment = movie.getAlignment()
                shiftX, shiftY = alignment.getShifts() \
                    if alignment is not None else (None, None)
                reasons, maxFrame, totalPath = judge_movie(
                    shiftX, shiftY, samplingRate, self.rejType.get(),
                    self.maxFrameShift.get(), self.maxMovieShift.get())

                self._writeVerdict(movieId, {
                    'id': int(movieId),
                    'name': os.path.basename(movie.getFileName() or ''),
                    'accepted': not reasons,
                    'reasons': [[criterion, message]
                                for criterion, message in reasons],
                    'maxFrameShift': maxFrame,
                    'totalPath': totalPath,
                })

    def closeOutputStep(self):
        """ Last step: close the outputs. """
        with self._lock:
            self._collectResults()

            for outputName in self._possibleOutputs:
                outputSet = getattr(self, outputName, None)

                if outputSet is not None:
                    outputSet.setStreamState(Set.STREAM_CLOSED)
                    outputSet.write()
                    self._store(outputSet)

        if self.insertedIds and not self.decidedCount:
            raise Exception('Not a single movie could be judged, see the '
                            'errors above. Continue judges them again.')

        self.info('Judged %d movie(s): %d accepted, %d discarded.'
                  % (self.decidedCount,
                     self.decidedCount - self.discardedCount,
                     self.discardedCount))

    # ---------------------------- STREAMING ---------------------------------
    def _stepsCheck(self):
        """ The only place the outputs are written, under the lock: the
        batches may finish out of order and the generator is reading the
        same input. """
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ What the criteria need from the input, the micrographs the
        alignment made, and what a previous run already decided on
        Continue. """
        makePath(self._getMaxshiftPath())

        movieSet = self.inputMovies.get()
        self.samplingRate = movieSet.getSamplingRate()

        # The micrographs travel with the decision of the movie: the
        # alignment that made the movies also made the micrographs, by
        # the movie's id.
        self._parentMicSets = self._findParentMicSets()

        if not self._parentMicSets:
            self.warning('The input movies have no associated '
                         'micrographs (no outputMicrographs, or '
                         'outputMicrographsDoseWeighted, on the '
                         'protocol that made them): only the movie sets '
                         'will be split.')

        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        return self._loadLogicalSet(self.inputMovies)

    def _discoverNewIds(self):
        """ Movie ids of the input set that no step has been created for -
        the watermark query of the estimation protocol, over the movie
        set. """
        with self._lock:
            if self._discoveryDone:
                return []

            movieSet = self._openInputSet()
            producerClosed = movieSet.isStreamClosed()

            newIds, self._lastMovieId = self._discoverIdsAfter(
                movieSet, self._lastMovieId)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                movieSet, newIds, self.insertedIds, producerClosed)
            newIds = [movieId for movieId in newIds
                      if movieId not in self.insertedIds]
            self.inputSize = movieSet.getSize()
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent:
                self._discoveryDone = True

            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _refreshParentMics(self):
        """ Read each micrograph set of the alignment up to its watermark:
        the micrographs seen so far, by the movie's id, so the decision
        of a movie can find its micrograph when it is published. The
        alignment publishes the movies and their micrographs in the same
        block, so a micrograph is never behind the movie that names it;
        a watermark keeps the cost of a poll at the new rows. """
        with self._lock:
            for outputName, parentSet in list(self._parentMicSets.items()):
                try:
                    parentSet.loadAllProperties()
                    lastId = self._parentMicWatermarks.setdefault(
                        outputName, 0)
                    newIds, self._parentMicWatermarks[outputName] = \
                        self._discoverIdsAfter(parentSet, lastId)

                    # Clones: a set hands back one and the same object
                    # over and over, and these have to outlive the loop.
                    for mic in self._loadLogicalSetItemsByIds(parentSet,
                                                              newIds):
                        self._parentMicMaps[outputName][mic.getObjId()] = \
                            mic
                except Exception as error:
                    # The set of the alignment disappeared (the run was
                    # cleaned): the movies keep being judged, without
                    # their micrographs.
                    self.warning('The micrograph set %s of the alignment '
                                 'cannot be read (%s): the movies will '
                                 'be split without them.'
                                 % (outputName, error))
                    self._parentMicSets.pop(outputName, None)
                    self._parentMicMaps.pop(outputName, None)
                    self._parentMicWatermarks.pop(outputName, None)

    def _insertBatchSteps(self, newIds):
        """ One judged batch per step, chained: judging is cheap and in
        this process, and one step per block is what makes the progress
        of the run readable in the step list. """
        batchSize = max(1, self.batchSize.get())
        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(newIds), batchSize):
            batch = sorted(newIds[start:start + batchSize])
            previous = self._insertFunctionStep(
                self.maxShiftStep, batch,
                prerequisites=[previous] if previous else [],
                needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d batch step(s) for %d new movie(s).'
                  % (int(-(-len(newIds) // batchSize)), len(newIds)))

    def _collectResults(self):
        """ Publish every judged movie that is not published yet, into the
        accepted or the discarded pair, with its micrographs. """
        # Everything inserted that has no verdict published yet - decided
        # or not: after a Continue the decided ones are exactly the
        # verdicts that were written but never made it to an output, and
        # they are published from the very same json.
        ready = [movieId for movieId in sorted(self.insertedIds)
                 if movieId not in self.failedIds
                 and movieId not in self.publishedIds]

        if not ready:
            return

        movieSet = self._openInputSet()
        accepted = []
        discarded = []

        for movieId in ready:
            path = self._getVerdictPath(movieId)

            if not os.path.exists(path):
                continue

            verdict = self._readVerdict(movieId)

            if verdict is None or verdict.get('error'):
                self.failedIds.add(movieId)
                self.error('The movie %d could not be judged: %s'
                           % (movieId, (verdict or {}).get('error',
                                                           'unreadable '
                                                           'verdict')))
                continue

            movie = movieSet.getItem('id', movieId)

            if movie is None:
                self.failedIds.add(movieId)
                self.error('Movie %d is no longer in the input set; it '
                           'cannot be published.' % movieId)
                continue

            movie = movie.clone()
            mics = {}

            for outputName, parentSet in self._parentMicSets.items():
                mic = self._parentMicMaps[outputName].get(movieId)

                if mic is None:
                    # The watermark may be behind this movie: the
                    # alignment writes the movie set and the micrograph
                    # set one after the other, and the movie can be
                    # published in between. Ask the set directly, and
                    # keep the answer for the watermark.
                    try:
                        mic = parentSet.getItem('id', movieId)
                    except (KeyError, UnboundLocalError):
                        mic = None

                    if mic is not None:
                        self._parentMicMaps[outputName][movieId] = mic

                if mic is not None:
                    mics[outputName] = mic.clone()

            self.decidedIds.add(movieId)
            self.verdicts[movieId] = verdict

            if verdict['accepted']:
                accepted.append((movie, mics))
            else:
                # The discarded items say why they were discarded, and
                # they are disabled: xmipp's convention, and the viewer
                # shows them greyed.
                movie.setEnabled(False)

                for mic in mics.values():
                    mic.setEnabled(False)

                movie.setObjComment('hermes maxshift: %s'
                                    % '; '.join(message
                                                for _, message
                                                in verdict['reasons']))
                discarded.append((movie, mics))

        if accepted:
            self._publish(OUTPUT_MOVIES, OUTPUT_MICS, OUTPUT_MICS_DW,
                          accepted)

        if discarded:
            self._publish(OUTPUT_MOVIES_DISCARDED, OUTPUT_MICS_DISCARDED,
                          OUTPUT_MICS_DW_DISCARDED, discarded)

        published = len(accepted) + len(discarded)

        if published:
            self.publishedIds.update(movieId for movieId in ready
                                     if movieId in self.decidedIds)

        self.decidedCount = len(self.decidedIds)
        self.discardedCount = sum(1 for movieId in self.decidedIds
                                  if not self.verdicts[movieId]['accepted'])

    def _publish(self, moviesName, micsName, micsDWName, pairs):
        """ Append the movies and their micrographs to their output sets. """
        self._appendOutputStream(moviesName,
                                 [movie for movie, _ in pairs],
                                 self.inputMovies)

        for outputName, outName in ((OUTPUT_MICS, micsName),
                                    (OUTPUT_MICS_DW, micsDWName)):
            mics = [mics[outputName] for _, mics in pairs
                    if outputName in mics]

            if mics and outputName in self._parentMicSets:
                self._appendOutputStream(outName, mics,
                                         self._parentMicSets[outputName])

    def _findParentMicSets(self):
        """ The micrograph sets the protocol that made the input movies
        published, by attribute name: the movies and their micrographs
        are one row per movie in each, the micrograph carrying the
        movie's id. """
        found = {}

        try:
            parent = self.getMapper().getParent(self.inputMovies.get())
        except Exception:
            parent = None

        if parent is None:
            return found

        for name in (OUTPUT_MICS, OUTPUT_MICS_DW):
            parentSet = getattr(parent, name, None)

            if parentSet is not None:
                found[name] = parentSet
                self._parentMicMaps[name] = {}

        return found

    def _updateFinishedState(self):
        handled = len(self.decidedIds) + len(self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed
                             and handled >= len(self.insertedIds)
                             and len(self.publishedIds)
                             >= len(self.decidedIds))

        if self.finished and not wasFinished:
            self.info('All %d input movie(s) judged: %d accepted, %d '
                      'discarded, %d could not be judged.'
                      % (len(self.insertedIds),
                         self.decidedCount - self.discardedCount,
                         self.discardedCount, len(self.failedIds)))

    def _restoreState(self):
        """ Take back the verdicts of a previous run: the json files say
        what was decided, the output sets who was published. """
        for fileName in os.listdir(self._getMaxshiftPath()) \
                if os.path.isdir(self._getMaxshiftPath()) else []:
            if not fileName.startswith('verdict_') \
                    or not fileName.endswith('.json'):
                continue

            movieId = int(fileName[len('verdict_'):-len('.json')])
            verdict = self._readVerdict(movieId)

            if verdict is None or verdict.get('error'):
                self.warning('Movie %d had an unreadable verdict in the '
                             'previous run; it will be judged again.'
                             % movieId)

                try:
                    os.remove(self._getVerdictPath(movieId))
                except OSError:
                    self.failedIds.add(movieId)
                continue

            self.verdicts[movieId] = verdict
            self.decidedIds.add(movieId)

        # The movie outputs only: they carry the movie ids of the input,
        # while the micrograph outputs carry micrograph ids - the same
        # numbers here by construction, but another set's rows.
        for outputName in (OUTPUT_MOVIES, OUTPUT_MOVIES_DISCARDED):
            self.publishedIds |= self._getPersistedOutputIds(
                outputName, SetOfMovies,
                self._getPath(self._outputFileName(outputName)))

        self.decidedIds |= self.publishedIds & self.insertedIds
        self.insertedIds = self.decidedIds | self.failedIds
        self.decidedCount = len(self.decidedIds)
        self.discardedCount = sum(1 for movieId in self.decidedIds
                                  if not self.verdicts[movieId]['accepted'])

        if self.insertedIds:
            self.info('Resuming: %d movie(s) already judged, %d '
                      'published.'
                      % (len(self.decidedIds), len(self.publishedIds)))

    def _hasActiveStreamingWork(self):
        deciding = self.insertedIds - self.decidedIds - self.failedIds
        waiting = self.decidedIds - self.publishedIds

        return bool(deciding or waiting)

    # ------------------------------ OUTPUTS ---------------------------------
    @staticmethod
    def _outputFileName(outputName):
        """ The sqlite of each of the six outputs. """
        discarded = outputName in (OUTPUT_MOVIES_DISCARDED,
                                   OUTPUT_MICS_DISCARDED,
                                   OUTPUT_MICS_DW_DISCARDED)
        suffix = '_discarded' if discarded else ''

        if outputName in (OUTPUT_MOVIES, OUTPUT_MOVIES_DISCARDED):
            return 'movies%s.sqlite' % suffix

        if outputName in (OUTPUT_MICS_DW, OUTPUT_MICS_DW_DISCARDED):
            return 'micrographs_dose_weighted%s.sqlite' % suffix

        return 'micrographs%s.sqlite' % suffix

    def _createOutputSet(self, outputName):
        """ One of the six outputs, described by its own input: the movie
        sets by the movie set in, the micrograph sets by the parent's
        micrograph set (its sampling rate, its dose information). """
        if outputName in (OUTPUT_MOVIES, OUTPUT_MOVIES_DISCARDED):
            inputSet = self.inputMovies.get()
            outputSet = SetOfMovies(filename=self._getPath(
                self._outputFileName(outputName)))
        else:
            parentName = OUTPUT_MICS_DW if outputName in (OUTPUT_MICS_DW,
                                                          OUTPUT_MICS_DW_DISCARDED) \
                else OUTPUT_MICS
            inputSet = self._parentMicSets[parentName]
            inputSet.loadAllProperties()
            outputSet = SetOfMicrographs(filename=self._getPath(
                self._outputFileName(outputName)))

        outputSet.copyInfo(inputSet)
        outputSet.setStreamState(Set.STREAM_OPEN)
        outputSet.write()

        return outputSet

    # ------------------------------ VERDICTS --------------------------------
    def _getMaxshiftPath(self):
        return self._getExtraPath(MAXSHIFT_DIR)

    def _getVerdictPath(self, movieId):
        return os.path.join(self._getMaxshiftPath(),
                            VERDICT_FILE_PATTERN % int(movieId))

    def _writeVerdict(self, movieId, verdict):
        """ Write-then-rename, as everywhere: a half-written verdict is
        worse than none. """
        destination = self._getVerdictPath(movieId)
        temporary = destination + '.tmp'

        with open(temporary, 'w') as out:
            json.dump(verdict, out)
        os.replace(temporary, destination)

    def _readVerdict(self, movieId):
        path = self._getVerdictPath(movieId)

        if not os.path.exists(path):
            return None

        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError as error:
            self.error('Could not read %s: %s' % (path, error))
            return None

    # ------------------------------- INFO -----------------------------------
    def _summary(self):
        # Everything is counted from what survives a reload of the
        # protocol - the output sets and the verdict jsons of the run -
        # because the summary is rendered by whoever asks for it: the
        # desktop after reopening the project, the web inside a child
        # process that loads the protocol afresh. The runtime attributes
        # of the run are not stored anywhere, and a summary that read
        # them would say "nothing judged" over a finished run.
        acceptedSet = getattr(self, OUTPUT_MOVIES, None)
        discardedSet = getattr(self, OUTPUT_MOVIES_DISCARDED, None)
        accepted = acceptedSet.getSize() if acceptedSet is not None else 0
        discarded = (discardedSet.getSize()
                     if discardedSet is not None else 0)
        judged = accepted + discarded

        verdicts = self.verdicts or self._scanVerdicts()
        failed = (len(self.failedIds) if self.verdicts
                  else sum(1 for verdict in verdicts.values()
                           if verdict.get('error')))

        if not judged and not failed:
            return ['No movie has been judged yet.']

        byCriterion = {}
        frameShifts = []
        travels = []

        for verdict in verdicts.values():
            for criterion, _ in verdict.get('reasons', []):
                byCriterion[criterion] = byCriterion.get(criterion, 0) + 1

            if verdict.get('maxFrameShift') is not None:
                frameShifts.append(float(verdict['maxFrameShift']))
                travels.append(float(verdict['totalPath']))

        message = ['%d movie(s) judged (%d accepted, %d discarded).'
                   % (judged, accepted, discarded),
                   '*Criteria*:',
                   ' - _Rejection_: %s' % REJ_TYPES[self.rejType.get()]]

        if self.rejType.get() in (REJ_FRAME, REJ_AND, REJ_OR):
            count = byCriterion.get('frame', 0)
            message.append(' - _Frame shift_ max %.1f A%s %d discarded'
                           % (self.maxFrameShift.get(),
                              '' if not count else '  (%d)' % count,
                              count))

        if self.rejType.get() in (REJ_MOVIE, REJ_AND, REJ_OR):
            count = byCriterion.get('movie', 0)
            message.append(' - _Movie shift_ max %.1f A%s %d discarded'
                           % (self.maxMovieShift.get(),
                              '' if not count else '  (%d)' % count,
                              count))

        if frameShifts:
            message.append('Largest step between frames: %.1f A on '
                           'average, %.1f A at the worst.'
                           % (sum(frameShifts) / len(frameShifts),
                              max(frameShifts)))
            message.append('Total travel: %.1f A on average, %.1f A at '
                           'the worst.'
                           % (sum(travels) / len(travels),
                              max(travels)))

        if failed:
            message.append('%d movie(s) could not be judged.' % failed)

        return message

    def _scanVerdicts(self):
        """ The verdicts as they live on disk, for a summary rendered over
        a reloaded protocol - the run's own dict died with its process. """
        verdicts = {}
        path = self._getMaxshiftPath()

        if os.path.isdir(path):
            for fileName in os.listdir(path):
                if not fileName.startswith('verdict_') \
                        or not fileName.endswith('.json'):
                    continue

                try:
                    movieId = int(fileName[len('verdict_'):-len('.json')])
                except ValueError:
                    continue

                verdict = self._readVerdict(movieId)

                if verdict is not None:
                    verdicts[movieId] = verdict

        return verdicts
