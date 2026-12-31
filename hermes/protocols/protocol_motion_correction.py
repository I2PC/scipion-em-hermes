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
""" Motion correction of a set of movies.

 Aligns the frames of every movie and sums them into a micrograph: the same
 algorithm MotionCor3 implements (iterative alignment on a Fourier-cropped
 grid, then a local stage on a patch grid), restated in array operations and
 run on the GPU by hermes/bin/hermes_motion_correction.py.

 Design of this protocol, which is what makes it different from the motioncorr
 version it is derived from:

 * No pixel is read inside a step. The binary is launched with runJob with a
   BATCH of movies and leaves, per movie, one micrograph, one plot and one
   small json in the run directory. The protocol reads the jsons.
 * One process per batch instead of one per movie: the JAX context, the CUDA
   buffers and the gain reference are paid once per batch. The alignment of a
   movie is a few seconds of GPU; the process around MotionCor3 is not.
 * It streams: new movies arriving in the input set are aligned in new
   batches, and the outputs stay open until the input closes.
 * A movie that already has its json and its micrograph is not aligned again,
   which is what makes Continue cheap.

 The shifts are stored as they were measured: the displacement of each frame
 from the first one, in unbinned px, in the orientation of the movie file.
 MotionCor3's TIFF input path reads the frames upside down and its log reports
 the negated displacement, so on TIFF movies both this protocol's micrographs
 and its shifts differ from MotionCor3's by that flip (and its sign): each is
 self-consistent, they are not interchangeable. See CHANGES.txt.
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
from pyworkflow.protocol.constants import GPU_LIST, USE_GPU
from pyworkflow.utils import (Message, getListFromRangeString, makePath,
                              removeBaseExt)

from pwem.objects import (Image, Micrograph, MovieAlignment, SetOfMicrographs,
                          SetOfMovies)
from pwem.protocols import EMProtocol

from .. import Plugin
from ..lib.constants import (DEFAULT_EER_FRAMES, DEFAULT_MC_BATCH_SIZE,
                             DEFAULT_MC_GROUP, DEFAULT_MC_GROUP_LOCAL,
                             DEFAULT_MC_ITERATIONS, DEFAULT_MC_PATCHES,
                             DEFAULT_MC_TOLERANCE, DEFAULT_MEMORY_BUDGET_MB,
                             DEFAULT_WORKERS, MC_DIR, MC_FILE_PATTERN,
                             MC_PLOT_SUFFIX, READERS, READER_VITRIO)
from ..lib.streaming_base import HermesStreamingBase

MC_SCRIPT = 'hermes_motion_correction.py'
OUTPUT_MOVIES = 'outputMovies'
OUTPUT_MICROGRAPHS = 'outputMicrographs'


class HermesProtMotionCorrection(HermesStreamingBase, ProtStreamingBase,
                                 EMProtocol):
    """ Align the frames of a set of movies and sum them into micrographs,
    in batches and on the GPU, with the MotionCor3 algorithm.

    The input movies may be a static or a streaming set. Every movie yields an
    aligned micrograph (binned by the output factor) and the same movie
    carrying its frame alignment, which is what extraction downstream needs.

    ## Movies per batch

    **Movies per batch** is how many movies a single call of the program
    aligns. The cost that a batch amortizes is bigger here than anywhere else
    in the plugin - the JAX context and the CUDA buffers are seconds each, and
    MotionCor3 pays them per movie - so a batch of four is already comfortably
    faster than the reference; the limit is the GPU memory, which is a
    per-movie matter, not the batch size. Small batches react sooner in
    streaming.

    ## Alignment

    The global stage measures one shift per frame against the sum of the
    others, iteratively, on a grid Fourier-cropped to about 2048 px; **frames
    per group** groups the frames for that measurement (1 means every frame
    gets its own shift, as MotionCor3's default). The local stage re-measures
    on a **patch grid** of the globally corrected movie and applies the result
    as a deformation field; "0 0" runs the global stage alone, which is faster
    and is what a well-behaved microscope mostly needs.

    ## GPU

    The alignment is Fourier arithmetic on every frame of the movie and it is
    made for a card. **Use GPU** asks pyworkflow for one; **GPU devices** is
    which physical ones it may use. The program - not this protocol - is what
    puts the assigned card into CUDA_VISIBLE_DEVICES before jax is imported.
    """
    _label = 'hermes - motion correction'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_MOVIES: SetOfMovies,
                        OUTPUT_MICROGRAPHS: SetOfMicrographs}

    stepsExecutionMode = cons.STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that must survive a Continue is either in
        # the per-movie json files or in the output sets, and is rebuilt from
        # there by _initialize().
        self.insertedIds = set()
        self._discoveryDone = False
        #: highest input id the watermark discovery has already seen; a
        #: Continue leaves it at zero on purpose, so the first poll rereads
        #: the whole id list and finds the movies a previous run discovered
        #: but never aligned.
        self._lastInputId = 0
        self.results = {}
        self.alignedIds = set()
        self.failedIds = set()
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label=Message.LABEL_INPUT)

        eerCondition = ('bool(inputMovies) and '
                        'next(iter(inputMovies.getFiles())).endswith(".eer")')

        form.addParam('inputMovies', params.PointerParam,
                      pointerClass='SetOfMovies', important=True,
                      label=Message.LABEL_INPUT_MOVS,
                      help='Select the movies to align. The set may still be '
                           'growing: movies are aligned as they arrive.')
        form.addParam('gainImage', params.PointerParam, pointerClass='Image',
                      default=None, allowsNull=True,
                      label='Gain image',
                      help='The gain reference every frame is divided by '
                           'before being aligned. When empty, the gain '
                           'associated with the input set is used, if any.')
        form.addParam('gainRot', params.IntParam, default=0,
                      validators=[params.Range(0, 3, 'Rotations go from '
                                                     '0 to 3.')],
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Gain rotations (90 degrees, counterclockwise)',
                      help='How many counterclockwise rotations of 90 degrees '
                           'the gain image needs to match the movies.')
        form.addParam('gainFlip', params.IntParam, default=0,
                      validators=[params.Range(0, 2, 'The flip is 0 (none), '
                                                     '1 (left-right) or '
                                                     '2 (up-down).')],
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Gain flip',
                      help='Flip applied to the gain after the rotations: 0 '
                           'none, 1 left-right, 2 up-down.')

        group = form.addGroup('Alignment')
        group.addParam('binFactor', params.FloatParam, default=2.0,
                       validators=[params.GT(
                           0.0, 'Must be greater than zero.')],
                       important=True, label='Dose-weighted binning',
                       help='The output micrographs are the aligned movies '
                            'binned by this factor. MotionCor3 calls it '
                            '-FtBin.')
        group.addParam('tolerance', params.FloatParam,
                       default=DEFAULT_MC_TOLERANCE,
                       validators=[params.Positive],
                       label='Tolerance (px)',
                       help='The alignment stops when no shift moves more '
                            'than this many unbinned pixels in an iteration. '
                            'MotionCor3 -Tol.')
        group.addParam('iterations', params.IntParam,
                       default=DEFAULT_MC_ITERATIONS,
                       validators=[params.Positive],
                       label='Maximum iterations',
                       help='Cap on the iterations of the global stage.')
        group.addParam('group', params.IntParam, default=DEFAULT_MC_GROUP,
                       validators=[params.Positive],
                       label='Frames per group (global)',
                       help='Frames grouped together for the global '
                            'measurement; 1 gives every frame its own shift. '
                            'MotionCor3 -Group.')
        group.addParam('groupLocal', params.IntParam,
                       default=DEFAULT_MC_GROUP_LOCAL,
                       validators=[params.Positive],
                       label='Frames per group (local)',
                       help='Frames per group of the patch stage. MotionCor3 '
                            '-Group for -Patch.')
        group.addParam('patchX', params.IntParam,
                       default=DEFAULT_MC_PATCHES[0],
                       label='Patches X',
                       help='Columns of the patch grid of the local stage; '
                            '0 (with Patches Y) runs the global stage only. '
                            'MotionCor3 -Patch.')
        group.addParam('patchY', params.IntParam,
                       default=DEFAULT_MC_PATCHES[1],
                       label='Patches Y',
                       help='Rows of the patch grid of the local stage.')
        group.addParam('bFactor', params.FloatParam, default=500.0,
                       validators=[params.Positive],
                       expertLevel=cons.LEVEL_ADVANCED,
                       label='B factor',
                       help='The Gaussian filter the correlations start with, '
                            'halved every iteration down to a floor. The '
                            'local stage starts at a fifth of it. MotionCor3 '
                            '-Bft.')
        group.addParam('phaseOnly', params.BooleanParam, default=False,
                       expertLevel=cons.LEVEL_ADVANCED,
                       label='Phase only',
                       help='Correlate the phases of the sums instead of '
                            'their amplitudes. MotionCor3 -PrtBd 2.')

        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_MC_BATCH_SIZE,
                      validators=[params.Positive], important=True,
                      label='Movies per batch',
                      help='Number of movies handed to the alignment program '
                           'in one call. The context and the gain are paid '
                           'once per batch, so larger batches are faster; the '
                           'movies of a batch align one after another, so the '
                           'parallelism comes from running batches at the '
                           'same time. Small batches answer sooner in '
                           'streaming.')
        form.addParam('nFrames', params.IntParam, default=DEFAULT_EER_FRAMES,
                      label='Number of EER frames',
                      condition=eerCondition,
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      help='EER movies store subframes, which are grouped '
                           'into this number of frames before being read. '
                           'Ignored for other formats.')
        form.addParam('workers', params.IntParam, default=DEFAULT_WORKERS,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='IO threads per batch',
                      help='Threads the reader uses to go through a movie.')
        form.addParam('memoryBudget', params.IntParam,
                      default=DEFAULT_MEMORY_BUDGET_MB,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Memory per movie (MB)',
                      help='Frames are read and transformed in chunks of at '
                           'most this many megabytes.')
        form.addParam('extraParams', params.StringParam, default='',
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Additional program parameters',
                      help='Passed verbatim to the alignment program.')

        self._defineStreamingParams(form)

        form.addParam(USE_GPU, params.BooleanParam, default=True,
                      label='Use GPU',
                      help='Align on the GPU. Without one the program falls '
                           'back to the CPU and the run is much slower.')
        form.addParam(GPU_LIST, params.StringParam, default='0',
                      label='GPU devices',
                      help='Which physical GPUs this run may use, as a list '
                           'of ids ("0", "0,1", "0-3"). One card can serve '
                           'the batches of a run one after another; more '
                           'cards let more of them run at the same time.',
                      condition='useGpu')

        form.addParallelSection(threads=4, mpi=1)

    # --------------------------- STEPS functions -----------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers movies, hands them to the binary in batches and keeps going
        while the input set is open; it only leaves when every movie of the
        input has been aligned or declared lost, which is what lets the last
        step close the outputs.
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
                self.info('Input closed: %d movie(s) still being aligned, '
                          '%d waiting to be published.'
                          % (len(self.insertedIds) - len(self.results)
                             - len(self.failedIds),
                             len(self.results) - len(self.alignedIds)))

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def motionCorrectionStep(self, movieIds):
        """ Align one batch: the only place pixels are read, and they are
        read by another process.
        """
        pending = [i for i in movieIds
                   if not exists(self._getMcResultPath(i))]

        if not pending:
            self.info('Skipping batch of %d movie(s), already aligned.'
                      % len(movieIds))
            return

        manifestFn = self._writeManifest(pending)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(MC_SCRIPT)
        # Absolute paths: the run directory of the protocol may be given
        # relative to the project, and the program is another process.
        args = '"%s" --manifest "%s" --output-dir "%s" --reader %s ' \
               '--bin-factor %g --tol %g --group %d --group-local %d ' \
               '--patch %d %d --iterations %d --b-factor %g ' \
               '--eer-frames %d --workers %d --memory-budget-mb %d ' \
               '--gain "%s" --gain-rot %d --gain-flip %d %s%s' \
               % (script, os.path.abspath(manifestFn),
                  os.path.abspath(self._getMcPath()), READER_VITRIO,
                  self.binFactor.get(), self.tolerance.get(),
                  self.group.get(), self.groupLocal.get(),
                  self.patchX.get(), self.patchY.get(),
                  self.iterations.get(), self.bFactor.get(),
                  self.nFrames.get(), self.workers.get(),
                  self.memoryBudget.get(), self._gainFn(),
                  self.gainRot.get(), self.gainFlip.get(),
                  ' --phase-only' if self.phaseOnly.get() else '',
                  self.extraParams.get())
        # The compiled GPU programs live in the run's temp folder (on the SSD):
        # every block of this run shares it, so the JIT compilation is paid once
        # per run instead of once per block. Concurrent blocks are safe - the
        # cache is keyed by program signature and written atomically.
        args += ' --jax-cache "%s"' % os.path.abspath(self._getTmpPath('jaxCache'))
        args += self._deviceArgs()

        self.info('Aligning %d movie(s) with the %s reader.'
                  % (len(pending), READER_VITRIO))
        # The program reports the movies it could not align in its json
        # files, so a non zero status is not expected here; when it happens
        # the movies simply stay unaligned and Continue picks them up again.
        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception:
            # The program died (a crash, an out of memory, a killed process)
            # and its json files will never come: unless the batch is marked
            # failed the protocol could never finish. The step still fails,
            # so the run shows why; Continue rebuilds its state from the json
            # files, which do not exist for these ids, and aligns them again.
            self.error('The alignment program of %d movie(s) failed; they are '
                       'marked as failed so the protocol can finish, and '
                       'Continue aligns them again.' % len(pending))

            with self._lock:
                self.failedIds.update(pending)

            raise

    def closeOutputStep(self):
        """ Last step: close the outputs and fail if nothing was aligned. """
        # An empty micrograph set is not a valid result on its own, but the
        # viewer expects both outputs to exist.
        for outputName in (OUTPUT_MOVIES, OUTPUT_MICROGRAPHS):
            if not hasattr(self, outputName):
                self._updateOutputSet(outputName,
                                      self._createOutputSet(outputName),
                                      Set.STREAM_CLOSED)

        if self.inputSize and not self.alignedIds:
            raise Exception('No movie of the %d could be aligned, see the '
                            'errors above. Continue aligns them again.'
                            % self.inputSize)

        self._closeOutputSet()

    # ------------------------ STREAMING functions ----------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in a single thread: this is the
        only place where the outputs are written, so the batches finishing out
        of order cannot race on them.

        Under the protocol's lock, because the streaming loop discovers new
        movies on the input through the same sqlite connection.
        """
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ Gather what the alignment needs from the input set, and take back
        the state of a previous run on Continue.
        """
        makePath(self._getMcPath())

        inputMovies = self.inputMovies.get()
        self.samplingRate = inputMovies.getSamplingRate()
        self.framesRange = inputMovies.getFramesRange()

        # _runSteps forces MODE_RESUME while executing, so the mode the user
        # asked for is kept in _originalRunMode: only a real Continue should
        # adopt the results of the previous run.
        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        """ The input movies, reread from where they are. """
        return self._loadLogicalSet(self.inputMovies)

    def _discoverNewIds(self):
        """ Movie ids of the input set that no step has been created for yet.

        A watermark query, not a scan: the cost of a poll is the new movies,
        not the dataset. Once the producer has closed, the ids still seen are
        reconciled against the size the set declares.
        """
        with self._lock:
            if self._discoveryDone:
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

            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _insertBatchSteps(self, newIds):
        """ One step per batch of movies, all independent of each other. """
        batchSize = max(1, self.batchSize.get())

        for start in range(0, len(newIds), batchSize):
            batch = sorted(newIds[start:start + batchSize])
            self._insertFunctionStep(self.motionCorrectionStep, batch,
                                     prerequisites=[],
                                     needsGPU=self.usesGpu())

        self.info('Inserted %d batch step(s) for %d new movie(s).'
                  % (int(np.ceil(len(newIds) / float(batchSize))), len(newIds)))

    def _collectResults(self):
        """ Read the json files the binary has left behind since the last
        check, and publish whatever they allow to publish.
        """
        newIds = [i for i in sorted(self.insertedIds)
                  if i not in self.results and i not in self.failedIds
                  and exists(self._getMcResultPath(i))]

        for movieId in newIds:
            result = self._readMcResult(movieId)

            if result is None:
                self.failedIds.add(movieId)
                self.error('The alignment result of movie %d is unreadable; '
                           'it is left out and Continue aligns it again.'
                           % movieId)
                continue

            if result.get('error'):
                self.failedIds.add(movieId)
                self.error('The motion of movie %d could not be corrected: %s'
                           % (movieId, result['error']))
                continue

            self.results[movieId] = result

        if newIds:
            self._publishResults()

    def _updateFinishedState(self):
        """ Done when the input is closed and every movie of it has been
        published or declared impossible to align.
        """
        handled = len(self.alignedIds) + len(self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed and handled >= self.inputSize)

        if self.finished and not wasFinished:
            self.info('All %d input movie(s) aligned: %d published, %d failed.'
                      % (self.inputSize, len(self.alignedIds),
                         len(self.failedIds)))
            self._closeOutputSet()

    # --------------------------- OUTPUT functions ----------------------------
    def _publishResults(self):
        """ Attach the alignment to the movies and build their micrographs. """
        toPublish = [i for i in sorted(self.results)
                     if i not in self.alignedIds]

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

        alignedMovies, micrographs = [], []

        for movie in movies:
            result = self.results[movie.getObjId()]
            alignedMovie = self._createOutputMovie(movie, result)
            alignedMovies.append(alignedMovie)
            micrographs.append(self._createOutputMicrograph(alignedMovie,
                                                            result))

        self._appendOutputStream(OUTPUT_MOVIES, alignedMovies, self.inputMovies)
        self._appendOutputStream(OUTPUT_MICROGRAPHS, micrographs,
                                 self.inputMovies)

        with self._lock:
            self.alignedIds.update(m.getObjId() for m in alignedMovies)

        self.info('Published %d aligned movie(s) and their micrographs.'
                  % len(alignedMovies))

    def _createOutputMovie(self, movie, result):
        """ The input movie carrying the alignment of its frames.

        The shifts are stored as measured - the displacement of each frame
        from the first one, in unbinned px, in the orientation of the movie
        file - and re-anchored to the first frame, which is what Scipion
        consumers of a MovieAlignment expect.
        """
        shifts = np.asarray(result['shifts'], dtype=float)
        first = shifts[0]
        movie.setFramesRange(self.framesRange)
        movie.setAlignment(MovieAlignment(
            first=1, last=len(shifts),
            xshifts=(shifts[:, 0] - first[0]).tolist(),
            yshifts=(shifts[:, 1] - first[1]).tolist()))

        return movie

    def _createOutputMicrograph(self, movie, result):
        """ The aligned, summed movie as a micrograph of the run. """
        micFn = os.path.join(self._getMcPath(), result['micrograph'])
        mic = Micrograph()
        # The id of the movie, so a downstream protocol finds the
        # micrograph of a movie by id, as everywhere else in Scipion.
        mic.copyObjId(movie)
        mic.setMicName(movie.getMicName())
        mic.setFileName(micFn)
        mic.setSamplingRate(float(result['micSamplingRate']))
        mic.plotGlobal = Image(
            location=os.path.join(self._getMcPath(),
                                  removeBaseExt(os.path.basename(
                                      result['filename'])) + MC_PLOT_SUFFIX))

        return mic

    def _outputSetFile(self, outputName):
        return ('micrographs.sqlite' if outputName == OUTPUT_MICROGRAPHS
                else 'movies.sqlite')

    def _createOutputSet(self, outputName):
        """ A fresh output set, described by the input one. """
        outputClass = self._possibleOutputs[outputName]
        outputSet = outputClass(
            filename=self._getPath(self._outputSetFile(outputName)))
        outputSet.copyInfo(self.inputMovies.get())

        if outputName == OUTPUT_MICROGRAPHS:
            # The micrographs live on the binned grid.
            outputSet.setSamplingRate(self.samplingRate *
                                      self.binFactor.get())

        outputSet.setStreamState(Set.STREAM_OPEN)
        # Write the properties right away: an sqlite without them would be
        # visible to the project in the meantime.
        outputSet.write()

        return outputSet

    def _hasActiveStreamingWork(self):
        """ A batch still aligning or a result still waiting to be published
        is progress, so the terminal stall detector of the base stays out of
        the way while either exists.
        """
        aligning = self.insertedIds - set(self.results) - self.failedIds

        return bool(aligning or (set(self.results) - self.alignedIds))

    # ------------------------------ PLOTS ------------------------------------
    # The plot of the shift trajectory of each movie is written by the binary
    # next to its micrograph and travels with the micrograph as plotGlobal,
    # the way the motioncorr viewer expects it.

    # --------------------------- UTILS functions -----------------------------
    def _getMcPath(self):
        return self._getExtraPath(MC_DIR)

    def _getMcResultPath(self, movieId):
        return os.path.join(self._getMcPath(), MC_FILE_PATTERN % movieId)

    def _readMcResult(self, movieId):
        try:
            with open(self._getMcResultPath(movieId)) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            self.error('Could not read the alignment result of movie %d: %s'
                       % (movieId, e))

            return None

    def _gainFn(self):
        """ The gain the program divides by: the one asked for, or the one
        the input set carries, or none.
        """
        gainImage = self.gainImage.get()

        if gainImage is not None:
            return gainImage.getFileName()

        return self.inputMovies.get().getGain() or ''

    def _deviceArgs(self):
        """ The device part of the command line, and nothing else.

        "%(GPU)s" is a placeholder pyworkflow replaces with the GPU ids assigned
        to the step, and it only does so when the placeholder is there and the
        step got a card. It therefore goes last: the replacement is a list
        separated by spaces, and anything written after it would be taken as
        another id.
        """
        if not self.useGpu.get():
            return ' --device cpu'

        if self._gpuIds():
            return ' --device gpu --gpus %(GPU)s'

        return ' --device auto'

    def _gpuIds(self):
        """ The GPU devices of the protocol, as numbers; empty if unusable. """
        try:
            return getListFromRangeString(self.gpuList.get() or '')
        except (ValueError, AttributeError):
            return []

    def _writeManifest(self, movieIds):
        """ Describe the batch for the program. Metadata only. """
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

        # Named after the batch through a digest, as everywhere else in the
        # plugin: the same batch of the same run is always the same file, so a
        # Continue finds the manifest it already wrote.
        digest = hashlib.sha256(repr(sorted(movieIds)).encode()).hexdigest()[:12]
        manifestFn = self._getTmpPath('manifest_%d_%s.json'
                                      % (min(movieIds), digest))

        with open(manifestFn, 'w') as f:
            json.dump(entries, f, indent=1)

        return manifestFn

    def _restoreState(self):
        """ Take back the alignments of a previous run.

        The json files hold the measurements, the output set who was published;
        together they describe the run completely, so a Continue neither
        aligns a movie twice nor publishes it twice.
        """
        mcDir = self._getMcPath()

        for fileName in os.listdir(mcDir) if os.path.isdir(mcDir) else []:
            if not fileName.startswith('movie_') or not fileName.endswith('.json'):
                continue

            movieId = int(fileName[len('movie_'):-len('.json')])
            result = self._readMcResult(movieId)

            if result is None or result.get('error'):
                self.failedIds.add(movieId)
            else:
                self.results[movieId] = result

        # The live attribute first: the outputs of a project kept in a
        # database never existed as files.
        outputMovies = getattr(self, OUTPUT_MOVIES, None)
        fromFile = False

        if outputMovies is None:
            fn = self._getPath(self._outputSetFile(OUTPUT_MOVIES))

            if exists(fn) and getsize(fn) > 0:
                outputMovies = SetOfMovies(filename=fn)
                outputMovies.loadAllProperties()
                fromFile = True

        if outputMovies is not None:
            try:
                self.alignedIds = {movie.getObjId() for movie in outputMovies}
            finally:
                if fromFile:
                    outputMovies.close()

        self.insertedIds = set(self.results) | self.failedIds \
            | self.alignedIds

        if self.insertedIds:
            self.info('Resuming: %d movie(s) already aligned, %d failed.'
                      % (len(self.results), len(self.failedIds)))

    # --------------------------- INFO functions ------------------------------
    def _validate(self):
        errors = []

        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 threads: one is held by '
                          'the streaming generator and another by the '
                          'executor, the rest align batches.')

        if self.inputMovies.get() is None:
            return errors

        firstMovie = self.inputMovies.get().getFirstItem()

        if firstMovie is not None and not exists(firstMovie.getFileName()):
            errors.append('The movie files do not exist. Input movies are '
                          'usually symbolic links: check that they are not '
                          'broken if the project was moved.')

        gainFn = self._gainFn()

        if gainFn and not exists(gainFn):
            errors.append('The gain image %s does not exist.' % gainFn)

        return errors

    def _summary(self):
        if not self.results:
            return ['No movie aligned yet.']

        iterations = [r['iterations'] for r in self.results.values()]
        summary = ['Aligned %d of %d movie(s), %d per batch, with the '
                   'MotionCor3 algorithm on the GPU.'
                   % (len(self.results), self.inputSize, self.batchSize.get())]
        summary.append('Global stage: tolerance %.2f px, %d frame(s) per '
                       'group, %d iteration(s) at most (last movies used '
                       '%d-%d).'
                       % (self.tolerance.get(), self.group.get(),
                          self.iterations.get(), min(iterations),
                          max(iterations)))

        if self.patchX.get() > 1 and self.patchY.get() > 1:
            summary.append('Local stage: %dx%d patches, %d frame(s) per '
                           'group.'
                           % (self.patchX.get(), self.patchY.get(),
                              self.groupLocal.get()))
        else:
            summary.append('Local stage: disabled (global shifts only).')

        summary.append('Micrographs binned x%.2f. Published: %d movie(s), '
                       'failed: %d.'
                       % (self.binFactor.get(), len(self.alignedIds),
                          len(self.failedIds)))

        return summary

    def _methods(self):
        return ['The motion of %d movie(s) was corrected with the MotionCor3 '
                'algorithm (iterative alignment on a Fourier-cropped grid%s), '
                'reading the frames with %s in batches of %d movie(s), and '
                'their frames summed into micrographs binned x%.2f.'
                % (len(self.results),
                   ' plus a %dx%d patch grid' % (self.patchX.get(),
                                                 self.patchY.get())
                   if self.patchX.get() > 1 and self.patchY.get() > 1 else '',
                   READER_VITRIO, self.batchSize.get(), self.binFactor.get())]
