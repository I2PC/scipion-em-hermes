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

 The shifts are stored as they were measured: the physical displacement of each
 frame from the first one, in unbinned px, in the orientation of the movie file,
 with the x and the y component carrying the very same meaning (a positive value
 is the frame content sitting further along that axis). MotionCor3's log reports
 the negated displacement and its TIFF path also reads the frames upside down,
 so on TIFF movies its x and y do not mean the same thing as each other; this
 protocol's do, which is why its global-shifts plot can look x-mirrored against
 the motioncorr plugin's. Each is self-consistent, they are not interchangeable.
 See CHANGES.txt.
"""
import hashlib
import json
import os
import time
from os.path import exists, getsize

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import CsvList, Set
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
from ..lib.attributes import setAttribute
from ..lib.constants import (ATTR_MC_DRIFT, ATTR_MC_UNMODELLED,
                             DEFAULT_EER_FRAMES, DEFAULT_MC_BATCH_SIZE,
                             DEFAULT_MC_GROUP, DEFAULT_MC_GROUP_LOCAL,
                             DEFAULT_MC_ITERATIONS, DEFAULT_MC_PATCHES,
                             DEFAULT_MC_TOLERANCE, DEFAULT_MEMORY_BUDGET_MB,
                             DEFAULT_OUTPUT_DTYPE, MC_DIR, MC_FILE_PATTERN,
                             MC_PLOT_SUFFIX, OUTPUT_DTYPES, READERS,
                             READER_VITRIO)
from ..lib.streaming_base import HermesStreamingBase

MC_SCRIPT = 'hermes_motion_correction.py'
OUTPUT_MOVIES = 'outputMovies'
OUTPUT_MICROGRAPHS = 'outputMicrographs'

#: The two gain orientations the form offers, in the order the program
#: applies them: rot90 first, then the mirror.
GAIN_ROTATIONS = ['no rotation', '90 degrees', '180 degrees', '270 degrees']
GAIN_FLIPS = ['no flip', 'left-right', 'up-down']


def gainShapeAfter(shape, rotations=0, flip=0):
    """ The shape (rows, cols) of a gain after the orientation the program
    gives it. Only the rotation moves the shape, and only when it is odd;
    the mirror sends the rows and columns through the same order the other
    way, and changes nothing else. """
    rows, cols = shape

    if int(rotations) % 2:
        rows, cols = cols, rows

    return (rows, cols)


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
    MotionCor3 pays them per movie - so the default is a batch of sixteen: at
    four, the process startup alone is worth about a third of a movie's
    alignment. The memory of a batch is flat per movie, so a long batch costs
    nothing; small batches only answer sooner in streaming.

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
        #: ids of every movie whose block has run, whether or not the program
        #: wrote a result for it. The run ladder (stage < 6) writes no results
        #: at all, and "done" must be measured in blocks then, not in the
        #: published rows a full run counts.
        self.blockDoneIds = set()
        #: set when a block's program has returned, so the executor's poll
        #: collects and publishes that whole block once, instead of publishing
        #: each movie the moment its json appears (a database round trip per
        #: movie). Transient: a Continue re-runs the blocks, and the ones whose
        #: jsons already exist return at once and set it again.
        self._blockDone = False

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
        # The gain reference is the one the set carries (as the motioncorr
        # protocol uses it), not a free pointer: a set of movies comes with
        # its gain, and picking a different one here would be a way to divide
        # by something the movies were not shot with. Its orientation is set in
        # the "Gain and defects" section.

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
                       expertLevel=cons.LEVEL_ADVANCED,
                       label='Tolerance (px)',
                       help='The alignment stops when no shift moves more '
                            'than this many unbinned pixels in an iteration. '
                            'MotionCor3 -Tol.')
        group.addParam('iterations', params.IntParam,
                       default=DEFAULT_MC_ITERATIONS,
                       validators=[params.Positive],
                       expertLevel=cons.LEVEL_ADVANCED,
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
        group.addParam('patchOverlap', params.IntParam, default=0,
                       validators=[params.Range(0, 100, 'Overlap is a '
                                                      'percentage, 0 to 100.')],
                       label='Patches overlap (%)',
                       help='How much each patch overlaps its neighbour, per '
                            'dimension. The patch centres keep the tiling '
                            'distance and the patches grow around them, so a '
                            'bigger overlap measures the field on more, '
                            'overlapping windows. MotionCor3 parses a third '
                            '-Patch value for this and ignores it; here it is '
                            'real. 0 (the default) is the non-overlapping grid.')
        group.addParam('bFactor', params.FloatParam, default=500.0,
                       validators=[params.Positive],
                       expertLevel=cons.LEVEL_ADVANCED,
                       label='B factor',
                       help='A Gaussian low-pass, in A^2, applied to the '
                            'cross-correlations that are searched for the shift '
                            'peak. A larger B keeps only the low frequencies at '
                            'the first iteration - a coarse, robust peak that '
                            'cannot lock onto noise - and the filter is relaxed '
                            'each iteration until it barely bites. MotionCor3 '
                            '-Bft (default 500). Leave it unless a very noisy '
                            'movie aligns to a spurious peak.')
        group.addParam('phaseOnly', params.BooleanParam, default=False,
                       expertLevel=cons.LEVEL_ADVANCED,
                       label='Phase only',
                       help='Divide the cross-correlation by the amplitude of '
                            'the spectrum, so every frequency votes equally '
                            'instead of the strong ones dominating. It sharpens '
                            'the peak when the frames differ a lot in contrast, '
                            'at the cost of trusting high-frequency noise. '
                            'MotionCor3 -PhaseOnly; off is the reference.')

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
        # There is no separate "IO threads" parameter: the general thread
        # count (the parallel section below) is the one the user sets, and the
        # reader is handed a share of it (see _ioThreads). Asking twice for
        # the same thing, on two different lines of the form, is where users
        # get lost.
        form.addParam('memoryBudget', params.IntParam,
                      default=DEFAULT_MEMORY_BUDGET_MB,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Memory per movie (MB)',
                      help='Frames are read and transformed in chunks of at '
                           'most this many megabytes.')
        form.addParam('micPrecision', params.EnumParam,
                      choices=OUTPUT_DTYPES,
                      default=OUTPUT_DTYPES.index(DEFAULT_OUTPUT_DTYPE),
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Micrograph precision',
                      help='Storage type of the output micrographs. Half '
                           'precision halves the size of the output and is '
                           'well within the precision of a micrograph summed '
                           'from tens of frames; choose full precision only '
                           'for a consumer that cannot read half-precision '
                           'MRC.')
        form.addParam('splitEvenOdd', params.BooleanParam, default=False,
                      label='Save even and odd micrographs',
                      help='Besides the sum of all the frames, also write the '
                           'sum of the odd frames and the sum of the even ones '
                           '(two more micrographs per movie, _EVN and _ODD). The '
                           'frames are aligned once, all together, and only the '
                           'summing splits - as MotionCor3 does. The odd/even '
                           'pair is a quick check that the motion is smooth '
                           '(they should look alike) and a way to see the early '
                           'and late dose separately.')
        form.addParam('doApplyDoseFilter', params.BooleanParam, default=True,
                      label='Apply dose weighting to the sum',
                      help='Weight each frame by the accumulated beam dose '
                           'before summing, so late (more damaged) frames '
                           'contribute less at high resolution. This needs the '
                           'per-frame dose and the voltage on the input set; '
                           'when either is missing it is skipped, as '
                           'MotionCor3 does. It changes only the summed '
                           'micrograph, never the alignment.')
        form.addParam('logShifts', params.BooleanParam, default=False,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Print the per-frame shifts to the log',
                      help='Write the whole per-frame shift table of each movie '
                           'to the run log, as it finishes. The two numbers that '
                           'sum it up (drift and unmodelled motion) are always '
                           'on the output micrograph, so this is for looking at '
                           'a single movie up close; off by default, because a '
                           'run of fifty movies wants the log to stay readable.')
        form.addParam('stage', params.IntParam, default=6,
                      validators=[params.Range(1, 6)],
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Pipeline stage',
                      help='Stop the program after this stage: 1 decode, '
                           '2 +FFT and upload, 3 +global alignment, 4 +patch '
                           'alignment, 5 +sum, 6 +write the outputs. Below 6 '
                           'nothing is written and the output sets stay '
                           'empty: this is the timing ladder, the program '
                           'prints the mean wall and CPU time of every stage '
                           'that ran. Leave at 6 for a real run.')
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

        form.addSection(label='Gain and defects')
        form.addParam('gainRot', params.EnumParam,
                      choices=GAIN_ROTATIONS,
                      default=0, display=params.EnumParam.DISPLAY_COMBO,
                      label='Rotate gain reference',
                      help='Counterclockwise rotation of the gain the input set '
                           'carries, to line it up with the movies. The gain '
                           'itself is taken from the set, not chosen here.')
        form.addParam('gainFlip', params.EnumParam,
                      choices=GAIN_FLIPS,
                      default=0, display=params.EnumParam.DISPLAY_COMBO,
                      label='Flip gain reference',
                      help='Mirror applied to the gain after the rotation.')

        form.addSection(label='EER')
        form.addParam('eerText', params.LabelParam,
                      label='These options are ignored for non-EER movies.')
        form.addParam('nFrames', params.IntParam, default=DEFAULT_EER_FRAMES,
                      label='Number of EER frames',
                      condition=eerCondition,
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      help='EER movies store subframes, which are grouped into '
                           'this number of frames before being read.')
        form.addParam('eerUpsample', params.EnumParam, default=0,
                      choices=['1x', '2x', '4x'],
                      display=params.EnumParam.DISPLAY_HLIST,
                      label='EER upsampling',
                      condition=eerCondition,
                      help='EER events are stored with a sub-pixel position, '
                           'finer than a detector pixel. Rendering them onto a '
                           'grid 2x or 4x finer (MotionCor3 -EerSampling) '
                           'recovers that resolution: the frames are larger, '
                           'their pixel F times smaller, and so is the output '
                           'micrograph. A file whose events are placed coarser '
                           'than the asked factor is rendered at the finest it '
                           'supports. The frames grow F times on each axis, so '
                           'so does the cost of reading and aligning them.')

        form.addSection(label='Super resolution')
        form.addParam('superResolution', params.BooleanParam, default=False,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Post-acquisition super resolution (2x)',
                      help='Pixel-double every frame by nearest-neighbour '
                           'replication (each pixel becomes a 2x2 block of '
                           'identical sub-pixels) before the alignment, halve '
                           'the effective pixel size, and align and sum on that '
                           'finer grid. The sub-pixel drift between frames then '
                           'diversifies the replicated sub-pixels into real '
                           'high-resolution information in the summed '
                           'micrograph. Use it when the data already reaches (or '
                           'is limited by) the physical Nyquist of the detector '
                           'and there is inter-frame drift; the downstream CTF '
                           'estimation, extraction and refinement then run at '
                           'the halved pixel size (the output micrographs '
                           'already carry it). It doubles the frames on each '
                           'axis, so reading and aligning cost about four times. '
                           'Composes with EER upsampling. Method: Burton-Smith & '
                           'Murata, "Post-acquisition super resolution for '
                           'cryo-electron microscopy", IUCrJ 13(5):589-605 '
                           '(2026), https://dx.doi.org/10.1107/S2052252526005348.')

        form.addSection(label='Mag. correction')
        form.addParam('doMagCor', params.BooleanParam, default=False,
                      label='Correct anisotropic magnification?',
                      help='Stretch the aligned micrograph along one axis to '
                           'undo an anisotropic magnification. Like MotionCor3 '
                           'this is applied to the final sum only - the '
                           'alignment runs on the un-stretched frames. Off, and '
                           'equal scale factors below, leave the image '
                           'untouched.')
        form.addParam('scaleMaj', params.FloatParam, default=1.0,
                      condition='doMagCor',
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      label='Major scale factor',
                      help='Scale of the axis the correction stretches, relative '
                           'to the other. 1.0 does nothing.')
        form.addParam('scaleMin', params.FloatParam, default=1.0,
                      condition='doMagCor',
                      validators=[params.GT(0, 'Must be greater than zero.')],
                      label='Minor scale factor',
                      help='Scale of the other axis; only the ratio to the major '
                           'factor is used.')
        form.addParam('angDist', params.FloatParam, default=0.0,
                      condition='doMagCor',
                      label='Distortion angle (deg)',
                      help='The major axis, in degrees from the horizontal of the '
                           'displayed micrograph (counterclockwise).')

        # The thread count is what the binary decodes a movie on (see
        # _ioThreads): one reader decodes at the speed of one core whatever
        # the format, so this number is the decode parallelism, and eight
        # shards is where the measurement stops buying anything back.
        form.addParallelSection(threads=8, mpi=1)

    def _streamingSleepOnWait(self):
        """ The idle poll, without the announcement.

        The base class logs "Waiting N now before checking again for new
        input" on every poll, and a run with a closed input does that every
        ten seconds for as long as the last movie takes. The poll sleeps in
        silence instead: the log already says what changes (a batch inserted,
        the input closing, a movie published), and a timer announcing that it
        is about to wait is the one line users want gone.
        """
        sleepOnWait = self._getStreamingSleepOnWait()

        if sleepOnWait > 0:
            time.sleep(sleepOnWait)

    # --------------------------- STEPS functions -----------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers movies, hands them to the binary in batches and keeps going
        while the input set is open; it only leaves when every movie of the
        input has been aligned or declared lost, which is what lets the last
        step close the outputs.
        """
        self._initialize()
        closedAnnounced = False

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

            if self.streamClosed and not closedAnnounced:
                closedAnnounced = True
                self.info('Input closed: %d movie(s) to align.'
                          % len(self.insertedIds))

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def motionCorrectionStep(self, movieIds):
        """ Align one batch: the only place pixels are read, and they are
        read by another process.
        """
        # A movie is done if it is already in the output set (published) or if
        # its result json still sits on disk (aligned, not yet published). The
        # json is the fallback for a run that dies between the two, and it is
        # what a Continue without a database (a run kept in files) reads back.
        pending = [i for i in movieIds
                   if i not in self.alignedIds
                   and not exists(self._getMcResultPath(i))]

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
               '--patch %d %d --patch-overlap %d --iterations %d ' \
               '--b-factor %g --eer-frames %d --eer-upsampling %d --workers %d ' \
               '--memory-budget-mb %d --mic-dtype %s --stage %d ' \
               '--gain "%s" --gain-rot %d --gain-flip %d %s' \
               % (script, os.path.abspath(manifestFn),
                  os.path.abspath(self._getMcPath()), READER_VITRIO,
                  self.binFactor.get(), self.tolerance.get(),
                  self.group.get(), self.groupLocal.get(),
                  self.patchX.get(), self.patchY.get(),
                  self.patchOverlap.get(),
                  self.iterations.get(), self.bFactor.get(),
                  self.nFrames.get(), 2 ** self.eerUpsample.get(),
                  self._ioThreads(),
                  self.memoryBudget.get(),
                  OUTPUT_DTYPES[self.micPrecision.get()], self.stage.get(),
                  self._gainFn(),
                  self.gainRot.get(), self.gainFlip.get(),
                  (' --phase-only' if self.phaseOnly.get() else '')
                  # The timing ladder is the only run that wants the per-step
                  # times; a full run stays quiet.
                  + (' --print-times' if self.stage.get() < 6 else ''))

        # The anisotropic magnification resample of the final sum; equal scale
        # factors (the default) leave it a no-op, so it is only sent when on.
        if self.doMagCor.get():
            args += (' --mag-maj %g --mag-min %g --mag-ang %g'
                     % (self.scaleMaj.get(), self.scaleMin.get(),
                        self.angDist.get()))

        # Post-acquisition super resolution: the frames are pixel-doubled by
        # nearest-neighbour replication before the alignment (see the section).
        if self.superResolution.get():
            args += ' --super-resolution 2'

        # Two more sums from the same alignment: the odd and the even frames.
        if self.splitEvenOdd.get():
            args += ' --split-even-odd'

        # The dose weighting of the sum, from the acquisition the set carries;
        # a zero dose or voltage makes the program skip it, as MotionCor3 does.
        if self.doApplyDoseFilter.get():
            args += ' --dose-per-frame %g --kv %g' \
                    % (self._dosePerFrame(), self._kV())

        args += self.extraParams.get()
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
        finally:
            # The block is over, aligned or not. Let the executor's next poll
            # collect and publish every movie this block left behind, in one
            # pass - so the output sets reach the database once per block and
            # not once per movie.
            with self._lock:
                self._blockDone = True
                self.blockDoneIds.update(pending)

    def closeOutputStep(self):
        """ Last step: close the outputs and fail if nothing was aligned. """
        # An empty micrograph set is not a valid result on its own, but the
        # viewer expects both outputs to exist.
        for outputName in (OUTPUT_MOVIES, OUTPUT_MICROGRAPHS):
            if not hasattr(self, outputName):
                self._updateOutputSet(outputName,
                                      self._createOutputSet(outputName),
                                      Set.STREAM_CLOSED)

        if self.inputSize and not self.alignedIds and self.stage.get() >= 6:
            raise Exception('No movie of the %d could be aligned, see the '
                            'errors above. Continue aligns them again.'
                            % self.inputSize)

        self._closeOutputSet()

    # ------------------------ STREAMING functions ----------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in a single thread: this is the
        only place where the outputs are written, so the batches finishing out
        of order cannot race on them.

        The results are collected only once a block's program has returned, and
        then all of them at once: the movies of a block reach the database in
        one write instead of one per movie, which is what the per-movie poll
        used to cost. `_updateFinishedState` still runs every poll - it touches
        no database, it only counts what is already handled.

        Under the protocol's lock, because the streaming loop discovers new
        movies on the input through the same sqlite connection.
        """
        super()._stepsCheck()

        with self._lock:
            if self._blockDone:
                self._blockDone = False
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
        """ One step per batch of movies, all independent of each other.

        Independence is what lets the run use several GPUs at once: the blocks
        have no edge between them, so the executor hands one to a worker for
        every free GPU (a Scipion thread on a multi-GPU box, or a separate job
        per GPU through a SLURM queue), and the GPU slot of pyworkflow keeps
        the number of blocks actually running at or below the number of cards
        the run was given. With a single card that means the blocks still run
        one after another - which is also the safe choice on one box, since a
        block saturates the cores by itself and two blocks on one card would
        only share memory bandwidth and slow each other down.
        """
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
            # The per-frame shift table, in the log and not in a file: this is
            # the information MotionCor3 leaves in its per-movie Full.log, and
            # one file per movie in the extra folder is exactly what users
            # complain about. Same numbers the MovieAlignment and the plot
            # carry: unbinned px, from the first frame. An advanced option, off
            # by default - a run of many movies wants the log to stay readable,
            # and the two numbers that sum the table up are always on the
            # output micrograph anyway.
            if self.logShifts.get():
                self._logShifts(movieId, result)

        if newIds:
            self._publishResults()

    def _updateFinishedState(self):
        """ Done when the input is closed and every movie of it has been
        published or declared impossible to align.

        The timing ladder (stage < 6) writes no results by design, so for it
        "done" is measured in the blocks that have run, not in published rows
        - otherwise the generator would wait for rows that never come.
        """
        if self.stage.get() < 6:
            handled = len(self.blockDoneIds)
        else:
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
            # The measurement lives in the database now - the aligned movie's
            # MovieAlignment and the micrograph - so the json that carried it
            # here is spent. Delete it: the extra folder keeps the micrograph
            # and the plot, not a third file per movie, and a Continue finds a
            # published movie in the output set rather than in a file on disk.
            for m in alignedMovies:
                fn = self._getMcResultPath(m.getObjId())

                if exists(fn):
                    os.remove(fn)
        # No "published N movies" line: each movie already announced itself with
        # its shift table as it finished, and repeating the count on every poll
        # that found something new is the noise, not the news.

    def _createOutputMovie(self, movie, result):
        """ The input movie carrying the alignment of its frames.

        The shifts are the physical displacement of each frame from the first
        one, in unbinned px, re-anchored to the first frame, which is what
        Scipion consumers of a MovieAlignment expect. Both axes carry the same
        meaning (see the module docstring); with post-acquisition super
        resolution on they are in px of the pixel-doubled grid the frames were
        aligned on.
        """
        shifts = np.asarray(result['shifts'], dtype=float)
        first = shifts[0]
        movie.setFramesRange(self.framesRange)
        alignment = MovieAlignment(
            first=1, last=len(shifts),
            xshifts=(shifts[:, 0] - first[0]).tolist(),
            yshifts=(shifts[:, 1] - first[1]).tolist())

        # The local (patch) correction, kept so the exact same warp can be
        # reproduced downstream. It travels as three columns of the alignment,
        # beside _xshifts: _patchShifts is the residual shift of every patch of
        # every frame (xcf px, flattened frame-major as nFrames*nPatches*2),
        # _patchCenters is where those shifts were measured - the centre of
        # every patch (xcf px, flattened as nPatches*2, the same patch order as
        # the shifts), the points the displacement field is built on - and
        # _patchGrid is [patchX, patchY, patX, patY, planeNx, planeNy, nFrames,
        # nPatches], enough to reshape and interpret them. The centres are
        # stored rather than re-derived because landing them needs the overlap
        # and the border clamping rule. A new CsvList reads back as strings
        # (the flat hydrator has no pType for it), so a consumer casts to
        # float; the write side is exact.
        patchShifts = result.get('patchShifts')

        if patchShifts:
            alignment._patchShifts = CsvList(pType=float)
            alignment._patchShifts.set(patchShifts)
            alignment._patchGrid = CsvList(pType=int)
            alignment._patchGrid.set(result['patchGrid'])
            alignment._patchCenters = CsvList(pType=int)
            alignment._patchCenters.set(result['patchCenters'])

        movie.setAlignment(alignment)

        return movie

    def _createOutputMicrograph(self, movie, result):
        """ The aligned, summed movie as a micrograph of the run.

        The two numbers that say whether the movie was worth aligning - its
        drift and its unmodelled motion - go on the micrograph as attributes,
        so they reach the set's table as two columns, the way the dose analysis
        carries its measurements. When the split was asked for, the sums of the
        odd and the even frames ride along as two more images, beside the
        plot.
        """
        micFn = os.path.join(self._getMcPath(), result['micrograph'])
        mic = Micrograph()
        # The id of the movie, so a downstream protocol finds the
        # micrograph of a movie by id, as everywhere else in Scipion.
        mic.copyObjId(movie)
        mic.setMicName(movie.getMicName())
        mic.setFileName(micFn)
        mic.setSamplingRate(float(result['micSamplingRate']))
        # The two numbers that say whether the movie was worth aligning, as
        # attributes so they reach the set's table as columns. A label or a
        # comment is not a column and does not show.
        setAttribute(mic, ATTR_MC_DRIFT, float(result.get('driftRms', 0.0)))
        setAttribute(mic, ATTR_MC_UNMODELLED,
                     float(result.get('spikeRms', 0.0)))
        mic.plotGlobal = Image(
            location=os.path.join(self._getMcPath(),
                                  removeBaseExt(os.path.basename(
                                      result['filename'])) + MC_PLOT_SUFFIX))
        # The odd and even sums, when the split was asked for: two more
        # micrographs of the one alignment, attached the way the plot is.
        for key, attr in (('micrographOdd', 'odd'), ('micrographEvn', 'even')):
            if result.get(key):
                setattr(mic, attr, Image(
                    location=os.path.join(self._getMcPath(), result[key])))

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
            # The micrographs live on the binned grid, finer by the
            # super-resolution factor when it is on (the per-micrograph value
            # the binary reports carries the same division).
            outputSet.setSamplingRate(self.samplingRate *
                                      self.binFactor.get()
                                      / self._superResolutionFactor())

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
        if self.stage.get() < 6:
            # The timing ladder writes no results by design: there is nothing
            # to publish, so there is no streaming work left once the blocks
            # themselves have run.
            return False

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

    def _logShifts(self, movieId, result):
        """ The shift table of one movie, in the run log.

        The motioncorr protocol leaves it in a per-movie Full.log next to the
        micrograph; here it goes to the log, one entry per movie as it
        finishes, so the extra folder keeps one micrograph and one plot per
        movie and no more.

        The header carries the two numbers that flag a problematic movie at a
        glance: how far it drifted (drift) and how much of its motion the smooth
        drift model could not fit (unmodelled). A clean movie drifts smoothly, so
        its unmodelled motion is small; a contaminant, a dose jump or a frame the
        model cannot straighten shows up as a large unmodelled number, and a movie
        that used every iteration without settling is marked not converged.
        """
        shifts = np.asarray(result['shifts'], dtype=float)
        first = shifts[0]
        name = os.path.basename(result.get('filename') or str(movieId))
        iterations = result.get('iterations') or 0
        converged = result.get('converged', True)
        flag = '' if converged else ', not converged'
        lines = ['Movie %s (id %d): %d frame(s), %d iteration(s)%s, '
                 'drift %.1f px, unmodelled %.2f px.'
                 % (name, movieId, len(shifts), iterations, flag,
                    result.get('driftRms', 0.0), result.get('spikeRms', 0.0)),
                 '    global shifts, px, from the first frame:']
        lines.extend('%6d   %10.2f   %10.2f'
                     % (frame, x - first[0], y - first[1])
                     for frame, (x, y) in enumerate(shifts, 1))

        self.info('\n'.join(lines))

    def _gainFn(self):
        """ The gain the program divides by: the one the input set carries,
        as the motioncorr protocol uses it, or none if the set has no gain.
        """
        return self.inputMovies.get().getGain() or ''

    def _gainShapeComplaint(self, gainFn):
        """ Why the gain, oriented as the form says, cannot be multiplied
        with the movie frames - or '' when it can, or when either shape
        cannot be read to have an opinion.

        The frames are read at their own size (an upsampled EER grows the
        gain inside the program, never here), so the gain must match the
        movie file's own frame dimensions after rot90 and the mirror. """
        try:
            import mrcfile
            with mrcfile.open(self._absolute(gainFn), mode='r',
                              permissive=True) as mrc:
                gainShape = (int(mrc.header.ny), int(mrc.header.nx))
        except Exception:
            # An unreadable header is the run's complaint to make, with
            # the path and the details; validation stays out of it.
            return ''

        firstMovie = self.inputMovies.get().getFirstItem()

        if firstMovie is None:
            return ''

        try:
            dim = firstMovie.getDim()
        except Exception:
            dim = None

        if not dim or not dim[0] or not dim[1]:
            return ''

        frameShape = (int(dim[1]), int(dim[0]))
        rotations, flip = self.gainRot.get(), self.gainFlip.get()
        oriented = gainShapeAfter(gainShape, rotations, flip)

        if oriented == frameShape:
            return ''

        return ('The gain reference is %d x %d and the movie frames are '
                '%d x %d: after %s and %s the gain is %d x %d, and the '
                'alignment would multiply shapes that do not match. A 90 '
                'or 270 degree rotation swaps the sides of the gain; if '
                'the orientation itself is unknown, hermes - movie gain '
                'searches it.'
                % (gainShape[1], gainShape[0], frameShape[1], frameShape[0],
                   GAIN_ROTATIONS[rotations], GAIN_FLIPS[flip],
                   oriented[1], oriented[0]))

    def _dosePerFrame(self):
        """ The per-frame beam dose of the input set, in e/A^2; 0 if unknown.

        The dose weighting needs it together with the voltage and the pixel
        size; when it is absent the program skips the weighting, exactly as
        MotionCor3 does when its dose inputs are missing.
        """
        acquisition = self.inputMovies.get().getAcquisition()

        if acquisition is None:
            return 0.0

        return float(acquisition.getDosePerFrame() or 0.0)

    def _kV(self):
        """ The accelerating voltage of the input set, in kV; 0 if unknown. """
        acquisition = self.inputMovies.get().getAcquisition()

        if acquisition is None:
            return 0.0

        return float(acquisition.getVoltage() or 0.0)

    def _ioThreads(self):
        """ The cores the binary decodes on, from the one thread count.

        The parallel section hands the run its threads (one stays with the
        streaming generator, another with the executor, the rest work). The
        binary is given the same number as its decode shards: one reader
        decodes one movie at the speed of one core whatever the format, so
        this count is how many cores the frames of the movie currently being
        aligned are sliced over. Eight is where the measurement stops buying
        anything back, and the shard readers are one-thread each, so the
        binary never spins up more threads than the run was given.
        """
        return max(1, self.numberOfThreads.get())

    def _superResolutionFactor(self):
        """ 2 when post-acquisition super resolution is on, else 1.

        The pixel-doubling factor the binary runs at; the output micrographs are
        this many times finer than the binned input, and their sampling rate is
        divided by it (the per-micrograph value the binary reports carries the
        same division, this is the set-level default).
        """
        return 2 if self.superResolution.get() else 1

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
                          'executor, the rest decode the movies of a batch '
                          'on as many cores.')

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
        elif gainFn:
            # Protocol 34 lost every movie of its run to a gain reference
            # that was the transpose of the frames: the alignment divides
            # the frames by the gain, and shapes that do not agree kill
            # the whole batch on the first multiplication. The two file
            # headers know whether they agree before a single frame is
            # read, so say it here instead.
            complaint = self._gainShapeComplaint(gainFn)

            if complaint:
                errors.append(complaint)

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
        methods = ['The motion of %d movie(s) was corrected by the iterative '
                   'alignment of the frames on a Fourier-cropped grid '
                   '[zheng2017motioncor2]%s, reading them with %s in batches of '
                   '%d movie(s), and summing their frames into micrographs '
                   'binned x%.2f.'
                   % (len(self.results),
                      ' plus a %dx%d patch grid' % (self.patchX.get(),
                                                    self.patchY.get())
                      if self.patchX.get() > 1 and self.patchY.get() > 1 else '',
                      READER_VITRIO, self.batchSize.get(), self.binFactor.get())]

        if self.superResolution.get():
            methods.append('Every frame was pixel-doubled by nearest-neighbour '
                           'replication before the alignment, and the frames '
                           'were aligned and summed on that finer grid at half '
                           'the pixel size [smith2026pasr].')

        return methods
