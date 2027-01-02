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
""" Streaming particle picking, with a model learned from a block.

 The Scipion half of the picker. It reads metadata, decides which micrographs
 still need picking, launches batches at
 ``hermes/bin/hermes_particle_picking.py`` and turns the json files that program
 leaves behind into three SetsOfCoordinates. It never reads a pixel - that is the
 program's job - which is what keeps the protocol responsive while a streaming
 input is still growing, and makes Continue cheap.

 ## A block teaches, the stream applies

 The first ``micrographsPerBlock`` micrographs are not picked one by one: they
 are handed over together and *teach* the run what a particle of this dataset is -
 the sizes that recur across micrographs rather than within one of them, and a
 mixture over the shape of a detection (diameter, coherence, local dimension,
 relative amplitude). Every micrograph after that block is picked against that
 model, in the stream, as it arrives.

 This is what makes the picker unsupervised without making it memoryless. A
 per-micrograph detector has to answer "is this blob a particle?" from the pixels
 around the blob alone, which is the question an empty micrograph answers just as
 confidently as a full one. Across twenty-odd micrographs the same question
 becomes "does this kind of blob come back in other micrographs at the same
 size?", and on an empty dataset nothing does: the run abstains instead of
 inventing particles.

 The block is held until it is full on purpose. A model of three micrographs is
 not a model of the dataset, and a stream that happens to deliver three
 micrographs before its first poll would otherwise teach one.

 ## Three output sets, nested on purpose

 ``coordinates`` is the definitive estimate. ``candidates`` is everything the
 detector found, and ``population`` is the middle of the two: what the model
 recognised as a particle population, before the strength threshold. They are
 subsets of each other, and they are all published, because the honest output of
 an unsupervised picker is not one threshold choice but the ladder of them - a
 consensus protocol over several pickers (this one, cryoEF, a template match)
 combines ladders far better than it combines single answers, since agreement
 between two permissive sets is evidence that neither set's threshold invented
 anything.

 ## Coordinates that can be extracted

 A coordinate whose extraction box overhangs the edge of the micrograph is not a
 particle that was found too close to the border, it is a particle that cannot be
 extracted at all: the box either fails to be cut or is padded, and a padded box
 teaches the reconstruction a shape that is half particle. Such coordinates are
 dropped from all three sets, by a margin of half the box by default. The
 reference picking this protocol is measured against emits a visible number of
 them, which is why the rule is applied here to every set and not only to the
 main one - a consensus would otherwise pull the border back in through the
 permissive set.

 ## Working resolution

 Particles are detected at ``workingPixelSize`` (3 A by default) and the
 coordinates are returned in the native pixels of each micrograph, so the output
 sets are extractable as they are. Detection is run at 3 A because a blob
 detector's cost is the number of pixels it scans and a 4 K micrograph has
 sixteen times as many at 1.5 A as it has at 6 A; a 100 A particle is still forty
 pixels wide at 3 A, which is plenty for a Laplacian to resolve.
"""
import json
import os
import shutil

from pyworkflow import BETA
from pyworkflow.object import Pointer, Set
from pyworkflow.protocol import ProtStreamingBase
import pyworkflow.protocol.constants as cons
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED
import pyworkflow.protocol.params as params
from pyworkflow.utils import makePath
from pwem.objects import SetOfCoordinates
from pwem.protocols import ProtMicrographs

from .. import Plugin
from ..objects import HermesCoordinate
from ..lib.constants import (PICK_DIR, PICK_FILE_PATTERN, PICK_MODEL_FILE,
                             DEFAULT_PICK_BLOCK_SIZE)
from ..lib.streaming_base import HermesStreamingBase

PICK_SCRIPT = 'hermes_particle_picking.py'
#: The three published sets, one nested ladder of one detection, from the
#: permissive tier out. outputCoordinates is the whole pool the detector kept at
#: the operating size - the set a consensus protocol combines, and the one this
#: protocol's summary quotes; the two refined sets are progressively stricter
#: cuts of it (fewer, more certain).
OUTPUT_COORDINATES = 'outputCoordinates'
OUTPUT_MIDDLE = 'outputMiddle'
OUTPUT_RESTRICTIVE = 'outputRestrictive'
#: where each of the three sets lives when the project keeps outputs as files
COORD_DB = 'coordinates.sqlite'
MIDDLE_DB = 'coordinates_middle.sqlite'
RESTRICTIVE_DB = 'coordinates_restrictive.sqlite'
#: output name -> (file name of its set, key of its list inside the json). The
#: json keys are the detector's tier names: candidates (the permissive pool
#: rate), population (the middle rate), coordinates (the strict rate).
OUTPUT_SETS = {
    OUTPUT_COORDINATES: (COORD_DB, 'candidates'),
    OUTPUT_MIDDLE: (MIDDLE_DB, 'population'),
    OUTPUT_RESTRICTIVE: (RESTRICTIVE_DB, 'coordinates'),
}


class HermesProtParticlePicking(HermesStreamingBase, ProtStreamingBase,
                                ProtMicrographs):
    """ Pick particles in a set of micrographs, learning from a block of them. """
    _label = 'hermes - particle picking'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_COORDINATES: SetOfCoordinates,
                        OUTPUT_MIDDLE: SetOfCoordinates,
                        OUTPUT_RESTRICTIVE: SetOfCoordinates}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that has to survive a Continue is either in
        # the per-micrograph jsons, in the model file or in the output sets, and
        # is rebuilt from there by _initialize().
        self.insertedIds = set()
        self.pickedIds = set()
        self.publishedIds = set()
        self.failedIds = set()
        self.results = {}
        self._discoveryDone = False
        #: highest input id the watermark discovery has already seen; a Continue
        #: leaves it at zero so that the first poll rereads the whole id list -
        #: one cheap query - and finds the micrographs a previous run discovered
        #: but never picked.
        self._lastInputId = 0
        #: ids discovered but not yet handed to a step. Only the teaching block
        #: waits here (it waits until it is full); after the model exists every
        #: id is inserted the moment it is discovered.
        self._pendingIds = []
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.pickedCount = 0
        self.failedCount = 0
        self.coordinateCount = 0
        self._lastOutstanding = None
        #: the extraction box, once the first micrograph has established it. One
        #: SetOfCoordinates carries one box, so the first measurement wins and
        #: every later micrograph is filtered against the same margin.
        self._boxSize = 0

    # ------------------------------ PARAMS ----------------------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputMicrographs', params.PointerParam, important=True,
                      pointerClass='SetOfMicrographs',
                      label='Input micrographs',
                      help='The micrographs to pick particles in. They are '
                           'usually the summed, motion corrected micrographs of '
                           'a motion correction, and they may still be '
                           'arriving: this protocol is streaming.')
        form.addParam('micrographsPerBlock', params.IntParam,
                      default=DEFAULT_PICK_BLOCK_SIZE,
                      validators=[params.Positive], important=True,
                      label='Micrographs to teach the model',
                      help='How many micrographs teach the model, and how many '
                           'are handed to the picking program in one call. '
                           'If the input has fewer micrographs than this, ALL of '
                           'them teach and the run starts at once - it never '
                           'waits for a teaching block that cannot fill. '
                           'Twenty to thirty is the useful range: the model is '
                           'the recurrence of a size and a shape across '
                           'micrographs, so it needs enough of them to tell what '
                           'is characteristic of the dataset from what is '
                           'characteristic of one ice patch, and below about '
                           'fifteen it starts calling noise characteristic. The '
                           'same number is the batch of the program, so it also '
                           'sets how often streaming publishes - a micrograph is '
                           'published once its whole block is picked, so a small '
                           'block answers sooner at the cost of a thinner model. '
                           'The first block is waited for until it is full; the '
                           'rest are filled as micrographs arrive.')
        form.addParam('workingPixelSize', params.FloatParam, default=3.0,
                      validators=[params.Positive], important=True,
                      label='Working pixel size (A)',
                      help='The pixel size the detection runs at. Micrographs are '
                           'downsampled to it, particles are detected there and '
                           'the coordinates are returned in the native pixels of '
                           'each micrograph, so the output is extractable as it '
                           'stands. Bigger is much faster (the cost is the number '
                           'of pixels scanned, so going from 1.5 A to 3 A costs a '
                           'quarter of the time) and costs resolution only on '
                           'small particles: keep the particle at least ten '
                           'working pixels wide, which at 3 A means a particle of '
                           'at least ~35 A. Pick 5-6 A for a large complex and '
                           '1.5-2 A below ~80 A.')
        form.addParam('particlePolarity', params.EnumParam, default=0,
                      choices=['Dark particles', 'Bright particles'],
                      important=True,
                      label='Dark particles',
                      help='Whether the particles are DARK on a brighter '
                           'background (the cryo-electron microscopy convention, '
                           'and the default: the particles exclude the beam more '
                           'than the surrounding ice, so they appear as dark '
                           'blobs) or the opposite. The detector looks for blobs '
                           'of the chosen polarity; on inverted data, choose '
                           '"Bright particles". Getting this backwards makes the '
                           'picker find bright noise instead of the particles.')
        # The GPU id lives here, in the general Input tab and not buried in the
        # expert Detection options, because it is a machine fact the user knows
        # before they know anything about the detection (which card this dataset
        # will run on), and a param hidden behind the advanced toggle reads as
        # "not offered". It is still only shown when the device is the GPU.
        form.addParam('gpuId', params.IntParam, default=0,
                      label='GPU id',
                      visibleFunction=lambda: self.device.get() == 1,
                      help='Which GPU, when the device is the GPU: the card\'s '
                           'index as nvidia-smi names it, 0 for the first. '
                           'Relevant only when the machine has more than one.')
        group = form.addGroup('Model')
        group.addParam('nPopulations', params.IntParam, default=4,
                       validators=[params.Positive],
                       expertLevel=LEVEL_ADVANCED, label='Populations',
                       help='Number of components of the mixture fitted to the '
                            'shape of the detections of the teaching block. The '
                            'model is deliberately over-fitted and then '
                            'filtered: what decides whether a component is a '
                            'particle is not that the mixture wanted four '
                            'components but that its kind of blob recurs across '
                            'micrographs at one size, is compact and is not '
                            'brighter than the ice can be. Extra components are '
                            'therefore cheap, and a dataset with two particle '
                            'species and gold will use them.')
        group.addParam('modelRun', params.PointerParam, default=None,
                       allowsNull=True,
                       pointerClass='HermesProtParticlePicking',
                       label='Pick with the model of',
                       help='A previous hermes picking whose model is reused '
                            'here, instead of teaching a new one. Use it to pick '
                            'a second session, a later part of a continuous '
                            'acquisition or a test hold-out with the model of the '
                            'first: the model is what knows this dataset\'s '
                            'particle, and reusing it is both faster and the only '
                            'way to pick two datasets on the same terms. The '
                            'working pixel size has to match the run that taught '
                            'the model, since that is the resolution the model\'s '
                            'sizes are measured in.')
        group = form.addGroup('Detection')
        group.addParam('fpTarget', params.FloatParam, default=1000.0,
                       validators=[params.Positive],
                       expertLevel=LEVEL_ADVANCED,
                       label='Candidate rate (false peaks per Mpx)',
                       help='How many peaks per megapixel the detector accepts as '
                            'candidates, calibrated against phase-randomised '
                            'noise of the same power spectrum as the micrograph. '
                            'This is a pool size and not a promise about the '
                            'output: the model does the rejecting afterwards. '
                            'Raise it when particles are faint and their recall '
                            'is what hurts, lower it when the model is handed so '
                            'many candidates that a real species is diluted among '
                            'them. It does not make an empty micrograph produce '
                            'particles - the abstention comes from the model, not '
                            'from here.')
        group.addParam('nSurrogates', params.IntParam, default=2,
                       validators=[params.Positive],
                       expertLevel=LEVEL_ADVANCED, label='Noise realisations',
                       help='How many phase-randomised versions of each '
                            'micrograph are measured to calibrate the detection '
                            'threshold. Two is enough to place a peak rate within '
                            'a few percent; more costs the same again per '
                            'realisation and buys very little.')
        group.addParam('useContamination', params.BooleanParam, default=True,
                       expertLevel=LEVEL_ADVANCED,
                       label='Penalise contamination?',
                       help='Down-weight detections that are elongated rather '
                            'than compact (a carbon edge, a filament), that fill '
                            'the neighbourhood rather than sit in it, or that are '
                            'far brighter than the ice can make a particle. Gold '
                            'is the case this catches best, being both compact '
                            'and absurdly bright. Turn it off to see what the '
                            'detector alone says, which is also what the '
                            'candidates set is for.')
        group = form.addGroup('Coordinates')
        group.addParam('boxSize', params.IntParam, default=0,
                       expertLevel=LEVEL_ADVANCED, label='Extraction box size (px)',
                       help='Box size of the particles, in the native pixels of '
                            'the micrographs. It is used here for one thing only: '
                            'deciding how close to the border a coordinate may '
                            'sit and still be extractable. Leave it at 0 to take '
                            '1.5 times the particle diameter the model measured, '
                            'which is the usual extraction box and is known '
                            'without being told, since the diameter is what the '
                            'detector estimates anyway.')
        group.addParam('borderMargin', params.FloatParam, default=0.0,
                       validators=[params.Range(0.0, float('inf'),
                                      error='The border margin cannot be negative')],
                       expertLevel=LEVEL_ADVANCED, label='Border margin (px)',
                       help='How far from the edge of the micrograph a coordinate '
                            'has to be to be kept, in native pixels. Leave it at '
                            '0 for half the box size, which is exactly "the whole '
                            'box has to fit inside the micrograph" - the rule '
                            'that keeps every published coordinate extractable. A '
                            'positive value overrides it: use a larger one when '
                            'the extraction later binnings and so needs more '
                            'support around the box, or a smaller one when the '
                            'particles really do go up to the edge and losing them '
                            'costs more than padding them.')
        form.addParam('device', params.EnumParam, default=2,
                      choices=['auto', 'gpu', 'cpu'],
                      expertLevel=LEVEL_ADVANCED, label='Device',
                      help='What the detection runs on. The algorithm is the '
                           'same on both and has been verified to agree to a '
                           'hundredth of a pixel, so this is a speed switch and '
                           'never a change of result. On the CPU a block of '
                           'micrographs is picked across many cores at once; for '
                           'these image sizes that is typically the fastest '
                           'path, so it is the default. The GPU is a single '
                           'device the block feeds in turn, and each block is a '
                           'fresh process that pays its first compile - pick it '
                           'when the machine has more micrographs per block than '
                           'cores. Auto takes the GPU when the plugin\'s python '
                           'has a CUDA build of JAX and a GPU is present, else '
                           'the CPU.')

        self._defineStreamingParams(form)

        # The streaming generator and the executor each hold a thread of their
        # own for the whole run, so the protocol needs at least three and the
        # user must be able to say how many more batches run at once: the
        # parallelization section is what makes numberOfThreads a parameter of
        # the form rather than the hidden Integer(1) of the base class.
        form.addParallelSection(threads=3, mpi=0)

    def _validate(self):
        errors = []

        # With fewer than 3 threads there is no worker left: one is reserved by
        # the executor for its own bookkeeping and the streaming generator holds
        # another for the whole run. With one thread the executor does not even
        # use threads, and the generator step blocks it so that the batches it
        # inserts are never launched.
        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 Scipion threads (in the '
                          'Parallelization section): one is held by the '
                          'streaming generator and another by the executor, the '
                          'rest pick micrographs.')

        if self.workingPixelSize.get() <= 0.0:
            errors.append('The working pixel size must be positive.')

        if self.boxSize.get() < 0:
            errors.append('The extraction box size must be positive, or 0 to '
                          'measure it from the particles.')

        if self.borderMargin.get() * 2.0 > min(self._inputDimensions() or (0, 0)):
            errors.append('The border margin is wider than half the micrograph, '
                          'so no coordinate could ever be kept.')

        return errors

    def _inputDimensions(self):
        """ (width, height) of the input micrographs, or None when they cannot
        be read at validation time (no input chosen yet). """
        try:
            micrographs = self.inputMicrographs.get()
        except Exception:
            return None

        if micrographs is None:
            return None

        for mic in micrographs:
            dimensions = mic.getDimensions()

            if dimensions:
                return int(dimensions[0]), int(dimensions[1])

        return None

    # ------------------------------ STEPS -----------------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers micrographs, holds the teaching block until it is full, hands
        full blocks to the program and keeps going while the input set is open;
        it only leaves when every micrograph that arrived has been picked or
        declared impossible and published, which is what lets the last step close
        the outputs.
        """
        self._initialize()

        while True:
            # A failed step makes the executor stop and then join every thread,
            # this generator included: keep polling and the run hangs for good
            # with nothing left to do.
            if self._streamingMustStop():
                break

            self._pendingIds.extend(self._discoverNewIds())
            self._insertPendingSteps()

            if self.finished:
                break

            outstanding = (len(self.insertedIds) - len(self.pickedIds)
                           - len(self.failedIds),
                           len(self.pickedIds) - len(self.publishedIds))

            if outstanding != self._lastOutstanding:
                # The generic heartbeat would say "waiting for new input", which
                # is a lie once the input is closed and also while the teaching
                # block is still filling up: say what is actually outstanding.
                # Only when it changes, since a closed set is polled on a short
                # tick.
                self._lastOutstanding = outstanding
                self.info('Waiting: %d micrograph(s) being picked, %d waiting to '
                          'be published.' % outstanding)

            if self._isWaitingForBlock():
                # Not a stall and not idleness: the block is short because the
                # model of this run is supposed to be taught by that many
                # micrographs, and the ones that would complete it may still be
                # on their way.
                self._lastOutstanding = None
                self.info('Waiting for the teaching block: %d of %d micrograph(s) '
                          'here.' % (len(self._pendingIds),
                                     self.micrographsPerBlock.get()))

            if self.streamClosed:
                # Nothing is waited for from outside any more: what is left are
                # the steps of this run, and the streaming interval measures how
                # often to look for input that cannot arrive.
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def _isWaitingForBlock(self):
        """ True while a not-yet-full teaching block is still worth waiting for.
        """
        return (bool(self._pendingIds) and not self.streamClosed
                and not self._modelExists()
                and len(self._pendingIds) < self.micrographsPerBlock.get())

    def _insertPendingSteps(self):
        """ Turn the ids waiting to be scheduled into steps.

        Before the model exists nothing is scheduled until the teaching block is
        whole, because a model of a partial block is a worse model of the same
        dataset and the block cannot be un-taught afterwards. Once it exists, ids
        go out in blocks and the parallelism moves inside the program.
        """
        block = max(1, self.micrographsPerBlock.get())

        if not self._pendingIds:
            return

        if not self._modelExists() and len(self._pendingIds) < block \
                and not self.streamClosed:
            return

        pending = sorted(self._pendingIds)
        self._pendingIds = []

        if not self._modelExists():
            # The teaching block, and only it: one step, so that one process
            # learns the model and writes it once. Its own micrographs are picked
            # in the same pass, from the model they just produced. It is chosen to
            # span the defocus range of the candidates, not to be the first that
            # arrived: a particle looks very different at each defocus (its CTF
            # weights different frequencies), so a model taught on one band
            # misjudges the rest. The candidates that are not taught are not
            # dropped - they go back to wait for the apply steps.
            teaching = self._selectTeachingBlock(pending, block)
            self._insertFunctionStep(self.pickStep, teaching,
                                     prerequisites=[], needsGPU=False)
            self._pendingIds.extend(i for i in pending if i not in set(teaching))
            self.info('Inserted the teaching step of %d micrograph(s) chosen '
                      'from %d candidate(s) to span their defocus range; the '
                      'model is learned from these and applied to the rest.'
                      % (len(teaching), len(pending)))
            return

        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(pending), block):
            previous = self._insertFunctionStep(
                self.pickStep, sorted(pending[start:start + block]),
                prerequisites=[previous] if previous else [], needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d block step(s) for %d new micrograph(s).'
                  % (int(-(-len(pending) // block)), len(pending)))

    def pickStep(self, micIds):
        """ Pick one block: the only place pixels are read, and they are read by
        another process. """
        pending = [micId for micId in micIds
                   if not os.path.exists(self._getPickResultPath(micId))]

        if not pending:
            self.info('Skipping block of %d micrograph(s), already picked.'
                      % len(micIds))
            return

        manifestFn = self._writeManifest(pending)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(PICK_SCRIPT)
        modelFn = self._getModelPath()
        # How many micrographs this block detects in parallel. The block steps are
        # CHAINED (each waits for the previous one), so only one block runs at a
        # time and it owns the whole machine: its workers fill the cores, capped by
        # the number of threads the user asked for (which is the parallelism they
        # set). The parallelism is therefore INSIDE the block, not between blocks,
        # and the inter-block arrival time is the only idle. (Dividing by
        # numberOfThreads used to hand a single block one worker, so "8 threads"
        # ran on one core.) The teaching block is the exception - it runs before the
        # model exists, so it takes the program's own default (n_workers 0).
        isTeaching = not os.path.exists(modelFn)
        cores = os.cpu_count() or 1
        nWorkers = 0 if isTeaching else \
            max(1, min(cores, self.numberOfThreads.get()))
        args = '"%s" --manifest "%s" --output-dir "%s" --working-pixel-size %.6f' \
               ' --fp-target %.1f --n-surrogates %d --n-populations %d' \
               ' --box-size %d --border-margin %.3f --device %s' \
               ' --n-workers %d --gpu-id %d --polarity %s%s' % (
                   script, os.path.abspath(manifestFn),
                   os.path.abspath(self._getPickPath()),
                   self.workingPixelSize.get(), self.fpTarget.get(),
                   self.nSurrogates.get(), self.nPopulations.get(),
                   self.boxSize.get(), self.borderMargin.get(),
                   ('cuda' if self.device.get() == 1 else
                    'cpu' if self.device.get() == 2 else 'auto'),
                   nWorkers, self.gpuId.get(),
                   # 0 = Dark particles (cryo-EM convention), 1 = Bright
                   ('dark' if self.particlePolarity.get() == 0 else 'bright'),
                   # The first block teaches, every later one applies. The file
                   # is the authority, so a Continue that died mid-run resumes on
                   # the model it had already learned instead of learning a new
                   # one from whichever block runs next.
                   (' --build-model' if isTeaching
                    else ' --model "%s"' % os.path.abspath(modelFn)))

        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception as error:
            # The block is declared impossible rather than retried forever, and
            # the other blocks go on picking: one unreadable micrograph must not
            # end a run that has been collecting particles for an hour.
            self.failedIds.update(micIds)
            self.error('Picking failed for %d micrograph(s): %s'
                       % (len(micIds), error))

    def closeOutputStep(self):
        """ Last step: close the outputs and fail if nothing was picked. """
        with self._lock:
            self._collectResults()

            for outputName in OUTPUT_SETS:
                outputSet = self._getOutputStream(outputName,
                                                  self.inputMicrographs)
                outputSet.setStreamState(Set.STREAM_CLOSED)
                outputSet.write()
                self._store(outputSet)

        if self.insertedIds and not self.pickedCount:
            raise Exception('No micrograph could be picked out of the %d that '
                            'arrived, see the errors above. Continue picks them '
                            'again.' % len(self.insertedIds))

        self.info('Picked %d micrograph(s) (%d impossible), %d published, %d '
                  'coordinate(s) in the definitive set.'
                  % (self.pickedCount, self.failedCount, len(self.publishedIds),
                     self.coordinateCount))

    # ---------------------------- STREAMING ---------------------------------
    def _stepsCheck(self):
        # The base collects nothing; the results are read here, under the same
        # lock the generator uses to insert steps, because both touch the sets.
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ Prepare the run, once, from the form and from whatever a previous run
        of this protocol left behind. """
        if getattr(self, '_initialized', False):
            return

        makePath(self._getPickPath())
        micrographs = self.inputMicrographs.get()
        self.samplingRate = micrographs.getSamplingRate() or 1.0

        if self.modelRun.get() is not None:
            self._importModel(self.modelRun.get())

        if self._modelExists():
            # The sizes a model speaks in are working pixels of the resolution it
            # was taught at, so applying it at another one silently rescales every
            # particle it recognises.
            taughtAt = self._getStoredModelPixelSize()

            if taughtAt and abs(taughtAt - self.workingPixelSize.get()) > 1e-3:
                raise Exception('The model being reused was taught at %.3f A but '
                                'this run works at %.3f A: the model\'s sizes are '
                                'pixels of the resolution it learned, so reuse it '
                                'at its own pixel size.'
                                % (taughtAt, self.workingPixelSize.get()))

        # _runSteps forces MODE_RESUME while executing, so the mode the user asked
        # for is kept in _originalRunMode: only a real Continue should adopt the
        # picking of the previous run, or a fresh run over new micrographs would
        # believe the coordinates of an older one were already published.
        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

        self._initialized = True

    def _openInputSet(self):
        return self._loadLogicalSet(self.inputMicrographs)

    def _discoverNewIds(self):
        """ Micrographs that arrived since the last poll, and whether the input
        has closed. """
        with self._lock:
            inputSet = self._openInputSet()
            newIds, self._lastInputId = self._discoverIdsAfter(inputSet,
                                                               self._lastInputId)
            producerClosed = inputSet.isStreamClosed()
            knownIds = set(self.insertedIds).union(self.pickedIds,
                                                   self.failedIds,
                                                   self._pendingIds)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                inputSet, newIds, knownIds, producerClosed)

            # Discovered means owed: from here on the micrograph has to be picked
            # or declared impossible before the run may finish, whether or not a
            # step exists for it yet - a teaching block that is still filling up
            # holds ids that are already promised.
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent and not self._discoveryDone:
                self._discoveryDone = True

            # Not closed until the closed set has shown everything it declared:
            # what is still missing may still be on its way.
            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _insertBatchSteps(self, newIds):
        """ Kept for the streaming contract: the ids go through the block-aware
        _insertPendingSteps, which is what holds the teaching block back. """
        self._pendingIds.extend(newIds)
        self._insertPendingSteps()

    # ------------------------------- MODEL ----------------------------------
    def _getModelPath(self):
        return os.path.join(self._getPickPath(), PICK_MODEL_FILE)

    def _modelExists(self):
        return os.path.exists(self._getModelPath())

    def _selectTeachingBlock(self, candidateIds, blockSize):
        """ Which of the candidate micrographs teach the model.

        With no more candidates than the block asks for, the block is as it is.
        With more, the candidates are ordered by defocus and an even stride
        across that order is taken, first and last included: the result spans
        the whole defocus range of the candidates instead of clustering at
        wherever the acquisition happened to start. A particle looks very
        different at each defocus - its CTF envelope weights different
        frequencies - so a model taught on one defocus band misjudges the
        others, and the user asked for the teaching block to represent them
        uniformly. A candidate whose defocus is not (yet) estimated reads as 0
        and sorts where it sorts; with no defocus information at all the order
        is by id and the selection degenerates to the first blockSize, which is
        the previous behaviour.
        """
        if blockSize <= 1:
            # one teaching micrograph: there is no range to span
            return list(candidateIds)[:max(1, blockSize)]
        if len(candidateIds) <= blockSize:
            return list(candidateIds)

        defocus = {}
        with self._lock:
            micrographs = self._openInputSet()
            for micId in candidateIds:
                mic = micrographs.getItem('id', micId)
                try:
                    d = float(mic.getDefocusU()) if mic is not None else 0.0
                except Exception:
                    d = 0.0
                defocus[micId] = d

        ordered = sorted(candidateIds, key=lambda i: (defocus[i], i))
        chosen = self._strideSelect(ordered, blockSize)
        # back in the caller's order, so the block is deterministic
        return [i for i in candidateIds if i in set(chosen)]

    @staticmethod
    def _strideSelect(orderedIds, blockSize):
        """ blockSize items evenly spread across an already-ordered list, first
        and last included. The order is whatever the caller chose (defocus), and
        the even stride is what makes the selection span its whole range: it
        takes the first, the last, and one at each position in between, so no
        band of the order is skipped. """
        if blockSize <= 1:
            return list(orderedIds)[:max(1, blockSize)]
        if len(orderedIds) <= blockSize:
            return list(orderedIds)
        n = len(orderedIds)
        idx = sorted({int(round(i * (n - 1) / (blockSize - 1)))
                      for i in range(blockSize)})
        return [orderedIds[i] for i in idx]

    def getPickingModelPath(self):
        """ The model file of this run, for another run to reuse it. """
        return self._getModelPath() if self._modelExists() else None

    def _importModel(self, otherRun):
        """ Copy another run's model into this run's directory.

        Copied, not pointed at: the program of a block reads the model of the run
        it belongs to, and a run that later deletes its own picking directory
        would otherwise take the model of a run that is still publishing with it.
        """
        source = otherRun.getPickingModelPath()

        if not source:
            raise Exception('The picking run %s has no model to reuse: it either '
                            'did not reach its first block or failed inside it.'
                            % otherRun.getObjId())

        destination = self._getModelPath()

        if not os.path.exists(destination):
            makePath(os.path.dirname(destination))
            shutil.copyfile(source, destination)
            self.info('Reusing the picking model of run %s.' % otherRun.getObjId())

    def _getStoredModelPixelSize(self):
        """ The working pixel size the reused model was taught at, or 0 when the
        model predates the record and nothing can be said about it. """
        try:
            import numpy
            with numpy.load(self._getModelPath()) as data:
                return float(data['working_pixel_size']) if \
                    'working_pixel_size' in data else 0.0
        except Exception:
            return 0.0

    # ------------------------------- RESULTS --------------------------------
    def _getPickPath(self):
        return self._getExtraPath(PICK_DIR)

    def _getPickResultPath(self, micId):
        return os.path.join(self._getPickPath(), PICK_FILE_PATTERN % int(micId))

    def _readPickResult(self, micId):
        path = self._getPickResultPath(micId)

        if not os.path.exists(path):
            return None

        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError as error:
            self.error('Could not read %s: %s' % (path, error))
            return None

    def _writeManifest(self, micIds):
        """ The block, as the program asks for it: id, file and pixel size.

        Read under the protocol's lock and written outside it: the streaming loop
        reads the same set from another thread, and one sqlite connection cannot
        serve two of them at once.
        """
        items = []

        with self._lock:
            micrographs = self._openInputSet()

            for micId in sorted(micIds):
                mic = micrographs.getItem('id', micId)

                if mic is None:
                    self.failedIds.add(micId)
                    self.error('Micrograph %d is no longer in the input set; it is '
                               'left out of this block.' % micId)
                    continue

                items.append({'id': int(micId),
                              'filename': os.path.abspath(mic.getFileName()),
                              'samplingRate': mic.getSamplingRate()
                              or self.samplingRate})

        if not items:
            return None

        manifestFn = os.path.join(self._getPickPath(),
                                  'manifest_%06d.json' % int(min(micIds)))

        with open(manifestFn, 'w') as handle:
            json.dump({'micrographs': items,
                       'samplingRate': self.samplingRate}, handle)

        return manifestFn

    def _collectResults(self):
        """ Publish every picked micrograph that is not published yet.

        The json files the program left are the authority on what was found,
        which is what makes a Continue, a restart and a crash land on the same
        three outputs.
        """
        ready = [micId for micId in sorted(self.insertedIds)
                 if micId not in self.pickedIds
                 and micId not in self.failedIds
                 and micId not in self.publishedIds]

        if not ready:
            return

        # The micrographs are read once for the whole batch, and only the
        # reading: the streaming loop reads the same set from another thread, and
        # one sqlite connection cannot serve two of them at once.
        micrographs = self._openInputSet()
        items = {outputName: [] for outputName in OUTPUT_SETS}
        published = []

        for micId in ready:
            if not os.path.exists(self._getPickResultPath(micId)):
                # Not picked yet: its block is still running, or it never ran at
                # all. Nothing to do but wait for the next check.
                continue

            payload = self._readPickResult(micId)

            if payload is None:
                self.failedIds.add(micId)
                self.error('The picking result of micrograph %d is unreadable; it '
                           'is left out and Continue picks it again.' % micId)
                continue

            mic = micrographs.getItem('id', micId)
            # A clone, because iterating or getting an item of a set hands back
            # one and the same object over and over, filled with the next row
            # each time: every coordinate would then carry the last micrograph's
            # id.
            mic = mic.clone() if mic is not None else None

            if mic is None:
                self.failedIds.add(micId)
                self.error('Micrograph %d is no longer in the input set; its '
                           'coordinates cannot be published.' % micId)
                continue

            if payload.get('error'):
                self.failedIds.add(micId)
                self.results[micId] = payload
                self.error('Micrograph %d could not be picked: %s'
                           % (micId, payload['error']))
                # Failed, not picked: nothing is published for it, and the finished
                # state is published >= picked. Counting it as picked would keep the
                # run waiting for a publication that is never coming.
                continue

            self.pickedIds.add(micId)
            self.results[micId] = payload
            self._boxSize = self._boxSize or int(payload.get('box_size') or 0)

            for outputName, (_, key) in OUTPUT_SETS.items():
                items[outputName].extend(
                    self._createCoordinates(mic, payload.get(key) or {}))
                # The three lists of one micrograph are published together, so a
                # micrograph is only marked published once all three are in hand.
            published.append(micId)

        with self._lock:
            for outputName, outputItems in items.items():
                self._appendOutputStream(outputName, outputItems,
                                         self.inputMicrographs)

        self.publishedIds.update(published)
        self.pickedCount = len(self.pickedIds)
        self.failedCount = len(self.failedIds)
        # Accumulated rather than recomputed from this batch, and counting the
        # definitive set only: it is the number the log and the summary quote, and
        # a fresh run of it over the last batch alone would understate it by
        # however much was published before.
        self.coordinateCount += len(items[OUTPUT_COORDINATES])

    @property
    def inputMicrographsSet(self):
        """ The input micrographs, resolved through THIS protocol.

        This is the attribute the output coordinate sets point at (extended), and
        the reason it is a property rather than the input param itself: an extended
        pointer resolves with a single getattr, and getattr of an input PointerParam
        yields the intermediate Pointer, not the set - which is what made pwem's own
        `getMicrographs()[micId]` blow up. A property whose get() returns the set is
        the one shape that is simultaneously (a) extended, so Scipion's "direct
        pointer" warning is satisfied, (b) resolvable to a real SetOfMicrographs by
        anything that reads the coordinate set back, and (c) re-read through the
        protocol every time it is followed, so it tracks a streaming input instead of
        pinning the snapshot taken when the set was opened.
        """
        return self.inputMicrographs.get()

    def _createOutputSet(self, outputName=None):
        """ A fresh set of coordinates, described by the micrographs.

        All three outputs are built here, and identically but for their file: they
        are the same kind of object holding the same kind of items, and a
        consensus protocol has to be able to treat them interchangeably.
        """
        fileName, _ = OUTPUT_SETS.get(outputName, (COORD_DB, 'coordinates'))
        coordinates = SetOfCoordinates(filename=self._getPath(fileName),
                                       itemType=HermesCoordinate,
                                       indexes=['_micId'])
        # Not copyInfo: SetOfCoordinates overrides it to copy a _boxSize that
        # micrographs do not have, and the set has no sampling rate of its own to
        # be given one - the pointer below is how a coordinate set reaches the
        # pixel size, the acquisition and the micrograph names, which is exactly
        # what extraction needs and what pwem's own coordinate sets rely on.
        #
        # An EXTENDED pointer (a pointer to THIS protocol, resolving the
        # `inputMicrographsSet` property by name), not a direct object pointer: a
        # direct pointer is what Scipion warns about for developers ("Direct
        # pointers to objects should be avoided. They are problematic in complex
        # streaming scenarios"), and this protocol is exactly that scenario - a
        # streaming input whose set grows while these coordinate sets are open. The
        # property (not the input param) is what the pointer resolves to, so
        # getMicrographs() hands back a real SetOfMicrographs and re-reads the stream
        # through the protocol each time it is followed. See inputMicrographsSet.
        coordinates.setMicrographs(Pointer(self, extended='inputMicrographsSet'))

        if self._boxSize > 0:
            coordinates.setBoxSize(int(self._boxSize))

        coordinates.setStreamState(Set.STREAM_OPEN)
        # Write the properties right away: an sqlite without them would be visible
        # to the project in the meantime.
        coordinates.write()

        return coordinates

    def _createCoordinates(self, mic, column):
        """ One micrograph's column of coordinates, as HermesCoordinates.

        In the native pixels of the micrograph and rounded to whole pixels,
        because that is what an extraction cuts on. The score, the diameter and
        the population are set on every item without exception: the first object
        stored decides the columns of the whole set, and an item that skips one
        makes that column unreadable for the rest of the set.
        """
        xValues = column.get('x') or []
        items = []

        for index in range(len(xValues)):
            coordinate = HermesCoordinate()
            coordinate.setMicrograph(mic)
            coordinate.setX(int(round(float(xValues[index]))))
            coordinate.setY(int(round(float((column.get('y') or xValues)[index]))))
            coordinate.setScore(self._at(column, 'score', index, 0.0))
            coordinate.setDiameter(self._at(column, 'diameter', index, 0.0))
            coordinate.setPopulation(int(self._at(column, 'population', index, -1)))
            items.append(coordinate)

        return items

    @staticmethod
    def _at(column, key, index, default):
        values = column.get(key)

        if not values or index >= len(values):
            return default

        try:
            return float(values[index])
        except (TypeError, ValueError):
            return default

    def _updateFinishedState(self):
        """ Done when the input is closed and every micrograph that arrived has
        been picked or declared impossible, and the coordinates are published.
        """
        handled = len(self.pickedIds) + len(self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed
                             and not self._pendingIds
                             and handled >= len(self.insertedIds)
                             and len(self.publishedIds) >= len(self.pickedIds))

        if self.finished and not wasFinished:
            self.info('All %d input micrograph(s) processed: %d picked (%d of '
                      'them impossible), %d published.'
                      % (len(self.insertedIds), len(self.pickedIds),
                         self.failedCount, len(self.publishedIds)))
            # The last published block may have been written while the stream was
            # still considered open.
            self._closeOutputSet()

    def _hasActiveStreamingWork(self):
        """ A block still running is progress, not a stalled producer. """
        return bool(len(self.insertedIds) - len(self.pickedIds)
                    - len(self.failedIds))

    def _restoreState(self):
        """ Take back the picking of a previous run.

        The jsons hold the coordinates, the model file holds what was learned and
        the output sets hold what was published; together they describe the run
        completely, so a Continue neither picks a micrograph twice nor publishes a
        coordinate a second time.
        """
        pickPath = self._getPickPath()

        for fileName in os.listdir(pickPath) if os.path.isdir(pickPath) else []:
            if not fileName.startswith('micrograph_') \
                    or not fileName.endswith('.json'):
                continue

            try:
                micId = int(fileName[len('micrograph_'):-len('.json')])
            except ValueError:
                continue

            payload = self._readPickResult(micId)

            if payload is None:
                # An unreadable report is not a result to keep: the program skips
                # a micrograph whose report is already there, so the stale report
                # has to go for the retry to happen at all.
                self.warning('Micrograph %d had an unreadable picking report '
                             'from the previous run; it will be picked again.'
                             % micId)

                try:
                    os.remove(self._getPickResultPath(micId))
                except OSError:
                    self.failedIds.add(micId)
                continue

            if payload.get('error'):
                self.failedIds.add(micId)
                continue

            self.pickedIds.add(micId)
            self.results[micId] = payload
            self._boxSize = self._boxSize or int(payload.get('box_size') or 0)

        self.pickedCount = len(self.pickedIds)
        self.failedCount = len(self.failedIds)

        for outputName in OUTPUT_SETS:
            fileName, _ = OUTPUT_SETS[outputName]
            self.publishedIds.update(
                self._getPersistedOutputIds(outputName, SetOfCoordinates,
                                            self._getPath(fileName)))

        if self.publishedIds:
            self.info('Found %d micrograph(s) already picked by the previous run '
                      'and %d already published.'
                      % (len(self.pickedIds), len(self.publishedIds)))

    def _scanResults(self):
        """ The payloads as they live on disk, for a summary rendered over a
        reloaded protocol - the run's own dict died with its process. """
        results = {}
        path = self._getPickPath()

        if os.path.isdir(path):
            for fileName in os.listdir(path):
                if not fileName.startswith('micrograph_') \
                        or not fileName.endswith('.json'):
                    continue

                try:
                    micId = int(fileName[len('micrograph_'):-len('.json')])
                except ValueError:
                    continue

                payload = self._readPickResult(micId)

                if payload is not None:
                    results[micId] = payload

        return results

    # ------------------------------ SUMMARY ---------------------------------
    def _summary(self):
        """ What this run picked, in the four numbers that say something.

        Counted from the payload jsons when the run's own results are gone: the
        summary is rendered by whoever asks - the desktop after a reopen, the web
        inside a child process that loads the protocol afresh - and only the form
        parameters survive a reload, never the runtime counters. The files next to
        the run are the memory.
        """
        results = self.results or self._scanResults()

        if not results:
            return ['No micrograph has been picked yet.']

        good = {micId: payload for micId, payload in results.items()
                if not payload.get('error')}
        counts = [len((payload.get('coordinates') or {}).get('x') or [])
                  for payload in good.values()]
        abstained = sum(1 for payload in good.values()
                        if not len((payload.get('candidates') or {}).get('x') or []))
        diameters = [d for payload in good.values()
                     for d in (payload.get('characteristic_diameters') or [])]
        boxes = {int(payload.get('box_size') or 0) for payload in good.values()}

        summary = ['%d micrograph(s) picked, %d impossible, %d abstained (no '
                   'particle population found).'
                   % (len(good), len(results) - len(good), abstained)]
        summary.append('%d coordinate(s) in total, %.1f per micrograph (median '
                       '%d).' % (sum(counts), sum(counts) / max(len(counts), 1),
                                 int(sorted(counts)[len(counts) // 2]) if counts
                                 else 0))

        if diameters:
            diameters.sort()
            summary.append('Particles of %.0f A across (%.0f-%.0f A), extraction '
                           'box %s px.'
                           % (np_median(diameters) * self.samplingRate,
                              diameters[0] * self.samplingRate,
                              diameters[-1] * self.samplingRate,
                              ', '.join(str(b) for b in sorted(boxes) if b)
                              or 'not measured'))
        else:
            summary.append('No size came out clearly characteristic of this '
                           'dataset; the box was taken from the detections of the '
                           'first micrograph.')

        if self._modelExists():
            summary.append('Model of %d micrograph(s) in %s.'
                           % (self.micrographsPerBlock.get(), PICK_MODEL_FILE))

        return summary


def np_median(values):
    """ Median of a small sorted-able list, without importing numpy here. """
    values = sorted(values)
    middle = len(values) // 2

    return values[middle] if len(values) % 2 else 0.5 * (
        values[middle - 1] + values[middle])
