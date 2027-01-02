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
""" Simple blob picking, for the case the particle size is already known.

This is a different algorithm from the learning picker
(``protocol_particle_picking``), not a mode of it, and it is a different
protocol for the same reason: the two answer different questions and carry
different forms.

The size is an integer parameter, in the native pixels of the micrographs. It
can be typed, or - the Relion/xmipp pattern, an ``IntParam`` that allows
pointers - pointed at the output of a previous picking (the cryolo picking of
this acquisition being the usual one), whose box size pyworkflow then takes as
the diameter to look for. The picker then looks for blobs of exactly that size.
That is all:

- no model is learned, no teaching block waits for the stream, no shape is
  analysed. A micrograph is picked the moment it is read;
- nothing in the method depends on how many blobs are in the micrograph, so
  the number of particles can change from one micrograph to the next without
  the method noticing;
- the protection against picking noise is the same null the learning picker
  uses: the threshold at the size is calibrated against phase-randomised
  surrogates of the micrograph's own power spectrum, so a micrograph without
  blobs of this size is answered with a bounded, small number of points
  (the calibrated rate), not with whatever the noise happens to contain.

The detection is one Laplacian scale around the told size (three nearby
scales, since the size a previous protocol measured is right within a few
percent and the Laplacian amplitude falls off quickly as its scale misses the
blob), the local maxima above the calibrated threshold, a nearest-neighbour
merge, and the same border rule as the learning picker: no coordinate is
published whose extraction box leaves the micrograph. The box is 1.5 times
the told size when the user gives none, because that is the usual extraction
box and the size is known here without being estimated.

The three output sets of the learning picker are the same three, and nested
the same way: the candidates are every blob of the told size the permissive
rate kept, the population the subset at the middle rate, and the coordinates
the subset at the strict rate. A later consensus protocol combines them
exactly as it combines the learning picker's.

It runs through the same program as the learning picker
(``hermes/bin/hermes_particle_picking.py``) with ``--particle-size``, which is
the box size of the previous picking the form points at, read at step time so a
Continue picks up a box size edited since the run started.
"""
import os

from pyworkflow import BETA
from pyworkflow.protocol.constants import LEVEL_ADVANCED
import pyworkflow.protocol.constants as cons
import pyworkflow.protocol.params as params
from pyworkflow.utils import makePath

from .. import Plugin
from ..lib.constants import DEFAULT_PICK_BLOCK_SIZE
from .protocol_particle_picking import (HermesProtParticlePicking,
                                        PICK_SCRIPT)


class HermesProtParticlePickingBlob(HermesProtParticlePicking):
    """ Blob picking at a size measured by a previous protocol.

    Everything streaming-related (the generator, the output sets, the
    per-micrograph results, the summary, the box bookkeeping) is inherited
    from the learning picker: the two protocols publish the same kind of
    coordinates and a consensus protocol must be able to treat them
    interchangeably. What is different is what waits for what: there is no
    model to learn, so nothing waits - a micrograph is picked as soon as it
    is read - and the command line carries the size instead of the model.
    """
    _label = 'hermes - particle picking (blob)'
    _devStatus = BETA

    # ------------------------------ PARAMS ----------------------------------
    def _defineParams(self, form):
        # The GPU id goes in the General tab, before any section is opened: the
        # form starts on its General section, and which card a run lands on is a
        # machine fact known before anything about the detection, so it belongs
        # with the run, not buried in the Input tab or the expert options. It is
        # shown always, not only when the device happens to be the GPU.
        form.addParam('gpuId', params.IntParam, default=0,
                      label='GPU id',
                      help='Which GPU, when the device is the GPU: the card\'s '
                           'index as nvidia-smi names it, 0 for the first. '
                           'Relevant only when the machine has more than one.')
        form.addSection(label='Input')
        form.addParam('inputMicrographs', params.PointerParam, important=True,
                      pointerClass='SetOfMicrographs',
                      label='Input micrographs',
                      help='The micrographs to pick particles in. They are '
                           'usually the summed, motion corrected micrographs of '
                           'a motion correction, and they may still be '
                           'arriving: this protocol is streaming.')
        form.addParam('particleSize', params.IntParam, important=True,
                      allowsPointers=True,
                      label='Particle size (px)',
                      help='The diameter the picker looks for, in the native '
                           'pixels of the micrographs. Type it, or point it at '
                           'the output of the previous picking - the cryolo '
                           'picking of this acquisition (Protocol 40) being the '
                           'usual one - and its box size is taken as the '
                           'particle size, the way Relion and xmipp automatic '
                           'picking take the size from the previous picking '
                           'rather than a number typed here. The picker then '
                           'looks for blobs of exactly that size and does '
                           'nothing else: it learns no model, waits for no '
                           'block, does no shape analysis, and does not depend '
                           'on how many particles a micrograph has. The '
                           'protection against picking noise is that the '
                           'threshold at this size is calibrated against noise '
                           'of the micrograph\'s own power spectrum, so a '
                           'micrograph without blobs of this size returns at '
                           'most a small, bounded number of points.')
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
        form.addParam('micrographsPerBlock', params.IntParam,
                      default=DEFAULT_PICK_BLOCK_SIZE,
                      validators=[params.Positive], important=True,
                      label='Micrographs per block',
                      help='How many micrographs are handed to the picking '
                           'program in one call. The block is a batch and a '
                           'publishing boundary - a micrograph is published '
                           'once its block is picked - so a small block '
                           'answers sooner and a big one uses the cores better. '
                           'It is not a teaching size: nothing is learned here.')
        form.addParam('workingPixelSize', params.FloatParam, default=3.0,
                      validators=[params.Positive], important=True,
                      label='Working pixel size (A)',
                      help='The pixel size the detection runs at. Micrographs '
                           'are downsampled to it, blobs of the told size are '
                           'detected there and the coordinates come back in the '
                           'native pixels of each micrograph, so the output is '
                           'extractable as it stands. Bigger is much faster '
                           '(the cost is the number of pixels scanned) and costs '
                           'resolution only on small particles: keep the '
                           'particle at least ten working pixels wide, which at '
                           '3 A means a particle of at least ~35 A.')
        group = form.addGroup('Detection')
        group.addParam('fpTarget', params.FloatParam, default=1000.0,
                       validators=[params.Positive],
                       expertLevel=LEVEL_ADVANCED,
                       label='Candidate rate (false blobs per Mpx)',
                       help='How many blobs per megapixel the detector accepts '
                            'as candidates, calibrated against phase-randomised '
                            'noise of the same power spectrum as the micrograph. '
                            'This is a pool size and not a promise about the '
                            'output: the population and coordinate tiers cut it '
                            'at stricter rates of the same null. Raise it when '
                            'blobs are faint and recall is what hurts, lower it '
                            'when the candidates pile up. It does not make an '
                            'empty micrograph produce blobs - the rate is the '
                            'bound it answers with.')
        group.addParam('nSurrogates', params.IntParam, default=2,
                       validators=[params.Positive],
                       expertLevel=LEVEL_ADVANCED, label='Noise realisations',
                       help='How many phase-randomised versions of each '
                            'micrograph are measured to calibrate the detection '
                            'threshold. Two is enough to place a peak rate within '
                            'a few percent; more costs the same again per '
                            'realisation and buys very little.')
        group = form.addGroup('Coordinates')
        group.addParam('boxSize', params.IntParam, default=0,
                       expertLevel=LEVEL_ADVANCED,
                       label='Extraction box size (px)',
                       help='Box size of the particles, in the native pixels of '
                            'the micrographs. It is used here for one thing '
                            'only: deciding how close to the border a coordinate '
                            'may sit and still be extractable. Leave it at 0 to '
                            'take 1.5 times the told particle size, which is the '
                            'usual extraction box and is known here without '
                            'being estimated.')
        group.addParam('borderMargin', params.FloatParam, default=0.0,
                       validators=[params.Range(0.0, float('inf'),
                                      error='The border margin cannot be '
                                            'negative')],
                       expertLevel=LEVEL_ADVANCED,
                       label='Border margin (px)',
                       help='How far from the edge of the micrograph a '
                            'coordinate has to be to be kept, in native pixels. '
                            'Leave it at 0 for half the box size, which is '
                            'exactly "the whole box has to fit inside the '
                            'micrograph" - the rule that keeps every published '
                            'coordinate extractable.')
        form.addParam('device', params.EnumParam, default=1,
                      choices=['gpu', 'cpu'],
                      expertLevel=LEVEL_ADVANCED, label='Device',
                      help='What the detection runs on. The algorithm is the '
                           'same on both and has been verified to agree to a '
                           'hundredth of a pixel, so this is a speed switch and '
                           'never a change of result. On the CPU a block of '
                           'micrographs is picked across many cores at once; on '
                           'the GPU a single card is fed in sequence. There is '
                           'no auto: the choice is the machine, and the machine '
                           'is what the user knows.')

        self._defineStreamingParams(form)

        # The streaming generator and the executor each hold a thread of their
        # own for the whole run, so the protocol needs at least three and the
        # user must be able to say how many more batches run at once.
        form.addParallelSection(threads=3, mpi=0)

    # ------------------------------ INIT ------------------------------------
    def _initialize(self):
        """ Like the base, minus the model: there is no model to import from a
        previous run and none to check the pixel size against, because the one
        thing this protocol needs - the size - comes from the previous picking
        it points at, and it is checked here, where a run with no size to look
        for fails early with a message that says why instead of picking nothing
        and finishing. """
        if getattr(self, '_initialized', False):
            return

        makePath(self._getPickPath())
        micrographs = self.inputMicrographs.get()
        self.samplingRate = micrographs.getSamplingRate() or 1.0

        size = self._particleSize()

        if size <= 0:
            raise Exception('The particle size is either typed here or pointed '
                            'at the output of the previous picking (its box size '
                            'is then the size); as given it is not a positive '
                            'number, and without a size there is nothing to look '
                            'for. If it is pointed at a picking, that set must '
                            'carry a box size.')

        # _runSteps forces MODE_RESUME while executing, so the mode the user
        # asked for is kept in _originalRunMode, as in the base.
        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

        self._initialized = True

    def _particleSize(self):
        """ The particle size, in the native pixels of the micrographs. The form
        parameter is an IntParam that allows pointers (the Relion/xmipp pattern):
        typed, it is the size; pointed at a previous picking's output set, pyworkflow
        resolves the pointer to that set's box size. Read at step time so a Continue
        picks up a size changed since the run started. 0 when unset or not positive. """
        try:
            return int(round(float(self.particleSize.get())))
        except Exception:
            return 0

    # ---------------------------- STREAMING ---------------------------------
    def _isWaitingForBlock(self):
        """ Never. There is no model to teach, so a micrograph is picked the
        moment it is read and waiting for a full block would only delay the
        stream for nothing. """
        return False

    def _insertPendingSteps(self):
        """ Every id goes straight to the block steps, from the first
        micrograph: there is no teaching block to wait for, because there is
        no model to teach. The batch size is still the block, because the
        program picks a batch at once and a micrograph is published once its
        batch is done. """
        if not self._pendingIds:
            return

        block = max(1, self.micrographsPerBlock.get())
        pending = sorted(self._pendingIds)
        self._pendingIds = []

        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(pending), block):
            previous = self._insertFunctionStep(
                self.pickStep, sorted(pending[start:start + block]),
                prerequisites=[previous] if previous else [], needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d block step(s) for %d new micrograph(s).'
                  % (int(-(-len(pending) // block)), len(pending)))

    # ------------------------------ STEPS -----------------------------------
    def pickStep(self, micIds):
        """ Pick one block at the told size: the only place pixels are read,
        and they are read by another process. The command line is the base's
        with the size in place of the model: ``--particle-size`` selects the
        known-size path of the program, which learns nothing and writes no
        model file, so there is no ``--build-model`` and no ``--model``. """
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
        # Every block is a normal apply block - there is no teaching block - and
        # the blocks are chained (each waits for the previous), so only one runs at
        # a time and it owns the machine: its workers fill the cores, capped by the
        # number of threads the user set. The parallelism is inside the block, not
        # between blocks. The size is read here, from the previous picking's
        # output, not at form time: a Continue re-reads it fresh, and the set it
        # points at may have gained its box size after this protocol was configured.
        size = self._particleSize()
        cores = os.cpu_count() or 1
        nWorkers = max(1, min(cores, self.numberOfThreads.get()))
        args = '"%s" --manifest "%s" --output-dir "%s" --working-pixel-size ' \
               '%.6f --fp-target %.1f --n-surrogates %d' \
               ' --particle-size %d --box-size %d --border-margin %.3f' \
               ' --device %s --n-workers %d --gpu-id %d --polarity %s' % (
                   script, os.path.abspath(manifestFn),
                   os.path.abspath(self._getPickPath()),
                   self.workingPixelSize.get(), self.fpTarget.get(),
                   self.nSurrogates.get(),
                   size,
                   self.boxSize.get(), self.borderMargin.get(),
                   # the form has no auto: gpu is the first choice, cpu the
                   # second
                   ('cuda' if self.device.get() == 0 else 'cpu'),
                   nWorkers, self.gpuId.get(),
                   # 0 = Dark particles (cryo-EM convention), 1 = Bright
                   ('dark' if self.particlePolarity.get() == 0 else 'bright'))

        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception as error:
            # The block is declared impossible rather than retried forever, and
            # the other blocks go on picking: one unreadable micrograph must not
            # end a run that has been collecting particles for an hour.
            self.failedIds.update(micIds)
            self.error('Picking failed for %d micrograph(s): %s'
                       % (len(micIds), error))
