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
""" Streaming CTF estimation from micrographs.

 The Scipion-side half of the estimation: it reads metadata, decides which
 micrographs still need measuring, launches batches at
 ``hermes/bin/hermes_ctf_estimation.py`` and turns the json files that program
 leaves behind into a SetOfCTF.  It never reads a pixel -- that is the program's
 job -- which is what keeps the protocol responsive while a streaming input is
 still growing, and makes Continue cheap.

 The estimation itself reproduces ctffind 4.1.14, so the option surface here is
 ctffind's, not Xmipp's: a defocus search range and step, a resolution range, an
 astigmatism tolerance and an optional phase-plate search.  Voltage, spherical
 aberration, amplitude contrast and pixel size are not asked for: they come from
 the acquisition of the input set, because a micrograph measured against the
 wrong wavelength is wrong in a way no viewer shows.

 Units on the form are Angstroms and degrees, as in ctffind and in the cisTEM
 plugin.  This is deliberate and worth repeating because pwem's own CTF protocols
 use microns for defocus and digital frequency for resolution, and mixing the two
 conventions is the classic way to get a defocus that is off by a factor of
 10000.

 ## Micrographs per batch

 One step of ``batchSize`` micrographs is one runJob, not one runJob per
 micrograph. An estimation takes about a second, so the Scipion bookkeeping of a
 step costs a visible part of it; a batch of twenty-five finishes in the time
 twenty-five single steps would take to be scheduled. The other side of that is
 latency in streaming: a micrograph is only estimated once its batch is
 complete, so a large batch held open by one late micrograph delays all of them.

 ## What a failed micrograph becomes

 A micrograph whose CTF could not be estimated is published with the wrong
 defocus markers (-999), as the xmipp CTF protocols do, rather than left out of
 the set as the cisTEM plugin leaves it. The two say different things -- a
 missing entry silently shrinks the dataset, a -999 says this micrograph was
 measured and did not yield a CTF -- and the second is the useful one downstream,
 where a particle carries the contrast transfer of the micrograph it was cut from
 and needs to say when that is nobody's.
"""
import json
import os

from pyworkflow import BETA
from pyworkflow.object import Set
from pyworkflow.protocol import ProtStreamingBase
import pyworkflow.protocol.constants as cons
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED
import pyworkflow.protocol.params as params
from pyworkflow.utils import makePath
from pwem.objects import SetOfCTF
from pwem.protocols import ProtMicrographs

from .. import Plugin
from ..objects import HermesCTFModel
from ..lib.constants import (CTF_DIR, CTF_FILE_PATTERN, CTF_PSD_FILE_PATTERN,
                             CTF_WRONG_DEFOCUS, CTF_WRONG_DEFOCUS_V,
                             DEFAULT_CTF_BATCH_SIZE)
from ..lib.streaming_base import HermesStreamingBase

CTF_SCRIPT = 'hermes_ctf_estimation.py'
OUTPUT_CTF = 'outputCTF'
#: where the output set lives when the project keeps its outputs as files
CTF_DB = 'ctfs.sqlite'


class HermesProtCtfEstimation(HermesStreamingBase, ProtStreamingBase,
                              ProtMicrographs):
    """ Estimate the CTF of a set of micrographs, as they arrive. """
    _label = 'hermes - ctf estimation'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_CTF: SetOfCTF}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that must survive a Continue is either in
        # the per-micrograph json files or in the output set, and is rebuilt
        # from there by _initialize().
        self.insertedIds = set()
        self.estimatedIds = set()
        self.publishedIds = set()
        self.failedIds = set()
        self.results = {}
        self._discoveryDone = False
        #: highest input id the watermark discovery has already seen; a
        #: Continue leaves it at zero on purpose, so the first poll rereads the
        #: whole id list - one cheap query - and finds the micrographs a
        #: previous run discovered but never estimated, which live below any
        #: watermark a partial run could have left.
        self._lastInputId = 0
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.estimatedCount = 0
        self.failedCount = 0
        self._lastOutstanding = None

    # ------------------------------ PARAMS ----------------------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputMicrographs', params.PointerParam, important=True,
                      label='Input micrographs',
                      pointerClass='SetOfMicrographs',
                      help='The micrographs to estimate. They are usually the '
                           'summed, motion corrected micrographs of a motion '
                           'correction, and they may still be arriving: this '
                           'protocol is streaming.')
        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_CTF_BATCH_SIZE,
                      validators=[params.Positive], important=True,
                      expertLevel=LEVEL_ADVANCED,
                      label='Micrographs per batch',
                      help='Number of micrographs handed to the estimation '
                           'program in one call, and so one Scipion step. This '
                           'is NOT the parallelism (that is the thread count, '
                           'which the program spends on one micrograph per '
                           'worker): it only amortizes the program start-up and '
                           'sets how often streaming publishes - a micrograph is '
                           'published once its whole batch is done, so smaller '
                           'batches answer sooner.')
        form.addParam('windowSize', params.IntParam, default=512,
                      label='FFT box size (px)',
                      validators=[params.Positive],
                      help='Size of the amplitude spectrum the CTF is fitted '
                           'to, in pixels. Keep it even: the fit mask indexes '
                           'the spectrum assuming an even box. Larger boxes '
                           'resolve the low frequencies better and cost '
                           'quadratically in time.')
        group = form.addGroup('Search limits')
        line = group.addLine('Resolution (A)',
                             help='The CTF model is fitted to the part of the '
                                  'amplitude spectrum between these two '
                                  'resolutions. Note that the initial search '
                                  'never goes beyond 5 A, whatever is given '
                                  'here as the maximum resolution: that is '
                                  'ctffind\'s behaviour and it is what makes '
                                  'its defoci reproducible.')
        line.addParam('lowRes', params.FloatParam, default=30.0, label='Min')
        line.addParam('highRes', params.FloatParam, default=5.0, label='Max')
        line = group.addLine('Defocus search range (A)',
                             help='Minimum and maximum of the defocus search, '
                                  'in Angstroms, underfocus positive. These '
                                  'should bracket the nominal defocus of the '
                                  'acquisition: a micrograph whose true '
                                  'defocus falls outside the range gets the '
                                  'nearest edge of it, silently.')
        line.addParam('minDefocus', params.FloatParam, default=5000.0,
                      label='Min')
        line.addParam('maxDefocus', params.FloatParam, default=50000.0,
                      label='Max')
        group.addParam('stepDefocus', params.FloatParam, default=500.0,
                       label='Defocus step (A)',
                       help='Step of the coarse scan the refinement starts '
                            'from. A step much larger than the width of a '
                            'Thon-ring period can make the coarse scan pick '
                            'the wrong basin.')
        group.addParam('fixAstig', params.BooleanParam, default=True,
                       expertLevel=LEVEL_ADVANCED,
                       label='Restrain astigmatism?',
                       help='Penalise astigmatism much larger than the '
                            'tolerance given below. The penalty is small '
                            'enough that it does not move the defocus, but it '
                            'is reported, so the score stays comparable with '
                            'ctffind.')
        group.addParam('astigmatism', params.FloatParam, default=200.0,
                       condition='fixAstig', expertLevel=LEVEL_ADVANCED,
                       label='Tolerated astigmatism (A)',
                       help='Astigmatism values much larger than this are '
                            'penalised during the search.')
        group.addParam('previousCtf', params.PointerParam, default=None,
                       allowsNull=True, pointerClass='SetOfCTF',
                       expertLevel=LEVEL_ADVANCED,
                       label='Previous CTF estimation',
                       help='A SetOfCTF to take an initial defocus guess from '
                            '- another algorithm (Gctf, ctffind, a previous '
                            'pass of this protocol) that has already measured '
                            'these micrographs. Micrographs are matched by '
                            'file name; when one has a guess, the defocus '
                            'search is restricted to the neighbourhood given '
                            'below instead of the full range above, which is '
                            'both faster and immune to the coarse scan '
                            'landing in a wrong basin. Micrographs the '
                            'previous set does not know (or could not '
                            'measure) keep the full range.')
        group.addParam('defocusNeighborhood', params.FloatParam,
                       default=2000.0, validators=[params.Positive],
                       condition='previousCtf',
                       expertLevel=LEVEL_ADVANCED,
                       label='Defocus neighbourhood (A)',
                       help='The defocus search of a micrograph with a '
                            'previous guess runs from the smaller guessed '
                            'defocus minus this window to the larger one plus '
                            'it, always kept inside the global range above.')
        form.addSection(label='Phase shift')
        form.addParam('findPhaseShift', params.BooleanParam, default=False,
                      label='Find additional phase shift?',
                      help='Set this when the data were recorded with a phase '
                           'plate and the phase shift is to be estimated.')
        line = form.addLine('Phase shift (deg)', condition='findPhaseShift',
                            help='Range and step of the search for the '
                                 'additional phase shift, in degrees; they are '
                                 'converted to radians for the program.')
        line.addParam('minPhaseShift', params.FloatParam, default=0.0,
                      label='Min')
        line.addParam('maxPhaseShift', params.FloatParam, default=180.0,
                      label='Max')
        line.addParam('stepPhaseShift', params.FloatParam, default=10.0,
                      label='Step')
        form.addParam('writePsd', params.BooleanParam, default=True,
                      expertLevel=LEVEL_ADVANCED,
                      label='Write the diagnostic spectrum?',
                      help='Store, next to the results, the amplitude spectrum '
                           'the fit was done on and the 1D curves of the '
                           'micrograph. The CTF model points at the spectrum '
                           'whenever it exists, so turning this off leaves the '
                           'CTF viewer of Scipion with nothing to show.')
        form.addParam('estimateBfactor', params.BooleanParam, default=True,
                      expertLevel=LEVEL_ADVANCED,
                      label='Estimate the B-factor?',
                      help='Read the effective B-factor of every micrograph '
                           'off its power spectrum, as an exponential decay '
                           'exp(-B s^2 / 4) of the CTF, and store it on the '
                           'CTF model together with the resolution at which '
                           'that envelope drops to a tenth of its height, the '
                           'correlation of the fit between the first and the '
                           'third CTF zero and the iciness (the 4.0-3.6 over '
                           '4.4-4.0 A energy ratio, below 1 when the power '
                           'decays). The B-factor is measured after the fit '
                           'and never moves the defoci: it only changes what '
                           'the model predicts, and the diagnostic spectrum '
                           'is drawn with the decay. It is clamped so that '
                           'the envelope cannot fall below a tenth before '
                           'the maximum resolution, which keeps the predicted '
                           'spectrum from collapsing to zero.')

        self._defineStreamingParams(form)

        # The streaming generator and the executor each hold a thread of their
        # own for the whole run, so the protocol needs at least three and the
        # user must be able to say how many more batches run at once: the
        # parallelization section is what makes numberOfThreads a parameter of
        # the form rather than the hidden Integer(1) of the base class.
        form.addParallelSection(threads=3, mpi=0)

    def _validate(self):
        errors = []

        # With fewer than 3 threads there is no worker left: one is reserved
        # by the executor for its own bookkeeping, and the streaming generator
        # holds another for the whole run. With one thread the executor does
        # not even use threads, and the generator step blocks it so that the
        # batches it inserts are never launched.
        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 Scipion threads (in the '
                          'Parallelization section): one is held by the '
                          'streaming generator and another by the executor, '
                          'the rest estimate micrographs.')

        if self.highRes.get() >= self.lowRes.get():
            errors.append('The maximum resolution must be numerically smaller '
                          'than the minimum one (they are Angstroms).')
        if self.minDefocus.get() >= self.maxDefocus.get():
            errors.append('The defocus search range is empty.')
        if self.windowSize.get() % 2:
            errors.append('The FFT box size must be even.')
        if self.stepDefocus.get() <= 0.0:
            errors.append('The defocus step must be positive.')
        if self.findPhaseShift.get():
            if not (0.0 <= self.minPhaseShift.get()
                    < self.maxPhaseShift.get() <= 180.0):
                errors.append('The phase shift search must lie within '
                              '[0, 180] degrees, in increasing order.')
            if self.stepPhaseShift.get() <= 0.0:
                errors.append('The phase shift step must be positive.')

        return errors

    # ------------------------------ STEPS -----------------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers micrographs, hands them to the program in batches and keeps
        going while the input set is open; it only leaves when every micrograph
        that arrived has been estimated or declared impossible and published,
        which is what lets the last step close the output.
        """
        self._initialize()

        while True:
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the run hangs
            # for good with nothing left to do.
            if self._streamingMustStop():
                break

            newIds = self._discoverNewIds()

            if newIds:
                self._insertBatchSteps(newIds)

            if self.finished:
                break

            outstanding = (len(self.insertedIds) - len(self.estimatedIds)
                           - len(self.failedIds),
                           len(self.estimatedIds) - len(self.publishedIds))

            if outstanding != self._lastOutstanding:
                # The generic heartbeat would say "waiting for new input",
                # which is a lie once the input is closed: say what is actually
                # outstanding. Only when it changes, since a closed set is
                # polled on a short tick.
                self._lastOutstanding = outstanding
                self.info('Waiting: %d micrograph(s) being estimated, %d '
                          'waiting to be published.' % outstanding)

            if self.streamClosed:
                # Nothing is waited for from outside any more: what is left are
                # the steps of this run, and the streaming interval measures
                # how often to look for input that cannot arrive.
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def estimateCtfStep(self, micIds):
        """ Estimate one batch: the only place pixels are read, and they are
        read by another process. """
        pending = [micId for micId in micIds
                   if not os.path.exists(self._getCtfResultPath(micId))]

        if not pending:
            self.info('Skipping batch of %d micrograph(s), already estimated.'
                      % len(micIds))
            return

        manifestFn = self._writeManifest(pending)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(CTF_SCRIPT)
        # Absolute paths: the run directory of the protocol may be given
        # relative to the project, and the program is another process.
        args = '"%s" --manifest "%s" --output-dir "%s" --pixel-size %.6f ' \
               '--voltage %.6f --cs %.6f --amp-contrast %.6f --box-size %d ' \
               '--min-res %.6f --max-res %.6f --min-defocus %.6f ' \
               '--max-defocus %.6f --defocus-step %.6f --astig-tolerance %.6f' \
               '%s%s' % (
                   script, os.path.abspath(manifestFn),
                   os.path.abspath(self._getCtfPath()), self.samplingRate,
                   self.voltage, self.sphericalAberration, self.ampContrast,
                   self.windowSize.get(), self.lowRes.get(), self.highRes.get(),
                   self.minDefocus.get(), self.maxDefocus.get(),
                   self.stepDefocus.get(),
                   self.astigmatism.get() if self.fixAstig.get() else -1.0,
                   ' --write-psd' if self.writePsd.get() else '',
                   ' --phase-shift --min-phase-shift %.6f --max-phase-shift '
                   '%.6f --phase-shift-step %.6f' % (
                       self._radians(self.minPhaseShift.get()),
                       self._radians(self.maxPhaseShift.get()),
                       self._radians(self.stepPhaseShift.get()))
                   if self.findPhaseShift.get() else '')

        # The parallelism lives inside the program: it estimates one micrograph
        # per worker of this pool, and the batches are chained so only one
        # program runs at a time (see _insertBatchSteps). "8 threads" therefore
        # means "8 micrographs at once", about 8 times faster.
        args += ' --threads %d' % self._ctfThreads()

        if not self.estimateBfactor.get():
            args += ' --no-estimate-bfactor'

        if self.previousCtf.get() is not None:
            args += ' --defocus-window %.6f' % self.defocusNeighborhood.get()

        self.info('Estimating the CTF of %d micrograph(s).' % len(pending))
        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception:
            # The program died rather than reporting bad micrographs, so the
            # json files of this batch will never come: unless the batch is
            # marked failed the protocol could never finish, and the Continue
            # that would estimate these micrographs again is only reachable
            # once it has. The step still fails, so the run shows why; Continue
            # rebuilds its state from the json files, finds none for these ids,
            # and estimates them again.
            self.error('The ctf estimation program of %d micrograph(s) failed; '
                       'they are marked as failed so the protocol can finish, '
                       'and Continue estimates them again.' % len(pending))

            with self._lock:
                self.failedIds.update(pending)

            raise

    def closeOutputStep(self):
        """ Last step: close the output and fail if nothing was estimated. """
        with self._lock:
            self._collectResults()
            outputCTF = self._getOutputStream(OUTPUT_CTF, self.inputMicrographs)
            outputCTF.setStreamState(Set.STREAM_CLOSED)
            outputCTF.write()
            self._store(outputCTF)

        if self.insertedIds and not self.estimatedCount:
            raise Exception('The CTF could not be estimated for any of the %d '
                            'micrographs, see the errors above. Continue '
                            'estimates them again.' % len(self.insertedIds))

        self.info('Estimated the CTF of %d micrograph(s), %d of which could '
                  'not be measured; %d published.'
                  % (self.estimatedCount, self.failedCount,
                     len(self.publishedIds)))

    # ---------------------------- STREAMING ---------------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in a single thread: this is the
        only place where the output is written, so the batches finishing out of
        order cannot race on it.

        Under the protocol's lock, because the streaming loop discovers new
        micrographs on the input through the same sqlite connection, and one
        connection cannot serve two threads at the same time.
        """
        # First let the base persist the steps the generator has just added.
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ Gather what the estimation needs from the input set, and take back
        the state of a previous run on Continue.
        """
        makePath(self._getCtfPath())

        micrographs = self.inputMicrographs.get()
        acquisition = micrographs.getAcquisition()
        self.samplingRate = micrographs.getSamplingRate()
        self.voltage = acquisition.getVoltage()
        self.sphericalAberration = acquisition.getSphericalAberration()
        self.ampContrast = acquisition.getAmplitudeContrast()

        if not self.voltage or not self.samplingRate:
            raise RuntimeError(
                'The input micrographs do not declare a voltage (%s) or a '
                'sampling rate (%s); the CTF cannot be estimated without the '
                'wavelength.' % (self.voltage, self.samplingRate))

        # _runSteps forces MODE_RESUME while executing, so the mode the user
        # asked for is kept in _originalRunMode: only a real Continue should
        # adopt the results of the previous run.
        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        """ The input micrographs, reread from where they are: the set of the
        pointer itself, not closed by the callers, read under the protocol's
        lock - the contract of HermesStreamingBase._loadLogicalSet.
        """
        return self._loadLogicalSet(self.inputMicrographs)

    def _discoverNewIds(self):
        """ Micrograph ids of the input set that no step has been created for.

        A watermark query, not a scan: the cost of a poll is the new
        micrographs, not the dataset. Once the producer has closed, the ids
        still seen are reconciled against the size the set declares, so rows
        that became visible late are still found - and a set that declares more
        than it will ever show fails the run after a while instead of waiting
        for them forever.
        """
        with self._lock:
            if self._discoveryDone:
                # The set was found closed and consistent, and a closed set does
                # not open again; the stream state was left saying so.
                return []

            micrographs = self._openInputSet()
            producerClosed = micrographs.isStreamClosed()

            newIds, self._lastInputId = self._discoverIdsAfter(
                micrographs, self._lastInputId)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                micrographs, newIds, self.insertedIds, producerClosed)
            newIds = [micId for micId in newIds if micId not in self.insertedIds]
            self.inputSize = micrographs.getSize()
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent:
                self._discoveryDone = True

            # Not closed until the closed set has shown everything it declared:
            # what is still missing may still be on its way.
            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _ctfThreads(self):
        """ The workers the program estimates with: one micrograph each.

        The whole thread count goes to the single batch program that runs at a
        time (the batches are chained), so "8 threads" is "8 micrographs at
        once".
        """
        return max(1, self.numberOfThreads.get())

    def _insertBatchSteps(self, newIds):
        """ One step per batch of micrographs, each waiting for the previous one.

        The batches are chained on purpose - the opposite of the motion
        correction, where independent steps let the blocks fan out over GPUs.
        Here the parallelism lives INSIDE the program, which estimates one
        micrograph per worker of a --threads pool sized to the run's thread
        count. Two batch programs running at once would each spawn that many
        workers and oversubscribe the machine, so the executor runs one batch at
        a time and that one batch uses every thread.
        """
        batchSize = max(1, self.batchSize.get())
        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(newIds), batchSize):
            batch = sorted(newIds[start:start + batchSize])
            previous = self._insertFunctionStep(
                self.estimateCtfStep, batch,
                prerequisites=[previous] if previous else [],
                needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d batch step(s) for %d new micrograph(s).'
                  % (int(-(-len(newIds) // batchSize)), len(newIds)))

    def _collectResults(self):
        """ Publish every estimated micrograph that is not published yet.

        The json files the program left are the authority on what was measured,
        which is what makes a Continue, a restart and a crash land on the same
        output.
        """
        ready = [micId for micId in sorted(self.insertedIds)
                 if micId not in self.estimatedIds
                 and micId not in self.failedIds
                 and micId not in self.publishedIds]

        if not ready:
            return

        # The micrographs are read once for the whole batch, and only the
        # reading: the streaming loop reads the same set from another thread,
        # and one sqlite connection cannot serve two of them at once.
        micrographs = self._openInputSet()
        items = []

        for micId in ready:
            path = self._getCtfResultPath(micId)

            if not os.path.exists(path):
                # Not estimated yet: its batch is still running, or it never
                # ran at all. Nothing to do but wait for the next check.
                continue

            payload = self._readCtfResult(micId)

            if payload is None:
                self.failedIds.add(micId)
                self.error('The CTF result of micrograph %d is unreadable; it '
                           'is left out and Continue estimates it again.'
                           % micId)
                continue

            # A clone, because iterating or getting an item of a set hands back
            # one and the same object over and over, filled with the next row
            # each time: every CTF would then carry the last micrograph's id.
            mic = micrographs.getItem('id', micId)
            mic = mic.clone() if mic is not None else None

            if mic is None:
                self.failedIds.add(micId)
                self.error('Micrograph %d is no longer in the input set; its '
                           'CTF cannot be published.' % micId)
                continue

            self.estimatedIds.add(micId)
            self.results[micId] = payload
            items.append(self._createCtfModel(mic, payload))

        if items:
            self._appendOutputStream(OUTPUT_CTF, items, self.inputMicrographs)
            self.publishedIds.update(micId for micId in ready
                                     if micId in self.estimatedIds)

        self.estimatedCount = len(self.estimatedIds)
        self.failedCount = sum(1 for micId in self.estimatedIds
                               if self.results[micId].get('error'))

    def _updateFinishedState(self):
        """ Done when the input is closed and every micrograph that arrived has
        been estimated or declared impossible, and the estimates are published.
        """
        handled = len(self.estimatedIds) + len(self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed
                             and handled >= len(self.insertedIds)
                             and len(self.publishedIds)
                             >= len(self.estimatedIds))

        if self.finished and not wasFinished:
            self.info('All %d input micrograph(s) processed: %d estimated (%d '
                      'of them not measurable), %d published.'
                      % (len(self.insertedIds), len(self.estimatedIds),
                         self.failedCount, len(self.publishedIds)))
            # The last published batch may have been written while the stream
            # was still considered open.
            self._closeOutputSet()

    def _restoreState(self):
        """ Take back the estimations of a previous run.

        The json files hold the measurements, the output set holds who was
        published; together they describe the run completely, so a Continue
        neither estimates a micrograph twice nor publishes a CTF a second time.
        """
        for fileName in os.listdir(self._getCtfPath()) \
                if os.path.isdir(self._getCtfPath()) else []:
            if not fileName.startswith('micrograph_') \
                    or not fileName.endswith('.json'):
                continue

            micId = int(fileName[len('micrograph_'):-len('.json')])
            payload = self._readCtfResult(micId)

            if payload is None:
                # An unreadable report is not a result to keep: the program
                # skips a micrograph whose report is already there, so the stale
                # report has to go for the retry to happen at all.
                self.warning('Micrograph %d had an unreadable CTF report in the '
                             'previous run; it will be estimated again.' % micId)

                try:
                    os.remove(self._getCtfResultPath(micId))
                except OSError:
                    # Nothing can be retried while the report stands; leave it
                    # failed rather than loop on it.
                    self.failedIds.add(micId)
                continue

            if payload.get('error'):
                # A micrograph that could not be measured is a result: the
                # program said so, and publishing the markers again is what a
                # Continue owes the output set.
                self.warning('Micrograph %d did not yield a CTF in the previous '
                             'run: %s' % (micId, payload['error']))

            self.results[micId] = payload
            self.estimatedIds.add(micId)

        ctfSet, fromFile = self._outputSetToRead()

        if ctfSet is not None:
            try:
                for ctfModel in ctfSet:
                    mic = ctfModel.getMicrograph()

                    if mic is not None:
                        self.publishedIds.add(mic.getObjId())
            finally:
                # Only what this function opened; the live attribute stays
                # connected for the appends that follow.
                if fromFile:
                    ctfSet.close()

        # Published implies estimated, even if the reports were deleted in the
        # meantime: the CTFs are in the output set and there is nothing left to
        # do with those micrographs either way.
        self.estimatedIds |= self.publishedIds
        self.insertedIds = self.estimatedIds | self.failedIds
        self.estimatedCount = len(self.estimatedIds)
        self.failedCount = sum(1 for micId in self.estimatedIds
                               if self.results[micId].get('error'))

        if self.insertedIds:
            self.info('Resuming: %d micrograph(s) already estimated, %d '
                      'CTF(s) already published.'
                      % (len(self.estimatedIds), len(self.publishedIds)))

    def _outputSetToRead(self):
        """ The published CTFs, as a set that can be iterated, and whether the
        caller has to close it.

        The live attribute of the protocol first: the outputs of a project kept
        in a database never existed as files, and a Continue that did not take
        back who was published would append them a second time.
        """
        ctfSet = getattr(self, OUTPUT_CTF, None)

        if ctfSet is not None:
            loadAllProperties = getattr(ctfSet, 'loadAllProperties', None)

            if callable(loadAllProperties):
                loadAllProperties()

            return ctfSet, False

        fn = self._getPath(CTF_DB)

        if not (os.path.exists(fn) and os.path.getsize(fn) > 0):
            return None, False

        ctfSet = SetOfCTF(filename=fn)
        ctfSet.loadAllProperties()

        return ctfSet, True

    def _hasActiveStreamingWork(self):
        """ A batch still estimating or an estimate not published yet is
        progress, so the terminal stall detector of the base stays out of the
        way while either exists.
        """
        estimating = self.insertedIds - self.estimatedIds - self.failedIds
        waiting = self.estimatedIds - self.publishedIds

        return bool(estimating or waiting)

    # ------------------------------ OUTPUTS ---------------------------------
    def _createOutputSet(self, outputName=None):
        """ A fresh set of CTFs, described by the micrographs.

        The name is the one of the base's _getOutputStream convention; this
        protocol has a single output, so it goes unused.
        """
        # The hermes model, not the bare pwem one: it carries the B-factor
        # and the three quality numbers of the estimation (hermes.objects).
        ctfs = SetOfCTF(filename=self._getPath(CTF_DB),
                        itemType=HermesCTFModel)
        ctfs.copyInfo(self.inputMicrographs.get())
        # The relation to the micrographs, so that a CTF can be found by the
        # micrograph it belongs to and not only by iterating the set.
        ctfs.setMicrographs(self.inputMicrographs)
        ctfs.setStreamState(Set.STREAM_OPEN)
        # Write the properties right away: an sqlite without them would be
        # visible to the project in the meantime.
        ctfs.write()

        return ctfs

    def _createCtfModel(self, mic, payload):
        """ One micrograph's json, as a CTFModel.

        The program reports defocus1 >= defocus2 and an azimuth in [-90, 90],
        which is ctffind's convention; ``setStandardDefocus`` rewrites it into
        the EMX one (U the larger, angle in [0, 180)) and stores the ratio, so
        the downstream protocols find what they expect.

        A micrograph ctffind could not measure is published with the wrong
        defocus markers rather than being dropped, and with a comment saying
        why: a missing CTF and a failed CTF are different facts, and only the
        second is interesting.
        """
        defocusU = float(payload.get('defocus1', CTF_WRONG_DEFOCUS))
        defocusV = float(payload.get('defocus2', CTF_WRONG_DEFOCUS_V))
        error = payload.get('error')

        ctfModel = HermesCTFModel()
        # The B-factor belongs to the model itself (it decays the CTF the
        # downstream protocols evaluate), and its default is 0: no decay.
        # The six numbers are set on every model, failures included - their
        # zero says "nothing was measured", which the defocus markers of a
        # failed model say just as well, and the first object stored decides
        # the columns of the whole set.
        ctfModel.setBfactor(max(0.0, float(payload.get('bfactor', 0.0))))

        if error or defocusU < 0.0 or defocusV < 0.0:
            ctfModel.setDefocusU(CTF_WRONG_DEFOCUS)
            ctfModel.setDefocusV(CTF_WRONG_DEFOCUS_V)
            ctfModel.setDefocusAngle(CTF_WRONG_DEFOCUS)
            ctfModel.setFitQuality(CTF_WRONG_DEFOCUS)
            ctfModel.setResolution(CTF_WRONG_DEFOCUS)
            ctfModel.setObjComment('hermes: %s'
                                   % (error or 'negative defocus returned'))
            self.warning('No CTF for micrograph %s: %s'
                         % (mic.getObjId(), error or 'negative defocus'))
        else:
            ctfModel.setStandardDefocus(defocusU, defocusV,
                                        float(payload.get('azimuth', 0.0)))
            ctfModel.setFitQuality(float(payload.get('crossCorrelation', 0.0)))
            resolution = float(payload.get('resolution', 0.0))

            if resolution > 0.0:
                ctfModel.setResolution(resolution)

            # The quality numbers of the estimation, xmipp's set: the
            # resolution at which the B-factor envelope has dropped to a
            # tenth, the correlation of the fit between the first and the
            # third CTF zero, and the iciness (below 1 when the power
            # decays, above 1 when something at 4 A does not).
            ctfModel.setEnvelopeResolution(
                max(0.0, float(payload.get('envelopeResolution', 0.0))))
            # The resolution at which the astigmatism (the defocus spread
            # between the two axes) has averaged the ring pattern down to a
            # tenth: 0 when the defocus is circular, so it never filters.
            ctfModel.setAstigmatismResolution(
                max(0.0, float(payload.get('astigmatismResolution', 0.0))))
            ctfModel.setCorr13(float(payload.get('corr13', 0.0)))
            # -1 is the estimator's "the ring could not be measured", which
            # the default 0 of the field already says; anything else is a
            # real ratio.
            iciness = float(payload.get('iciness', 0.0))

            if iciness >= 0.0:
                ctfModel.setIciness(iciness)

            # xmipp's CTF margin: how far the first CTF minimum sits above
            # the first zero, in noise sigmas. 0 means "not measured".
            ctfModel.setCtfMargin(
                max(0.0, float(payload.get('ctfMargin', 0.0))))

            # radians here, degrees in Scipion, and left unset when zero so that
            # hasPhaseShift() keeps meaning "this dataset has phase contrast".
            phaseShift = float(payload.get('phaseShift', 0.0))

            if phaseShift:
                ctfModel.setPhaseShift(self._degrees(phaseShift))

            if self.writePsd.get():
                psdFn = self._getPsdPath(mic.getObjId())

                if os.path.exists(psdFn):
                    ctfModel.setPsdFile(psdFn)

        ctfModel.setMicrograph(mic)

        return ctfModel

    # ------------------------------ PATHS -----------------------------------
    def _getCtfPath(self):
        return self._getExtraPath(CTF_DIR)

    def _getCtfResultPath(self, micId):
        return os.path.join(self._getCtfPath(),
                            CTF_FILE_PATTERN % int(micId))

    def _getPsdPath(self, micId):
        return os.path.join(self._getCtfPath(),
                            CTF_PSD_FILE_PATTERN % int(micId))

    def _readCtfResult(self, micId):
        path = self._getCtfResultPath(micId)

        if not os.path.exists(path):
            return None

        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError as error:
            self.error('Could not read %s: %s' % (path, error))
            return None

    def _scanResults(self):
        """ The payloads as they live on disk, for a summary rendered over
        a reloaded protocol - the run's own dict died with its process. """
        results = {}
        path = self._getCtfPath()

        if os.path.isdir(path):
            for fileName in os.listdir(path):
                if not fileName.startswith('micrograph_') \
                        or not fileName.endswith('.json'):
                    continue

                try:
                    micId = int(fileName[len('micrograph_'):-len('.json')])
                except ValueError:
                    continue

                payload = self._readCtfResult(micId)

                if payload is not None:
                    results[micId] = payload

        return results

    # ------------------------------ MANIFEST --------------------------------
    def _writeManifest(self, micIds):
        """ Describe the batch for the program: where each micrograph is, and
        the pixel size of the set alongside it so that the program can prefer
        the one the file itself declares.

        The input is read under the protocol's lock and only the reading: the
        streaming loop reads the same set from another thread, and one sqlite
        connection cannot serve two of them at once. The file is written
        outside it.
        """
        entries = []

        with self._lock:
            micrographs = self._openInputSet()
            # Read under the same lock as the input: the previous set is
            # another sqlite, but the streaming thread may be reading a set
            # of this protocol at this very moment, and the conversion below
            # walks the whole of it.
            previous = self._previousDefoci()

            for micId in micIds:
                mic = micrographs.getItem('id', micId)

                if mic is None:
                    self.error('Micrograph %s is no longer in the input set.'
                               % micId)
                    self.failedIds.add(micId)
                    continue

                # A set may hold its files relative to the project directory,
                # and the program is launched from somewhere else.
                fileName = self._absolute(mic.getFileName())

                if not os.path.exists(fileName):
                    self.error('Micrograph %s is missing: %s'
                               % (micId, fileName))
                    self.failedIds.add(micId)
                    continue

                entry = {'id': int(micId),
                         'name': os.path.basename(fileName),
                         'path': fileName,
                         'pixelSize': self.samplingRate}

                # The guess travels with the micrograph: the program knows
                # nothing about sets, it just sees a defocus pair to stay
                # near, in its own convention (defocus1 >= defocus2).
                guess = previous.get(os.path.basename(fileName))

                if guess is not None:
                    entry['previousDefocus1'] = guess[0]
                    entry['previousDefocus2'] = guess[1]

                entries.append(entry)

        if not entries:
            return None

        manifestFn = os.path.join(self._getCtfPath(),
                                  'manifest_%s.json'
                                  % '_'.join(str(micId) for micId in micIds[:4]))

        with open(manifestFn, 'w') as handle:
            json.dump({'micrographs': entries}, handle, indent=1)

        return manifestFn

    def _previousDefoci(self):
        """ The previous SetOfCTF, as {micrograph file name: (defocus1,
        defocus2)} in ctffind's convention (defocus1 >= defocus2, Angstroms).

        The set stores the EMX convention (U the larger, angle in [0, 180));
        the pair is ordered here rather than trusted to be standardised, and
        the azimuth is not needed at all: it is only the defocus search that
        the guess restricts, ctffind's mirror trick still finds the direction.
        A micrograph the previous estimation could not measure (negative
        defocus markers) is as unknown as one it never saw.
        """
        previous = {}
        ctfSet = self.previousCtf.get()

        if ctfSet is None:
            return previous

        # A closed set will not change during the run, and re-walking all of
        # it for every batch of a large dataset is pure repetition. An open
        # one is still growing (the other algorithm is streaming), so it is
        # read afresh each time.
        cache = getattr(self, '_previousDefociCache', None)

        if cache is not None and not ctfSet.isStreamOpen():
            return cache

        for ctfModel in ctfSet:
            mic = ctfModel.getMicrograph()

            if mic is None or not mic.getFileName():
                continue

            defocusU = ctfModel.getDefocusU()
            defocusV = ctfModel.getDefocusV()

            if defocusU <= 0.0 or defocusV <= 0.0:
                continue

            previous[os.path.basename(mic.getFileName())] = (
                (defocusU, defocusV) if defocusU >= defocusV
                else (defocusV, defocusU))

        if not ctfSet.isStreamOpen():
            self._previousDefociCache = previous

        return previous

    # ------------------------------ HELPERS ---------------------------------
    @staticmethod
    def _radians(degrees):
        """ The form is in degrees because that is what people set; the search
        is in radians because that is what ctffind takes. """
        return float(degrees) * 3.141592653589793 / 180.0

    @staticmethod
    def _degrees(radians):
        return float(radians) * 180.0 / 3.141592653589793

    # ------------------------------- INFO -----------------------------------
    def _summary(self):
        """ The three numbers that say what this run measured.

        Counted from the payload jsons when the run's own results are gone:
        the summary is rendered by whoever asks - the desktop after a
        reopen, the web inside a child process that loads the protocol
        afresh - and only the form parameters survive a reload, never the
        runtime counters. The files next to the run are the memory. """
        results = self.results or self._scanResults()

        if not results:
            return ['No micrograph has been estimated yet.']

        scores = [float(payload.get('crossCorrelation', 0.0))
                  for payload in results.values()
                  if not payload.get('error')]
        resolutions = [float(payload.get('resolution', 0.0))
                       for payload in results.values()
                       if not payload.get('error')
                       and payload.get('resolution', 0.0) > 0.0]
        estimated = (self.estimatedCount if self.results else len(results))
        failed = (self.failedCount if self.results
                  else sum(1 for payload in results.values()
                           if payload.get('error')))

        summary = ['%d micrograph(s) estimated, %d not measurable.'
                   % (estimated, failed)]

        if scores:
            summary.append('Cross-correlation of the fit: %.3f on average, '
                           '%.3f at the worst.' % (sum(scores) / len(scores),
                                                   min(scores)))
        if resolutions:
            summary.append('Resolution of the fit: %.2f A on average, %.2f A '
                           'at the best.' % (sum(resolutions) / len(resolutions),
                                             min(resolutions)))

        return summary

    def _methods(self):
        return ['CTF estimated on %d micrographs with the hermes CTF estimation '
                '(a python reimplementation of ctffind 4.1.14), fitting the '
                '%d-%d A band of the amplitude spectrum of a %d px box against a '
                'defocus search of %d-%d A in %g A steps%s.'
                % (self.estimatedCount, int(self.lowRes.get()),
                   int(self.highRes.get()), self.windowSize.get(),
                   int(self.minDefocus.get()), int(self.maxDefocus.get()),
                   self.stepDefocus.get(),
                   ' and an additional phase shift'
                   if self.findPhaseShift.get() else '')]
