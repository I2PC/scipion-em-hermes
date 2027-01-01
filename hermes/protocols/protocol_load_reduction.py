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
""" Load reduction: a smaller copy of a set, for the protocols that cannot
keep up with it.

A streaming producer can arrive faster than the protocol behind it can
digest: the picking writes micrographs while the CTF estimation is still
two blocks behind. This protocol sits in between and lets through a fixed
fraction of what arrives: of every twenty entries, as many as the chosen
reduction says are dropped - 5 % drops one, 10 % drops two, 15 % drops
three - and the survivors are copied, unchanged, into an output of the
same kind of set as the input.

The rule is arithmetic and the same input always loses the same entries:
the entry number p (counting from one, in arrival order) is dropped when

    (p * discarded) mod 20 < discarded

which is Bresenham's way of laying k drops over a period of 20: exactly k
of every twenty consecutive entries go, and they are spread as evenly as
whole numbers allow - every twentieth for 5 %, every tenth for 10 %, at
positions 7, 14 and 20 for 15 % - so the flow that leaves is as regular as
the flow that entered, rather than a burst and a pause.

Nothing is judged and no pixel is read: an entry is copied or not, with
everything it carries (its alignment, its dose, its transform), and the
output set is described by the input set - the sampling rate, the
acquisition, and the properties that only some sets carry: for movies,
the gain and the dark reference and the frames range, which travel to the
output so the downstream protocols still find them.

Like the rest of the plugin the protocol is streaming and works in
blocks: entries are discovered as they arrive, copied in batches, and
published as each batch finishes, while the producer is still running.
"""
from pyworkflow import BETA
from pyworkflow.object import Set
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED
import pyworkflow.protocol.params as params
from pwem.objects import EMSet
from pwem.protocols import EMProtocol

from ..lib.constants import DEFAULT_BATCH_SIZE
from ..lib.streaming_base import HermesStreamingBase

OUTPUT_SET = 'outputSet'

#: The sqlite of the single output.
REDUCED_FILE = 'reduced.sqlite'

#: Entries are counted in groups of this many: the reduction is expressed
#: in how many of every group are dropped, which is why it moves in steps
#: of 5 %.
PERIOD = 20

#: The reductions on offer: the k-th one drops k entries of every PERIOD.
REDUCTIONS = ['%d %%' % (5 * k) for k in range(PERIOD)]


def survives(position, discarded):
    """ Whether the entry at position `position` (counting from one, in
    arrival order) is kept when `discarded` of every PERIOD entries are
    dropped.

    Bresenham's rule: drop the entry where the line of slope
    discarded/PERIOD crosses a multiple of one, which drops exactly
    `discarded` of every PERIOD consecutive entries and spreads them as
    evenly as whole numbers allow. With nothing to discard everything
    survives.
    """
    if not discarded:
        return True

    return (position * discarded) % PERIOD >= discarded


def _isEmptyProperty(value):
    """ Whether a set-level property carries nothing yet: no value, no
    text, no rate, and for a frames range (which reads as first, last,
    increment) a last frame of zero. """
    if value is None:
        return True

    if isinstance(value, str):
        return not value

    if isinstance(value, (int, float)):
        return value == 0

    try:
        unpacked = tuple(value)
    except TypeError:
        return False

    if len(unpacked) not in (2, 3):
        return False

    return unpacked[1] == 0


class HermesProtLoadReduction(HermesStreamingBase, ProtStreamingBase,
                              EMProtocol):
    """ Copy the entries of any set that survive a load reduction, as
    they arrive. """
    _label = 'hermes - load reduction'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_SET: EMSet}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. The rule is deterministic and the output set is
        # its own record: a Continue recomputes the same survivors and
        # finds the already copied ones in the output, so nothing here
        # needs to be written anywhere.
        self.insertedIds = set()
        self.droppedIds = set()
        self.steppedIds = set()
        self.failedIds = set()
        self.copiedIds = set()
        self._nextPosition = 1
        self._discoveryDone = False
        self._lastInputId = 0
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self._lastOutstanding = None

    # ------------------------------ FORM ------------------------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputSet', params.PointerParam, pointerClass='EMSet',
                      important=True, label='Input set',
                      help='Any set of the project: movies, micrographs, '
                           'particles, CTFs, coordinates... Whatever its '
                           'producer is still writing is fine - this '
                           'protocol is streaming, and it copies what '
                           'arrives. It never reads a pixel: entries are '
                           'copied or not, never measured.')
        form.addParam('reduction', params.EnumParam, choices=REDUCTIONS,
                      default=0, label='Load reduction',
                      help='How much of what arrives is dropped, in steps '
                           'of one entry per group of twenty: 5 % drops 1 '
                           'of every 20 entries, 10 % drops 2, 15 % drops '
                           '3... The dropped entries simply do not reach '
                           'the output; the survivors are copied with '
                           'everything they carry, and the output set is '
                           'described by the input (sampling rate, '
                           'acquisition, and for movies the gain, the '
                           'dark reference and the frames range). The '
                           'rule is deterministic - the same input always '
                           'loses the same entries - and the drops are '
                           'spread evenly, so the flow that leaves is as '
                           'regular as the flow that enters.')
        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_BATCH_SIZE,
                      validators=[params.Positive],
                      expertLevel=LEVEL_ADVANCED,
                      label='Entries per batch',
                      help='Entries copied in one step. Copying is '
                           'cheap, so this only sets how often the '
                           'output grows and the progress is reported.')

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

        if self.inputSet.get() is None:
            errors.append('An _Input Set_ must be selected.')

        # An empty input is not an error: the producer may not have
        # written its first entry yet, and this protocol is meant to be
        # attached to a run that is already streaming.

        return errors

    # ------------------------------ STEPS -----------------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop: discover entries, decide each one by its
        position, and copy the survivors in batches. """
        self._initialize()
        discarded = self.reduction.get()

        while True:
            if self._streamingMustStop():
                break

            newIds = self._discoverNewIds()

            if newIds:
                survivors = []

                for itemId in newIds:
                    position = self._nextPosition
                    self._nextPosition += 1

                    if survives(position, discarded):
                        survivors.append(itemId)
                    else:
                        self.droppedIds.add(itemId)

                if survivors:
                    self._insertBatchSteps(survivors)

            if self.finished:
                break

            outstanding = len(self.insertedIds - self.droppedIds
                              - self.steppedIds - self.failedIds)

            if outstanding != self._lastOutstanding:
                self._lastOutstanding = outstanding
                self.info('Waiting: %d entr%s still being copied.'
                          % (outstanding,
                             'y' if outstanding == 1 else 'ies'))

            if self.streamClosed:
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def reduceStep(self, itemIds):
        """ Copy one batch of survivors: the entries are read from the
        input and appended to the output with the ids they have there. """
        pending = [itemId for itemId in itemIds
                   if itemId not in self.copiedIds
                   and itemId not in self.failedIds]

        if not pending:
            self.info('Skipping batch of %d entr%s, already copied.'
                      % (len(itemIds),
                         'y' if len(itemIds) == 1 else 'ies'))

            with self._lock:
                self.steppedIds.update(itemIds)

            return

        with self._lock:
            inputSet = self._openInputSet()
            # Clones with the acquisition of the set filled in: a set
            # hands back one and the same object over and over, and an
            # item read on its own does not carry the acquisition its
            # set declares.
            items = self._loadLogicalSetItemsByIds(inputSet, pending)
            found = {item.getObjId() for item in items}

            for itemId in pending:
                if itemId not in found:
                    self.failedIds.add(itemId)
                    self.error('Entry %d is no longer in the input set; '
                               'it cannot be copied.' % itemId)

            if items:
                self._appendOutputStream(OUTPUT_SET, items, self.inputSet)
                self.copiedIds.update(item.getObjId() for item in items)

            self.steppedIds.update(itemIds)

    def closeOutputStep(self):
        """ Last step: close the output. """
        with self._lock:
            outputSet = getattr(self, OUTPUT_SET, None)

            if outputSet is not None:
                outputSet.setStreamState(Set.STREAM_CLOSED)
                outputSet.write()
                self._store(outputSet)

        # A failed entry is stepped too (its batch did run): what has to
        # raise is a run that lost every entry it tried to copy.
        if self.failedIds and not self.copiedIds:
            raise Exception('Not a single entry could be copied, see the '
                            'errors above. Continue copies them again.')

        self.info('Received %d entr%s: %d copied, %d dropped by the %s '
                  'reduction, %d could not be copied.'
                  % (self.inputSize,
                     'y' if self.inputSize == 1 else 'ies',
                     len(self.copiedIds), len(self.droppedIds),
                     REDUCTIONS[self.reduction.get()],
                     len(self.failedIds)))

    # ---------------------------- STREAMING ---------------------------------
    def _stepsCheck(self):
        super()._stepsCheck()

        with self._lock:
            self._updateFinishedState()

    def _initialize(self):
        """ What a previous run already copied: the output set is its own
        record. The dropped entries left no trace, and they do not need
        one - the rule is deterministic, so a Continue drops exactly the
        same ones again. """
        inputSet = self._openInputSet()
        self.copiedIds |= self._getPersistedOutputIds(
            OUTPUT_SET, self._nativeSetClass(inputSet),
            self._getPath(REDUCED_FILE))

        if self.copiedIds:
            self.info('Resuming: %d entr%s already copied.'
                      % (len(self.copiedIds),
                         'y' if len(self.copiedIds) == 1 else 'ies'))

    def _openInputSet(self):
        return self._loadLogicalSet(self.inputSet)

    def _discoverNewIds(self):
        """ Input ids above the current watermark, in arrival (id) order:
        the positions the reduction counts are assigned here, once, in
        this single-threaded loop. """
        with self._lock:
            if self._discoveryDone:
                return []

            inputSet = self._openInputSet()
            producerClosed = inputSet.isStreamClosed()

            newIds, self._lastInputId = self._discoverIdsAfter(
                inputSet, self._lastInputId)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                inputSet, newIds, self.insertedIds, producerClosed)
            newIds = [itemId for itemId in newIds
                      if itemId not in self.insertedIds]
            self.inputSize = inputSet.getSize()
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent:
                self._discoveryDone = True

            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _insertBatchSteps(self, survivorIds):
        """ One copied batch per step, chained: the progress of the run
        reads in the step list, one entry of it per block of the input. """
        batchSize = max(1, self.batchSize.get())
        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(survivorIds), batchSize):
            batch = sorted(survivorIds[start:start + batchSize])
            previous = self._insertFunctionStep(
                self.reduceStep, batch,
                prerequisites=[previous] if previous else [],
                needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d batch step(s) for %d new survivor(s).'
                  % (int(-(-len(survivorIds) // batchSize)),
                     len(survivorIds)))

    def _updateFinishedState(self):
        handled = (self.droppedIds | self.steppedIds | self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed
                             and self.insertedIds <= handled)

        if self.finished and not wasFinished:
            self.info('All %d input entr%s reduced: %d copied, %d '
                      'dropped, %d could not be copied.'
                      % (len(self.insertedIds),
                         'y' if len(self.insertedIds) == 1 else 'ies',
                         len(self.copiedIds), len(self.droppedIds),
                         len(self.failedIds)))

    def _hasActiveStreamingWork(self):
        pending = (self.insertedIds - self.droppedIds - self.steppedIds
                   - self.failedIds)

        return bool(pending)

    # ------------------------------ OUTPUTS ---------------------------------
    @staticmethod
    def _nativeSetClass(inputSet):
        """ The class the output set is built from: the input's own when
        that is a class pwem defines, and the native class underneath
        when it is not.

        A project does not only hand back pwem's classes on the other end
        of a pointer: pyworkflow gives protocol outputs subclasses of its
        own, and ScipionWeb wraps the sets of a run in a runtime class
        whose load goes through the web's mapper factory - an answer only
        the loaded set can give, so instantiating that type for a new
        file fails (Protocol 32 died here). The web builds that class
        with the native class's name and module, so nothing about it says
        it is not pwem's own; what it does carry is the native class
        itself as its _postgresqlNativeSetClass, and that is the web's
        own way down. For the subclasses pyworkflow makes, the pwem class
        underneath is found in the bases. """
        native = getattr(inputSet, '_postgresqlNativeSetClass', None)

        if isinstance(native, type):
            return native

        for cls in type(inputSet).__mro__:
            module = cls.__module__ or ''

            if module.startswith('pwem.objects') \
                    or module.startswith('pyworkflow.object'):
                return cls

        return type(inputSet)

    def _createOutputSet(self, outputName):
        """ The output, of the input's kind of set and described by the
        input itself: copyInfo is the set's own way of describing another
        like it - for movies that carries the gain, the dark reference
        and the frames range - and what a set whose copyInfo does not
        know is added by hand below. """
        inputSet = self._openInputSet()
        outputSet = self._nativeSetClass(inputSet)(
            filename=self._getPath(REDUCED_FILE))
        copyInfo = getattr(outputSet, 'copyInfo', None)

        if callable(copyInfo):
            copyInfo(inputSet)
        self._copyMissingSetProperties(inputSet, outputSet)
        outputSet.setStreamState(Set.STREAM_OPEN)
        outputSet.write()

        return outputSet

    #: The set-level properties the output must not be left without, by
    #: getter and the setter that takes the same kind of value. EMSet's
    #: copyInfo is a stub and not every set overrides it, so these are
    #: also copied by name when the set's own copyInfo left them empty.
    _SET_PROPERTY_ACCESSORS = (
        ('getSamplingRate', 'setSamplingRate'),
        ('getAcquisition', 'setAcquisition'),
        ('getGain', 'setGain'),
        ('getDark', 'setDark'),
        ('getFramesRange', 'setFramesRange'),
    )

    def _copyMissingSetProperties(self, inputSet, outputSet):
        """ Every property of the list the output does not carry yet,
        taken from the input. """
        for getterName, setterName in self._SET_PROPERTY_ACCESSORS:
            getter = getattr(inputSet, getterName, None)
            setter = getattr(outputSet, setterName, None)

            if getter is None or setter is None:
                continue

            try:
                value = getter()
                current = getattr(outputSet, getterName, lambda: None)()
            except Exception:
                continue

            if value is not None and _isEmptyProperty(current):
                try:
                    setter(value)
                except Exception as error:
                    self.warning('The output set could not take the %s of '
                                 'the input (%s).'
                                 % (getterName[3:].lower(), error))

    # ------------------------------- INFO -----------------------------------
    def _summary(self):
        # Counted from what survives a reload of the protocol - the
        # output set and the input set - because the summary is rendered
        # by whoever asks for it, over a protocol loaded afresh: the
        # runtime counters of the run are not stored anywhere.
        try:
            inputSet = self.inputSet.get()
            received = inputSet.getSize() if inputSet is not None else 0
        except Exception:
            # The input set is gone (the project was cleaned): the output
            # still says how much survived the reduction.
            received = 0

        outputSet = getattr(self, OUTPUT_SET, None)
        kept = outputSet.getSize() if outputSet is not None else 0
        discarded = self.reduction.get()

        lines = ['*Load reduction*: %s of every entry arriving (of every '
                 '%d, %d %s dropped).'
                 % (REDUCTIONS[discarded], PERIOD, discarded,
                    'is' if discarded == 1 else 'are')]

        if not received and not kept:
            lines.append('No entry has arrived yet.')

            return lines

        lines.append('%d entr%s arrived, %d copied to the output.'
                     % (received,
                        'y' if received == 1 else 'ies', kept))

        if self.isFinished() and received >= kept:
            dropped = received - kept
            lines.append('%d entr%s %s dropped.'
                         % (dropped,
                            'y' if dropped == 1 else 'ies',
                            'was' if dropped == 1 else 'were'))

        return lines
