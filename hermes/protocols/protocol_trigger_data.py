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
""" Release an output when a set of images has grown big enough.

 A workflow-control protocol, not an image-processing one: it never touches a
 pixel, it only copies items from an input set to one or more output sets. Its
 use is to hold a streaming workflow back until enough data have accumulated,
 so that a downstream step starts on a meaningful amount of it, and to let
 streaming branches coordinate with each other through a stop signal.

 The protocol is streaming: it polls the input while the producer of that
 input is still writing it, and it releases its output while it runs rather
 than at the end. What the release looks like depends on the options, and the
 stream state of the output follows it:

 * "Send all items to output?" No, static output. The protocol waits until
   the minimum output size is reached, releases one closed set, and finishes.
 * "Send all items to output?" Yes, "Split items to multiple sets?" No, full
   streaming. It waits for the minimum size, then releases one set that keeps
   growing as the input does; that output stays open until the input closes or
   a stop signal arrives, when it is closed.
 * "Send all items to output?" Yes, "Split items to multiple sets?" Yes,
   semi-streaming batches. It releases one closed set every time another
   minimum number of items is ready, and the last, smaller batch when the
   input closes.

 So the output is sometimes a streaming set and sometimes a closed one, and
 the logic below is what decides which.

 It is derived from the xmipp protocol of the same name; there is nothing
 here that reads an image, so there is no program to launch and the whole of
 it runs in the steps.
"""
import os
import time

from pyworkflow import VERSION_3_0
from pyworkflow.object import Set
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.params import (BooleanParam, IntParam, PointerParam,
                                        GT)
from pwem.protocols import EMProtocol

from ..lib.streaming_base import HermesStreamingBase

#: name of the file that carries a stop signal between two runs of this
#: protocol; one writes it into the extra directory of the one that waits.
SIGNAL_FILENAME = 'STOP_STREAM.TXT'


class _PersistedImagePlaceholder:
    """ A stand-in for an item already published to a real output, restored on
    a Continue. Only getObjId() is needed by the processed-id filter; the
    item's real content already lives in the persisted output.
    """

    def __init__(self, objId):
        self._objId = objId

    def getObjId(self):
        return self._objId


class HermesProtTriggerData(HermesStreamingBase, ProtStreamingBase, EMProtocol):
    """ Release an output set when the input has grown to a given size, and
    optionally coordinate streaming branches with a stop signal.

    See the module docstring for the three output modes and for why the output
    is sometimes a streaming set and sometimes a closed one.
    """
    _label = 'hermes - trigger data'
    _lastUpdateVersion = VERSION_3_0

    @property
    def _possibleOutputs(self):
        """ What this protocol may output, said before it runs: the trigger
        copies its input set, so the name and the class of the output belong
        to the input - 'outputMovies' of class SetOfMovies for movies, and so
        on. In split mode the output is numbered in batches, of which the
        first is the only one certain to exist. Nothing can be promised
        before an input is connected, and None says exactly that.

        A property and not the usual class attribute because the name and
        the class depend on the input; pyworkflow and the web read it through
        the instance (getPossibleOutputs, the output adapter), and the one
        class-level reader skips whatever is not a static dict.
        """
        inputSet = self.inputImages.get()
        if inputSet is None:
            return None

        # Computed from the connected set and not from getOutputName(): that
        # one caches its answer in an attribute, which is right for a run and
        # wrong here, where the input may still change and an empty set (a
        # stream that has not received anything) is still an input.
        className = inputSet.getClassName()
        if 'SetOf' not in className:
            return None

        outputName = 'output%s' % className.split('SetOf')[1]
        if self.allImages.get() and self.splitImages.get():
            outputName += '1'

        return {outputName: inputSet.getClass()}

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label='Input')

        form.addParam('inputImages', PointerParam,
                      pointerClass='SetOfImages',
                      label='Input images', important=True)
        form.addParam('triggerWait', BooleanParam, default=False,
                      label='Wait for signal to stop the stream?',
                      help='If NO is selected, normal functionality.\n'
                           'If YES is selected it will wait for a signal to '
                           'stop the stream.\n'
                           'For this option, select send all items to output '
                           'with a minimum size of 1')
        form.addParam('outputSize', IntParam, default=10000,
                      label='Minimum output size',
                      help='How many particles need to be on input to create '
                           'the output set.')
        form.addParam('allImages', BooleanParam, default=True,
                      label='Send all items to output?',
                      help='If NO is selected, only a closed subset of the '
                           '"minimum output size" items is sent to output.\n'
                           'If YES is selected it keeps running in streaming.')
        form.addParam('splitImages', BooleanParam, default=False,
                      label='Split items to multiple sets?',
                      condition='allImages',
                      help='If YES is selected, multiple closed outputs of '
                           'the "minimum output size" are returned.\n'
                           'If NO is selected, only one open and growing '
                           'output is returned')
        form.addParam('triggerSignal', BooleanParam, default=False,
                      label='Send signal to stop a stream?',
                      help='If NO is selected, normal functionality.\n'
                           'If YES is selected it will send a signal to a '
                           'connected trigger data protocol.\n'
                           'For this option, select the option send all '
                           'items to output.')
        form.addParam('triggerProt', PointerParam,
                      pointerClass=self.getClassName(),
                      condition='triggerSignal',
                      label='Trigger data protocol',
                      help='Select the trigger data protocol to send the '
                           'signal to stop the stream to.')
        form.addParam('delay', IntParam, default=10, label='Delay (sec)',
                      validators=[GT(3, 'must be larger than 3sec.')],
                      help='Delay in seconds before checking for new input')

        form.addParallelSection(threads=3, mpi=0)

    # --------------------------- INSERT steps functions ----------------------
    def _prepareStreamingGenerator(self):
        self.finished = False
        self.setImagesClass()
        self.setImagesType()
        self._signalSent = False

        if self.isContinued():
            self._restoreStreamingState()
        else:
            self.images = []
            self.splitedImages = []
            self.outputCount = 0

    def stepsGeneratorStep(self):
        self.newDeps = []
        self._prepareStreamingGenerator()

        while not getattr(self, 'finished', False):
            # A failed step makes the executor stop and then join every
            # thread, this generator included: keep polling and the run hangs
            # for good with nothing left to do.
            if self._streamingMustStop():
                break

            self._checkNewInput()
            self._checkNewOutput()

            if getattr(self, 'finished', False):
                break

            self._streamingSleepOnWait()

        self._insertFunctionStep(self.createOutputStep,
                                 prerequisites=self.newDeps, needsGPU=False)

    def _streamingSleepOnWait(self):
        # Reuse the existing, already-validated delay param instead of also
        # adding the generic streamingSleepOnWait one, which would duplicate
        # the same "how long to sleep" concept in the UI.
        time.sleep(self.delay.get())

    def _restoreStreamingState(self):
        """ Restore the durable streaming state from the persisted outputs. """
        persistedIds, batchCount = self._getPersistedOutputs()
        self.outputCount = batchCount
        self.images = [_PersistedImagePlaceholder(itemId)
                       for itemId in sorted(persistedIds)]
        self.splitedImages = []
        self._lastInputId = max(persistedIds) if persistedIds else 0

    def _getPersistedOutputs(self):
        """ The ids already published to the real output(s), and - in
        semi-streaming batch mode - how many batches already exist.
        """
        outputName = self.getOutputName()

        if self.allImages.get() and self.splitImages.get():
            persistedIds = set()
            batchCount = 0

            while True:
                splitOutputName = '%s%d' % (outputName, batchCount + 1)

                if getattr(self, splitOutputName, None) is None:
                    break
                persistedIds.update(
                    self._getPersistedOutputIds(splitOutputName))
                batchCount += 1

            return persistedIds, batchCount

        # Static output or full streaming: a single named output.
        return self._getPersistedOutputIds(outputName), 0

    def createOutputStep(self):
        """ Last step: whatever the mode, the output must end closed. """
        self._closeOutputSet()

    def _checkNewInput(self):
        # The set of the pointer itself, and deliberately not closed after
        # the poll: it is the object the project shares, closing it detaches
        # its mapper, and the next poll would only have to open it again.
        self.imsSet = self._loadLogicalSet(self.inputImages)
        processedIds = {image.getObjId() for image in self.images}

        newIds, self._lastInputId = self._discoverIdsAfter(
            self.imsSet, getattr(self, '_lastInputId', 0))
        producerClosed = self.imsSet.isStreamClosed()
        newIds, terminalConsistent = self._reconcileClosedStreamIds(
            self.imsSet, newIds, processedIds, producerClosed)
        newIds = [itemId for itemId in newIds if itemId not in processedIds]
        remaining = None if self.allImages.get() else \
            max(0, self.outputSize.get() - len(self.images))

        if remaining is not None:
            newIds = newIds[:remaining]
        self.newImages = self._loadLogicalSetItemsByIds(self.imsSet, newIds)
        self.streamClosed = producerClosed and terminalConsistent

        self.splitedImages += self.newImages
        self.images += self.newImages
        self._fillingOutput()

    def _checkNewOutput(self):
        if getattr(self, 'finished', False):
            return

        if self.streamClosed:
            self.finished = True
        elif not self.allImages.get() and not self.triggerSignal.get():
            self.finished = len(self.images) >= self.outputSize
        else:
            self.finished = False

        # Send the signal to the connected protocol, once: it is a marker
        # that the minimum has been reached, not a heartbeat.
        if self.triggerSignal.get() \
                and not getattr(self, '_signalSent', False) \
                and len(self.images) >= self.outputSize:
            self._signalSent = True
            self.info('Sending signal to stop the stream of the connected '
                      'trigger data protocol')
            self.stopWait()

        # Wait for the stop signal of a connected protocol.
        if self.triggerWait.get():
            if not getattr(self, '_waitAnnounced', False):
                self._waitAnnounced = True
                self.info('Waiting for a signal to stop the stream')

            if self.waitingHasFinished():
                self.info('Stopped by a signal from a trigger data protocol')
                self.finished = True

        if self.finished:
            self._fillingOutput()  # one last filling of the output

    def _fillingOutput(self):
        outputName = self.getOutputName()

        if len(self.images) < self.outputSize and not self.finished:
            return

        if self.allImages:
            if self.splitImages:
                if len(self.splitedImages) < self.outputSize \
                        and not (self.finished and self.splitedImages):
                    return
                splitLimIndex = self.outputSize.get() \
                    if not self.finished else None
                numIter = 1 if len(self.splitedImages) < self.outputSize.get() \
                    else int(len(self.splitedImages) / self.outputSize.get())

                for _ in range(numIter):
                    self.outputCount += 1
                    splitOutputName = '%s%d' % (outputName, self.outputCount)
                    imagesToAdd = self.splitedImages[
                        :splitLimIndex or len(self.splitedImages)]
                    imageSet = self._loadOutputSet(self.getImagesClass(),
                                                   splitOutputName,
                                                   imagesToAdd)
                    self._updateOutputSet(splitOutputName, imageSet,
                                          Set.STREAM_CLOSED)
                    self.splitedImages = self.splitedImages[
                        splitLimIndex:] if splitLimIndex else []
            else:
                imagesToAdd = self.images \
                    if getattr(self, outputName, None) is None else \
                    (self.newImages if not self.finished else [])
                imageSet = self._loadOutputSet(self.getImagesClass(),
                                               outputName, imagesToAdd)
                self._updateOutputSet(
                    outputName, imageSet,
                    Set.STREAM_CLOSED if self.finished else Set.STREAM_OPEN)
        else:
            imageSet = self._loadOutputSet(self.getImagesClass(), outputName,
                                           self.images)
            self._updateOutputSet(outputName, imageSet, Set.STREAM_CLOSED)

    def _loadOutputSet(self, SetClass, outputName, newImages):
        baseOutputName = self.getOutputName()

        if outputName != baseOutputName \
                and not outputName.startswith(baseOutputName):
            raise ValueError('Unknown trigger data output: %s' % outputName)

        suffix = outputName[len(baseOutputName):]
        outputSet, created = self._loadOrCreateOutputSet(
            outputName, SetClass, suffix)

        if created:
            outputSet.copyInfo(self.inputImages.get())

        outputIds = set(outputSet.getIdSet()) if outputSet.getSize() else set()

        for image in newImages:
            imageId = image.getObjId()

            if imageId not in outputIds:
                outputSet.append(image)
                outputIds.add(imageId)

        return outputSet

    # --------------------------- INFO functions ------------------------------
    def _summary(self):
        summary = []
        outputStr = self.getOutputName()

        if self.allImages.get() and not self.splitImages.get():
            summary.append('MODE: *full streaming*.')
            triggeredMsg = ("'%s' released, it will be growing up as soon "
                            "as the input does." % outputStr)
        elif self.splitImages.get():
            summary.append('MODE: *semi streaming (batches)*.')
            triggeredMsg = ("%d '%s' are being released with %d items "
                            "each. A new batch will be created when ready."
                            % (self.getOutputsSize(), outputStr,
                               self.outputSize))
        else:
            summary.append('MODE: *static output*.')
            triggeredMsg = ("'%s' released and closed. Nothing else to do."
                            % outputStr)

        if self.getOutputsSize():
            summary.append(triggeredMsg)
        else:
            inputStr = self.getImagesType() if self.inputImages.get() \
                else '(or not ready)'
            summary.append('Not enough input %s to release an output, yet.'
                           % inputStr)
            summary.append('At least, %d items are needed to trigger an '
                           'output.' % self.outputSize.get())

        outputs = list(self.iterOutputAttributes())

        # The first of the outputs, when there is any: the input closed
        # below the minimum and there is nothing to say of a set that was
        # never released.
        if self.isFinished() and outputs and \
                self.outputSize.get() > outputs[0][1].getSize():
            summary.append('Output released because the streaming finished.')

        return summary

    def _validate(self):
        errors = []

        if self.triggerSignal.get():
            if not isinstance(self.triggerProt.get(),
                              HermesProtTriggerData):
                errors.append('There is no trigger data protocol connected '
                              'to send a stop signal to.')

        errors.extend(self._validateParallelProcessing())

        return errors

    def _validateParallelProcessing(self):
        # pyworkflow's executor reserves one thread of the numberOfThreads
        # for its own bookkeeping, and one more of the remaining slots is
        # held for the whole run by the streaming generator step: at least
        # three are needed to leave a worker slot free.
        if self.numberOfThreads.get() < 3:
            return ['At least 3 threads are needed: one is reserved by the '
                    'executor for its own bookkeeping and another is held '
                    'for the whole run by the streaming generator.']

        return []

    # --------------------------- UTILS functions -----------------------------
    def setImagesClass(self):
        self._inputClass = self.inputImages.get().getClass()

    def getImagesClass(self):
        return self._inputClass

    def setImagesType(self):
        inputSet = self.inputImages.get()

        if inputSet:
            inputClassName = inputSet.getClassName()
            self._inputType = inputClassName.split('SetOf')[1]
        else:
            self._inputType = None

    def getImagesType(self, letters='default'):
        if not self.hasAttribute('_inputType'):
            self.setImagesType()
        typeStr = str(self._inputType)

        if letters == 'lower':
            return typeStr.lower()

        return typeStr

    def getOutputName(self):
        return 'output%s' % self.getImagesType()

    def stopWait(self):
        """ Write the stop signal into the extra directory of the protocol
        that is waiting for it.
        """
        f = open(self._getStopConnectingFilename(), 'w')
        f.close()

    def _getStopConnectingFilename(self):
        triggerProtocol = self.triggerProt.get()

        if triggerProtocol is not None:
            fileName = triggerProtocol._getExtraPath(SIGNAL_FILENAME)
        else:
            fileName = None

        return fileName

    def waitingHasFinished(self):
        return os.path.exists(self._getStopWaitingFilename())

    def _getStopWaitingFilename(self):
        return self._getExtraPath(SIGNAL_FILENAME)
