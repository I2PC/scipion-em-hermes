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
""" The machinery a streaming protocol shares.

 A streaming protocol reads a set that is still growing while the protocol
 that produces it runs, and it releases its output while it lives rather than
 at the end. Three things make that work:

 * the input is watched with a watermark of item ids instead of reading the
   whole set over and over, so the cost of a poll is the new items, not the
   dataset;
 * once the producer closes, the set cannot grow any more, and the protocol
   reconciles the ids it still sees against the size the set declares,
   refusing to wait forever for rows that never come;
 * an output set is either created from the input's own class (a set of
   particles in, a set of particles out) or reused when it is already an
   attribute of the protocol, which is what lets a Continue find the outputs
   it already wrote.

 All the streaming protocols of the plugin are built on this: trigger data
 for the input side, and dose, gain and extraction for the input and the
 output sides together. What stays in each protocol is what only it can
 know: what a poll does with the new items, and when the run is over.
"""
import os
import time
from os.path import exists, getsize

import pyworkflow.protocol.constants as cons
from pyworkflow.object import Set


class HermesStreamingBase:
    """ Backend-agnostic streaming helpers. """

    # How many polls a closed producer may keep showing exactly the same
    # incomplete view before the protocol gives up on it.
    TERMINAL_STALL_POLLS = 10

    #: Seconds the streaming loop waits between checks once the input set is
    #: closed. The streaming interval answers how often to look for new
    #: input, which is a question with a fixed answer from the moment the
    #: input closes; what the loop waits for after that are the steps of its
    #: own run, and paying the interval again for each one that finishes
    #: shows up as ten seconds of doing nothing between two results. Short
    #: enough not to be noticed, long enough not to be a spin.
    CLOSED_SET_WAIT = 1.0

    def _streamingSleepOnClosed(self):
        """ The short tick a closed input is polled on (CLOSED_SET_WAIT). """
        time.sleep(self.CLOSED_SET_WAIT)

    # -------------------------- STEP PERSISTENCE -----------------------------
    # The streaming generator is a thread outside the executor, and
    # pyworkflow persists steps without a lock: the generator writes a new
    # step to the run's steps database while the executor records the start
    # or the end of another step in the same one, and sqlite answers
    # "Recursive use of cursors not allowed" for the two threads stepping
    # one connection. The protocols here already share a lock for their
    # sets; the steps go through the same lock, which makes the steps
    # database belong to one thread at a time. The lock is reentrant, and
    # no guarded call waits for a step to finish, so no path holds it
    # across the thing another thread needs from it.

    def _insertFunctionStep(self, func, *funcArgs, **kwargs):
        with self._lock:
            return super()._insertFunctionStep(func, *funcArgs, **kwargs)

    def updateSteps(self):
        with self._lock:
            super().updateSteps()

    def _stepStarted(self, step):
        with self._lock:
            super()._stepStarted(step)

    def _stepFinished(self, step):
        with self._lock:
            return super()._stepFinished(step)

    # ------------------------------ INPUT -----------------------------------
    def _streamingMustStop(self):
        """ True when the generator has to abandon its polling loop.

        A failed step makes pyworkflow mark the protocol FAILED and the
        executor break out of its own loop - and then join every running
        thread, the generator's among them. A generator that keeps polling is
        never joined, so the whole run hangs with nothing left to do. The
        same applies once the run has been aborted.
        """
        status = getattr(self, 'status', None)
        value = status.get() if hasattr(status, 'get') else status

        return value in (cons.STATUS_FAILED, cons.STATUS_ABORTED)

    @staticmethod
    def _loadLogicalSet(pointer):
        """ Load and return the logical Set referenced by a pointer.

        This is the set of the pointer itself and not a new one built from
        its file name: the properties of a set live in the database of the
        project that owns it, and a set detached to its own file cannot
        resolve the ids its pointers hold.

        It is deliberately not closed by the caller. The steps of the run
        read the same object from their own threads, and closing it while
        one of them is iterating would break it; the connections are
        reopened on demand anyway. Reads from several threads go through
        the protocol's lock, since one sqlite connection cannot serve two
        of them at once.
        """
        inputSet = pointer.get()
        inputSet.loadAllProperties()

        return inputSet

    def _discoverIdsAfter(self, inputSet, lastId):
        """ Ids of the input above the current watermark, and the new one. """
        try:
            ids = list(inputSet.getUniqueValues('id', where='id > %d' % lastId))
        except NotImplementedError:
            ids = [itemId for itemId in inputSet.getUniqueValues('id')
                   if itemId > lastId]
        ids = sorted(ids)

        if ids:
            lastId = max(ids)

        return ids, lastId

    def _hasActiveStreamingWork(self):
        """ Whether something is still in flight for this protocol.

        Work in flight is progress, however long it takes, so it must never
        be counted towards a terminal stall. A protocol that does not know
        how to answer this says so by returning True, which simply means the
        stall detector stays out of its way.
        """
        return True

    def _recordTerminalProgress(self, inputSet, knownIds, watermarkAttr,
                                terminalConsistent):
        """ Refuse to poll forever for rows that are never coming.

        A producer can close declaring more items than the consumer can see,
        and usually the rest turn up a moment later. When they do not - the
        declared size, what is known, and the watermark all stay exactly as
        they were, poll after poll, with nothing in flight - the protocol
        would otherwise sit there RUNNING for the rest of time. Say what is
        missing and fail instead.
        """
        if terminalConsistent:
            self._terminalStallSignature = None
            self._terminalStallCount = 0

            return

        if self._hasActiveStreamingWork():
            self._terminalStallCount = 0

            return

        signature = (inputSet.getSize(), len(knownIds),
                     getattr(self, watermarkAttr, 0))

        if signature == getattr(self, '_terminalStallSignature', None):
            self._terminalStallCount = getattr(
                self, '_terminalStallCount', 0) + 1
        else:
            self._terminalStallSignature = signature
            self._terminalStallCount = 1

        if self._terminalStallCount >= self.TERMINAL_STALL_POLLS:
            raise RuntimeError(
                "The input stream closed declaring %d items but only %d "
                "are visible, and that has not changed in %d polls with "
                "nothing left to process. Refusing to wait for rows that "
                "are not coming."
                % (inputSet.getSize(), len(knownIds),
                   self._terminalStallCount))

    def _reconcileClosedStreamIds(self, inputSet, discoveredIds, knownIds,
                                  producerClosed, watermarkAttr='_lastInputId'):
        """ Recover late-visible ids only during terminal reconciliation. """
        discoveredIds = list(discoveredIds)

        if not producerClosed:
            return discoveredIds, True

        expectedSize = inputSet.getSize()
        knownIds = set(knownIds)
        visibleKnownIds = knownIds.union(discoveredIds)

        if len(visibleKnownIds) >= expectedSize:
            self._recordTerminalProgress(inputSet, visibleKnownIds,
                                         watermarkAttr, True)

            return discoveredIds, True

        reconciledIds = list(inputSet.getUniqueValues('id'))

        if reconciledIds:
            setattr(
                self,
                watermarkAttr,
                max(
                    getattr(self, watermarkAttr, 0),
                    max(reconciledIds),
                ),
            )

        visibleIds = set(discoveredIds)
        visibleIds.update(reconciledIds)

        newIds = [itemId
                  for itemId in sorted(visibleIds)
                  if itemId not in knownIds]

        reconciledKnownIds = knownIds.union(visibleIds)
        terminalConsistent = (len(reconciledKnownIds) >= expectedSize)

        self._recordTerminalProgress(inputSet, reconciledKnownIds,
                                     watermarkAttr, terminalConsistent)

        return newIds, terminalConsistent

    # ------------------------------ PATHS -----------------------------------
    def _absolute(self, path):
        """ A file name of the project as the child process will understand it.

        A set may hold its files relative to the project directory, and the
        program is launched from somewhere else.
        """
        if os.path.isabs(path):
            return path

        project = getattr(self, '_project', None)

        return os.path.join(project.getPath(),
                            path) if project is not None else path

    # ------------------------------ ITEMS -----------------------------------
    @staticmethod
    def _cloneLogicalSetItem(item):
        clone = getattr(item, 'clone', None)

        return clone() if callable(clone) else item

    @staticmethod
    def _hydrateLogicalSetItemAcquisition(inputSet, item):
        """ Give the item the acquisition of its set, where it has none.

        A set of micrographs carries the acquisition once, and its items
        inherit it; an item read on its own does not, and a downstream
        protocol would then see no voltage or magnification for it.
        """
        getItemAcquisition = getattr(item, 'getAcquisition', None)
        setItemAcquisition = getattr(item, 'setAcquisition', None)
        getSetAcquisition = getattr(inputSet, 'getAcquisition', None)

        if not callable(getItemAcquisition) or not callable(setItemAcquisition) \
                or not callable(getSetAcquisition):
            return item

        setAcquisition = getSetAcquisition()

        if setAcquisition is None:
            return item

        itemAcquisition = getItemAcquisition()

        if itemAcquisition is None:
            setItemAcquisition(setAcquisition)

            return item

        for getterName, setterName in (
                ('getMagnification', 'setMagnification'),
                ('getVoltage', 'setVoltage'),
                ('getSphericalAberration', 'setSphericalAberration'),
                ('getAmplitudeContrast', 'setAmplitudeContrast')):
            itemGetter = getattr(itemAcquisition, getterName, None)
            setGetter = getattr(setAcquisition, getterName, None)
            itemSetter = getattr(itemAcquisition, setterName, None)

            if callable(itemGetter) and callable(setGetter) \
                    and callable(itemSetter) and itemGetter() is None:
                value = setGetter()

                if value is not None:
                    itemSetter(value)

        return item

    @staticmethod
    def _selectLogicalSetItemsByIds(inputSet, itemIds, batchSize=500,
                                    prepareItem=None):
        """ Read exact logical ids through the Set's own operations.

        Prefer batched membership filters, and fall back to bounded id
        ranges, and to a lookup per id. Native iteration of a Set may reuse
        one object for every row, so each item goes through prepareItem (a
        clone by default) while it is the current row; the returned list
        never holds iteration objects.

        Return None when the available filtered and direct lookup operations
        cannot retrieve the items; callers may use their iterable fallback.
        """
        itemIds = sorted(set(itemIds))

        if not itemIds:
            return []

        prepare = prepareItem or HermesStreamingBase._cloneLogicalSetItem
        batchSize = max(1, int(batchSize))
        iterItems = getattr(inputSet, 'iterItems', None)

        if callable(iterItems):
            # The fast path for Sets supporting membership filters. Collect
            # every chunk before returning so an unsupported filter in a
            # later chunk cannot leak a partial result.
            try:
                items = []

                for offset in range(0, len(itemIds), batchSize):
                    batch = itemIds[offset:offset + batchSize]
                    where = 'id IN (%s)' % ','.join(
                        str(itemId) for itemId in batch)
                    items.extend(prepare(item)
                                 for item in iterItems(
                                     orderBy='id', direction='ASC',
                                     where=where))

                return items
            except NotImplementedError:
                pass

            # Keep the requested ranges small to avoid broad reads for
            # sparse ids, while reducing individual lookups for dense input
            # batches.
            maxSpan = min(batchSize, 500)
            ranges = []
            lower = upper = itemIds[0]
            wanted = {lower}

            for itemId in itemIds[1:]:
                if itemId - lower > maxSpan:
                    ranges.append((lower, upper, wanted))
                    lower = itemId
                    wanted = {itemId}
                else:
                    wanted.add(itemId)
                upper = itemId
            ranges.append((lower, upper, wanted))

            try:
                items = []

                for lower, upper, wanted in ranges:
                    where = 'id >= %d AND id <= %d' % (lower, upper)

                    for item in iterItems(orderBy='id', direction='ASC',
                                          where=where):
                        if item.getObjId() in wanted:
                            items.append(prepare(item))

                return items
            except NotImplementedError:
                pass

        # Compatibility for custom Sets without either filtering syntax.
        getItem = getattr(inputSet, 'getItem', None)

        if callable(getItem):
            items = []

            for itemId in itemIds:
                try:
                    item = getItem('id', itemId)
                except (UnboundLocalError, KeyError):
                    item = None

                if item is not None:
                    items.append(prepare(item))

            return items

        return None

    def _loadLogicalSetItemsByIds(self, inputSet, itemIds, batchSize=500):
        """ The items of one input set, given their ids, kept. """
        itemIds = sorted(set(itemIds))

        if not itemIds:
            return []

        def cloneItem(item):
            item = self._hydrateLogicalSetItemAcquisition(inputSet, item)

            return HermesStreamingBase._cloneLogicalSetItem(item)

        items = HermesStreamingBase._selectLogicalSetItemsByIds(
            inputSet, itemIds, batchSize=batchSize, prepareItem=cloneItem)

        if items is None:
            # Retain compatibility with nonstandard, iterable-only Sets.
            wantedIds = set(itemIds)
            items = [cloneItem(item) for item in inputSet
                     if item.getObjId() in wantedIds]

        return items

    # ------------------------------ OUTPUT ----------------------------------
    @staticmethod
    def _getOutputIds(outputSet):
        if outputSet is None:
            return set()

        getSize = getattr(outputSet, 'getSize', None)

        if callable(getSize) and getSize() == 0:
            return set()

        getIdSet = getattr(outputSet, 'getIdSet', None)

        if callable(getIdSet):
            return set(getIdSet())

        return {item.getObjId() for item in outputSet}

    def _loadOrCreateOutputSet(self, outputName, SetClass, suffix='',
                               factoryArgs=()):
        """ The output set as a live attribute of the protocol.

        Reused when it already is one, which is what keeps a Continue from
        writing a second, differently-named output over the first; created
        from the input's own class when it is not yet.
        """
        outputSet = getattr(self, outputName, None)

        if outputSet is not None:
            loadAllProperties = getattr(outputSet, 'loadAllProperties', None)

            if callable(loadAllProperties):
                loadAllProperties()

            enableAppend = getattr(outputSet, 'enableAppend', None)

            if callable(enableAppend):
                enableAppend()

            return outputSet, False

        factory = getattr(self, '_create%s' % SetClass.__name__)
        factoryArgs = tuple(factoryArgs or ())

        if suffix:
            factoryArgs += (suffix,)
        outputSet = factory(*factoryArgs)
        outputSet.setStreamState(outputSet.STREAM_OPEN)

        return outputSet, True

    def _getOutputStream(self, outputName, inputPointer=None):
        """ The live output set, created and defined the first time it is
        needed.

        The set stays an attribute of the protocol from then on: reopening it
        from a file of the run only works while the outputs are such files,
        and the project may keep them in its database instead. There, a set
        built again and handed over is a foreign object, and copying it over
        the existing output does not end well.

        The protocol builds a fresh set in _createOutputSet(outputName); the
        relation to the input, given as its pointer parameter, comes last
        because it is written to the mapper, and a set only has an id in the
        mapper once it has been stored there.
        """
        outputSet = getattr(self, outputName, None)

        if outputSet is not None:
            outputSet.enableAppend()

            return outputSet

        outputSet = self._createOutputSet(outputName)
        self._defineOutputs(**{outputName: outputSet})
        self._store(outputSet)

        if inputPointer is not None:
            self._defineTransformRelation(inputPointer, outputSet)

        return outputSet

    def _appendOutputStream(self, outputName, items, inputPointer=None):
        """ Append to the live output set and persist it, as the streaming
        protocols of Scipion 4 do; _updateOutputSet is only for outputs that
        are defined once and closed, never for these.

        Under the protocol's lock: the generator thread creates steps at the
        same time the executor collects results, and both touch the outputs.
        The lock is reentrant, so a caller already holding it does not
        deadlock.
        """
        if not items:
            return

        with self._lock:
            outputSet = self._getOutputStream(outputName, inputPointer)

            for item in items:
                outputSet.append(item)

            outputSet.setStreamState(Set.STREAM_CLOSED if self.finished
                                     else Set.STREAM_OPEN)
            outputSet.write()
            self._store(outputSet)

    def _getPersistedOutputIds(self, outputName, SetClass=None, fileName=None):
        """ The ids already in one output, refreshed before reading them.

        The live attribute of the protocol first; when the output never
        became one - a run that died between creating the set and defining
        it as an output - and SetClass and fileName are given, the set is
        read from the file of the run instead, and closed again: only what
        this function opened, the live attribute stays connected for the
        appends that follow.
        """
        outputSet = getattr(self, outputName, None)
        fromFile = False

        if outputSet is None:
            if SetClass is None or not (fileName
                                        and exists(fileName)
                                        and getsize(fileName) > 0):
                return set()

            outputSet = SetClass(filename=fileName)
            fromFile = True

        try:
            loadAllProperties = getattr(outputSet, 'loadAllProperties', None)

            if callable(loadAllProperties):
                loadAllProperties()

            return self._getOutputIds(outputSet)
        finally:
            if fromFile:
                outputSet.close()
