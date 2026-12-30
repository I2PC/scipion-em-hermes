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
""" Cutting the particles of a set of coordinates out of their micrographs.

 The step between picking and classifying, and the one where a dataset is most
 easily ruined: everything the extraction writes into a box is what every
 downstream protocol will believe about the particle.

 Design of this protocol, which is what makes it different from the xmipp
 version it is derived from:

 * No pixel is read inside a step. The micrographs are read by
   hermes/bin/hermes_extract_particles.py, launched with runJob.
 * The four programs xmipp chains per micrograph - downsample, dust, scissor,
   normalize - are one call of that binary for a whole block of micrographs,
   and they happen in memory. xmipp leaves three temporary files per
   micrograph on the way and deletes them at the end; here nothing
   intermediate exists at all, which is fewer system calls, less disk and no
   cleanup to get wrong.
 * It streams: the input is a set of coordinates, and a set of coordinates
   keeps growing while the picking protocol that produces it is still running.
   A micrograph is extracted the first time it arrives with coordinates, and
   the particles are published to the output set as the blocks finish, without
   waiting for the last micrograph of the dataset.
 * The micrographs are grouped into blocks, one step each, and the steps run
   in parallel: they share nothing, so the only thing that limits the number
   of blocks running at once is the memory.
 * Coordinates whose box does not fit inside the micrograph are dropped. xmipp
   writes them blank and marks them disabled, which keeps a stack slot and a
   row of the output for a particle that does not exist.
 * No phase flipping, so no CTF is needed to extract; the normalization is
   always the ramp one; and the variance and Gini scores are not computed.

 The geometry - how a coordinate picked on one micrograph becomes a box on
 another one, and how big that box is - follows xmipp3's protocol exactly,
 down to the truncation of the scaled coordinate, because a particle extracted
 with the two must be the same particle.
"""
import hashlib
import json
import os
from os.path import exists, getsize
import time

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import Set
import pyworkflow.protocol.constants as cons
import pyworkflow.protocol.params as params
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.utils import Message, makePath

from pwem.objects import Particle, SetOfParticles
from pwem.protocols import EMProtocol

from .. import Plugin
from ..lib.attributes import setAttribute
from ..lib.constants import (ATTR_LOCAL_AVERAGE, DEFAULT_DUST_THRESHOLD,
                         DEFAULT_MEMORY_CHUNK_MB, DEFAULT_MICROGRAPHS_PER_BLOCK,
                         DEFAULT_OUTPUT_DTYPE, DEFAULT_THREADS_PER_BLOCK,
                         EXTRACT_DIR, EXTRACT_FILE_PATTERN, OUTPUT_DTYPES,
                         STACK_DIR, STACK_FILE_PATTERN)
from ..lib.extractcore import evenBox

EXTRACT_SCRIPT = 'hermes_extract_particles.py'
OUTPUT_PARTICLES = 'outputParticles'
#: how often to look for results once the input is closed: nothing new can
#: arrive, so the streaming interval only measures how long a finished block
#: waits before the next one is noticed.
CLOSED_SET_WAIT = 1.0
#: what xmipp3 multiplies the box of the coordinates by when the user does not
#: give one: a coordinate from a template match is the size of the template, not
#: the size of the particle around it.
FACTOR_BOXSIZE = 1.5


class HermesProtExtractParticles(ProtStreamingBase, EMProtocol):
    """ Extract the particles of a set of coordinates from their micrographs,
    in blocks and in parallel, with dust removal, Fourier downsampling,
    contrast inversion and ramp normalization.

    The input is a set of coordinates, which brings its micrographs with it,
    and the output is a set of particles: one stack of boxes per micrograph and
    one item per box that fitted.

    The set may still be growing: a micrograph is extracted the first time it
    arrives with coordinates and its particles are published to the output set
    as the blocks finish, so the extraction can run side by side with the
    picking that produces the coordinates. A micrograph that is already being
    extracted does not get re-extracted if more coordinates arrive for it,
    which is the same rule xmipp3 works under.

    ## Micrographs per block

    **Micrographs per block** is the maximum number of micrographs handed to
    one call of the program, and therefore processed by one step. A block is
    the unit of parallelism: the program reads each micrograph, does everything
    that is ever going to be done to it, and writes its stack, so there is
    nothing for the micrographs of a block to share. Blocks are what the
    executor runs side by side, so many small blocks spread better over the
    threads than few large ones, and they answer sooner in streaming.

    ## Memory

    Each micrograph being extracted at a time holds itself in memory - a 4k
    micrograph is a few hundred megabytes in double - plus the boxes being cut
    from it. The number of micrographs extracted at once is the product of the
    parallel steps and the threads per block, so that is the figure to keep an
    eye on; **pixels per block** bounds the second half of it.

    ## The size of the particles

    **Box size** is asked in pixels of the micrographs as they are, before any
    downsampling, and the particles that come out are smaller by the
    downsampling factor and coarser by the same, which is the same physical
    particle. Left at -1 it is the box of the coordinates times 1.5 rounded to
    an even number, as in xmipp3: a coordinate found by a template match is the
    size of the template, and a particle is bigger than that.
    """
    _label = 'hermes - extract particles'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_PARTICLES: SetOfParticles}

    # Inherited from ProtStreamingBase: the steps are run in parallel.

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state. Everything that must survive a Continue is either in
        # the per-micrograph json files, in the stacks or in the output set,
        # and is rebuilt from there by _restoreState.
        self.insertedMicIds = set()
        self.extractedMicIds = set()
        self.failedMicIds = set()
        self.publishedMicIds = set()
        self.results = {}
        self.totalParticles = 0
        self.droppedCount = 0
        self.repairedCount = 0
        self.streamClosed = False
        self._discoveryDone = False
        self._lastOutstanding = None
        self.finished = False

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label=Message.LABEL_INPUT)

        form.addParam('inputCoordinates', params.PointerParam,
                      pointerClass='SetOfCoordinates', important=True,
                      label='Input coordinates',
                      help='Select the coordinates to extract. The '
                           'micrographs they were picked on come with them, '
                           'and they are what the particles are cut from. The '
                           'set may still be growing: a micrograph is '
                           'extracted the first time it arrives with '
                           'coordinates, and the output set stays open until '
                           'the input one closes.')
        form.addParam('boxSize', params.IntParam, default=-1, important=True,
                      label='Box size',
                      help='Edge of the extracted particles, in pixels of the '
                           'micrographs as they are, before downsampling. '
                           'Leave it at -1 to take the box of the '
                           'coordinates times 1.5, rounded to an even number, '
                           'which is what xmipp does with a coordinate that '
                           'marks a particle rather than frames it.')
        form.addParam('doDownsample', params.BooleanParam, default=False,
                      important=True,
                      label='Downsample the micrographs',
                      help='Resample the micrographs by cutting their '
                           'spectrum before cutting the particles out of '
                           'them. The particles come out smaller and with the '
                           'same physical size, which is how a dataset is '
                           'moved to a coarser sampling without throwing away '
                           'the micrographs.')
        form.addParam('downFactor', params.FloatParam, default=2.0,
                      condition='doDownsample', important=True,
                      validators=[params.GT(1.0, 'Must be greater than one.')],
                      label='Downsampling factor',
                      help='The micrograph is divided by this in each '
                           'direction, and so are the box and the '
                           'coordinates. It need not be a whole number: the '
                           'spectrum is cut at the frequency that corresponds '
                           'to it.')
        form.addParam('doRemoveDust', params.BooleanParam, default=True,
                      important=True, label='Remove dust',
                      help='Replace the pixels that are far away from the rest '
                           'of the micrograph by the median of their '
                           'neighbours, before anything else is done to the '
                           'image. Dust left in place is cut into the '
                           'particles that contain it, and a bright spot that '
                           'survives into the Fourier domain is not removed '
                           'any more but spread, so this happens first.')
        form.addParam('dustThreshold', params.FloatParam,
                      default=DEFAULT_DUST_THRESHOLD, condition='doRemoveDust',
                      validators=[params.Positive],
                      label='Dust threshold (deviations)',
                      help='How far a pixel has to be from the median of its '
                           'micrograph, in standard deviations estimated from '
                           'the median absolute deviation, to be taken for '
                           'dust. Five is a spike on any micrograph; two '
                           'starts eating the ice. The centre and the spread '
                           'are measured robustly on purpose: a threshold '
                           'drawn from the mean and the standard deviation is '
                           'drawn by the dust it is supposed to find.')
        form.addParam('doInvert', params.BooleanParam, default=True,
                      important=True, label='Invert contrast',
                      help='Reflect the micrograph about its own range, so '
                           'that particles are bright on a dark background. '
                           'Proteins in ice are dark in the raw micrograph '
                           'and most of what Scipion expects afterwards is '
                           'bright.')
        form.addParam('outputDataType', params.EnumParam,
                      choices=OUTPUT_DTYPES, default=OUTPUT_DTYPES.index(
                          DEFAULT_OUTPUT_DTYPE),
                      important=True, label='Data type of the stacks',
                      help='Half precision stores the four significant digits '
                           'a micrograph is worth in half the bytes, and the '
                           'normalization that always follows leaves the '
                           'particles of the order of one, which is well '
                           'inside what it can hold. Full precision is there '
                           'for the workflows that read the stacks with '
                           'something that does not know the half type, or '
                           'that normalize again.')
        form.addParam('backgroundRadius', params.IntParam, default=-1,
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Background radius',
                      help='Radius, in pixels of the extracted box, of the '
                           'circle inside which the image is taken to be '
                           'background for the ramp normalization. Leave it '
                           'at -1 for half the box.')

        form.addSection(label='Blocks and resources')

        form.addParam('micrographsPerBlock', params.IntParam,
                      default=DEFAULT_MICROGRAPHS_PER_BLOCK, important=True,
                      validators=[params.Positive],
                      label='Micrographs per block',
                      help='Maximum micrographs extracted by one call of the '
                           'program, and therefore by one step. Blocks are '
                           'independent and run side by side, so this trades '
                           'the number of steps against how evenly the work '
                           'spreads: many small blocks answer sooner in '
                           'streaming and restart cheaper after a failure.')
        form.addParam('threadsPerBlock', params.IntParam,
                      default=DEFAULT_THREADS_PER_BLOCK,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Threads per block',
                      help='Micrographs a single call extracts at the same '
                           'time. It is only worth raising above one when '
                           'there are fewer blocks than threads, since the '
                           'steps are already parallel; the arithmetic of one '
                           'micrograph releases the interpreter, so the '
                           'threads do overlap.')
        form.addParam('memoryChunkMb', params.IntParam,
                      default=DEFAULT_MEMORY_CHUNK_MB,
                      expertLevel=cons.LEVEL_ADVANCED,
                      validators=[params.Positive],
                      label='Pixels per block (MB)',
                      help='Boxes the program holds at a time while it cuts '
                           'one micrograph, which it writes to disk as it '
                           'goes. Raise it if the extraction is limited by '
                           'the disk rather than by the cpu; it bounds '
                           'memory, not correctness.')
        form.addParam('extraParams', params.StringParam, default='',
                      expertLevel=cons.LEVEL_ADVANCED,
                      label='Additional program parameters',
                      help='Passed verbatim to the extraction program.')

        self._defineStreamingParams(form)
        form.addParallelSection(threads=4, mpi=1)

    # --------------------------- STEPS functions -----------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop, running in a step of its own thread.

        Discovers micrographs as the coordinates arrive, hands them to the
        binary in blocks and keeps going while the input set is open; it only
        leaves when every micrograph that arrived has been extracted or
        declared impossible, which is what lets the last step close the output
        set.
        """
        self._initialize()

        while True:
            newIds = self._discoverNewMicIds()

            if newIds:
                self._insertBlockSteps(newIds)

            if self.finished:
                break

            outstanding = (len(self.insertedMicIds)
                           - len(self.extractedMicIds)
                           - len(self.failedMicIds),
                           len(self.extractedMicIds)
                           - len(self.publishedMicIds))

            if outstanding != self._lastOutstanding:
                # The generic heartbeat would say "waiting for new input",
                # which is a lie once the input is closed: say what is
                # actually outstanding. Only when it changes, since a closed
                # set is polled on a short tick.
                self._lastOutstanding = outstanding
                self.info('Waiting: %d micrograph(s) being extracted, %d '
                          'waiting to be published.' % outstanding)

            if self.streamClosed:
                # Nothing is waited for from outside any more: what is left
                # are the steps of this run, and the streaming interval
                # measures how often to look for input that cannot arrive.
                time.sleep(CLOSED_SET_WAIT)
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def extractBlockStep(self, micIds):
        """ Extract one block: the only place pixels are read, and they are
        read by another process.
        """
        pending = [i for i in micIds
                   if not exists(self._getExtractResultPath(i))]

        if not pending:
            self.info('Skipping block, its micrographs are already '
                      'extracted.')

            return

        manifestFn, coordsFn = self._writeManifest(pending)

        if manifestFn is None:
            return

        program, script = Plugin.getProgram(EXTRACT_SCRIPT)
        downFactor = self._getDownFactor()
        # Absolute paths: the run directory of the protocol may be given
        # relative to the project, and the program is another process.
        args = '"%s" --manifest "%s" --output-dir "%s" --stack-dir "%s" ' \
               '--box-size %d --down-factor %g --dust %g --dtype %s ' \
               '--threads %d --chunk-mb %d%s%s' \
               % (script, os.path.abspath(manifestFn),
                  os.path.abspath(self._getExtractPath()),
                  os.path.abspath(self._getStackPath()),
                  self.getExtractBoxSize(), downFactor,
                  self.dustThreshold.get() if self.doRemoveDust else 0.0,
                  self.getOutputDataType(), self.threadsPerBlock.get(),
                  self.memoryChunkMb.get(),
                  '' if self.doInvert else ' --no-invert',
                  ' ' + self.extraParams.get() if self.extraParams.get()
                  else '')
        bgRadius = self.backgroundRadius.get()

        if bgRadius > 0:
            args += ' --bg-radius %d' % bgRadius

        self.info('Extracting %d micrograph(s) into boxes of %d pixel(s).'
                  % (len(pending), self.getExtractBoxSize()))
        # The program reports the micrographs it could not extract in its json
        # files, so a non zero status here means it died rather than that a
        # micrograph was unreadable.
        try:
            self.runJob(program, args, env=Plugin.getEnviron())
        except Exception:
            # The program died and the json files of its unfinished
            # micrographs will never come: unless they are marked not
            # extractable the protocol could never finish, and the Continue
            # that would extract them again is only reachable once it has.
            # The micrographs it did finish have their json files and are not
            # touched.
            stillPending = [i for i in pending
                            if not exists(self._getExtractResultPath(i))]

            self.error('The extraction program of %d micrograph(s) failed; '
                       'they are marked as not extractable so the protocol '
                       'can finish, and Continue extracts them again.'
                       % len(stillPending))

            with self._lock:
                self.failedMicIds.update(stillPending)

            raise
        finally:
            # The manifest and the coordinates of the block are the temporary
            # of this step and nothing else: the coordinates came from the
            # input set and will be read from it again.
            self._cleanManifest(manifestFn, coordsFn)

    def closeOutputStep(self):
        """ Last step: close the output and fail if nothing could be
        extracted.
        """
        with self._lock:
            outputSet = self._getOutputSet(OUTPUT_PARTICLES)
            outputSet.setStreamState(Set.STREAM_CLOSED)
            outputSet.write()
            self._store(outputSet)

        if self.insertedMicIds and not self.totalParticles:
            raise Exception('No particle could be extracted from any of the '
                            '%d micrographs, see the errors above. Continue '
                            'extracts them again.' % len(self.insertedMicIds))

        self.info('Extracted %d particle(s) from %d micrograph(s); %d '
                  'coordinate(s) went out of the micrograph and %d pixel(s) '
                  'of dust were repaired.'
                  % (self.totalParticles, len(self.extractedMicIds),
                     self.droppedCount, self.repairedCount))

    # ------------------------ STREAMING functions ----------------------------
    def _stepsCheck(self):
        """ Called by the executor on a timer, in a single thread: this is
        the only place where the outputs are written, so the blocks finishing
        out of order cannot race on them.

        Under the protocol's lock, because it is also the only place where the
        input is read for the publishing - and the streaming loop reads the
        same sets, and the steps read the coordinates of their block, from
        their own threads, on one sqlite connection.
        """
        super()._stepsCheck()

        with self._lock:
            self._collectExtractions()
            self._updateFinishedState()

    def _initialize(self):
        """ What the run needs from the input set, plus the state of a
        previous run when this is a Continue.
        """
        makePath(self._getExtractPath())
        makePath(self._getStackPath())

        # _runSteps forces MODE_RESUME while executing, so the mode the user
        # asked for is kept in _originalRunMode: only a real Continue should
        # adopt the results of the previous run.
        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == cons.MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        """ The input coordinates, reread from where they are.

        This is the set of the pointer itself and not a new one built from its
        file name: the properties of a set live in the database of the project
        that owns it, and a set detached to its own file cannot resolve the
        id that its pointer to the micrographs holds.

        It is deliberately not closed by the caller. The steps read the
        coordinates of their block through the same object, and closing it
        while one of them is iterating would break it; the connections are
        reopened on demand anyway.
        """
        coords = self.inputCoordinates.get()
        coords.loadAllProperties()

        return coords

    def _discoverNewMicIds(self):
        """ Micrograph ids of the input that no step has been created for
        yet, and that have something to extract.

        A micrograph is ready the first time it arrives with coordinates;
        it is extracted once, which is the rule xmipp3 works under. The
        coordinates are not walked: one DISTINCT query answers which
        micrographs have any, so the cost of a poll does not grow with the
        size of the picking. Once the set is closed it cannot grow any more,
        and the scan is skipped from then on.
        """
        with self._lock:
            coords = self._openInputSet()
            self.streamClosed = coords.isStreamClosed()

            if self.streamClosed and self._discoveryDone:
                return []

            withCoords = set(coords.getUniqueValues('_micId'))
            newIds = [mic.getObjId()
                      for mic in coords.getMicrographs()
                      if mic.getObjId() in withCoords
                      and mic.getObjId() not in self.insertedMicIds]

            self.insertedMicIds.update(newIds)

            if self.streamClosed:
                self._discoveryDone = True

            return newIds

    def _insertBlockSteps(self, newIds):
        """ One step per block of micrographs, all independent of each other.
        """
        blockSize = max(1, self.micrographsPerBlock.get())

        for start in range(0, len(newIds), blockSize):
            block = sorted(newIds[start:start + blockSize])
            self._insertFunctionStep(self.extractBlockStep, list(block),
                                     prerequisites=[], needsGPU=False)

        self.info('Inserted %d block step(s) for %d new micrograph(s).'
                  % (int(np.ceil(len(newIds) / float(blockSize))),
                     len(newIds)))

    def _collectExtractions(self):
        """ Read the json files the binary has left behind since the last
        check, and publish whatever they allow to publish.
        """
        newIds = [i for i in sorted(self.insertedMicIds)
                  if i not in self.extractedMicIds
                  and i not in self.failedMicIds
                  and exists(self._getExtractResultPath(i))]

        for micId in newIds:
            result = self._readExtractResult(micId)

            if result is None or result.get('error'):
                self.failedMicIds.add(micId)

                if result is None:
                    self.error('The extraction result of micrograph %d is '
                               'unreadable; it is left out and Continue '
                               'extracts it again.' % micId)
                else:
                    self.error('Micrograph %d could not be extracted: %s'
                               % (micId, result['error']))

                continue

            self.results[micId] = result
            self.extractedMicIds.add(micId)
            self.droppedCount += result.get('dropped', 0)
            self.repairedCount += result.get('repaired', 0)

        self._publishParticles()

    def _publishParticles(self):
        """ Turn the extracted micrographs that are not published yet into
        the particles of the output set.
        """
        toPublish = [i for i in sorted(self.extractedMicIds)
                     if i not in self.publishedMicIds]

        if not toPublish:
            return

        batchByMic = []
        coords = self._openInputSet()
        boxScale = self.getBoxScale()

        for micId in toPublish:
            mic = self._inputMicrographs().getItem('id', micId)

            if mic is None:
                self.error('Micrograph %d is no longer in the input set; its '
                           'particles are left out of the outputs.' % micId)
                # Moved, not added: the sets stay disjoint so that counting
                # them counts every micrograph once.
                self.extractedMicIds.discard(micId)
                self.failedMicIds.add(micId)
                continue

            result = self.results[micId]
            kept = result['kept']
            batch = []

            if kept:
                coordinates = self._coordinatesOf(coords, mic)

                if len(kept) > len(coordinates) or \
                        any(k >= len(coordinates) for k in kept):
                    self.error('Micrograph %d reports a particle extracted '
                               'from a coordinate the input set does not have '
                               'any more; it is left out and Continue '
                               'extracts it again.' % micId)
                    self.extractedMicIds.discard(micId)
                    self.failedMicIds.add(micId)
                    continue

                stack = os.path.abspath(self._getStackPath(micId))
                particle = Particle()

                for index, particleNumber in enumerate(kept):
                    # The coordinate of the particle is in the pixels of the
                    # box it was cut into, which is what a downstream protocol
                    # centres on.
                    coordinate = coordinates[particleNumber].clone()
                    coordinate.scale(boxScale)
                    particle.copyObjId(coordinate)
                    particle.setLocation(index + 1, stack)
                    particle.setCoordinate(coordinate)
                    particle.setMicId(micId)
                    setAttribute(particle, ATTR_LOCAL_AVERAGE,
                                 result['localAverage'][index])
                    batch.append(particle.clone())

            # A micrograph whose every coordinate fell outside of it has
            # nothing to publish, but it is done and must be marked as such:
            # anything left unmarked would be found again, and published
            # again, on every check.
            batchByMic.append((micId, batch))

        streamMode = Set.STREAM_CLOSED if self.finished else Set.STREAM_OPEN

        with self._lock:
            # Under the lock: the generator thread may be creating steps at
            # the same time, and both touch the output set.
            outputSet = self._getOutputSet(OUTPUT_PARTICLES)

            for micId, batch in batchByMic:
                for particle in batch:
                    outputSet.append(particle)

                self.totalParticles += len(batch)
                self.publishedMicIds.add(micId)

            outputSet.setStreamState(streamMode)
            outputSet.write()
            self._store(outputSet)

        self.info('Published %d particle(s) of %d micrograph(s).'
                  % (self.totalParticles, len(self.publishedMicIds)))

    def _updateFinishedState(self):
        """ Done when the input is closed and every micrograph that arrived
        with coordinates has been extracted or declared impossible.
        """
        handled = len(self.extractedMicIds) + len(self.failedMicIds)
        wasFinished = self.finished
        self.finished = bool(self.streamClosed
                             and handled >= len(self.insertedMicIds))

        if self.finished and not wasFinished:
            self.info('All %d input micrograph(s) processed: %d extracted, '
                      '%d not extractable, %d particle(s) published.'
                      % (len(self.insertedMicIds),
                         len(self.extractedMicIds),
                         len(self.failedMicIds), self.totalParticles))
            # The last published block may have been written while the stream
            # was still considered open.
            self._closeOutputSet()

    def _restoreState(self):
        """ Take back the extractions of a previous run.

        The json files hold the results, the output set holds what was
        published; together they describe the run completely, so a Continue
        neither extracts a micrograph twice nor publishes its particles a
        second time. What is in neither - the micrographs of a program that
        died before it could say what happened, and the ones whose report
        said it failed - is discovered again and tried again, which is what
        the errors of the previous run promised Continue would do.
        """
        for fileName in os.listdir(self._getExtractPath()) \
                if os.path.isdir(self._getExtractPath()) else []:
            if not fileName.startswith('micrograph_') \
                    or not fileName.endswith('.json'):
                continue

            micId = int(fileName[len('micrograph_'):-len('.json')])
            result = self._readExtractResult(micId)

            if result is None or result.get('error'):
                # A failed extraction is not a result to keep: the program
                # skips a micrograph whose report is already there, so the
                # stale report has to go for the retry to happen at all.
                self.warning('Micrograph %d did not extract in the previous '
                             'run; it will be tried again.' % micId)

                try:
                    os.remove(self._getExtractResultPath(micId))
                except OSError:
                    # Nothing can be retried while the report stands; leave
                    # it failed rather than loop on it.
                    self.failedMicIds.add(micId)
            else:
                self.results[micId] = result
                self.extractedMicIds.add(micId)
                self.droppedCount += result.get('dropped', 0)
                self.repairedCount += result.get('repaired', 0)

        particles = getattr(self, OUTPUT_PARTICLES, None)
        fromFile = False

        if particles is None:
            fn = self._getPath('particles.sqlite')

            if not (exists(fn) and getsize(fn) > 0):
                fn = None

            if fn is not None:
                particles = SetOfParticles(filename=fn)
                particles.loadAllProperties()
                fromFile = True

        if particles is not None:
            try:
                for particle in particles:
                    micId = particle.getMicId()

                    if micId is not None:
                        self.publishedMicIds.add(micId)
                        self.totalParticles += 1
            finally:
                # Only what this function opened; the live attribute stays
                # connected for the appends that follow.
                if fromFile:
                    particles.close()

        # Published implies extracted, even if the reports were deleted in
        # the meantime: the particles are in the output set and there is
        # nothing left to do with those micrographs either way.
        self.extractedMicIds |= self.publishedMicIds
        self.insertedMicIds = self.extractedMicIds | self.failedMicIds

        if self.insertedMicIds:
            self.info('Resuming: %d micrograph(s) already extracted, %d '
                      'particle(s) already published.'
                      % (len(self.extractedMicIds), self.totalParticles))

    # ------------------------------ GEOMETRY ---------------------------------
    def getCoords(self):
        return self.inputCoordinates.get()

    def _inputMicrographs(self):
        """ The micrographs the particles are cut from: the ones the
        coordinates belong to.
        """
        return self.getCoords().getMicrographs()

    def _getDownFactor(self):
        return float(self.downFactor.get()) if self.doDownsample else 1.0

    def getExtractBoxSize(self):
        """ Edge of the boxes, in pixels of the micrographs as extracted. """
        downFactor = self._getDownFactor()

        if self.boxSize.get() == -1:
            boxSize = evenBox(self.getCoords().getBoxSize() * FACTOR_BOXSIZE)
        else:
            boxSize = int(self.boxSize.get())

        return evenBox(boxSize / downFactor) if downFactor > 1 else boxSize

    def getBoxScale(self):
        """ What a coordinate has to be multiplied by to land in the box.

        Picking and extraction are normally done on the same micrographs,
        which is why the sampling of the two cancels here and only the
        downsampling is left; xmipp3 keeps the two apart because it can
        extract micrographs other than the ones that were picked.
        """
        return 1.0 / self._getDownFactor()

    def getOutputSampling(self):
        downFactor = self._getDownFactor()

        return self._inputMicrographs().getSamplingRate() * downFactor

    def getOutputDataType(self):
        return OUTPUT_DTYPES[self.outputDataType.get()]

    def _coordinatesOf(self, coords, mic):
        """ The coordinates of one micrograph, in a fixed order, kept.

        Queried by micrograph id rather than taken from iterCoordinates: that
        one resolves the micrograph of every coordinate it returns, which is a
        query per coordinate spent on something this protocol never looks at.

        Cloned because the iteration hands out one object refilled on every
        row - it is meant to be consumed as it comes, not kept - so a list
        built out of it would be as many copies of the last coordinate as
        there were coordinates. xmipp3 clones for the same reason.

        Sorted by id rather than left in whatever order the query returns,
        because the extraction refers to the coordinates by position and the
        publishing has to agree with the extraction about what a position
        means.
        """
        return sorted((coord.clone()
                       for coord in coords.iterItems(
                           where='_micId=%d' % int(mic.getObjId()))),
                      key=lambda coord: coord.getObjId())

    # ------------------------------- FILES -----------------------------------
    def _getExtractPath(self):
        return self._getExtraPath(EXTRACT_DIR)

    def _getExtractResultPath(self, micId):
        return os.path.join(self._getExtractPath(),
                            EXTRACT_FILE_PATTERN % int(micId))

    def _getStackPath(self, micId=None):
        path = self._getExtraPath(STACK_DIR)

        return (os.path.join(path, STACK_FILE_PATTERN % int(micId))
                if micId is not None else path)

    def _readExtractResult(self, micId):
        """ What the program said about one micrograph, or None if it never
        got to say anything readable.
        """
        try:
            with open(self._getExtractResultPath(micId)) as f:
                return json.load(f)
        except (OSError, ValueError) as e:
            self.error('Could not read the extraction result of micrograph '
                       '%d: %s' % (micId, e))

            return None

    def _writeManifest(self, micIds):
        """ Describe the block for the program: where each micrograph is, and
        which coordinates it has.

        The coordinates go in a binary array next to the json rather than
        inside it, which is both the fastest way to hand over half a million
        numbers and the only one that keeps them whole: xmipp stores a
        coordinate in an int, so the fractional part a picker may have left in
        it is gone before the box is cut, and it is gone here the same way.

        The input is read under the protocol's lock, and only the reading: the
        streaming loop and the publishing read the same sets from other
        threads, and one sqlite connection cannot serve two of them at the same
        time. The files are written outside it.
        """
        entries = []
        coordinates = []

        with self._lock:
            mics = self._inputMicrographs()
            scale = self.getBoxScale()

            for micId in micIds:
                mic = mics.getItem('id', micId)

                if mic is None:
                    self.error('Micrograph %d disappeared from the input set.'
                               % micId)
                    continue

                positions = [[int(coord.getX() * scale),
                              int(coord.getY() * scale)]
                             for coord in
                             self._coordinatesOf(self.getCoords(), mic)]

                if not positions:
                    continue

                entries.append({'id': micId,
                                'filename': self._absolute(mic.getFileName()),
                                'offset': sum(len(p) for p in coordinates),
                                'count': len(positions)})
                coordinates.append(np.array(positions, dtype=np.int32))

        if not entries:
            self.warning('No micrograph of this block is left to extract.')

            return None, None

        # Named after the block, not written out as it: a file name may hold
        # 255 bytes, which a block of a few hundred micrographs spelled out in
        # full does not. The digest keeps the name short and, being of the
        # ids, the same block the same file - so a Continue finds the manifest
        # it already wrote.
        digest = hashlib.sha256(repr(sorted(micIds)).encode()).hexdigest()[:12]
        fnCoords = self._getTmpPath('block_%d_%s_coords.npy'
                                    % (min(micIds), digest))
        np.save(fnCoords, np.concatenate(coordinates))
        manifestFn = self._getTmpPath('block_%d_%s.json'
                                      % (min(micIds), digest))

        with open(manifestFn, 'w') as f:
            json.dump({'coordinates': self._absolute(fnCoords),
                       'micrographs': entries}, f)

        return manifestFn, fnCoords

    def _cleanManifest(self, manifestFn, coordsFn):
        """ The coordinates of a block are read from the input set and are
        not needed once the program has them; the tmp directory of a run is
        not somewhere to leave things.
        """
        for fn in (manifestFn, coordsFn):
            try:
                os.remove(fn)
            except OSError:
                pass

    def _absolute(self, path):
        """ A file name of the project as the child process will understand
        it.

        A set may hold its files relative to the project directory, and the
        program is launched from somewhere else.
        """
        if os.path.isabs(path):
            return path

        project = getattr(self, '_project', None)

        return os.path.join(project.getPath(),
                            path) if project is not None else path

    # ---------------------------- OUTPUT SET ---------------------------------
    def _createOutputSet(self):
        """ A fresh set of particles, described by the micrographs.

        The box is not among the properties: in pwem only a set of coordinates
        has one, and a set of particles is described by the coordinates it
        points at and by the stacks its items live in. This protocol can
        extract a box other than the one the picking was done with, so the
        edge of the particles is to be read from the stacks - which is also
        where xmipp3's extraction leaves it.
        """
        particles = SetOfParticles(filename=self._getPath('particles.sqlite'))
        particles.copyInfo(self._inputMicrographs())
        particles.setSamplingRate(self.getOutputSampling())
        particles.setCoordinates(self.inputCoordinates)
        particles.setHasCTF(False)
        particles.setStreamState(Set.STREAM_OPEN)
        # Write the properties right away: an sqlite without them would be
        # visible to the project in the meantime.
        particles.write()

        return particles

    def _getOutputSet(self, outputName):
        """ The live output set, created the first time it is needed.

        The set stays the protocol's attribute from then on: reopening it
        from a file of the run only works while the outputs are such files,
        and the project may keep them in its database instead. There, a set
        built again and handed to _updateOutputSet is a foreign object, and
        copying it over the existing output does not end well.
        """
        outputSet = getattr(self, outputName, None)

        if outputSet is not None:
            outputSet.enableAppend()

            return outputSet

        outputSet = self._createOutputSet()
        self._defineOutputs(**{outputName: outputSet})
        self._store(outputSet)
        # Last: the relation is written to the mapper, and the set only has
        # an id in the mapper once it has been stored there.
        self._defineTransformRelation(self.inputCoordinates, outputSet)

        return outputSet

    # ------------------------------ INFO functions ---------------------------
    def _validate(self):
        errors = super()._validate()

        if self.inputCoordinates.get() is None:
            return errors

        mics = self._inputMicrographs()

        if mics is None:
            errors.append('The coordinates do not carry any micrographs.')

            return errors

        boxSize = self.getExtractBoxSize()

        if self.boxSize.get() < 1 and self.boxSize.get() != -1:
            errors.append('The box size must be a number of pixels, or -1 '
                          'to take it from the coordinates.')

        if self.backgroundRadius.get() >= boxSize / 2:
            errors.append('The background radius must be smaller than half '
                          'the box (%d), otherwise there is no background to '
                          'normalize against.' % boxSize)

        if self.doDownsample:
            downFactor = self._getDownFactor()
            dims = mics.getDim()

            if dims and min(dims[0], dims[1]) / downFactor < boxSize:
                errors.append('After downsampling by %g the micrographs are '
                              '%dx%d pixels, which does not leave room for a '
                              'box of %d.'
                              % (downFactor, dims[0] / downFactor,
                                 dims[1] / downFactor, boxSize))

        return errors

    def _summary(self):
        if not self.extractedMicIds:
            return ['No micrograph extracted yet.']

        return ['Extracted %d particle(s) from %d micrograph(s), boxes of %d '
                'pixels at %g A/pixel; %d coordinate(s) out of the '
                'micrograph.'
                % (self.totalParticles, len(self.extractedMicIds),
                   self.getExtractBoxSize(), self.getOutputSampling(),
                   self.droppedCount)]

    def _methods(self):
        messages = []

        if self.doRemoveDust:
            messages.append('\nDust pixels beyond %g deviations from the '
                            'median of their micrograph were replaced by the '
                            'median of their neighbours.'
                            % self.dustThreshold.get())

        if self.doDownsample:
            messages.append('\nThe micrographs were downsampled by a factor '
                            'of %g in Fourier space.' % self._getDownFactor())

        if self.doInvert:
            messages.append('\nThe contrast was inverted.')

        messages.append('\nParticles of %d pixels were normalized by '
                        'subtracting the background plane fitted outside a '
                        'circle of %d pixels.'
                        % (self.getExtractBoxSize(),
                           self.backgroundRadius.get() if
                           self.backgroundRadius.get() > 0 else
                           self.getExtractBoxSize() // 2))

        return messages
