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
""" Frame readers used by the hermes binaries.

 Both back-ends answer the same two questions, and differ only in how they get
 there:

     readMeans(requests)    the mean pixel value of some frames of many movies
     iterFrames(path, ...)  the pixels of some frames of one movie

 and in how many of them they can ask at once:

     VitrioFrameReader        one asynchronous batch for the whole call
     ImageHandlerFrameReader  reference implementation, one frame per call

 Reading three frames out of a movie is a handful of kilobytes of useful data
 and a lot of wasted seeking, so the back-ends are the whole difference between
 a fast and a slow dose analysis. vitrio reads a batch of frames from many
 files in one call (io_uring on Linux when available, a reader cache so a stack
 is opened once) and keeps the next batch in flight while the current one is
 reduced, which is why it is the default.
"""
import logging
import os
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Hashable, List, Tuple

import numpy as np

from .constants import (DEFAULT_EER_FRAMES, DEFAULT_MEMORY_BUDGET_MB,
                        DEFAULT_WORKERS, HERMES_PYTHON, READERS,
                        READER_IMAGE_HANDLER, READER_VITRIO)

logger = logging.getLogger('hermes')

EER_EXTENSIONS = ('.eer',)


def isEer(path):
    """ EER files store electron events and must be counted into frames
    before they can be read as a movie.
    """
    return os.path.splitext(str(path))[1].lower() in EER_EXTENSIONS


@dataclass(frozen=True)
class FrameRequest:
    """ The frames of one movie we want the mean of.

    `frames` are 1-based, the way Scipion and RELION count movie frames.
    `key` is whatever the caller wants the answer indexed by (a movie id).
    """
    key: Hashable
    path: str
    frames: Tuple[int, ...]


@dataclass
class FrameMeans:
    """ Per frame mean of one movie, or the reason it could not be read. """
    frames: Tuple[int, ...] = ()
    means: List[float] = field(default_factory=list)
    error: str = None

    @property
    def failed(self):
        return self.error is not None


class VitrioFrameReader:
    """ Batched, asynchronous reader on top of vitrio. """
    name = READER_VITRIO
    # frames are reduced to float32 buffers: conversion happens during the
    # read, and the mean of a float32 frame is taken in float64 by numpy.
    BYTES_PER_PIXEL = 4
    #: a batch may not mix "one image of a stack" with "whole file" locations,
    #: and here every location names one frame, so no constraint to work around.
    DEST_DTYPE = np.float32

    def __init__(self,
                 eerFrames=DEFAULT_EER_FRAMES,
                 workers=DEFAULT_WORKERS,
                 cache=None,
                 memoryBudgetMb=DEFAULT_MEMORY_BUDGET_MB,
                 maxInFlight=2,
                 eerUpsampling=1):
        # Imported here and not at module level: the plugin must stay
        # importable (and usable through ImageHandlerFrameReader) on machines
        # where the vitrio wheels are not available.
        import vitrio as vio

        self._vio = vio
        self.eerFrames = int(eerFrames)
        # EER upsampling (MotionCor3's -EerSampling): render the events onto a
        # grid 1x, 2x or 4x finer than the detector. The events carry their
        # position to a sub-pixel quantum finer than a detector pixel, so the
        # information for the finer grid is in the file - but vitrio's image
        # path only counts events AT the detector resolution (its binning is
        # an integer >= 1, coarser is fine, finer is not), so an upsampled
        # movie is rendered here from the event timeline instead.
        if int(eerUpsampling) not in (1, 2, 4):
            raise ValueError('the EER upsampling factor is 1, 2 or 4, not %s'
                             % eerUpsampling)
        self.eerUpsampling = int(eerUpsampling)
        self._eerInfos = {}
        self.workers = max(1, int(workers))
        # How many open readers to keep between movies. This is deliberately
        # tiny: a TIFF reader keeps its whole file mapped, so a cached reader
        # pins ~150 MB of the movie in the process for as long as it is kept,
        # and a process that aligns a block of movies one after another would
        # accumulate one such mapping per movie (measured: the RSS floor rose
        # ~155 MB per movie until the cache filled). The movies are read
        # sequentially, so only the current one (plus one) is ever wanted, and
        # reopening a file on a miss costs milliseconds, not the memory.
        self.cache = int(cache) if cache else 2
        self.budgetMb = max(1, int(memoryBudgetMb))
        self.memoryBudget = self.budgetMb * 1024 * 1024
        self.maxInFlight = max(1, int(maxInFlight))
        self._executor = None
        self._loaders = {}

    def newShardWorker(self, shards=1):
        """ A private reader for one shard of a movie.

        Decoding a movie is one thread per file: vitrio parallelizes the reads
        *inside* a batch, but a single reader still decompresses the frames it
        is given one after another, so a whole movie decodes at the speed of
        one core (measured: 5.4 s of LZW for a TIFF that costs 1.4 s when its
        frames are split over eight readers). The way to put a movie on many
        cores is therefore many readers, each on a slice of the frames - byte
        identical results, near-linear wall time, and it is the same trick for
        every format (MRC 3.3 -> 0.9 s, EER 1.8 -> 0.6 s at eight shards).

        Shard workers are deliberately minimal: one IO thread, a one-file
        cache, and a slice of the memory budget, so S shards hold no more in
        flight than the one reader they replace.
        """
        return VitrioFrameReader(eerFrames=self.eerFrames, workers=1, cache=1,
                                 memoryBudgetMb=max(64, self.budgetMb //
                                                    max(1, int(shards))),
                                 eerUpsampling=self.eerUpsampling)

    # ------------------------------------------------------------------ API
    def numberOfFrames(self, path):
        """ Frames available in `path`, read from the header only. """
        if isEer(path) and self.eerUpsampling > 1:
            return self._eerInfo(path)['frames']
        loader, readers = self._getLoader(isEer(path))
        descriptor = self._query(path, readers)

        return self._frameCount(descriptor)

    def imageShape(self, path):
        """ (rows, columns) of one frame, from the header only.

        The gain program asks for it before reading anything: whether the frames
        it is about to sample fit in memory is a question of bytes, and the
        answer decides if the movie is read once or once per iteration. An
        upsampled EER answers on the grid it will be rendered onto, so that
        everything sized from the shape - planes, budgets, the gain - sees the
        frames that are actually coming.
        """
        if isEer(path) and self.eerUpsampling > 1:
            return self._eerInfo(path)['shape']
        _, readers = self._getLoader(isEer(path))

        return tuple(self._query(path, readers).extents[-2:])

    def eerFactorOf(self, path):
        """ The upsampling factor `path` will really be rendered at.

        It is the asked one unless the file places its events too coarsely for
        it: an event grid of q quanta per detector pixel cannot be cut into
        more than q finer pixels, so the factor is clamped to what the file
        supports (MotionCor3 does the same with its 2-bit files). 1 for
        anything that is not an upsampled EER.
        """
        if isEer(path) and self.eerUpsampling > 1:
            return self._eerInfo(path)['factor']

        return 1

    def hwFramesOf(self, path):
        """ Detector frames behind an EER (None for the other formats).

        The dose of a fraction is the dose of the detector frames it gathers,
        and only the event header knows how many there are.
        """
        if isEer(path):
            return self._eerInfo(path)['hwFrames']

        return None

    def readMeans(self, requests):
        """ {request.key: FrameMeans} for every request. """
        results = {}

        for eer in (False, True):
            group = [r for r in requests if isEer(r.path) == eer]

            if group:
                results.update(self._readGroup(group, eer))

        return results

    def iterFrames(self, path, frames):
        """ (1-based frame numbers, buffer) of ONE movie, chunk by chunk.

        The gain estimation needs the pixels and not the means, and it needs them
        of one movie at a time: the estimation of a gain is not something two
        movies share. So this is the other shape of the same reading - a few
        consecutive frames of a stack, which is the cheapest thing a file can be
        asked for, yielded as soon as it is on memory so that the caller can
        reduce it and let the buffer go instead of holding a whole movie.
        """
        loader, readers = self._getLoader(isEer(path))
        descriptor = self._query(path, readers)
        core = tuple(descriptor.extents[-2:])
        available = self._frameCount(descriptor)
        wanted = [f for f in frames if 1 <= f <= available]

        if not wanted:
            raise ValueError('None of the requested frames exists, the movie '
                             'has %d frame(s).' % available)

        if isEer(path) and self.eerUpsampling > 1:
            for chunk in self._iterEerUpsampled(path, wanted):
                yield chunk

            return

        framesPerChunk = max(1, self.memoryBudget //
                             (core[0] * core[1] * self.BYTES_PER_PIXEL))

        for start in range(0, len(wanted), framesPerChunk):
            chunk = wanted[start:start + framesPerChunk]
            buffer = np.empty((len(chunk),) + core, dtype=self.DEST_DTYPE)
            locations = [self._vio.ImageLocation(path, frame - 1)
                         for frame in chunk]
            # Sequential on purpose: these are neighbours in the same file, and
            # one call that takes them all is what a stack is read with.
            self._vio.read_batch_async(loader, buffer, locations).get()

            yield chunk, buffer

    # -------------------------------------------------------------- internals
    def _getExecutor(self):
        """ The threads that carry the reads of the batch.

        One pool serves both loaders: the batch is read group by group (first
        the plain movies, then the EERs), so two pools would only double the
        threads while one of them sits idle.
        """
        if self._executor is None:
            self._executor = self._vio.ThreadPoolExecutor(self.workers)

        return self._executor

    def _getLoader(self, eer):
        """ Loaders are built once per process and reused: both share one
        thread pool (see _getExecutor) and each keeps a reader cache.
        """
        if eer not in self._loaders:
            vio = self._vio
            executor = self._getExecutor()

            if eer:
                # vio.loader() always builds a plain file reader, so an EER
                # loader has to be assembled by hand.
                readers = vio.detector_event_image_reader_provider(
                    self.eerFrames, binning=1, cache=self.cache)
                loader = vio.ExecutorImageLoader(readers, executor)
            else:
                # The loader caches the files it reads, but it does not lend that
                # cache to anyone: query_descriptor() called without readers
                # assembles a provider of its own which opens every file from
                # scratch. Passing one of our size is what makes inspecting a
                # movie as cheap as reading a frame of it.
                readers = vio.reader_provider(cache=self.cache)
                loader = vio.loader(workers=self.workers, cache=self.cache,
                                    executor=executor)

            self._loaders[eer] = (loader, readers)

        return self._loaders[eer]

    def _query(self, path, readers):
        return self._vio.query_descriptor(path, readers)

    # ------------------------------------------------- EER event rendering
    def _eventsProvider(self):
        if not hasattr(self, '_events'):
            self._events = self._vio.detector_event_timeline_reader_provider()

        return self._events

    def _eerInfo(self, path):
        """ Everything the upsampled EER path needs from the event header.

        The descriptor speaks in position quanta: `extents` is the event grid
        and `subdivisions` how many quanta a detector pixel spans. The
        rendered grid is the detector grid times the upsampling factor, and a
        rendered pixel is `subdivisions / factor` quanta wide - which is why
        the factor cannot exceed the subdivisions: a pixel of one quantum is
        as fine as the file goes, and asking for more is answered with less
        (the clamp MotionCor3 applies to its 2-bit files, generalised).

        Cached per path per reader: the header does not change under us and
        the shards ask for the same movie.
        """
        info = self._eerInfos.get(path)

        if info is None:
            d = self._eventsProvider().acquire(path).descriptor
            subNy, subNx = int(d.subdivisions[0]), int(d.subdivisions[1])
            detNy, detNx = (int(d.extents[0]) // subNy,
                            int(d.extents[1]) // subNx)
            factor = self.eerUpsampling

            while factor > 1 and min(subNy, subNx) < factor:
                factor //= 2

            hwFrames = int(d.time_extent)
            info = {'shape': (detNy * factor, detNx * factor),
                    'factor': factor,
                    'quanta': (subNy // factor, subNx // factor),
                    'hwFrames': hwFrames,
                    # the fractions cut the detector frames as evenly as they
                    # can - the same floor(i*T/N) vitrio's fractionation uses,
                    # so the 1x and the upsampled path split the time alike.
                    'frames': min(hwFrames, self.eerFrames),
                    'rank': int(d.rank)}
            self._eerInfos[path] = info

        return info

    def _iterEerUpsampled(self, path, wanted):
        """ The movie, rendered from its events onto the finer grid.

        Each fraction is the events of its slice of detector time, counted
        per rendered pixel: a histogram of `position / quanta-per-pixel`,
        which is exactly what the reference's EER renderer does. The read
        releases the GIL, so the shards decode for real.
        """
        vio = self._vio
        info = self._eerInfo(path)
        ny, nx = info['shape']
        qy, qx = info['quanta']
        n = info['frames']
        reader = self._eventsProvider().acquire(path)
        framesPerChunk = max(1, self.memoryBudget // (ny * nx
                                                      * self.BYTES_PER_PIXEL))

        for start in range(0, len(wanted), framesPerChunk):
            chunk = wanted[start:start + framesPerChunk]
            buffer = np.zeros((len(chunk), ny, nx), dtype=self.DEST_DTYPE)
            timeline = vio.DetectorEventTimeline(info['rank'])

            for k, frame in enumerate(chunk):
                # 1-based fraction -> its half-open slice of detector frames
                reader.read((frame - 1) * info['hwFrames'] // n,
                            frame * info['hwFrames'] // n, timeline)
                # a copy, not asarray: the view keeps the timeline guarded,
                # and the next read into it would raise BufferError
                pos = np.array(timeline.get_positions(), copy=True)

                if pos.size:
                    flat = ((pos[:, 0] // qy) * nx
                            + (pos[:, 1] // qx)).astype(np.int64)
                    buffer[k] = np.bincount(
                        flat, minlength=ny * nx
                    ).reshape(ny, nx).astype(self.DEST_DTYPE)

            yield chunk, buffer

    @staticmethod
    def _frameCount(descriptor):
        """Frames of a descriptor: its first extent when it describes a stack.

        Deliberately not `len(extents) > descriptor.core_rank`, the rule vitrio
        applies to its own data sources: an MRC file cannot tell a stack of N
        images from one volume of N planes and vitrio reports the core rank of
        a movie stack as 3, so that test answers "not a stack" for every movie
        and reduces the whole analysis to its first frame. A movie is a stack
        because Scipion says so, the same way the image handler back-end and
        Movie.getNumberOfFrames() read its third dimension.
        """
        extents = tuple(descriptor.extents)

        return extents[0] if len(extents) >= 3 else 1

    def _readGroup(self, requests, eer):
        """ Read the frames of every request of one shape group. """
        results = {}
        byShape = defaultdict(list)

        for request in requests:
            try:
                descriptor = self._query(request.path,
                                         self._getLoader(eer)[1])
                core = tuple(descriptor.extents[-2:])
                available = self._frameCount(descriptor)
                frames = tuple(f for f in request.frames if 1 <= f <= available)

                if not frames:
                    raise ValueError(
                        'None of the requested frames %s exists, the movie '
                        'has %d frame(s).' % (list(request.frames), available))

                byShape[core].append((request, frames))
                results[request.key] = FrameMeans(frames=frames,
                                                  means=[None] * len(frames))
            except Exception as e:
                results[request.key] = FrameMeans(error='%s: %s'
                                                  % (type(e).__name__, e))
                logger.error('Cannot inspect %s -> %s', request.path, e)

        for core, items in byShape.items():
            self._readShapeGroup(core, items, results, eer)

        return results

    def _readShapeGroup(self, core, items, results, eer):
        """ One chunk of slots per read, a few chunks in flight at a time.

        Frames of different movies must share a shape to live in the same
        destination array, which is why requests are grouped by it. The shape
        is (y, x) and not (x, y): vitrio gives the extents slowest axis first,
        so the last two of them are the rows and the columns of one image, in
        the order a numpy array wants them.
        """
        vio = self._vio
        loader, _ = self._getLoader(eer)

        slotsPerChunk = max(1, self.memoryBudget //
                            (core[0] * core[1] * self.BYTES_PER_PIXEL))
        # (request, slot of the request, 0-based index in the stack)
        flat = [(request, i, frame - 1)
                for request, frames in items
                for i, frame in enumerate(frames)]

        pending = deque()

        def drainOne():
            completion, buffer, chunk = pending.popleft()

            try:
                # get() waits and raises the first failure of the batch.
                completion.get()
                means = buffer.mean(axis=(1, 2))
            except Exception as e:
                # One completion covers the whole chunk and reports only its
                # first failure, and a chunk mixes frames of different movies:
                # before the failure is written against them, every movie of
                # the chunk gets a read of its own, so one unreadable movie
                # does not take its neighbors down.
                logger.error('Failed to read %d frame(s) -> %s; retrying '
                             'the movies of the chunk one by one.',
                             len(chunk), e)

                self._retryChunk(loader, core, chunk, results)
            else:
                for (request, index, _), mean in zip(chunk, means):
                    results[request.key].means[index] = float(mean)

            del buffer

        for start in range(0, len(flat), slotsPerChunk):
            chunk = flat[start:start + slotsPerChunk]
            buffer = np.empty((len(chunk),) + core, dtype=self.DEST_DTYPE)
            locations = [vio.ImageLocation(request.path, index)
                         for request, _, index in chunk]
            pending.append((vio.read_batch_async(loader, buffer, locations),
                            buffer, chunk))

            if len(pending) >= self.maxInFlight:
                drainOne()

        while pending:
            drainOne()

    def _retryChunk(self, loader, core, chunk, results):
        """ After a chunk failure, one read per movie of the chunk.

        A request is a handful of frames, so the reads are small and the
        retries are bounded by the movies the chunk touched. Whatever still
        fails is marked failed, with the frames it was planned with, so the
        failure is reported against the movie and not against a frame that
        was never read.
        """
        vio = self._vio
        byRequest = {}

        for request, index, stackIndex in chunk:
            byRequest.setdefault(request, []).append((index, stackIndex))

        for request, slots in byRequest.items():
            result = results[request.key]

            if result.failed:
                continue

            try:
                buffer = np.empty((len(slots),) + core, dtype=self.DEST_DTYPE)
                locations = [vio.ImageLocation(request.path, stackIndex)
                             for _, stackIndex in slots]
                # A single frame of the chunk: its failure is its own.
                vio.read_batch_async(loader, buffer, locations).get()
                means = buffer.mean(axis=(1, 2))
            except Exception as e:
                result.error = '%s: %s' % (type(e).__name__, e)
                logger.error('Cannot read %s even alone -> %s',
                             request.path, e)
            else:
                for (index, _), mean in zip(slots, means):
                    result.means[index] = float(mean)


class ImageHandlerFrameReader:
    """ Fallback reader: pwem's ImageHandler, one frame per call.

    Kept so the plugin runs where vitrio wheels are not available (vitrio
    needs Python >= 3.10). It is the same code path the xmipp protocol uses,
    and it is measurably slower for exactly the workload of the dose analysis:
    many files, a few frames each.
    """
    name = READER_IMAGE_HANDLER

    def __init__(self, eerFrames=DEFAULT_EER_FRAMES, **kwargs):
        try:
            from pwem.emlib.image import ImageHandler
        except ImportError as ex:
            # the environment of the programs holds the numerical libraries and
            # deliberately not the framework, so this reader is only reachable
            # when the programs run inside Scipion
            raise ImportError(
                'the "%s" reader needs the Scipion framework, which %s does not '
                'have (%s). Either install vitrio there with "python -m '
                'hermes.envsetup", or let the programs run with the interpreter '
                'of Scipion by leaving %s empty.'
                % (READER_IMAGE_HANDLER, sys.executable, ex, HERMES_PYTHON)) from ex

        self.eerFrames = int(eerFrames)
        # The ImageHandler counts EER events at the detector resolution and
        # has no notion of the event grid below it, so it cannot render an
        # upsampled movie - say so instead of quietly delivering 1x frames.
        self.eerUpsampling = int(kwargs.get('eerUpsampling', 1))
        self._ih = ImageHandler()

    def newShardWorker(self, shards=1):
        """ A second handler, so shard threads do not share one ImageHandler.

        There is no batching here to slice, but one frame per read on one
        thread is exactly the shape that a thread per range helps with, and
        the caller should not have to care which back-end it is sharding.
        """
        return ImageHandlerFrameReader(eerFrames=self.eerFrames,
                                       eerUpsampling=self.eerUpsampling)

    def _location(self, path, frame):
        # Xmipp syntax: the subframes of an EER are grouped into eerFrames
        # before being read.
        if isEer(path):
            path = '%s#%d,4K,uint16' % (path, self.eerFrames)

        return '%d@%s' % (frame, path)

    def numberOfFrames(self, path):
        _, _, _, n = self._ih.getDimensions(self._location(path, 1))

        return n or 1

    def readMeans(self, requests):
        results = {}

        for request in requests:
            means = []

            try:
                for frame in request.frames:
                    data = self._ih.read(self._location(request.path,
                                                        frame)).getData()
                    means.append(float(np.mean(data)))
                results[request.key] = FrameMeans(frames=request.frames,
                                                  means=means)
            except Exception as e:
                results[request.key] = FrameMeans(
                    frames=request.frames,
                    error='%s: %s' % (type(e).__name__, e))
                logger.error('Cannot read %s -> %s', request.path, e)

        return results

    def iterFrames(self, path, frames):
        """ One frame per read, which is all this back-end knows how to do. """
        if isEer(path) and self.eerUpsampling > 1:
            raise ValueError(
                'EER upsampling needs the %s reader: the ImageHandler counts '
                'the events at the detector resolution and cannot render them '
                'finer.' % READER_VITRIO)
        available = self.numberOfFrames(path)
        wanted = [f for f in frames if 1 <= f <= available]

        if not wanted:
            raise ValueError('None of the requested frames exists, the movie '
                             'has %d frame(s).' % available)

        for frame in wanted:
            data = self._ih.read(self._location(path, frame)).getData()

            yield [frame], np.asarray(data, dtype=np.float32)[np.newaxis]


def createReader(name=READER_VITRIO, **kwargs):
    """ Build a reader by back-end name. """
    if name == READER_VITRIO:
        return VitrioFrameReader(**kwargs)
    elif name == READER_IMAGE_HANDLER:
        return ImageHandlerFrameReader(**kwargs)

    raise ValueError('Unknown reader "%s", available: %s' % (name, READERS))
