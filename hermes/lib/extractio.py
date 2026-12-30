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
""" Reading micrographs and writing particle stacks, for the extraction binary.

 The extraction is a read of one big image followed by the write of a few
 thousand small ones, and it is the only place in the plugin where pixels are
 written. Two things follow from that, and they are the reason this is a module
 of its own instead of a couple of lines in the binary:

 * Nothing intermediate ever reaches the disk. xmipp runs the preparation as
   separate programs and hands the results over temporary files, one per
   micrograph; here the micrograph is read once, everything is done to it in
   memory, and the only file that comes out is the stack of particles.
 * The stack is written as it is produced. A micrograph of a good dataset is a
   few thousand boxes, which is more memory than one should be willing to hold
   for a single micrograph, so the writer is opened for its final shape and fed
   chunk by chunk - which is what vitrio's declare/write-batch/close lifecycle
   is for.

 vitrio is the back-end, as it is for the movies. The image handler of pwem is
 the fallback, and the only one available where the vitrio wheels are not; it
 holds a whole stack in memory to write it, which is the difference between the
 two worth knowing.
"""
import logging
import os
import threading

import numpy as np

from .constants import (DEFAULT_EER_FRAMES, DEFAULT_WORKERS, DT_FLOAT16,
                        DT_FLOAT32, OUTPUT_DTYPES, READER_IMAGE_HANDLER,
                        READER_VITRIO)

logger = logging.getLogger('hermes')

#: what a dtype name of the protocol becomes in each of the two back-ends
_NUMERICAL_TYPES = {DT_FLOAT32: 'float32', DT_FLOAT16: 'float16'}
_HANDLER_TYPES = {DT_FLOAT32: ('float32', 2), DT_FLOAT16: ('float16', 66)}


def isEer(path):
    from .readers import isEer as _isEer

    return _isEer(path)


class ParticleStack:
    """ One particle stack, open for writing.

    The shape is declared up front and the particles go in through `write`, so
    the caller never has to hold the whole stack. Whatever is written has to be
    float32 or float16, whatever the caller computed in: the file stores what
    the user asked for, and the ramp normalization leaves values of the order of
    one, which is what makes the half precision option worth offering.
    """

    def __init__(self, path, count, boxSize, dtype=DT_FLOAT32):
        if dtype not in OUTPUT_DTYPES:
            raise ValueError('unknown output dtype "%s", available: %s'
                             % (dtype, OUTPUT_DTYPES))

        self.path = path
        self.count = int(count)
        self.boxSize = int(boxSize)
        self.dtype = dtype
        self.written = 0

    def write(self, boxes, start=0):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def abort(self):
        """ Give up on the stack, leaving no half written file behind. """
        try:
            self.close()
        except Exception:  # pragma: no cover - nothing better to do
            pass

        if os.path.exists(self.path):
            try:
                os.remove(self.path)
            except OSError:  # pragma: no cover
                logger.warning('hermes: could not remove the incomplete %s.',
                               self.path)


class VitrioParticleStack(ParticleStack):
    """ The stack as vitrio writes it: declared, fed, closed. """

    def __init__(self, path, count, boxSize, dtype, io):
        ParticleStack.__init__(self, path, count, boxSize, dtype)
        self._io = io
        self._writers = io._writers()
        self._saver = io._saver()
        directory = os.path.dirname(self.path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        # A stack that exists is replaced: the extraction of a micrograph is
        # reproducible, and a file left by a run that died is not a result.
        self._writers.declare(
            self.path,
            io._vio.ImageDescriptor((self.count, self.boxSize, self.boxSize), 2,
                                    getattr(io._vio.NumericalType,
                                            _NUMERICAL_TYPES[self.dtype])))
        self._closed = False

    def write(self, boxes, start=0):
        boxes = np.ascontiguousarray(boxes, dtype=_NUMERICAL_TYPES[self.dtype])

        if boxes.ndim == 2:
            boxes = boxes[np.newaxis]

        first = self.written
        self._io._vio.write_batch_async(
            self._saver, boxes,
            [self._io._vio.ImageLocation(self.path, first + i)
             for i in range(boxes.shape[0])]).get()
        self.written += boxes.shape[0]

        return first

    def close(self):
        if not self._closed:
            self._writers.close(self.path)
            self._closed = True

    def abort(self):
        # The writer has to be given up before the file can be, since vitrio
        # holds the descriptor of a declared file open.
        if not self._closed:
            try:
                self._writers.close(self.path)
            except Exception:  # pragma: no cover
                pass

            self._closed = True

        ParticleStack.abort(self)


class ImageHandlerParticleStack(ParticleStack):
    """ The stack as pwem writes it: all of it, at the end. """

    def __init__(self, path, count, boxSize, dtype, io):
        ParticleStack.__init__(self, path, count, boxSize, dtype)
        self._io = io
        self._boxes = np.zeros((self.count, self.boxSize, self.boxSize),
                               dtype=_NUMERICAL_TYPES[self.dtype])

    def write(self, boxes, start=0):
        boxes = np.asarray(boxes, dtype=_NUMERICAL_TYPES[self.dtype])

        if boxes.ndim == 2:
            boxes = boxes[np.newaxis]

        self._boxes[self.written:self.written + boxes.shape[0]] = boxes
        self.written += boxes.shape[0]

        return self.written - boxes.shape[0]

    def close(self):
        if self.written != self.count:
            logger.warning('hermes: %s was declared for %d particle(s) and %d '
                           'were written.', self.path, self.count, self.written)

        self._io._ih.write(self._boxes.astype(_NUMERICAL_TYPES[self.dtype]),
                           self.path, _HANDLER_TYPES[self.dtype][1])
        del self._boxes


class ExtractionIO:
    """ The whole micrograph in, the particles out, through vitrio. """
    name = READER_VITRIO

    def __init__(self, eerFrames=DEFAULT_EER_FRAMES, workers=DEFAULT_WORKERS):
        import vitrio as vio

        self._vio = vio
        self.eerFrames = int(eerFrames)
        self.workers = max(1, int(workers))
        self._loaders = {}
        # One writer provider per thread: a declared file belongs to the writer
        # that declared it, and the binary extracts several micrographs at once.
        self._local = threading.local()

    # ------------------------------------------------------------------ read
    def read(self, path):
        """ One micrograph, as float64 rows by columns. """
        loader, readers = self._getLoader(isEer(path))
        descriptor = self._vio.query_descriptor(path, readers)
        core = tuple(descriptor.extents[-2:])
        # A micrograph is one image; when the file holds more than one - an EER,
        # or a stack somebody registered whole - the first is the image Scipion
        # means by it, the same one the image handler would answer with.
        whole = len(descriptor.extents) <= 2
        buffer = np.empty((1,) + core, dtype=np.float32)
        location = (self._vio.ImageLocation(path) if whole
                    else self._vio.ImageLocation(path, 0))
        self._vio.read_batch_async(loader, buffer, [location]).get()

        return np.asarray(buffer[0], dtype=np.float64)

    def shape(self, path):
        """ (rows, columns) of one micrograph, from its header only. """
        _, readers = self._getLoader(isEer(path))

        return tuple(self._vio.query_descriptor(path, readers).extents[-2:])

    # ----------------------------------------------------------------- write
    def openStack(self, path, count, boxSize, dtype=DT_FLOAT32):
        return VitrioParticleStack(path, count, boxSize, dtype, self)

    # ------------------------------------------------------------- internals
    def _getLoader(self, eer):
        if eer not in self._loaders:
            vio = self._vio
            cache = max(16, 4 * self.workers)

            if eer:
                readers = vio.detector_event_image_reader_provider(
                    self.eerFrames, binning=1, cache=cache)
                loader = vio.ExecutorImageLoader(
                    readers, vio.ThreadPoolExecutor(self.workers))
            else:
                loader = vio.loader(workers=self.workers, cache=cache)
                readers = None

            self._loaders[eer] = (loader, readers)

        return self._loaders[eer]

    def _writers(self):
        if not hasattr(self._local, 'writers'):
            self._local.writers = self._vio.writer_provider()
            self._local.saver = self._vio.saver(self._local.writers, workers=1)

        return self._local.writers

    def _saver(self):
        self._writers()   # makes both

        return self._local.saver


class ImageHandlerExtractionIO(ExtractionIO):
    """ The same, through pwem: slower, and it holds the stack in memory. """
    name = READER_IMAGE_HANDLER

    def __init__(self, eerFrames=DEFAULT_EER_FRAMES, **kwargs):
        try:
            from pwem.emlib.image import ImageHandler
        except ImportError as ex:
            raise ImportError(
                'the "%s" back-end needs the Scipion framework, which %s does '
                'not have (%s). Install vitrio there with "python -m '
                'hermes.envsetup", or let the programs run with the interpreter '
                'of Scipion by leaving HERMES_PYTHON empty.'
                % (READER_IMAGE_HANDLER, __import__('sys').executable,
                   ex)) from ex

        self.eerFrames = int(eerFrames)
        self._ih = ImageHandler()
        self._vio = None
        self._loaders = {}
        self._local = threading.local()

    def _location(self, path):
        if isEer(path):
            path = '%s#%d,4K,uint16' % (path, self.eerFrames)

        return path

    def read(self, path):
        return np.asarray(self._ih.read(self._location(path)).getData(),
                          dtype=np.float64)

    def shape(self, path):
        image = self._ih.readImage(self._location(path))
        _, rows, columns, _ = image.getDimensions()

        return rows, columns

    def openStack(self, path, count, boxSize, dtype=DT_FLOAT32):
        return ImageHandlerParticleStack(path, count, boxSize, dtype, self)


def createExtractionIO(name=READER_VITRIO, **kwargs):
    """ The IO back-end by name. """
    if name == READER_VITRIO:
        return ExtractionIO(**kwargs)
    elif name == READER_IMAGE_HANDLER:
        return ImageHandlerExtractionIO(**kwargs)

    raise ValueError('unknown IO back-end "%s", available: %s'
                     % (name, [READER_VITRIO, READER_IMAGE_HANDLER]))
