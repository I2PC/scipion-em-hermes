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
""" Reading and writing the images hermes leaves behind.

Only gain images, which are single images of floats. mrcfile is the first
choice: it is pure python, it does not need the xmipp libraries, and it lets the
plugin be tested where those libraries are not installed. The pwem image handler
is the fallback for the formats mrcfile does not know - a gain imported as a
tiff, which happens more than one would think - and for installations without
mrcfile.

Both writers are atomic. The protocol treats the existence of a gain file as the
evidence that a movie was estimated, and a half written mrc is exactly the kind
of evidence that is trusted and then fails three protocols later.
"""
import logging
import os

import numpy as np

logger = logging.getLogger('hermes')


def _readWithMrcfile(path):
    import mrcfile

    with mrcfile.open(path, mode='r', permissive=True) as mrc:
        data = mrc.data

        # The first image of a stack: a gain is one image even when it is
        # stored in a file that could hold many.
        if data.ndim == 3:
            data = data[0]

        return np.array(data, dtype=np.float64)


def _readWithImageHandler(path):
    from pwem.emlib.image import ImageHandler

    return np.asarray(ImageHandler().read(path).getData(), dtype=np.float64)


def readImage(path):
    """ The image at `path` as a numpy float64 array. """
    try:
        return _readWithMrcfile(path)
    except ImportError:
        pass
    except Exception as e:
        logger.warning('hermes: %s is not readable as mrc (%s), trying the '
                       'image handler.', path, e)

    return _readWithImageHandler(path)


def _writeWithMrcfile(path, data):
    import mrcfile

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data)


def _writeWithImageHandler(path, data):
    from pwem.emlib.image import ImageHandler

    ImageHandler().write(data, path)


def writeImage(path, array):
    """ Write one image as float32 mrc, atomically.

    float32 because that is what a gain image is worth and what every reader of
    Scipion expects; the array arrives in float64 from the arithmetic, where the
    extra mantissa was doing something else.
    """
    data = np.asarray(array, dtype=np.float32)
    tmpPath = '%s.tmp' % path
    directory = os.path.dirname(tmpPath)

    if directory:
        os.makedirs(directory, exist_ok=True)

    try:
        _writeWithMrcfile(tmpPath, data)
    except ImportError:
        _writeWithImageHandler(tmpPath, data)

    os.replace(tmpPath, path)

    return path


def readVolume(path):
    """ The volume at `path` as a numpy float64 array of three dimensions.

    `readImage` takes the first image of a file, which is what a gain is; this
    takes the whole of it, because a mask is not a stack and a file that holds a
    stack of them is a mistake worth naming. The formats mrcfile does not know
    go through the image handler of pwem, as they do for an image.
    """
    try:
        import mrcfile
    except ImportError:
        return _readVolumeWithImageHandler(path)

    with mrcfile.open(path, mode='r', permissive=True) as mrc:
        data = np.array(mrc.data, dtype=np.float64)

    if data.ndim == 2:  # a single image is a volume of one slice
        data = data[np.newaxis, ...]

    if data.ndim != 3:
        raise ValueError('%s holds %d-dimensional data, a mask needs a volume'
                         % (path, data.ndim))

    return data


def _readVolumeWithImageHandler(path):
    from pwem.emlib.image import ImageHandler

    volume = ImageHandler().readVolume(path)
    data = np.asarray(volume.getData(), dtype=np.float64)

    if data.ndim != 3:
        raise ValueError('%s holds %d-dimensional data, a mask needs a volume'
                         % (path, data.ndim))

    return data


def writeVolume(path, array, samplingRate=None, dtype=np.float32):
    """ Write a volume as mrc, atomically, with its sampling rate in the header.

    `dtype` is the mode the file is written in, and it is asked for because a
    mask is mostly zeros: written as float32 it is four times the size of what
    it says, and a 512 cubed mask is 512 MB of which 511 MB could have been a
    bit. The three that are worth having are int8 for a mask of ones and zeros,
    float16 for a soft one - whose ten mantissa bits are finer than the edge
    they describe - and float32 for anything else.

    int8 and not uint8 for the binary case, which is MRC's own preference: its
    byte mode is signed, and asking mrcfile for unsigned bytes quietly writes the
    16 bit unsigned mode instead, at twice the bytes for the same information.
    Ones and zeros are the same eight bits either way, and every reader of
    Scipion reads mode 0 - which was checked, because a mask nobody can open is
    not a saving.

    The sampling rate is written because a mask is used next to the map it was
    made from, and a reader that asks the file for its pixel size should not be
    told 1.0.
    """
    data = np.asarray(array, dtype=np.dtype(dtype))

    if data.ndim != 3:
        raise ValueError('a volume of three dimensions is written, %d given'
                         % data.ndim)

    tmpPath = '%s.tmp' % path
    directory = os.path.dirname(tmpPath)

    if directory:
        os.makedirs(directory, exist_ok=True)

    try:
        import mrcfile
    except ImportError:
        # the image handler of pwem writes the modes it was written for, which
        # does not include the narrow ones: without mrcfile the volume is saved
        # as float32, larger but readable, rather than lost over a dtype
        _writeWithImageHandler(tmpPath, data.astype(np.float32))
        os.replace(tmpPath, path)

        return path

    with mrcfile.new(tmpPath, overwrite=True) as mrc:
        mrc.set_data(data)

        if samplingRate:
            # the header's cell and its voxels per ångström are recomputed from
            # this; mrcfile is asked rather than the bytes, because it keeps the
            # two of them consistent
            mrc.voxel_size = float(samplingRate)

    os.replace(tmpPath, path)

    return path
