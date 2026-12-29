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
