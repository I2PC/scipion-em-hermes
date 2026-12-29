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
""" Pure arithmetic on dose measurements.

 No image input/output here: everything in this module is cheap enough to run
 inside a protocol step, which is the constraint the hermes binaries exist to
 respect.
"""
import numpy as np


def sampleFrames(nFrames, framesPerMovie):
    """ Frame numbers (1-based, as Scipion counts them) spread over a movie.

    The first and the last frame are always part of the sample, the rest are
    evenly spaced in between. With framesPerMovie=3 and 40 frames this gives
    [1, 21, 40]: the same three points of the exposure the xmipp protocol
    reads, one frame later because the spacing is rounded outwards.
    """
    nFrames = int(nFrames)
    k = max(1, int(framesPerMovie))

    if nFrames <= 1:
        return [max(1, nFrames)]

    k = min(k, nFrames)

    if k == 1:
        return [1]

    if k == 2:
        return [1, nFrames]

    return sorted({1 + round(i * (nFrames - 1) / (k - 1)) for i in range(k)})


def dosePerAngstrom2(meanPixelValue, samplingRate):
    """ Mean pixel value of a frame -> dose in e/A2.

    The pixel value is divided by the area of a pixel, so the result only
    carries the usual electron units when the movie holds counts (direct
    detectors, EER event maps). On gain-normalized movies it is still a valid
    relative measure, which is all the consistency check needs.
    """
    if not samplingRate:
        raise ValueError('A sampling rate greater than zero is needed to '
                         'convert pixel values into dose per A2.')

    return float(meanPixelValue) / (float(samplingRate) ** 2)


def computeStats(values):
    """ mean/std/min/max of the per-frame dose estimates of one movie. """
    values = np.asarray([float(v) for v in values], dtype=float)

    if values.size == 0:
        raise ValueError('Cannot compute statistics of an empty sequence.')

    return {'mean': float(values.mean()),
            'std': float(values.std()),
            'min': float(values.min()),
            'max': float(values.max())}


def acceptanceInterval(reference, percentage):
    """ Accepted dose interval around `reference` for a +-`percentage` window. """
    delta = reference * (percentage / 100.0)

    return reference - delta, reference + delta


def percentageDifference(value, reference):
    """ How far `value` sits from `reference`, in percent of `reference`. """
    if not reference:
        raise ValueError('The reference dose cannot be zero.')

    return (value / reference - 1.0) * 100.0


def faultyPercentage(values, lower, upper):
    """ Fraction of `values` falling OUTSIDE [lower, upper], in percent. """
    if not len(values):
        return 0.0

    return (1.0 - (len([v for v in values if lower <= v <= upper])
                   / len(values))) * 100.0
