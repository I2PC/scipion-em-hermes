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
""" Numerical core of the gain estimation, the part of hermes that does math.

It is imported by hermes/bin/hermes_movie_gain.py and by nothing else in the
plugin: a protocol step never comes near these functions, which is the whole
point of hermes.

## What is estimated

A detector does not respond the same way in every pixel. Writing Observed for
what the camera recorded and Ideal for what the specimen deserved, the two are
related by a pixel wise factor, and this module recovers that factor from the
movie itself, with no dark, no exposure and no reference image:

    Ideal = Observed * Correction

The reasoning is statistical. In a good image every column of the detector sees,
over the frames of a movie, more or less the same distribution of intensities as
every other column - the specimen moves, the beam does not care about columns.
So sort each column, and the value found at rank r in column j should be the same
for every j. Where it is not, the detector is more (or less) sensitive there.
Sorting the rows gives the same information along the other direction, and both
are averaged into the correction.

The histograms are noisy at a single movie, so the sorted column of column j is
replaced by a Gaussian weighted average of the sorted columns around it: sigma is
the width of that average, in columns. sigma=0 means "no averaging across
neighbours"; combined with --single-ref it becomes the strongest assumption of
all, "every column of the detector shares one histogram", which is what the
xmipp plugin uses by default. When sigma is searched, the width that makes the
transformed image smoothest (smallest total variation) wins, on the argument that
a gain pattern is smooth and specimen detail is not.

## Jax, and why the arrays are behind a namespace

Every function here is given its array module as `xp` and uses only the subset of
numpy that jax implements, so the same lines run on the GPU (jax, where the sort,
the gather and the smoothed histograms of a 4k x 4k frame are one kernel each)
and on the CPU (numpy, which is the fallback whenever jax is not installed or no
GPU answers). See selectBackend(): the choice is made once, in the process that
runs the estimation, and it is reported in the result json, because "which device
was used" is part of a result and not of a log file.

## Differences with xmipp_movie_estimate_gain

The algorithm is the one of the xmipp binary, down to the +-3 sigma window, the
factor 2 that accounts for the two directions and the upper_bound rank of the
transform (a line of tied pixels takes the last rank of the group, so a flat
level stays flat; see transformRanks). Two places differ on purpose:

* the affine warp of the orientation search is done with exact 90 degree
  rotations, a horizontal mirror and an integer roll, because those are the only
  transforms the search ever considers; interpolating them was paying for
  precision that does not exist in the question being asked.
* inverting a gain replaces the near zero pixels by the median of their
  neighbours before dividing. In the python of the xmipp plugin that replacement
  never reached the array (it assigned into a numpy copy), so the inversion was a
  bare 1/x with infinities wherever the gain was zero.
"""
import logging
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np

logger = logging.getLogger('hermes')

# --------------------------------------------------------------------------
# devices
# --------------------------------------------------------------------------
DEVICE_AUTO = 'auto'
DEVICE_GPU = 'gpu'
DEVICE_CPU = 'cpu'
DEVICES = [DEVICE_AUTO, DEVICE_GPU, DEVICE_CPU]

BACKEND_CPU = 'cpu'
BACKEND_GPU = 'gpu'

#: frames, histograms and corrections are float32: a 4096x4096 frame is 64 MB
#: instead of 128, and a gain image does not need the extra mantissa (the rank
#: of a pixel inside its line is exact either way).
DTYPE = np.float32

#: below this a pixel carries no information, and dividing by it is a mistake the
#: operator would rather be told about than silently get infinities from.
EPSILON = 1e-6


@dataclass
class Backend:
    """ The array module an estimation runs on, and what it took to get it. """
    name: str = BACKEND_CPU         # BACKEND_GPU or BACKEND_CPU
    xp: object = field(default=np)  # the array module: jax.numpy or numpy
    device: str = ''                # jax device description, empty for numpy
    jax: object = None
    reason: str = ''                # why this back-end and not the one asked for

    @property
    def isGpu(self):
        return self.name == BACKEND_GPU

    def describe(self):
        return '%s%s' % (self.name, ' (%s)' % self.device if self.device else '')


def jaxIsInstalled():
    """ Is jax importable here? Does not import it: this also runs in the GUI,
    where importing a gpu framework is neither wanted nor cheap.
    """
    import importlib.util

    try:
        return importlib.util.find_spec('jax') is not None
    except (ImportError, ValueError):  # an installation broken enough to fail here
        return False


def selectBackend(device=DEVICE_AUTO, gpuIds=(), memFraction=None):
    """ Choose (and prepare) the array back-end of this process.

    Has to run before jax is imported for the device selection to mean anything:
    jax reads CUDA_VISIBLE_DEVICES once, when its CUDA backend is first touched,
    and never asks again.

    :param device: DEVICE_AUTO (a GPU if there is one), DEVICE_GPU (say so
                   clearly and fall back to numpy if there is not), DEVICE_CPU.
    :param gpuIds: physical gpu ids handed over by pyworkflow through the
                   %(GPU)s placeholder of the command line. pyworkflow does not
                   set CUDA_VISIBLE_DEVICES itself (its
                   StepExecutor.setCudaVisibleDevices is never called), so this
                   is where the assignment of the scheduler reaches the card.
    :param memFraction: left to the operator, who can set
                        XLA_PYTHON_CLIENT_MEM_FRACTION in the environment. By
                        default preallocation is turned off instead, so that a
                        hermes estimation does not reserve a whole card from the
                        people sharing it.
    """
    gpuIds = [int(g) for g in gpuIds]

    if gpuIds and 'CUDA_VISIBLE_DEVICES' not in os.environ:
        # The ids come through %(GPU)s as PHYSICAL ids, but only when the run
        # is local. Through a queue the job template has already put the one
        # allocated GPU into CUDA_VISIBLE_DEVICES (so it shows up here as
        # device 0), and pyworkflow has rebased %(GPU)s to 0 for it - overriding
        # that with the physical ids would point at a card the job does not own.
        # A value already in the environment is therefore the scheduler's word
        # and wins over the command line.
        os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(str(g) for g in gpuIds)

    if device == DEVICE_CPU:
        # Both spellings: the variable was renamed and installations of either
        # vintage are around.
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        os.environ.setdefault('JAX_PLATFORM_NAME', 'cpu')

        return Backend(reason='cpu asked for on the command line')

    if memFraction is None:
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

    try:
        import jax
    except ImportError as e:
        reason = 'jax is not installed (%s)' % e

        if device == DEVICE_GPU:
            logger.warning('hermes: %s -> estimating with numpy on the CPU.',
                           reason)

        return Backend(reason=reason)

    try:
        devices = jax.local_devices(backend='gpu')
    except Exception as e:  # no CUDA, no driver, a jax built without gpu support
        devices, gpuError = [], str(e)
    else:
        gpuError = ''

    if devices:
        # CUDA_VISIBLE_DEVICES already restricts what jax sees to the GPUs the
        # scheduler assigned, so the first one is the one asked for.
        return Backend(BACKEND_GPU, jax.numpy, str(devices[0]), jax,
                       reason='%d GPU(s) visible' % len(devices))

    reason = 'no GPU visible to jax (%s)' % (gpuError or 'none reported')

    if device == DEVICE_GPU:
        logger.warning('hermes: %s -> estimating with numpy on the CPU.', reason)

    return Backend(reason=reason)


# --------------------------------------------------------------------------
# sigmas
# --------------------------------------------------------------------------
def sigmaList(maxSigma=3.0, sigmaStep=0.5, fixedSigma=None):
    """ The widths the histogram smoothing is tried with.

    The same sequence as the binary: 0, step, 2*step ... up to maxSigma. A fixed
    sigma collapses the list to the single width nearest to it, which is what the
    C++ does when --sigma is not negative, and it is worth doing explicitly
    because a list of one means the smoothness of the transformed image never has
    to be measured at all.
    """
    if fixedSigma is not None:
        fixedSigma = float(fixedSigma)
        candidates = [max(fixedSigma, 0.0)]

        if fixedSigma > 0:
            # The binary walks its list and keeps the entry nearest to the sigma
            # asked for; hermes can go straight to it.
            step = float(sigmaStep) or 0.5
            nearest = round(round(fixedSigma / step) * step, 6)
            candidates = [max(nearest, 0.0)]

        return candidates

    sigmaStep = float(sigmaStep) or 0.5
    count = int(float(maxSigma) / sigmaStep)

    return [round(i * sigmaStep, 6) for i in range(count + 1)]


def gaussianWeights(sigma):
    """ (width, weights) of the smoothing of one sigma.

    The window is +-ceil(3 sigma) and the weights are exp(-j^2/2 sigma^2)
    unnormalised: they are divided by their own sum at every pixel later on,
    which is what keeps the borders from going dark.
    """
    if sigma <= 0:
        return 0, np.ones(1)

    width = int(math.ceil(3 * float(sigma)))
    j = np.arange(width + 1, dtype=np.float64)

    return width, np.exp(-0.5 * (j / sigma) ** 2)


@lru_cache(maxsize=64)
def _weightSums(length: int, weights: Tuple[float, ...]) -> np.ndarray:
    """ Weight every pixel really receives, borders included.

    Convolving a line of ones with the kernel is exactly "sum the weights whose
    window does not fall off the image", which is the denominator the C++
    accumulates by hand inside its border test. Cached because it only depends on
    the length of the line and on sigma, and it is asked once per frame,
    direction and sigma.
    """
    w = np.asarray(weights, dtype=np.float64)
    width = len(w) - 1

    if length < 2 * width + 1:
        # Too few pixels for the kernel: count the in range weights directly.
        offsets = np.arange(-width, width + 1)
        positions = np.arange(length)[:, None] + offsets[None, :]
        inRange = (positions >= 0) & (positions < length)

        return inRange @ w[np.abs(offsets)]

    kernel = np.concatenate([w[::-1], w[1:]])  # symmetric, centred at index width

    return np.convolve(np.ones(length), kernel, mode='same')


# --------------------------------------------------------------------------
# array helpers, one of them numpy and jax at the same time
# --------------------------------------------------------------------------
def _slice(arr, axis, sl):
    return arr[(slice(None),) * axis + (sl,)]


def _shapeWith(shape, axis, size):
    shape = list(shape)
    shape[axis] = size

    return tuple(shape)


def _argsort(xp, arr, axis):
    """ Sort of a line that keeps equals in their original order.

    jax is stable by construction and does not accept every numpy kind, numpy
    has to be told; both end up with the same permutation.
    """
    if getattr(xp, '__name__', '').startswith('jax'):
        return xp.argsort(arr, axis=axis)

    return xp.argsort(arr, axis=axis, kind='stable')


def shiftZeroPad(arr, offset, axis, xp):
    """ `arr` moved `offset` places along `axis`, zeros where nothing came in.

    out[i] = arr[i - offset]. The smoothing is a correlation with a symmetric
    kernel, so the sign of the shift only decides which border gets padded, never
    the result.
    """
    length = arr.shape[axis]
    offset = max(-length, min(offset, length))

    if offset == 0:
        return arr

    if offset > 0:
        pad = xp.zeros(_shapeWith(arr.shape, axis, offset), dtype=arr.dtype)

        return xp.concatenate([pad, _slice(arr, axis, slice(0, length - offset))],
                              axis=axis)

    pad = xp.zeros(_shapeWith(arr.shape, axis, -offset), dtype=arr.dtype)

    return xp.concatenate([_slice(arr, axis, slice(-offset, length)), pad],
                          axis=axis)


# --------------------------------------------------------------------------
# the estimation
# --------------------------------------------------------------------------
def frameRanks(frame, axis, xp):
    """ Rank of every pixel inside its own column (axis=0) or row (axis=1).

    Two sorts: the permutation that orders a line, and the sort of that
    permutation, which is its inverse and lands every pixel on the place it
    occupies in the sorted line. The sorted values themselves are not returned,
    they are the histogram the caller has anyway.

    Ranks do not depend on sigma, which is why they are computed once per frame
    and direction and reused for every width tried.
    """
    order = _argsort(xp, frame, axis)

    return _argsort(xp, order, axis)


def lastOccurrenceRanks(sortedLine, axis, xp):
    """ For each rank, the rank of the LAST value equal to it in the sorted line.

    The C++ transform picks, with upper_bound, the last element not greater than
    the pixel, so a line full of ties (a 16-bit movie, a masked frame) must map
    every tied pixel to the same place. A run of equal values ends exactly where
    the value changes, so this scans, from the far end, for the first such change
    at or after each rank.
    """
    length = sortedLine.shape[axis]

    slNext = [slice(None)] * 2
    slCur = [slice(None)] * 2
    slNext[axis] = slice(1, None)
    slCur[axis] = slice(0, -1)
    changed = sortedLine[tuple(slNext)] != sortedLine[tuple(slCur)]

    if axis == 0:
        isLast = xp.concatenate(
            [changed, xp.ones((1,) + changed.shape[1:], dtype=bool)], axis=0)
        coord = xp.arange(length).reshape(
            (length,) + (1,) * (sortedLine.ndim - 1))
    else:
        isLast = xp.concatenate(
            [changed, xp.ones(changed.shape[:1] + (1,), dtype=bool)], axis=1)
        coord = xp.arange(length).reshape(
            (1,) * (sortedLine.ndim - 1) + (length,))

    boundary = xp.where(isLast, coord, xp.full(sortedLine.shape, length))

    return xp.flip(xp.minimum.accumulate(xp.flip(boundary, axis=axis),
                                         axis=axis), axis=axis)


def transformRanks(frame, sortedLine, axis, xp):
    """ The rank the transform gathers with: for each pixel, the position of the
    LAST value equal to it in the sorted line - the rule of the C++ upper_bound.

    Two stages: the pixel's own sorted position (frameRanks) selects its value,
    and lastOccurrenceRanks tells where the run of that value ends. On a line
    with no ties the second stage does nothing and the rank is the plain
    position; on a quantized movie, where almost every pixel is a tie, it is what
    keeps a flat level flat instead of giving each tied pixel its own place and
    inventing a slope.
    """
    stable = frameRanks(frame, axis, xp)

    return xp.take_along_axis(lastOccurrenceRanks(sortedLine, axis, xp), stable,
                              axis)


def smoothHistograms(hist, weights, axis, singleRef=False, xp=np):
    """ Average the histograms of the neighbouring lines with a Gaussian.

    `hist` holds one sorted line per column (sorted along axis=0 of the frame) or
    per row (axis=1); the averaging runs along the *other* axis, across columns or
    across rows, and never along the sorted one - rank r is compared with rank r.

    With singleRef the result is then averaged over all lines and copied back:
    one histogram for the whole image, the assumption that nothing in the field
    of view (no holes in the grid, no contamination) makes one part of the
    detector see a different specimen than another.
    """
    width = len(weights) - 1
    num = None

    for offset in range(-width, width + 1):
        weight = float(weights[abs(offset)])

        if not weight:
            continue

        term = shiftZeroPad(hist, offset, axis, xp) * weight
        num = term if num is None else num + term

    if num is None:
        num = xp.zeros(hist.shape, dtype=hist.dtype)

    den = _weightSums(hist.shape[axis],
                      tuple(float(w) for w in weights)).astype(np.float32)

    if axis == 0:
        den = den.reshape((-1,) + (1,) * (hist.ndim - 1))

    out = num / den

    if singleRef:
        out = xp.broadcast_to(xp.mean(out, axis=axis, keepdims=True), out.shape)

    return out


def transformFrame(smooth, ranks, axis, xp):
    """ Replace every pixel by the value of the smoothed histogram at its rank.

    This is the step that actually applies the correction: a pixel sitting at the
    80th percentile of its own column is told it should have been whatever the
    80th percentile of the (averaged) columns is.
    """
    return xp.take_along_axis(smooth, ranks, axis)


def totalVariation(img, axis, xp):
    """ Mean absolute difference between neighbours along `axis`.

    Pairs across the border are not counted, as in the binary, which divides by
    (n-1) and not by n: the image is not a torus, and wrapping would reward a
    correction for a difference that does not exist.
    """
    length = img.shape[axis]

    if length < 2:
        return 0.0

    a = _slice(img, axis, slice(0, length - 1))
    b = _slice(img, axis, slice(1, length))

    return float(xp.mean(xp.abs(a - b)))


#: What each direction means in axes. The histograms are sorted along the
#: detector line, smoothed across the perpendicular one, and the smoothness of
#: the transformed image is measured along the perpendicular one too: a column
#: histogram is smoothed across columns, and a gain pattern shows as columns of
#: different brightness.
DIRECTIONS = {
    'column': {'smoothAxis': 1, 'gatherAxis': 0, 'tvAxis': 1},
    'row': {'smoothAxis': 0, 'gatherAxis': 1, 'tvAxis': 0},
}


def bestSigma(hist, ranks, sigmas, direction, singleRef=False, xp=np):
    """ Width whose transformed image is the smoothest, and that transform.

    Returns (sigma, ideal image, total variations). With a single candidate
    nothing is measured, which is the common case: the plugin fixes sigma to 0.
    """
    axes = DIRECTIONS[direction]
    variations = []
    best, bestTv = None, None

    for sigma in sigmas:
        _, weights = gaussianWeights(sigma)
        smooth = smoothHistograms(hist, weights, axes['smoothAxis'],
                                  singleRef, xp)
        ideal = transformFrame(smooth, ranks, axes['gatherAxis'], xp)

        if len(sigmas) == 1:
            return sigma, ideal, []

        tv = totalVariation(ideal, axes['tvAxis'], xp)
        variations.append(tv)

        if bestTv is None or tv < bestTv:
            best, bestTv = (sigma, ideal), tv

    return best[0], best[1], variations


def _directionIdeal(frame, sigmas, direction, singleRef, xp):
    axes = DIRECTIONS[direction]
    hist = xp.sort(frame, axis=axes['gatherAxis'])
    ranks = transformRanks(frame, hist, axes['gatherAxis'], xp)

    return bestSigma(hist, ranks, sigmas, direction, singleRef, xp)


def frameIdeal(frame, sigmas, singleRef=False, xp=np):
    """ The ideal version of one frame, from both directions.

    Returns (ideal, sigma used for the columns, sigma used for the rows). Each
    direction chooses its own width: a detector may be read out in independent
    columns and in shared rows, and there is no reason to force one width on
    both.
    """
    colSigma, colIdeal, _ = _directionIdeal(frame, sigmas, 'column', singleRef, xp)
    rowSigma, rowIdeal, _ = _directionIdeal(frame, sigmas, 'row', singleRef, xp)

    return colIdeal + rowIdeal, colSigma, rowSigma


def observedSum(openFrames, gain, xp):
    """ 2 * the sum of the observed frames, divided by the current gain.

    The factor 2 is there because the ideal sum receives a contribution from each
    of the two directions; without it the correction would come out twice as
    steep as it should be.
    """
    total = None

    for frame in openFrames():
        obs = xp.asarray(frame, dtype=DTYPE)

        if gain is not None:
            obs = obs / gain

        total = obs if total is None else total + obs

    if total is None:
        raise ValueError('the movie gave no frame to estimate the gain from')

    return total * 2.0


def toCorrection(sumIdeal, sumObs):
    """ correction = Ideal / Observed, normalised to mean 1, numpy float64.

    Pixels that never collected anything (a mask, a dead box) keep 1: there is no
    measurement there, and inventing one is worse than nothing.
    """
    ideal = np.asarray(sumIdeal, dtype=np.float64)
    observed = np.asarray(sumObs, dtype=np.float64)

    correction = np.ones_like(observed)
    np.divide(ideal, observed, out=correction, where=np.abs(observed) > EPSILON)

    mean = correction.mean()

    if not np.isfinite(mean) or abs(mean) < EPSILON:
        logger.warning('hermes: the estimated correction is degenerate (mean '
                       '%s), leaving it at 1.', mean)

        return np.ones_like(observed)

    return correction / mean


def sanitizeGain(gain, what='gain image'):
    """ Replace the pixels that must not be divided by, and say how many. """
    gain = np.asarray(gain, dtype=np.float64)
    bad = np.abs(gain) < EPSILON

    if bad.any():
        logger.warning('hermes: %d pixel(s) of the %s are zero; they are read '
                       'as 1 instead of dividing by them.', int(bad.sum()), what)
        gain = gain.copy()
        gain[bad] = 1.0

    return gain


def estimateGain(openFrames, gain=None, sigmas=None, singleRef=True,
                 iterations=1, backend=None):
    """ The correction factor of one movie.

    :param openFrames: callable giving a fresh iterator over the frames to use,
                       as numpy arrays. Called once per pass - the observed sum
                       first, then one pass per iteration - which is why the
                       caller is asked to keep the frames around when they fit in
                       memory.
    :param gain: external gain already applied to the frames (their divisor), or
                 None. Estimating with a gain in place gives the residual
                 correction, which is how the protocol judges a gain reference.
    :param sigmas: widths to try, see sigmaList().
    :param singleRef: one shared histogram for the whole image, what the xmipp
                      plugin passes and what makes sigma=0 useful at all (with
                      neither, the transform would return the frame and the
                      correction be 1).
    :param iterations: the correction is estimated, applied, and estimated again.
                       One pass is what the xmipp plugin asks for; more sharpen
                       the pattern at the price of reading the movie again.
    :returns: (correction as numpy float64, information for the result json)
    """
    backend = backend or Backend()
    xp = backend.xp
    sigmas = sigmas if sigmas is not None else sigmaList()
    gainXp = None if gain is None else xp.asarray(sanitizeGain(np.asarray(gain)),
                                                  dtype=DTYPE)

    sumObs = observedSum(openFrames, gainXp, xp)
    info = {'backend': backend.name, 'backendDevice': backend.device,
            'backendReason': backend.reason, 'sigmas': list(sigmas),
            'singleRef': bool(singleRef), 'iterations': [], 'frames': 0}
    current = gainXp
    correction = np.ones(sumObs.shape, dtype=np.float64)

    for _ in range(max(1, int(iterations))):
        sumIdeal = None
        chosen = []

        for frame in openFrames():
            obs = xp.asarray(frame, dtype=DTYPE)

            if current is not None:
                obs = obs / current

            ideal, colSigma, rowSigma = frameIdeal(obs, sigmas, singleRef, xp)
            sumIdeal = ideal if sumIdeal is None else sumIdeal + ideal
            chosen.append({'sigmaColumn': colSigma, 'sigmaRow': rowSigma})
            info['frames'] += 1

        if sumIdeal is None:
            raise ValueError('the movie gave no frame to estimate the gain from')

        correction = toCorrection(sumIdeal, sumObs)
        info['iterations'].append(chosen)
        current = xp.asarray(correction.astype(DTYPE))

    return correction, info


def gainStats(correction):
    """ What a gain image is worth reporting: it is a diagnostic picture. """
    flat = np.asarray(correction, dtype=np.float64).ravel()

    return {'mean': float(flat.mean()),
            'std': float(flat.std()),
            'min': float(flat.min()),
            'max': float(flat.max()),
            'percentiles': [float(p)
                            for p in np.percentile(flat, [2.5, 25, 50, 75, 97.5])]}


def framesForStep(nFrames, frameStep=5):
    """ 1-based numbers of the frames the estimation reads.

    Every `frameStep`-th, always starting at the first, as the binary reads them
    (it counts frames from zero and keeps the ones whose index divides the step).
    """
    if nFrames <= 0:
        return []

    return list(range(1, int(nFrames) + 1, max(1, int(frameStep))))


# --------------------------------------------------------------------------
# orientation of an external gain
# --------------------------------------------------------------------------
def normalizeArray(arr):
    """ Zero mean, unit deviation: the scale a correlation needs. """
    arr = np.asarray(arr, dtype=np.float64)
    std = arr.std()

    return (arr - arr.mean()) / (std if std > 0 else 1.0)


def spectrum(arr):
    """ The conjugated spectrum a correlation against this image needs. """
    return np.conj(np.fft.rfft2(normalizeArray(arr)))


def _crossCorrelation(arr, targetFtConj):
    """ Correlation of `arr` with the target whose spectrum is given.

    Same as the plugin: real(ifft2(fft2(a) * conj(fft2(b)))) / size, which peaks
    at the shift that carries `b` onto `a`.

    The real-input transform is what makes that affordable. Both images are real,
    so the full transform computes a spectrum that is its own conjugate mirror and
    keeps half of it; on the gain of a real detector - four thousand pixels on a
    side, eight candidates in the search - that is the difference between a step
    of eighteen seconds and one of five. The result is the same correlation to the
    rounding of the arithmetic, and the search only ever asks which is larger.
    """
    ft = np.fft.rfft2(normalizeArray(arr))

    return np.fft.irfft2(ft * targetFtConj, s=np.asarray(arr).shape) / arr.size


def orient(arr, rotations=0, mirror=False):
    """ Horizontal mirror first, then rotations counterclockwise by 90 degrees.

    The order of the xmipp search (its mirror matrix is applied before the
    rotation). All four angles are tried, so the set of candidates is the same
    whichever direction is called positive; the angle reported is np.rot90's,
    counterclockwise.
    """
    out = np.fliplr(arr) if mirror else np.asarray(arr)

    return np.rot90(out, int(rotations) % 4)


def _foldShift(position, length):
    """ A peak of a circular correlation at position p is a shift of p, or of
    p - length when that is nearer to zero. Same rule as the plugin. """

    return position - length if position > length / 2 else position


def invertArray(gain, threshold=0.01, depth=1):
    """ 1/gain, with the pixels that would blow up taken from their neighbours.

    The neighbourhood is read on the original array and replaced in one go, so a
    zero next to a zero does not inherit from a value that was itself invented
    two pixels earlier.
    """
    gain = np.asarray(gain, dtype=np.float64)
    bad = np.abs(gain) < threshold

    if bad.any():
        padded = np.pad(gain, depth, mode='edge')
        height, width = gain.shape
        neighbourhood = np.stack([padded[d:d + height, e:e + width]
                                  for d in range(2 * depth + 1)
                                  for e in range(2 * depth + 1)
                                  if d != depth or e != depth])
        values = np.median(neighbourhood, axis=0)
        # A pixel whose neighbourhood is zeros too stays zero and would still
        # divide by zero. The median of the whole image is the least wrong thing
        # to put there, and when the image has no median worth speaking of, 1
        # (no correction) is the answer that damages nothing.
        fallback = float(np.median(gain))

        if abs(fallback) < threshold:
            fallback = 1.0

        values = np.where(np.abs(values) < threshold, fallback, values)
        gain = np.where(bad, values, gain)

    return 1.0 / gain


def _place(arr, shape):
    """ Center crop or center pad `arr` onto `shape`. """
    out = np.zeros(shape, dtype=arr.dtype)
    rows = min(arr.shape[0], shape[0])
    cols = min(arr.shape[1], shape[1])
    srcRow = (arr.shape[0] - rows) // 2
    srcCol = (arr.shape[1] - cols) // 2
    dstRow = (shape[0] - rows) // 2
    dstCol = (shape[1] - cols) // 2
    out[dstRow:dstRow + rows, dstCol:dstCol + cols] = \
        arr[srcRow:srcRow + rows, srcCol:srcCol + cols]

    return out


def matchOrientation(external, estimated):
    """ How an experimental gain has to be handled to match the movie.

    Rotations by multiples of 90 degrees and a horizontal mirror are tried, and
    for each of them the translation that aligns the two is the peak of the cross
    correlation. That peak may be strongly *negative* - a gain and its inverse
    correlate that way, and it happens when the reference file holds gains where
    the workflow expects corrections - so both extremes are watched, the one with
    the biggest absolute value wins, and the array is inverted when the winner is
    the negative one.

    :returns: (oriented gain as float32, decision as a json friendly dict with
              correlation, rotations, mirror, shift (row, col), inverted and
              the correlation of every candidate in candidates).
    """
    estimated = np.asarray(estimated, dtype=np.float64)
    external = np.asarray(external, dtype=np.float64)

    targetFtConj = spectrum(estimated)
    best = {'correlation': 0.0, 'rotations': 0, 'mirror': False, 'shift': (0, 0)}
    candidates = []
    placed = False

    def candidateOf(rotations, mirror):
        """ One of the eight, on the grid of the movie. A rotation by 90 degrees
        of a non square image changes its shape, and the correlation is only
        defined between two images of the same one; the C++ resampled with the
        warp, here the candidate is cropped or padded to the shape of the
        estimated gain, which is the same decision made earlier and visibly.
        """
        nonlocal placed
        candidate = orient(external, rotations, mirror)

        if candidate.shape != estimated.shape:
            placed = True
            candidate = _place(candidate, estimated.shape)

        return candidate

    for mirror in (False, True):
        for rotations in range(4):
            correlation = _crossCorrelation(candidateOf(rotations, mirror),
                                            targetFtConj)

            # What this candidate is worth is its strongest peak, whichever end
            # of the spectrum it sits at; the table of the eight is what the
            # Xmipp program prints, and it is worth keeping: a run that decides
            # on 0.06 with the runner-up at 0.05 is a weaker statement than one
            # that decides on 0.06 with the runner-up at 0.01.
            peaks = [(float(correlation.min()),
                      np.unravel_index(np.argmin(correlation), correlation.shape)),
                     (float(correlation.max()),
                      np.unravel_index(np.argmax(correlation), correlation.shape))]
            value, position = max(peaks, key=lambda peak: abs(peak[0]))
            candidates.append({'correlation': value,
                               'rotations': int(rotations),
                               'mirror': bool(mirror)})

            if abs(value) <= abs(best['correlation']):
                continue

            best = {'correlation': value,
                    'rotations': int(rotations),
                    'mirror': bool(mirror),
                    'shift': (int(_foldShift(position[0], correlation.shape[0])),
                              int(_foldShift(position[1], correlation.shape[1])))}

    oriented = candidateOf(best['rotations'], best['mirror'])

    if placed:
        logger.warning('hermes: the external gain (%s) does not have the shape '
                       'of the estimated one (%s); it was cropped or padded to '
                       'it.', external.shape, estimated.shape)

    # The peak says the candidate is the target displaced by `shift`, so the
    # oriented gain is the candidate rolled back by it.
    oriented = np.roll(oriented, (-best['shift'][0], -best['shift'][1]),
                       axis=(0, 1))

    decision = dict(best)
    decision['inverted'] = best['correlation'] < 0
    decision['candidates'] = candidates

    if decision['inverted']:
        oriented = invertArray(oriented)

    return oriented.astype(DTYPE), decision


def orientationReport(decision):
    """ The orientation decision as xmipp_movie_gain_orient prints it.

    The table of the eight candidates and the winner, in the words of the C++
    program, so a run of this plugin and a run of Xmipp can be read side by
    side. Works on the json of a finished match, which is what the protocol
    holds; a decision without the table (an json of an older run) still gets
    its winner.
    """
    lines = ['Estimating best orientation']

    if decision.get('candidates'):
        lines.append('%-12s %-17s %s'
                     % ('Rotation', 'Horizontal mirror', 'Correlation'))

    for candidate in decision.get('candidates') or []:
        lines.append('%-12d %-17d %.6f'
                     % (90 * candidate['rotations'],
                        int(candidate['mirror']),
                        candidate['correlation']))

    lines.append('Best correlation: %.6f' % decision['correlation'])
    lines.append('Rotation angle: %d' % (90 * decision['rotations']))
    lines.append('Horizontal mirror: %s' % bool(decision['mirror']))

    return '\n'.join(lines)


def normalizeGain(gain):
    """ Mean 1, so that correcting with a gain does not brighten the movie. """
    gain = np.asarray(gain, dtype=np.float64)
    mean = gain.mean()

    if not np.isfinite(mean) or abs(mean) < EPSILON:
        logger.warning('hermes: the gain to normalize has mean %s, leaving it '
                       'alone.', mean)

        return gain

    return gain / mean
