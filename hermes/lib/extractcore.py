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
""" The pixels of the extraction, in numpy.

 What xmipp does between "here is a micrograph and its coordinates" and "here
 is a stack of particles" is four programs in a row:

     xmipp_transform_downsample  --method fourier
     xmipp_transform_filter      --bad_pixels outliers <factor>
     xmipp_micrograph_scissor    --Xdim <box> [--invert]
     xmipp_transform_normalize   --method Ramp --background circle <radius>

 This module is those four, in memory, in the order above, and nothing else: no
 file is opened here, no Scipion object is touched, so the whole of it is
 testable with an array. hermes/bin/hermes_extract_particles.py is what feeds it
 and writes what comes out.

 Five decisions were taken for the plugin and are *not* xmipp's:

 * a particle whose box does not fit inside the micrograph is dropped. xmipp
   writes it blank and marks it disabled, which needs a --fillBorders flag to
   make any sense of; a coordinate that cannot be cut is not a particle, and
   keeping it only teaches the classifier what blank boxes look like.
 * no phase flipping, so no CTF is needed to extract.
 * the normalization is always the ramp one.
 * the variance and Gini scores are not computed.
 * dust is looked for with a robust criterion (see outlierMask) and removed
   before the downsampling rather than after it (see MicrographExtractor).

 The remaining two steps - the Fourier resample and the cut with its ramp - are
 transcriptions of the C++, down to the float32 round trip the stack imposes
 between them. hermes/tests/test_extractcore.py checks those against the programs
 themselves, and the dust removal against what a dust removal is for.
"""
import warnings
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# The conventions of xmipp, reproduced rather than approximated
# ---------------------------------------------------------------------------
def firstIndex(size):
    """ FIRST_XMIPP_INDEX(size), which is -(int)(size/2.0): the truncating half,
    so an even window reaches one pixel further down than up and an odd one is
    centred. The particle ends up at index -first of its box, which is what
    every viewer and every reference based protocol of Scipion assumes.
    """
    return -(int(size / 2.0))


def lastIndex(size):
    """ The last index of that window (it holds `size` of them). """
    return firstIndex(size) + size - 1


def xmippRound(value):
    """ ROUND(x) of xmipp_macros.h: away from zero on a half, and the cast
    truncates towards zero, which is not the same as floor for a negative x.
    """
    return int(value + 0.5) if value > 0 else int(value - 0.5)


def xmippRoundArray(values):
    """ xmippRound over an array. The cast truncates towards zero, as C's does.
    """
    values = np.asarray(values, dtype=np.float64)

    return np.where(values > 0, values + 0.5, values - 0.5).astype(np.int64)


def evenBox(size):
    """ xmipp3's getEven: the even number closest to `size`, up on a tie. """
    return int(int(size) / 2 + 0.75) * 2


def isNotOne(value, tolerance=1e-4):
    """ xmipp3's notOne: how the protocol decides a factor is worth a step. """
    return abs(float(value) - 1.0) > tolerance


# ---------------------------------------------------------------------------
# Fourier downsampling (xmipp_transform_downsample --method fourier)
# ---------------------------------------------------------------------------
def downsampleFourier(image, step):
    """ The image resampled by `step`, low-passed by cutting its spectrum.

    The "window in Fourier space" of the program is a hard rectangle: the
    transform is computed, the half-spectrum of the wanted size is copied out of
    it - the top rows and the bottom ones, which is the wrapped-frequency layout
    a spectrum of a real image has - and the inverse is taken. No apodization,
    no interpolation kernel.

    The scaling is the part that is easy to get wrong and silent when wrong.
    xmipp normalizes the forward transform by 1/(X*Y) and leaves the inverse
    unnormalized (FourierTransformer::Transform only divides when the direction
    is the one of normSign, which defaults to FFTW_FORWARD), so the amplitudes
    survive the resample: the mean of the output is the mean of the input.
    numpy normalizes the other way round, hence the two factors below.
    """
    image = np.asarray(image, dtype=np.float64)
    step = float(step)

    if step <= 0:
        raise ValueError('the downsampling step must be positive, got %s' % step)

    Y, X = image.shape
    Yp = int(np.floor(Y / step))
    Xp = int(np.floor(X / step))

    if Yp < 1 or Xp < 1:
        raise ValueError('a downsampling of %g leaves nothing of a %dx%d image'
                         % (step, Y, X))

    if Yp == Y and Xp == X:
        return image.copy()

    # The half spectrum of a real image is exactly what xmipp's FFTW plan
    # produces and exactly what the crop wants, so it is what is computed: a
    # full complex transform of a 4k micrograph is twice the memory for nothing.
    half = np.fft.rfft2(image) / (Y * X)
    cropped = np.empty((Yp, Xp // 2 + 1), dtype=np.complex128)
    # The rows of a spectrum of a real image run 0..positive..negative..last, so
    # the wanted band is the first half of them plus the last ones.
    iHalf = Yp // 2 + 1
    jHalf = Xp // 2 + 1
    cropped[:iHalf] = half[:iHalf, :jHalf]

    if Yp > iHalf:
        cropped[iHalf:] = half[Y - Yp + iHalf:, :jHalf]

    # numpy's inverse would divide by the size of the *output*; xmipp divides by
    # the size of the input and by nothing else.
    result = np.fft.irfft2(cropped, s=(Yp, Xp)) * (Yp * Xp)

    # The program writes the result as DT_Float, so the next program of the
    # chain reads it back as float32 and not as the double it computed.
    return result.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------
# Dust
# ---------------------------------------------------------------------------
#: Bad pixels looked at at once by the repair. Within one group the medians are
#: taken from the mask as it was when the group started; see removeDust.
DEFAULT_DUST_CHUNK = 4096
#: The repair is a fixed point iteration over the pixels that still have no
#: good neighbour to be repaired from; it converges in two or three passes.
DEFAULT_DUST_PASSES = 25
#: MAD to standard deviation: the median absolute deviation of a normal sample
#: is 0.6745 sigma, so multiplying it by 1/0.6745 makes the threshold of this
#: filter mean the same thing as a threshold given in standard deviations.
MAD_TO_SIGMA = 1.0 / 0.6744897501960817

#: the 5x5 neighbourhood of a pixel, its centre excluded: a pixel is never
#: repaired from itself, and it is never good enough to repair a neighbour.
_NEIGHBOURHOOD = tuple((di, dj)
                       for di in range(-2, 3)
                       for dj in range(-2, 3)
                       if (di, dj) != (0, 0))


def outlierMask(image, factor):
    """ Pixels further than `factor` robust standard deviations from the image.

    This is deliberately not xmipp's test. xmipp measures the distance from the
    mean in units of the standard deviation, and both of those are contaminated
    by the thing being looked for: a single bright spike of the kind this filter
    exists to remove moves the mean and widens the spread of a whole micrograph,
    which makes it and its neighbours harder to see, and a dataset with a lot of
    dust can reach the point where the threshold is drawn by the dust itself.

    So the distance is measured from the median in units of the median absolute
    deviation, which a spike cannot move: half of the pixels have to be wrong
    before the centre is, and one wrong pixel moves the MAD by one pixel's worth
    of rank. The result is that `factor` means the same thing on a clean
    micrograph and on a dirty one, and that five of them is dust rather than the
    tail of the ice.
    """
    image = np.asarray(image, dtype=np.float64)

    if image.size < 2:
        return np.zeros(image.shape, dtype=bool)

    centre = np.median(image)
    spread = np.median(np.abs(image - centre)) * MAD_TO_SIGMA

    if spread <= 0:
        # More than half of the image is one value, which quantized data does
        # sometimes. The robust width is zero and every deviation would be
        # infinite, so the ordinary one is asked instead; a flat image has
        # neither and no outliers either.
        spread = image.std(ddof=1)

        if spread <= 0:
            return np.zeros(image.shape, dtype=bool)

    return np.abs(image - centre) > factor * spread


def _mediansOfNeighbours(values, counts):
    """ The median of each row of `values`, reading only its first `counts`
    entries. `values` must be sorted along its rows, which puts the NaNs the
    masked neighbours left behind at the end.
    """
    rows = np.arange(values.shape[0])
    low = values[rows, np.maximum(counts - 1, 0) // 2]
    high = values[rows, counts // 2]

    # An odd count has its middle at both indices; an even one wants the mean of
    # the two central ones, which is what xmipp does and numpy's median does.
    return np.where(counts % 2 == 1, low, 0.5 * (low + high))


def removeDust(image, factor, chunk=DEFAULT_DUST_CHUNK,
               maxPasses=DEFAULT_DUST_PASSES):
    """ Replace the outliers by the median of their good neighbours.

    A bad pixel is repaired from the non-outlier pixels of its 5x5 window - the
    outliers around it are not allowed to vote, which is the whole point: the
    median of a window that still contains its own spike reproduces the spike. A
    pixel with no good neighbour at all waits for a later pass, when the
    neighbours around it may have been repaired, which is what lets a blob of
    dust shrink away instead of being smeared.

    The repair goes in raster order, group by group of `chunk` pixels, and a
    repaired pixel is a good neighbour of the groups after it. Within a group the
    medians are taken from the mask as it was when the group started, so two
    neighbouring outliers cannot see each other's repair until the next pass -
    which is a shade more conservative than doing it one pixel at a time, at a
    speed that is worth several orders of magnitude.
    """
    result = np.array(image, dtype=np.float64, copy=True)
    factor = float(factor)

    if factor <= 0:
        return result, 0

    mask = outlierMask(result, factor)
    flagged = int(mask.sum())

    if not flagged:
        return result, 0

    # Padding the image and the mask by the radius of the window is how the
    # "index out of range is simply skipped" of the C++ becomes a gather: the
    # pixels outside are there, but they are masked, so they never vote.
    padded = np.pad(result, 2)
    paddedMask = np.pad(mask, 2, constant_values=True)
    passes = 0
    repaired = 0

    while passes < maxPasses and mask.any():
        passes += 1
        # np.nonzero walks in raster order, which is the order xmipp does too.
        rows, cols = np.nonzero(mask)

        for start in range(0, rows.size, chunk):
            i = rows[start:start + chunk]
            j = cols[start:start + chunk]
            values = np.empty((i.size, len(_NEIGHBOURHOOD)),
                              dtype=np.float64)

            for n, (di, dj) in enumerate(_NEIGHBOURHOOD):
                # The mask is read from the padded copy, which is kept in step
                # with the image: a pixel repaired earlier is a good neighbour
                # from then on. The 2 is the padding, without which the window
                # is gathered around the wrong pixel and the bad pixel, walking
                # into it from the other side, votes for itself.
                bad = paddedMask[i + di + 2, j + dj + 2]
                values[:, n] = np.where(bad, np.nan,
                                        padded[i + di + 2, j + dj + 2])

            values.sort(axis=1)
            counts = values.shape[1] - np.isnan(values[:, ::-1]).sum(axis=1)
            fixable = counts > 0

            if not fixable.any():
                continue

            medians = _mediansOfNeighbours(values, counts)[fixable]
            i, j = i[fixable], j[fixable]
            result[i, j] = medians
            padded[i + 2, j + 2] = medians
            mask[i, j] = False
            paddedMask[i + 2, j + 2] = False
            repaired += int(fixable.sum())

        if repaired and not mask.any():
            break

    if mask.any():
        # Only reachable where a whole region is bad, down to an image that is
        # bad everywhere: after `maxPasses` there is nothing left that could
        # repair them, and saying so is better than the fixed point that never
        # arrives.
        warnings.warn('%d pixel(s) are outliers with no good neighbour and were '
                      'left alone.' % int(mask.sum()), RuntimeWarning)

    return result, repaired


# ---------------------------------------------------------------------------
# Ramp normalization (xmipp_transform_normalize --method Ramp)
# ---------------------------------------------------------------------------
def backgroundMask(shape, radius):
    """ The pixels that count as background: outside a centred circle.

    The circle is the one xmipp draws for `--background circle <radius>`: a
    pixel is background when its centred coordinates satisfy i*i + j*j >= r*r,
    so the pixel exactly on the radius is background and not particle.
    """
    Y, X = shape
    i = np.arange(Y) - Y // 2
    j = np.arange(X) - X // 2
    ii, jj = np.meshgrid(i, j, indexing='ij')

    return (ii * ii + jj * jj) >= float(radius) * float(radius)


def defaultBackgroundRadius(boxSize):
    """ What xmipp's protocol uses when the user leaves the radius alone. """
    return int(boxSize / 2)


def normalizeRamp(boxes, bgMask):
    """ Subtract the background plane and scale by the background std.

    A plane - not a quadratic, whatever the help of the program says - is fitted
    by ordinary least squares to the background pixels only, subtracted from
    every pixel, and the image is divided by the sample standard deviation of
    the background after the subtraction. The mean of the background is not
    subtracted separately: a plane with an intercept fitted to those pixels has
    residuals of mean zero over them by construction.

    `boxes` is (n, Y, X) float64 and is modified in place, which is what lets a
    stack of thousands of particles be normalized without making a copy of it.
    """
    nBg = int(bgMask.sum())

    # Three pixels is the least a plane can be fitted to; below that there is no
    # background to speak of and the box is left as it is.
    if nBg < 3 or boxes.size == 0:
        return boxes

    Y, X = bgMask.shape
    i = np.arange(Y) - Y // 2
    j = np.arange(X) - X // 2
    ii, jj = np.meshgrid(i, j, indexing='ij')
    x = jj[bgMask].astype(np.float64)
    y = ii[bgMask].astype(np.float64)
    z = boxes[:, bgMask]                      # (n, nBg)
    n = float(nBg)

    # The closed form of the least squares plane of xmippCore (geometry.cpp,
    # least_squares_plane_fit, All_Points). Written out rather than handed to a
    # solver because the sums are the same for every particle of the stack: the
    # whole stack is then fitted by two matrix products.
    D = float((x * x).sum())
    E = float((x * y).sum())
    F = float(x.sum())
    G = float((y * y).sum())
    H = float(y.sum())
    J = z @ x
    K = z @ y
    L = z.sum(axis=1)
    den = F * F * G - 2 * E * F * H + D * H * H + E * E * n - D * G * n

    if den == 0:
        # Background pixels along a line: the plane is not determined. xmipp
        # divides by zero and produces a nan image; leaving the box untouched is
        # the same information and does not poison a refinement.
        return boxes

    pA = (H * H * J - G * n * J + E * n * K + F * G * L
          - H * (F * K + E * L)) / den
    pB = (E * n * J + F * F * K - D * n * K + D * H * L
          - F * (H * J + E * L)) / den
    pC = (F * G * J - E * H * J - E * F * K + D * H * K
          + E * E * L - D * G * L) / den

    boxes -= (pA[:, None, None] * jj
              + pB[:, None, None] * ii
              + pC[:, None, None])

    # The division is by the background alone: a bright particle must not be
    # able to make the background look flat.
    residual = boxes[:, bgMask]
    average = residual.mean(axis=1)
    variance = np.abs((residual * residual).mean(axis=1) - average * average)
    std = np.sqrt(variance * (n / (n - 1.0))) if n > 1 else np.zeros_like(average)
    scale = np.where(std > 1e-6, 1.0 / np.where(std > 1e-6, std, 1.0), 1.0)
    boxes *= scale[:, None, None]

    return boxes


# ---------------------------------------------------------------------------
# The cut (xmipp_micrograph_scissor)
# ---------------------------------------------------------------------------
@dataclass
class Window:
    """ Where a set of coordinates is cut out of an image. """
    rows: np.ndarray      # (n,) first row of the window
    cols: np.ndarray      # (n,) first column
    inside: np.ndarray    # (n,) bool, False where the box does not fit


def windowPositions(positions, boxSize, shape):
    """ The windows of `positions` (x, y) over an image of `shape`.

    The window of a particle is the box of `boxSize` whose centre rounds to the
    coordinate, with xmipp's asymmetry: rows [c + FIRST, c + LAST], which for an
    even box puts the particle one half-pixel below its centre.

    A window is `inside` when all of it is inside the micrograph. xmipp offers
    two answers for the others - blank them out, or repeat the edge pixels - and
    the plugin offers neither: they are dropped, which is what the second answer
    is for and what the first one should have been.
    """
    positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))
    Y, X = shape

    if positions.size == 0:
        empty = np.zeros(0, dtype=np.int64)

        return Window(empty, empty, np.zeros(0, dtype=bool))

    cy = xmippRoundArray(positions[:, 1])
    cx = xmippRoundArray(positions[:, 0])
    first = firstIndex(boxSize)
    # The window is [c + first, c + last] and `rows` is already its first row,
    # so how far it reaches beyond that is the width of the window and not the
    # last index of the centred one.
    span = lastIndex(boxSize) - first
    rows = cy + first
    cols = cx + first
    inside = ((rows >= 0) & (rows + span < Y)
              & (cols >= 0) & (cols + span < X))

    return Window(rows, cols, inside)


def contrastRange(image):
    """ (min, max) of the whole image, as the scissor program computes it.

    Only needed to invert: the contrast inversion of xmipp is not a sign flip, it
    is a reflection of the whole micrograph about its own range, which is why it
    needs the two extremes of the image and not of the box.
    """
    return float(np.min(image)), float(np.max(image))


def invertContrast(boxes, dmin, dmax):
    """ (Dmax - value) / (Dmax - Dmin), the inversion of the scissor program.

    The division is what makes the inverted particles of xmipp live in [0, 1]
    and the non inverted ones keep the units of the micrograph; the ramp
    normalization that follows puts both back on the same footing.
    """
    span = dmax - dmin

    if span <= 0:
        # A flat micrograph has no contrast to invert. xmipp divides by zero.
        return boxes

    return (dmax - boxes) * (1.0 / span)


# ---------------------------------------------------------------------------
# The whole of one micrograph
# ---------------------------------------------------------------------------
#: Particles cut at a time. The bound is over the temporary of the cut, which is
#: a float64 copy of those particles; the stack itself is kept in float32.
DEFAULT_CHUNK_BYTES = 128 * 1024 * 1024


@dataclass
class ParticleChunk:
    """ A few particles of one micrograph, ready to be written. """
    start: int                  # index of the first of them among the kept ones
    boxes: np.ndarray           # (m, box, box) float32, normalized
    positions: np.ndarray       # (m, 2) int32, the coordinates they were cut at
    localAverage: np.ndarray    # (m,) float64


class MicrographExtractor:
    """ One micrograph, ready to be cut into particles.

    The micrograph is prepared once - freed of its dust, downsampled, its
    contrast range measured - and the particles come out in chunks, because a
    micrograph of a good dataset is a few thousand boxes and holding all of them
    in memory at once is the one way this could run out of it.

    The preparation runs dust, then downsampling, then the cut, then the ramp.
    xmipp does the first two the other way round, and the plugin's order is the
    one that makes the dust removal mean something: see MicrographExtractor.
    """

    def __init__(self, micrograph, positions, boxSize, downFactor=1.0,
                 dustFactor=0.0, invert=True, bgRadius=None, normalize=True,
                 chunkBytes=DEFAULT_CHUNK_BYTES):
        self.boxSize = int(boxSize)
        self.invert = bool(invert) and float(np.max(micrograph)) > float(np.min(micrograph))
        self.normalize = bool(normalize)
        self.downFactor = float(downFactor)
        self.dustFactor = float(dustFactor)
        self.repaired = 0

        image = np.asarray(micrograph, dtype=np.float64)

        if image.ndim != 2:
            raise ValueError('a micrograph is one image, got %d dimensions'
                             % image.ndim)

        # Dust before the resample, which is the opposite of xmipp and the
        # reason this is a plugin and not a port: a spike that is still there
        # when the spectrum is cut is not removed any more, it is spread. The
        # low-pass of the downsampling turns one bright pixel into a ripple over
        # a whole particle, so repairing afterwards is repairing the symptom of
        # having waited.
        if self.dustFactor > 0:
            image, self.repaired = removeDust(image, self.dustFactor)

        if self.downFactor > 1.0 and isNotOne(self.downFactor):
            image = downsampleFourier(image, self.downFactor)

        self.shape = image.shape
        self.dmin, self.dmax = contrastRange(image)
        self.invert = bool(invert) and self.dmax > self.dmin
        self.image = image

        # The coordinates the caller gives are already in the pixels of the
        # image this cuts from; scaling them is the protocol's job, and it is
        # done by truncation there, as xmipp3 does, so that the rounding below
        # is the only one applied to a position.
        window = windowPositions(positions, self.boxSize, self.shape)
        self.kept = np.nonzero(window.inside)[0]
        self.dropped = int((~window.inside).sum())
        self.rows = window.rows[self.kept]
        self.cols = window.cols[self.kept]
        self.positions = np.atleast_2d(np.asarray(positions, dtype=np.float64))[self.kept]

        self.bgRadius = (defaultBackgroundRadius(self.boxSize)
                         if bgRadius is None else int(bgRadius))
        self.bgMask = backgroundMask((self.boxSize, self.boxSize), self.bgRadius)
        self.chunkParticles = max(1, int(chunkBytes
                                         / float(self.boxSize * self.boxSize * 8)))

    @property
    def count(self):
        """ Particles this will produce: the coordinates that fit. """
        return int(self.kept.size)

    def __iter__(self):
        for start in range(0, self.count, self.chunkParticles):
            stop = min(start + self.chunkParticles, self.count)
            rows = self.rows[start:stop]
            cols = self.cols[start:stop]
            box = np.arange(self.boxSize)
            # The box of a particle is the rectangle at (row, col), so the stack
            # is the image indexed by the rows of every box along one axis and
            # its columns along the other; both indices have to carry the
            # particle, or numpy would pair them off instead of crossing them.
            rowIdx = rows[:, None] + box
            colIdx = cols[:, None] + box
            boxes = self.image[rowIdx[:, :, None],
                               colIdx[:, None, :]].copy()

            if self.invert:
                boxes = invertContrast(boxes, self.dmin, self.dmax)

            # Measured before the stack is written, as xmipp does, on the double
            # the cut produced. It is the local average of the particle in the
            # units of the micrograph, which is what the inversion reflects back.
            localAverage = boxes.mean(axis=(1, 2))
            average = (self.dmax - (self.dmax - self.dmin) * localAverage
                       if self.invert else localAverage)

            # and from here on it is the file the next program reads: the cut
            # leaves a float32 stack behind, and the normalization is fitted to
            # what that stack holds.
            boxes = boxes.astype(np.float32).astype(np.float64)

            if self.normalize:
                # A particle whose background is constant has nothing to divide
                # by; the ramp leaves it alone in that case.
                boxes = normalizeRamp(boxes, self.bgMask)

            yield ParticleChunk(start=start,
                                boxes=boxes.astype(np.float32),
                                positions=np.rint(self.positions[start:stop]
                                                  ).astype(np.int32),
                                localAverage=average)
