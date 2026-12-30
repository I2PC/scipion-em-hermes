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
""" The operations a mask is made of.

A mask is a volume that says, for every point of the space, how much of what is
there belongs to the particle: one inside, zero outside, and something in
between where the edge has been softened so that the mask does not put sharp
steps into a Fourier transform.

Everything here is an array in, an array out, and no file is opened: reading and
writing mrc is `imageio`, and deciding what to do with the arrays is the
protocol. They are separate functions rather than one program because the same
operations are wanted by more than one protocol - a mask is also how a subtraction
starts, and a soft edge is also how a mask is made usable - and because a
function that takes an array is a function that can be tested.

scipy is asked for the three things that are worth a library for: the connected
components, the distance transform, and the gaussian. The rest is numpy over a
grid of coordinates. scipy is imported inside the functions that need it so that
the shapes, which need nothing of it, stay available anywhere.

The centre of a volume is the centre of the array - `(n-1)/2`, which for an even
box is the middle of the middle voxel rather than a face of it - and the same
centre is used by the shapes, by the symmetrization and by the soft edge, so that
a mask made of a sphere and then symmetrized is still the sphere it started as.

The operations are not tied to one order, but `postProcessMask` applies them in
the order the protocol asks for them, which is written there and in the help of
the protocol: components first (they decide what the mask is made of), then the
symmetry, then the morphology, then the extensions, then the softening, and the
inversion last so that "invert the mask" means the mask you were shown.
"""
import logging

import numpy as np

logger = logging.getLogger('hermes')

# ---------------------------------------------------------------------------
# the shapes, as the protocol enumerates them
# ---------------------------------------------------------------------------
SPHERE, BOX, CROWN, CYLINDER, GAUSSIAN, RAISED_COSINE, RAISED_CROWN = range(7)
SHAPE_NAMES = ['Sphere', 'Box', 'Crown', 'Cylinder', 'Gaussian',
               'Raised cosine', 'Raised crown']

# ---------------------------------------------------------------------------
# the logical operations between two volumes
# ---------------------------------------------------------------------------
AND, OR, AND_NOT, OR_NOT = range(4)
COMBINE_NAMES = ['AND', 'OR', 'AND_NOT', 'OR_NOT']

# ---------------------------------------------------------------------------
# the morphological operations, on the white (one) region of the mask
# ---------------------------------------------------------------------------
DILATION, EROSION, CLOSING, OPENING = range(4)
MORPHOLOGY_NAMES = ['dilation', 'erosion', 'closing', 'opening']

#: how many grey levels a threshold is sought over: enough to place a threshold
#: by eye, few enough that the histogram of a big volume is not the slow part
OTSU_BINS = 256


# ---------------------------------------------------------------------------
# coordinates
# ---------------------------------------------------------------------------
def centreOf(shape):
    """ The centre of an array, in index coordinates (z, y, x). """
    return np.array([(size - 1) / 2.0 for size in shape], dtype=np.float64)


def _distances(shape, center=None):
    """ The distance of every voxel to the centre, and its coordinates around it.

    Returns (r, z, y, x) with the three coordinates measured from the centre, so
    that a shape is a condition on them and the centre of every shape is the
    same point by construction.
    """
    centre = centreOf(shape) if center is None else np.asarray(center, dtype=np.float64)[::-1]
    axes = [np.arange(size, dtype=np.float64) - middle
            for size, middle in zip(shape, centre)]
    z, y, x = np.meshgrid(*axes, indexing='ij')

    return np.sqrt(z * z + y * y + x * x), z, y, x


# ---------------------------------------------------------------------------
# from a volume to a mask
# ---------------------------------------------------------------------------
def lowPassFilter(volume, resolution, samplingRate=1.0):
    """ `volume` smoothed so that nothing finer than `resolution` ångströms survives.

    A gaussian of standard deviation resolution/2π, which is the filter whose
    value at the requested frequency is e^(-1/2) - the same place relion puts its
    low-pass, and the reason a mask is made from a filtered map: the threshold
    that separates particle from ice has to be applied to a map whose noise is
    already smaller than the difference between the two.
    """
    from scipy.ndimage import gaussian_filter

    samplingRate = float(samplingRate) or 1.0
    sigma = float(resolution) / (2.0 * np.pi * samplingRate)

    if sigma <= 0:
        return np.asarray(volume, dtype=np.float64)

    return gaussian_filter(np.asarray(volume, dtype=np.float64), sigma,
                           mode='constant', cval=0.0)


def thresholdMask(volume, threshold):
    """ One where the volume reaches `threshold`, zero where it does not. """
    return (np.asarray(volume, dtype=np.float64) >= float(threshold)).astype(np.float64)


def otsuThreshold(volume):
    """ The threshold Otsu's method puts between the two populations of the volume.

    The one threshold that minimises the variance inside each of the two groups
    it produces, which for a map of particle and ice is the valley between them.
    Computed over a histogram of the intensity range, as the method is written;
    a map whose histogram has no second population has no valley, and is answered
    with the middle of its range rather than with a failure.
    """
    values = np.asarray(volume, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return 0.0

    low, high = float(finite.min()), float(finite.max())

    if high <= low:
        return low

    counts, edges = np.histogram(finite, bins=OTSU_BINS, range=(low, high))
    centres = 0.5 * (edges[1:] + edges[:-1])
    weights = counts.astype(np.float64)
    total = weights.sum()
    # between-class variance, written as the product of the two weights and the
    # square of the distance between their means, which is the form that needs
    # only cumulative sums
    mean = (weights * centres).sum() / total
    cumulative = np.cumsum(weights)
    cumulativeMean = np.cumsum(weights * centres)
    valid = (cumulative > 0) & (cumulative < total)
    meanA = cumulativeMean[valid] / cumulative[valid]
    meanB = (mean * total - cumulativeMean[valid]) / (total - cumulative[valid])
    variance = (cumulative[valid] * (total - cumulative[valid]) / total ** 2
                * (meanB - meanA) ** 2)

    return float(centres[valid][int(np.argmax(variance))])


def maskByVoxels(volume, voxels):
    """ The `voxels` brightest voxels of the volume, as a mask.

    The threshold that keeps a known number of voxels is the value of the
    `voxels`-th brightest one, which a partial sort finds without sorting the
    volume.
    """
    values = np.asarray(volume, dtype=np.float64)
    voxels = int(voxels)

    if voxels < 1:
        return np.zeros(values.shape, dtype=np.float64)

    flat = values.ravel()

    if voxels >= flat.size:
        return np.ones(values.shape, dtype=np.float64)

    return thresholdMask(values, np.partition(flat, -voxels)[-voxels])


#: the density of a protein in g/cm3, which is what turns a mass into a number of
#: voxels once the grey levels of the map are calibrated as they are here. It is
#: xmipp's constant, and the field's convention rather than a measurement
PROTEIN_DENSITY = 1.207
#: the average mass of an aminoacid, in daltons
AMINOACID_DALTONS = 110.0


def voxelsOfMass(mass, samplingRate, unit='dalton'):
    """ How many voxels a mass of protein occupies at `samplingRate`.

    A voxel of side `samplingRate` ångströms of protein at the density above
    weighs a known number of daltons, so a mass asked for in daltons - or in
    aminoacids, at 110 Da each - is a number of voxels, and a number of voxels is
    a threshold: the value of the `n`-th brightest voxel of the map. That is how
    segmentation by mass works, and it is the same arithmetic xmipp's
    volume_segment does, which is why the two give the same mask.
    """
    samplingRate = float(samplingRate) or 1.0
    daltons = float(mass) * AMINOACID_DALTONS if unit == 'aminoacids' else float(mass)
    voxels = daltons * PROTEIN_DENSITY / (samplingRate ** 3)

    return max(1, int(round(voxels)))


def combineMasks(mask, other, operation):
    """ The two masks put together with one of AND, OR, AND_NOT, OR_NOT.

    The second volume of a comparison is thresholded the same way as the first,
    so what is being combined is two decisions and not two sets of grey levels:
    AND_NOT of a reconstruction and of a related one is the difference between
    them, which is how a subparticle is isolated, and AND is what is common.
    """
    a = np.asarray(mask, dtype=np.float64) > 0.5
    b = np.asarray(other, dtype=np.float64) > 0.5

    if operation == AND:
        result = a & b
    elif operation == OR:
        result = a | b
    elif operation == AND_NOT:
        result = a & ~b
    elif operation == OR_NOT:
        result = a | ~b
    else:
        raise ValueError('unknown combination between volumes: %r' % (operation,))

    return result.astype(np.float64)


# ---------------------------------------------------------------------------
# the shapes
# ---------------------------------------------------------------------------
def geometricalMask(shape, size, radius=-1, boxSize=-1, innerRadius=0,
                    outerRadius=-1, height=-1, sigma=-1, borderDecay=0,
                    center=None):
    """ A mask of `size` cubed voxels with one of the seven shapes drawn in it.

    The defaults are xmipp's, which are the answers a user means when the box is
    what they care about: a radius of -1 is half the box, a height of -1 is the
    box, a sigma of -1 is the box over six. The value is one inside the shape and
    zero outside it, except for the two shapes whose whole point is to fall off -
    the gaussian and the raised cosine - which are one at the centre and reach
    zero at their own pace.

    A gaussian of peak one rather than of unit integral: what a mask is worth is
    how much of the particle it keeps under it, and a mask that integrates to one
    over a 256 cubed box is a mask that keeps nothing.
    """
    size = int(size)

    if size < 2:
        raise ValueError('a mask of %d voxels a side is not a mask' % size)

    if radius == -1:
        radius = size / 2.0
    if outerRadius == -1:
        outerRadius = size / 2.0
    if boxSize == -1:
        boxSize = size / 2.0
    if height == -1:
        height = size
    if sigma == -1:
        sigma = size / 6.0

    r, z, y, x = _distances((size, size, size), center)
    shape = int(shape)

    if shape == SPHERE:
        return (r <= float(radius)).astype(np.float64)

    if shape == BOX:
        half = float(boxSize) / 2.0
        inside = (np.abs(z) <= half) & (np.abs(y) <= half) & (np.abs(x) <= half)

        return inside.astype(np.float64)

    if shape == CROWN:
        return ((r >= float(innerRadius)) & (r <= float(outerRadius))).astype(np.float64)

    if shape == CYLINDER:
        around = np.sqrt(y * y + x * x)

        return ((around <= float(radius))
                & (np.abs(z) <= float(height) / 2.0)).astype(np.float64)

    if shape == GAUSSIAN:
        sigma = float(sigma)

        if sigma <= 0:
            raise ValueError('a gaussian mask of sigma %g is a point' % sigma)

        return np.exp(-0.5 * (r / sigma) ** 2)

    if shape == RAISED_COSINE:
        return _raisedCosine(r, float(innerRadius), float(outerRadius))

    if shape == RAISED_CROWN:
        decay = max(float(borderDecay), 1e-6)
        # the crown that is not a step at its two borders: it opens with a raised
        # cosine at the inner radius and closes with another at the outer one
        inner = 1.0 - _raisedCosine(r, float(innerRadius) - decay, float(innerRadius) + decay)
        outer = _raisedCosine(r, float(outerRadius) - decay, float(outerRadius) + decay)

        return inner * outer

    raise ValueError('unknown mask shape: %r' % (shape,))


def _raisedCosine(r, inner, outer):
    """ One inside `inner`, zero from `outer` on, cosine in between.

    The shape a mask is made of: it keeps what is inside and lets go of what is
    outside, through a border that has a derivative - which is the whole reason
    to prefer it to a step, since a step in a mask is a slowly decaying ring in
    the Fourier transform of everything it multiplies.
    """
    inner, outer = float(inner), float(outer)

    if outer <= inner:
        raise ValueError('the raised cosine goes from %g to %g: it has no border '
                         'to fall through' % (inner, outer))

    result = np.ones(r.shape, dtype=np.float64)
    between = (r > inner) & (r < outer)
    step = np.pi / (outer - inner)
    result[between] = 0.5 * (1.0 + np.cos(step * (r[between] - inner)))
    result[r >= outer] = 0.0

    return result


# ---------------------------------------------------------------------------
# post-processing
# ---------------------------------------------------------------------------
def binarize(mask, level=0.5):
    """ The mask as one and zero, with `level` as the question asked of each voxel. """
    return (np.asarray(mask, dtype=np.float64) >= float(level)).astype(np.float64)


def isBinary(mask, tolerance=1e-6):
    """ Whether the mask holds only ones and zeros, which is what decides whether
    an operation has to make it binary again. """
    values = np.unique(np.asarray(mask, dtype=np.float64))

    return bool(np.all(np.minimum(np.abs(values), np.abs(values - 1.0)) <= tolerance))


#: what a mask is written as: a mask of ones and zeros is a byte per voxel, a
#: soft one a half float. See `imageio.writeVolume` for why the byte is signed
#: and for what Scipion makes of the two modes
BINARY_DTYPE = np.int8
SOFT_DTYPE = np.float16


def outputDtype(mask):
    """ The narrowest type a mask can be written in without losing itself.

    A 512 cubed mask is 512 MB as floats and 128 MB as bytes, and the difference
    is not information: a binary mask has one bit to say per voxel.
    """
    return BINARY_DTYPE if isBinary(mask) else SOFT_DTYPE


def components(mask):
    """ (the labelled mask, how many pieces there are), on the connected ones. """
    from scipy.ndimage import label

    labels, count = label(np.asarray(mask, dtype=np.float64) > 0.5)

    return labels, int(count)


def removeSmallComponents(mask, minVoxels):
    """ The pieces of the mask smaller than `minVoxels` are set to zero.

    The islands a threshold leaves behind are noise, and a mask that keeps them
    keeps the noise in every refinement that uses it.
    """
    minVoxels = int(minVoxels)

    if minVoxels <= 1:
        return np.asarray(mask, dtype=np.float64).copy()

    labels, count = components(mask)

    if count == 0:
        return np.asarray(mask, dtype=np.float64).copy()

    sizes = np.bincount(labels.ravel())
    keep = sizes >= minVoxels
    keep[0] = False  # the background is not a component, whatever its size

    return (keep[labels]).astype(np.float64)


def keepLargestComponent(mask):
    """ Only the biggest piece of the mask survives. """
    labels, count = components(mask)

    if count == 0:
        return np.zeros(np.shape(mask), dtype=np.float64)

    sizes = np.bincount(labels.ravel())
    sizes[0] = -1  # the background is not a candidate

    return (labels == int(np.argmax(sizes))).astype(np.float64)


def _radiusToDistance(mask, inside):
    """ Distance transform helper: how far each voxel is from the edge of `mask`.

    `inside` asks for the distance to the nearest voxel that is not in the mask
    (which is what a dilation needs), otherwise for the distance to the nearest
    one that is (what an erosion needs). The euclidean transform is exact, and a
    ball of any radius is then one comparison - a structuring element of radius
    twenty would be an array of nine thousand ones to convolve with.
    """
    from scipy.ndimage import distance_transform_edt

    mask = np.asarray(mask, dtype=np.float64) > 0.5

    # the two cases the transform cannot answer by itself, and whose answer is
    # the same word: nothing is infinitely far from what is not there, and
    # everything is infinitely far from what is nowhere. Without them the
    # transform falls back on the border of the array, which is a wall the mask
    # does not have, and an empty mask dilates into the whole volume.
    if inside and not mask.any():
        return np.full(mask.shape, np.inf)

    if not inside and mask.all():
        return np.full(mask.shape, np.inf)

    return distance_transform_edt(~mask if inside else mask)


def morphology(mask, operation, elementSize=1):
    """ Dilation, erosion, closing or opening of the white region of the mask.

    Euclidean morphology with a ball of `elementSize` as the structuring element,
    through the distance transform: dilation by r is "closer than r to the mask",
    erosion by r is "farther than r from what is not the mask". Closing fills the
    holes and the notches of radius r, opening removes the bumps and the bridges
    of that size.
    """
    radius = float(elementSize)
    mask = np.asarray(mask, dtype=np.float64) > 0.5
    operation = int(operation)

    if operation == DILATION:
        return (mask | (_radiusToDistance(mask, inside=True) <= radius)).astype(np.float64)

    if operation == EROSION:
        return (_radiusToDistance(mask, inside=False) > radius).astype(np.float64)

    if operation == CLOSING:
        return morphology(dilate(mask, radius), EROSION, radius)

    if operation == OPENING:
        return dilate(morphology(mask, EROSION, radius), radius)

    raise ValueError('unknown morphological operation: %r' % (operation,))


def dilate(mask, radius):
    """ The mask grown `radius` voxels out in every direction. """
    return morphology(mask, DILATION, radius)


def erode(mask, radius):
    """ The mask shrunk `radius` voxels in from every edge. """
    return morphology(mask, EROSION, radius)


def invertMask(mask):
    """ One where the mask was zero, zero where it was one.

    The solvent mask a reconstruction wants is the particle mask inverted, and
    the soft edge survives the inversion because the values are subtracted from
    one and not replaced.
    """
    return 1.0 - np.asarray(mask, dtype=np.float64)


def smoothMask(mask, sigma):
    """ The mask convolved with a gaussian of `sigma`, with no negative lobes.

    A mask whose edge is a step is a mask that rings every Fourier transform it
    multiplies. The convolution is done with the outside of the volume taken as
    zero - the background of a mask really is zero, and repeating the border
    would invent density around the box - and whatever the arithmetic of the
    interpolation leaves below zero is set to zero, because a mask that
    subtracts is not a mask.
    """
    from scipy.ndimage import gaussian_filter

    sigma = float(sigma)

    if sigma <= 0:
        return np.asarray(mask, dtype=np.float64).copy()

    smoothed = gaussian_filter(np.asarray(mask, dtype=np.float64), sigma,
                               mode='constant', cval=0.0)

    return np.clip(smoothed, 0.0, 1.0)


def softEdge(mask, width):
    """ The mask extended beyond its own border with a raised cosine of `width`.

    The value is one where the mask is one and falls to zero over `width` voxels
    of the outside, which is the soft edge relion puts on a mask before using it,
    and the reason it is asked for by width rather than by sigma: the number of
    voxels it costs is what a user is deciding.
    """
    width = float(width)
    mask = np.asarray(mask, dtype=np.float64)

    if width <= 0:
        return mask.copy()

    # how far each voxel is from the mask; zero inside it
    outside = _radiusToDistance(mask, inside=True)
    edge = 0.5 * (1.0 + np.cos(np.pi * np.minimum(outside, width) / width))

    return np.where(mask > 0.5, 1.0, edge)


def symmetrize(mask, group, center=None, interpolation=1):
    """ The mask averaged over a point group (see `hermes.lib.symmetries`).

    A mask of a symmetric particle should be symmetric: the density of one of its
    arms should not be allowed to hold a piece of ice that the other four did not
    get. If the mask was binary before, it is made binary again after, because the
    average of six rotated copies of a one-and-zero mask is a mask of six grey
    levels, and a refinement that expected a binary mask would be surprised.
    """
    from . import symmetries

    wasBinary = isBinary(mask)
    symmetric = symmetries.symmetrizeVolume(mask, group, center=center,
                                            interpolation=interpolation)

    return binarize(symmetric) if wasBinary else symmetric


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------
def postProcessMask(mask, removeSmall=0, keepLargest=False, symmetry=None,
                    symmetryCenter=None, morphologicalOperation=None,
                    elementSize=1, extend=0, edge=0, sigma=0.0, invert=False):
    """ The mask after the post-processing the protocol asked for, in order.

    The order is the one that makes the numbers mean what they say: the pieces
    are chosen before the symmetry is imposed (so that a piece of ice is not
    symmetrized into five), the symmetry before the morphology (so that growing
    the mask does not undo it), the extensions before the softening (the soft
    edge belongs to the final shape), and the inversion last of all, so that
    "invert the mask" inverts the mask that would have been written.

    Every argument that is off is left out, and the mask comes back unchanged
    when they all are.
    """
    result = np.asarray(mask, dtype=np.float64)

    if removeSmall and int(removeSmall) > 1:
        result = removeSmallComponents(result, removeSmall)

    if keepLargest:
        result = keepLargestComponent(result)

    if symmetry and str(symmetry).strip().lower() not in ('', 'c1'):
        result = symmetrize(result, symmetry, center=symmetryCenter)

    if morphologicalOperation is not None:
        result = morphology(result, morphologicalOperation, elementSize)

    if extend and int(extend) > 0:
        result = dilate(result, int(extend))

    if edge and int(edge) > 0:
        result = softEdge(result, int(edge))

    if sigma and float(sigma) > 0:
        result = smoothMask(result, sigma)

    if invert:
        result = invertMask(result)

    return result
