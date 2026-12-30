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
""" Point groups, and how to impose one on a volume.

A point group is a set of rotations - and, in the groups that have mirrors, of
reflections - that leave one point of the space fixed. It is described by a few
generators: for C4 the single rotation of 90 degrees about the z axis, for D4
that rotation plus the 2 fold axis along x, for the icosahedral group a 5 fold,
a 3 fold and a 2 fold in the right relative position. The group itself is all
the products of those, and it is the group - not the generators - that has to be
applied to a volume for the result to be symmetric: averaging a volume over its
generators only is one step towards symmetry, not symmetry, and doing it twice
changes the volume again.

So the centre of this module is `pointGroup()`, which takes the generators of a
name and closes them under composition, and `symmetrizeVolume()`, which averages
a volume over the whole group. Averaging over a group is a projection: what it
produces is invariant under every one of its matrices, and doing it a second
time leaves the volume alone.

The names are the ones xmipp uses (see SymList::isSymmetryGroup), so a session
that says c4, d2, t, o or i3 means the same thing here:

    C1 C2..C99   cyclic          rotation about z only
    Ci           inversion
    Cs           a mirror plane
    Cnh Cnv      Cn plus a horizontal / vertical mirror
    Sn           rotoreflection of order n
    Dn Dnh Dnv   Cn plus n perpendicular 2 fold axes, and mirrors
    T  Td  Th    tetrahedral, 12 rotations
    O  Oh        octahedral, 24 rotations
    I  I1..I4    icosahedral, 60 rotations, in five relative orientations
    Ih I1h..I4h  icosahedral with inversion

Two things are deliberately not xmipp's, both towards being correct rather than
than being familiar:

* the group is closed, as above - xmipp's symmetrize averages over the
  generators and their powers, which for a group like c4v (4 rotations plus one
  mirror) is 5 matrices where the group has 8;
* Sn is the rotoreflection of order n, the rotation of 360/n followed by the
  reflection through the plane perpendicular to the axis. xmipp builds it as
  C(n/2) with inversion, which is the same group only when n/2 is odd: for S6
  they agree, for S4 they do not.

The generators of the named groups are taken from xmipp's, which is where the
five orientations of the icosahedral group and the exact axis directions come
from. A file of generators in xmipp's own format (rot_axis, mirror_plane,
inversion) is accepted instead of a name, which is how a symmetry that is not in
the list - a helical segment, an asymmetric unit, a custom 7 fold - is used.

Nothing here needs the Scipion framework, and only `symmetrizeVolume()` needs
scipy, which it imports when it is called: the group arithmetic is numpy alone
and is worth being able to do anywhere.
"""
import logging
import os
import re

import numpy as np

logger = logging.getLogger('hermes')

#: the identity, first element of every group
IDENTITY = np.identity(3)
#: inversion through the centre
INVERSION = -np.identity(3)
#: reflection through the plane perpendicular to z
MIRROR_H = np.diag([1.0, 1.0, -1.0])

#: groups whose name carries no number
NAMED_GROUPS = ('ci', 'cs', 't', 'td', 'th', 'o', 'oh', 'i', 'i1', 'i2', 'i3',
                'i4', 'ih', 'i1h', 'i2h', 'i3h', 'i4h')
#: what a group is spelled with: the letter of its family, its fold, its suffix
GROUP_RE = re.compile(r'^(?P<family>[cdstio])(?P<fold>\d*)(?P<suffix>[a-z]*)$')
#: the golden ratio, which is where the icosahedral axes come from
PHI = (1.0 + np.sqrt(5.0)) / 2.0
#: the axes of the icosahedral group in the orientation xmipp calls i: a 2 fold
#: through the midpoints of opposite edges, a 5 fold through opposite vertices,
#: a 3 fold through the centres of opposite faces
ICOSAHEDRAL_AXES = ((0.0, 0.0, 1.0), (1.0, 0.0, PHI), (0.0, 1.0, 1.0 + PHI))
#: the five orientations, each one a turn about y of the first, as the angles
#: that put xmipp's i1, i3 and i4 axes where it says they are
ICOSAHEDRAL_ORIENTATIONS = {'': 0.0, '2': 0.0, '1': np.pi / 2.0,
                            '3': -np.arctan2(1.0, PHI), '4': np.arctan2(1.0, PHI)}
#: a line of a symmetry file: rot_axis, mirror_plane, inversion (xmipp's format)
AXIS_RE = re.compile(r'^(rot_axis|mirror_plane|inversion)\b(.*)$', re.IGNORECASE)
#: the largest group understood; the icosahedral with inversion is 120
MAX_GROUP_ORDER = 256
#: two matrices this close are the same rotation
TOLERANCE = 1e-6
#: two rotations this close are the same element of the group being closed
CLOSING_TOLERANCE = 1e-4

#: matrices asked for by name are kept: a protocol that symmetrizes many volumes
#: asks for the same group many times, and closing it is arithmetic
_groupCache = {}


def rotationMatrix(angle, axis):
    """ The rotation of `angle` radians about `axis` as a 3x3 matrix.

    Rodrigues' formula, which needs no convention: no Euler angles, no order in
    which they are applied, nothing to get wrong between two modules.
    """
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)

    if norm < TOLERANCE:
        raise ValueError('a rotation needs an axis that is not a point')

    x, y, z = axis / norm
    cos, sin = np.cos(angle), np.sin(angle)
    # the three terms of Rodrigues: along the axis, in the plane, and the twist
    along = np.outer(axis / norm, axis / norm)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])

    return cos * (np.identity(3) - along) + along + sin * skew


def mirrorMatrix(normal):
    """ The reflection through the plane through the origin perpendicular to `normal`. """
    normal = np.asarray(normal, dtype=np.float64)
    norm = np.linalg.norm(normal)

    if norm < TOLERANCE:
        raise ValueError('a mirror plane needs a normal that is not a vector')

    n = normal / norm

    return np.identity(3) - 2.0 * np.outer(n, n)


def _foldMatrices(fold, axis):
    """ The rotations of 360/fold, 2*360/fold, ... about `axis` (the identity is not one of them). """
    fold = int(fold)

    if fold < 1:
        raise ValueError('a rotation axis of order %d is not a rotation axis' % fold)

    step = 2.0 * np.pi / fold

    return [rotationMatrix(step * k, axis) for k in range(1, fold)]


def generatorsOf(spec):
    """ The generating matrices of a group: by name, or from a file of them.

    `spec` is a group name (c4, d3h, i, ...) or a file written in xmipp's
    symmetry format, whose lines are

        rot_axis     <fold> <x> <y> <z>
        mirror_plane <x> <y> <z>
        inversion

    with ; and # for comments. Only the generators are returned, one per line:
    it is `pointGroup()` that turns them into the group.
    """
    text = str(spec or '').strip()

    if not text:
        raise ValueError('no symmetry given, use c1 for none')

    if os.path.exists(text):
        return _generatorsFromFile(text)

    named = _namedGenerators(text.lower())

    if named is None:
        raise ValueError('unknown symmetry group "%s"; the names are c1, Cn, '
                         'Ci, Cs, Cnh, Cnv, Sn, Dn, Dnh, Dnv, T, Td, Th, O, '
                         'Oh, I, I1-I4, Ih, I1h-I4h, or a file of generators'
                         % spec)

    return named


def _namedGenerators(name):
    """ The generators of one of the named groups, None when the name is none of them.

    The axes are xmipp's, with the truncated decimals of its source replaced by
    the numbers they are rounding: an axis that is a millionth of a degree off
    makes the products of two rotations never come back to where they started,
    and a group that does not close is not a group. See `closeGroup`.
    """
    if name == 'ci':
        return [INVERSION]
    if name == 'cs':
        return [MIRROR_H]

    match = GROUP_RE.match(name)

    if not match:
        return None

    family, digits, suffix = match.group('family'), match.group('fold'), match.group('suffix')
    fold = int(digits) if digits else 0
    zAxis, xAxis, yAxis = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    # the tetrahedral angle: the 2 fold axes of T are at acos(1/sqrt(3)) from z
    tetra = (0.0, np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(3.0))
    bodyDiagonal = (1.0 / np.sqrt(3.0),) * 3

    if family == 'c':
        if not digits or suffix not in ('', 'h', 'v'):
            return None
        if fold == 1:
            return []  # C1 is the group with only the identity in it
        generators = _foldMatrices(fold, zAxis)

        if suffix == 'h':
            return generators + [MIRROR_H]
        if suffix == 'v':
            return generators + [mirrorMatrix(yAxis)]

        return generators

    if family == 's':
        if fold < 1 or suffix:
            return None
        # the rotoreflection itself: rotate 360/fold, then reflect through the
        # plane perpendicular to the axis. Its powers are the group.
        return [MIRROR_H @ rotationMatrix(2.0 * np.pi / fold, zAxis)]

    if family == 'd':
        if fold < 1 or suffix not in ('', 'h', 'v'):
            return None
        generators = _foldMatrices(fold, zAxis) + _foldMatrices(2, xAxis)

        if suffix == 'h':
            return generators + [MIRROR_H]
        if suffix == 'v':
            return generators + [mirrorMatrix(xAxis)]

        return generators

    if family == 't':
        if suffix not in ('', 'd', 'h'):
            return None
        if suffix == 'h':  # Th is not T with a mirror: it is T with inversion
            return (_foldMatrices(3, zAxis)
                    + _foldMatrices(2, -np.array(tetra)) + [INVERSION])
        generators = _foldMatrices(3, zAxis) + _foldMatrices(2, tetra)

        return generators + [mirrorMatrix((1.0, np.sqrt(3.0), 0.0))] if suffix == 'd' else generators

    if family == 'o':
        if suffix not in ('', 'h'):
            return None
        generators = (_foldMatrices(3, bodyDiagonal) + _foldMatrices(4, zAxis))

        return generators + [mirrorMatrix((0.0, 1.0, 1.0))] if suffix == 'h' else generators

    if family == 'i':
        # five orientations of the same group - i2 is xmipp's name for the one
        # called i - and the h's are those with inversion through the centre.
        # The orientation is not decoration: it is where the axes point, which
        # is how the orientation of an icosahedral reconstruction is written
        # down, so each of the five is built and kept.
        if digits not in ICOSAHEDRAL_ORIENTATIONS or suffix not in ('', 'h'):
            return None  # I5 is not implemented in xmipp either

        turn = rotationMatrix(ICOSAHEDRAL_ORIENTATIONS[digits], (0.0, 1.0, 0.0))
        generators = []

        for fold, axis in zip((2, 5, 3), ICOSAHEDRAL_AXES):
            generators.extend(_foldMatrices(fold, turn @ np.array(axis)))

        return generators + [INVERSION] if suffix == 'h' else generators

    return None


def _generatorsFromFile(path):
    """ The matrices a symmetry file declares, one per line it holds. """
    generators = []

    with open(path) as handle:
        for line in handle:
            line = line.strip()

            if not line or line[0] in ';#':
                continue

            match = AXIS_RE.match(line)

            if not match:
                logger.warning('hermes: line "%s" of %s is not a symmetry '
                               'generator and is skipped.', line, path)
                continue

            keyword, rest = match.group(1).lower(), match.group(2).split()

            if keyword == 'inversion':
                generators.append(INVERSION)
                continue

            numbers = [float(value) for value in rest]

            if keyword == 'rot_axis':
                if len(numbers) != 4:
                    raise ValueError('%s: a rot_axis needs a fold and an axis '
                                     'of three numbers' % path)
                generators.extend(_foldMatrices(int(numbers[0]), numbers[1:4]))
            elif len(numbers) != 3:
                raise ValueError('%s: a mirror_plane needs a normal of three '
                                 'numbers' % path)
            else:
                generators.append(mirrorMatrix(numbers))

    return generators


def _key(matrix):
    """ A hashable that two equal matrices share, however they got there. """
    return tuple(np.round(matrix, 6).ravel().tolist())


def closeGroup(generators, tolerance=CLOSING_TOLERANCE):
    """ The group generated by `generators`: them, their products, the identity.

    Breadth first over products, keeping a matrix when none kept already is the
    same rotation to within `tolerance`. Every generator of a point group has
    finite order, so the closure is finite and this stops; MAX_GROUP_ORDER stops
    it too, for a file of generators that does not describe a finite group - two
    rotations of incommensurable angles about the same axis generate infinitely
    many, which is a helix and not a point group.

    Comparing matrices with a tolerance, instead of by the exact equality of
    their rounded values, is what lets an axis be written in decimal: the 2 fold
    axis of T is at acos(1/sqrt(3)) from the 3 fold one, a number no source
    writes in full, and a rotation axis that is a millionth of a degree off
    makes the products of the two drift instead of coming back to the identity,
    which is a group of infinitely many matrices wearing the coat of twelve. The
    tolerance is far below the distance between two different rotations of any
    group understood here - the closest pair is 18 degrees apart, in C20 - and
    far above the drift of a product of a few rotations given to nine decimals.
    """
    elements = [IDENTITY]
    # the elements kept so far, as a (N,9) array: comparing a candidate against
    # all of them is then one subtraction, and a group of a hundred and twenty
    # matrices closes in a blink instead of in a couple of seconds
    kept = IDENTITY.ravel().reshape(1, -1).copy()
    frontier = [IDENTITY]

    while frontier:
        nxt, nxtFlat = [], []

        for element in frontier:
            for generator in generators:
                candidate = (generator @ element).ravel()

                if np.abs(candidate - kept).max(axis=1).min() <= tolerance:
                    continue

                if len(elements) >= MAX_GROUP_ORDER:
                    raise ValueError('the symmetry does not close in %d '
                                     'matrices: it is not a finite point '
                                     'group' % MAX_GROUP_ORDER)
                # added to what is kept before the next candidate is looked at:
                # two products of this round may be the same rotation, and one
                # of them has to notice
                kept = np.vstack([kept, candidate])
                elements.append(candidate.reshape(3, 3))
                nxt.append(candidate.reshape(3, 3))
                nxtFlat.append(candidate)

        frontier = nxt

    # the identity first, the rest in an order that does not depend on the
    # dictionary nor on the run: two symmetrizations of the same group add the
    # same matrices in the same order
    rest = sorted((element for element in elements if element is not IDENTITY),
                  key=_key)

    return np.array([IDENTITY] + rest, dtype=np.float64)


def pointGroup(spec):
    """ The point group of `spec` as an (N,3,3) array, the identity first.

    The whole group, not its generators: see the module docstring for why the
    difference is not cosmetic.

    A group asked for by name is kept for the rest of the process - a protocol
    that makes many masks of the same symmetry would otherwise re-close the same
    group many times - and a group asked for by a file is read again every time,
    because the file is the user's to change and the time a filesystem says it
    was written is not a promise about its content.
    """
    text = str(spec or '').strip()

    if os.path.exists(text):
        return closeGroup(generatorsOf(spec))

    key = ('name', text.lower())

    if key not in _groupCache:
        _groupCache[key] = closeGroup(generatorsOf(spec))

    return _groupCache[key]


def groupOrder(spec):
    """ How many matrices the group of `spec` has (1 for c1, 60 for i). """
    return len(pointGroup(spec))


def isSymmetryGroup(spec):
    """ Whether `spec` names a group this module can build, or is such a file. """
    try:
        generatorsOf(spec)
    except ValueError:
        return False

    return True


def hasMirrors(spec):
    """ Whether the group reflects (det -1) as well as rotates.

    A mask of a chiral object has no mirrors in it, and imposing a group that
    has them on it produces the object and its mirror image at once.
    """
    matrices = pointGroup(spec)

    return bool(np.any(np.linalg.det(matrices) < 0.0))


def _indexSpace(matrix):
    """ A matrix acting on (x,y,z) written for the indices of an array (z,y,x).

    numpy indexes a volume as [z,y,x] while a rotation is written for (x,y,z);
    reversing rows and columns is the change of basis between the two, and it is
    its own inverse, so the same call serves both ways.
    """
    return np.asarray(matrix, dtype=np.float64)[::-1, ::-1]


def symmetrizeVolume(volume, spec, center=None, interpolation=1, crop=True):
    """ `volume` averaged over the point group of `spec`, about `center`.

    The average of a volume over a group is the nearest volume that has that
    symmetry: it is invariant under every matrix of the group, and averaging it
    again changes nothing. Each matrix is applied as a resampling of the volume
    about the centre, and the results are added and divided by the number of
    matrices - so a binary mask comes out grey at the edges, where the rotated
    copies of it do not quite overlap, which is what `maskops.binarize` is for.

    `center` is in (x, y, z) and in pixels, as the protocols give it, and
    defaults to the centre of the array. `interpolation` is the order of the
    resampling: 1 for a mask, whose edges should not ring, 3 for a map.

    With `crop` the averaging is done in the smallest cube around the centre
    that contains the volume and its images, which for a mask inside a large box
    is the difference between 60 resamplings of the box and 60 of the particle.
    It is exact: a point outside that cube is farther from the centre than
    anything that is not zero, and a rotation preserves distance, so every term
    of the average would read a zero there.
    """
    from scipy.ndimage import affine_transform

    volume = np.asarray(volume, dtype=np.float64)

    if volume.ndim != 3:
        raise ValueError('symmetrizeVolume works on a volume, %d dimensions '
                         'given' % volume.ndim)

    matrices = pointGroup(spec)

    if len(matrices) == 1:  # c1: the group is the identity, the volume is alone
        return volume.copy()

    # the centre in index coordinates, which are (z,y,x)
    centre = (np.array([(size - 1) / 2.0 for size in volume.shape])
              if center is None
              else np.asarray(center, dtype=np.float64)[::-1].copy())

    window, origin = _supportCube(volume, centre) if crop else (None, None)
    work = volume if window is None else volume[window]
    middle = centre if window is None else centre - origin

    total = np.zeros(work.shape, dtype=np.float64)

    for matrix in matrices:
        # out[i] = in[A i + o] with A the inverse of the rotation: an orthogonal
        # matrix is inverted by transposing it, which covers the mirrors too
        inverse = _indexSpace(matrix).T
        total += affine_transform(work, matrix=inverse,
                                  offset=middle - inverse @ middle,
                                  order=interpolation, mode='constant', cval=0.0)

    total /= len(matrices)

    if window is None:
        return total

    symmetric = np.zeros(volume.shape, dtype=np.float64)
    symmetric[window] = total

    return symmetric


def _supportCube(volume, centre, margin=1.0):
    """ The cube around `centre` that the content of `volume` and its rotated copies can occupy.

    Its half side is the distance from the centre to the farthest non zero
    voxel, and that distance is all that is needed: a rotation keeps distances,
    so a point beyond it can only be reached from a point beyond it, and nothing
    beyond it is non zero. The bounding box of the support is found by reducing
    the volume along each axis, never by listing its voxels, because a volume
    that happens to be full of non zeros must not cost an array of coordinates
    as big as itself.

    None when the cube is the whole array, which is when cropping would copy the
    volume for nothing.
    """
    support = volume != 0.0

    if not support.any():
        return None, None

    limits = []

    for axis in range(3):
        others = tuple(other for other in range(3) if other != axis)
        along = np.flatnonzero(support.any(axis=others))
        limits.append((along[0], along[-1]))

    corners = np.stack(np.meshgrid(*limits), axis=0).reshape(3, -1).T
    radius = float(np.max(np.linalg.norm(corners - centre, axis=1))) + margin

    window, origin = [], []

    for size, middle in zip(volume.shape, centre):
        start = max(0, int(np.floor(middle - radius)))
        stop = min(size, int(np.ceil(middle + radius)) + 1)

        if stop - start >= size:
            return None, None

        window.append(slice(start, stop))
        origin.append(start)

    return tuple(window), np.array(origin, dtype=np.float64)
