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
""" Alignment of a movie, on the GPU.

 The algorithm is the one MotionCor3 implements, restated in array operations:
 the same grids, the same filters, the same stopping rule. That is a deliberate
 constraint rather than a lack of imagination. Motion correction is a solved
 problem whose answer is a set of shifts people trust their reconstructions to,
 and a new implementation is only usable while it agrees with the one everybody
 has already validated against. Where the two must differ - because a block of
 movies is one JAX program instead of one process per movie - is said so here.

 Three grids are involved, and mixing them up is the classic way to be wrong by a
 factor of two:

     raw      the frames as the detector wrote them (3710 x 3838, say)
     xcf      the raw frames Fourier-cropped down to about XCF_TARGET px
              (2048 x 2118). The alignment happens HERE, and what it measures is
              in the px of this grid.
     out      the raw frames Fourier-cropped by binFactor (1854 x 1918). The
              micrograph the protocol publishes is a sum on THIS grid.

 The shifts a caller gets back are in raw px, which is what a MovieAlignment
 stores and what correcting a frame needs; `Plane.binFrom` converts between the
 alignment grid and raw, and the output grid is simply raw over binFactor.

 Nothing here reads a movie. The caller Fourier transforms the frames once and
 hands `alignMovie` the transform cropped onto the alignment grid, because the
 cropping is where the memory is saved: the raw transform of a movie is 2.9 GB
 and the two grids it is cropped to together are 1.6 GB, and a program that holds
 the first of those cannot hold a second movie in flight.
"""
import logging
from dataclasses import dataclass, replace
from functools import partial
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

logger = logging.getLogger('hermes')

#: the alignment grid is the raw frames binned down to about this
XCF_TARGET = 2048
#: size in px of the correlation window the peak is searched in
SEA_SIZE = 128
#: the B factor of the correlation filter: where it starts, its step, its floor
B_FACTOR_DEFAULT = 500.0
B_FACTOR_STEP = 2.0
B_FACTOR_FLOOR = 20.0
#: a frame whose shift jumps by more than this from BOTH neighbours is a spike
DESPIKE_JUMP_TOL = 5.0
#: the same question at the two ends, where there is one neighbour and a wider
#: tolerance, since a real fast start has nobody on one side to agree with
DESPIKE_EDGE_TOL = 10.0
#: weights of the two passes of smoothing the trajectory ends with
SMOOTH_WEIGHT_DESPIKED = 0.5
#: frames per chunk of the two passes over the stack: a chunk is a few frames'
#: worth of transform and of correlation, sized to leave the device room
CHUNK_SIZE = 8


@dataclass(frozen=True)
class MotionParams:
    """ What a run of the alignment is configured with.

    The names follow the Scipion protocol's parameters and not the binary's
    flags, because the protocol is what fills them in. The defaults are the
    binary's own for the flags Scipion leaves alone.
    """
    pixelSize: float = 1.0
    #: the output micrograph is the movie binned by this
    binFactor: float = 1.0
    #: convergence, in raw px: an iteration whose largest shift is below this
    #: (and which is not the first) ends the loop
    tolerance: float = 0.2
    iterations: int = 15
    bFactor: float = B_FACTOR_DEFAULT
    phaseOnly: bool = False
    #: frames per group, for the global and for the patch alignment
    group: int = 1
    groupLocal: int = 4
    #: patch grid; anything with a 1 in it means "no patch alignment"
    patches: Tuple[int, int] = (0, 0)
    patchOverlap: int = 0
    #: 1-based first frame thrown away, frames kept from the end (0 = all)
    throw: int = 0
    truncate: int = 0
    #: the frame the shifts are relative to, -1 for the central one
    frameRef: int = -1
    #: anisotropic magnification of the final sum (MotionCor3 -Mag); equal
    #: major and minor scale factors leave the image untouched
    magMaj: float = 1.0
    magMin: float = 1.0
    magAng: float = 0.0
    #: write the sums of the odd and the even frames as well (MotionCor3
    #: -SplitSum): the frames are aligned once, only the summing splits
    splitEvenOdd: bool = False
    #: beam dose per frame (e/A^2) and the voltage (kV): with both (and a
    #: pixel size) the sum is dose weighted, MotionCor3's -FmDose and -kV
    dosePerFrame: float = 0.0
    kV: float = 0.0
    #: post-acquisition super resolution (Burton-Smith & Murata, IUCrJ 2026):
    #: every frame is pixel-doubled by nearest-neighbour replication by this
    #: factor before the alignment, the working pixel is this many times
    #: smaller, and the sum lands on the finer grid. 1 leaves the grid alone.
    superResolution: int = 1

    @property
    def hasPatches(self) -> bool:
        return self.patches[0] > 1 and self.patches[1] > 1


@dataclass(frozen=True)
class Plane:
    """ A Fourier working grid, named by its real size.

    MotionCor3 sizes its buffers from the complex width, which is why the rules
    below round the way they do: the y extent of a cropped grid is forced even
    (`n / 2 * 2` in integer C) because the code that computes it thinks in complex
    rows and not in image rows. Reproducing that is the difference between a
    shift that agrees to 0.01 px and one that agrees to 0.5.
    """
    ny: int
    nx: int

    @classmethod
    def fromShape(cls, shape) -> 'Plane':
        """ A plane from a (ny, nx) pair, or itself if it already is one. """
        if isinstance(shape, Plane):
            return shape

        return cls(int(shape[0]), int(shape[1]))

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.ny, self.nx)

    @classmethod
    def binned(cls, shape: Sequence[int], binFactor: float) -> 'Plane':
        """ The grid of the movie binned by `binFactor` (the output grid). """
        ny, nx = cls.fromShape(shape).shape

        return cls(int(ny / binFactor) // 2 * 2, int(nx / binFactor) // 2 * 2)

    @classmethod
    def xcf(cls, shape: Sequence[int], target: int = XCF_TARGET) -> 'Plane':
        """ The grid the alignment runs on: `shape` down to about `target`.

        One bin factor for both axes (the smaller of the two that would reach
        `target`, so the bigger axis lands on it and the smaller one stays
        bigger), never below 1 - the alignment grid is allowed to be a crop of the
        movie but never an interpolation of it.
        """
        ny, nx = cls.fromShape(shape).shape
        fBin = max(min(ny / float(target), nx / float(target)), 1.0)

        return cls(int(ny / fBin + 0.5) // 2 * 2, int(nx / fBin + 0.5))

    @property
    def cmp(self) -> Tuple[int, int]:
        """ Shape of the packed rfft of an image of this plane. """
        return (self.ny, self.nx // 2 + 1)

    def binFrom(self, other: 'Plane') -> Tuple[float, float]:
        """ (x, y) px of `other` per px of this plane. """
        return (float(other.nx // 2) / (self.nx // 2),
                float(other.ny) / self.ny)


# --------------------------------------------------------------------- Fourier
def _resizeIndices(outN: int, inN: int) -> Tuple[np.ndarray, np.ndarray]:
    """ Where every frequency of an out-sized grid lives in an in-sized one.

    Cropping a Fourier transform is not slicing its first rows: the negative
    frequencies sit at the END of the axis, so a crop keeps the low positive rows
    and the low negative ones and throws the middle away. The two halves are not
    symmetric - the positive side keeps row `inN / 2` itself, the negative side
    stops one short of it - because that is how the kernel being matched is
    written, and the asymmetry is what puts the cropped image back exactly on
    grid.
    """
    k = np.arange(outN)
    # signed frequency of each output row
    q = np.where(k <= outN // 2, k, k - outN)
    keep = np.where(q >= 0, q <= inN // 2, q > -(inN // 2))
    src = np.where(q >= 0, q, inN + q)

    return src.astype(np.int64), keep


def cropFft(fft: jnp.ndarray, plane: Plane) -> jnp.ndarray:
    """ (n, ny, cmpX) transform cropped (or zero padded) onto `plane`.

    The two axes are treated differently and that is not an oversight. The rows
    are a full transform axis, negatives at the end, so a crop of them is the
    fold `_resizeIndices` describes. The columns are the PACKED half of a real
    transform: they run from 0 up to the Nyquist and stop, there is no negative
    half hiding at the end of them. Folding them anyway - which is what doing to
    the columns what the rows need does - puts the highest frequencies of the
    movie where its lowest ones belong, and a mirrored spectrum is a mirrored
    image: the shifts come back with the wrong sign on that axis and the wrong
    answer everywhere else, which is a hard thing to notice from the outside.
    """
    inNy, inCmpX = fft.shape[-2:]
    outNy, outCmpX = plane.cmp
    rowSrc, rowKeep = _resizeIndices(outNy, inNy)
    col = np.arange(outCmpX)
    colKeep = col < inCmpX
    colSrc = np.minimum(col, inCmpX - 1)
    out = jnp.take(fft, np.where(rowKeep, rowSrc, 0), axis=-2)
    out = jnp.where(rowKeep[None, :, None], out, 0.0)
    out = jnp.take(out, colSrc, axis=-1)
    out = jnp.where(colKeep[None, None, :], out, 0.0)

    return out.astype(np.complex64, copy=False)


@partial(jax.jit, static_argnames=('planes',))
def _fftAndCrop(frames: jnp.ndarray,
                planes: Tuple['Plane', ...]) -> Tuple[jnp.ndarray, ...]:
    fft = jnp.fft.rfft2(frames)

    return tuple(cropFft(fft, plane) for plane in planes)


def fftAndCrop(frames: jnp.ndarray,
               *planes: 'Plane') -> Tuple[jnp.ndarray, ...]:
    """ The transform of `frames`, cropped onto each of `planes` at once.

    This is what reading a chunk of movie costs on the GPU, and it is one jit for
    a memory reason. Transforming and cropping as separate calls leaves the full
    transform - 489 MB for a chunk of nine frames - alive as its own buffer next
    to every crop's intermediates, and a 6 GB card spends the whole movie at its
    allocator's ceiling, which is where the next cuFFT plan kills the process.
    Inside one computation XLA sees that the transform dies the moment both
    crops are made, and reuses its buffer for the next chunk instead.
    """
    return _fftAndCrop(frames, tuple(planes))


# The frequency grids of a plane depend only on its size, and a run aligns many
# movies of the same size: build each grid once and share it across the batch.
_FREQS: Dict[Tuple[int, int], 'Frequencies'] = {}


@dataclass(frozen=True)
class Frequencies:
    """ The frequency axes of a plane, in the two forms the kernels need.

    `ky` is folded (rows above the middle count backwards), which is what a phase
    ramp and the B filter want, because a physical frequency is what they mean.
    `kyRaw` is the row index as it is stored, which is what the sign flip that
    centres the correlation peak wants, because that one is a parity trick and
    not a frequency.
    """
    plane: Plane
    kx: np.ndarray
    ky: np.ndarray
    kyRaw: np.ndarray
    k2: np.ndarray
    origin: np.ndarray

    @classmethod
    def of(cls, plane) -> 'Frequencies':
        # Cached by size: the grids are the same for every movie of the same
        # shape, and a batch of movies is exactly that.
        plane = Plane.fromShape(plane) if not isinstance(plane, Plane) else plane
        key = (plane.ny, plane.nx)
        hit = _FREQS.get(key)

        if hit is None:
            # numpy, and kept numpy in the cache: `of` runs inside the jitted
            # iteration too, and a cache that held tracers would hand the next
            # trace a value that died with the first one. Numpy grids are
            # constants to XLA, which is exactly what they are.
            cmpY, cmpX = plane.cmp
            kx = np.arange(cmpX, dtype=np.float32)[None, :]
            kyRaw = np.arange(cmpY, dtype=np.float32)[:, None]
            ky = np.where(kyRaw > cmpY // 2, kyRaw - cmpY, kyRaw).astype(np.float32)
            # (-1)^(kx + row): the parity flip that centres the correlation peak.
            # It depends only on the stored indices, so it lives with the grids.
            parity = (kx + kyRaw).astype(np.int32)
            origin = np.where(parity % 2 == 0, 1.0, -1.0).astype(np.float32)
            hit = cls(plane=plane, kx=kx, ky=ky, kyRaw=kyRaw,
                      k2=kx * kx + ky * ky, origin=origin)
            _FREQS[key] = hit

        return hit

    def ramp(self, shifts: jnp.ndarray) -> jnp.ndarray:
        """ exp(-2i pi (kx sx / nx + ky sy / ny)) for each (sx, sy) of `shifts`.

        Multiplying the transform of a frame by this moves its content by
        -(sx, sy): a frame whose content has drifted by `shifts` is put back where
        it belongs. Built separably - exp(ia+ib) = exp(ia)exp(ib) - so the
        exponential is taken once per axis (n x (nx/2 + ny) of them) and broadcast
        to the full grid by a multiply, not computed on the full grid.
        """
        shifts = jnp.atleast_2d(jnp.asarray(shifts, dtype=jnp.float32))
        nx, ny = float(self.plane.nx), float(self.plane.ny)
        expx = jnp.exp(-2.0j * np.pi * self.kx[None]
                       * shifts[:, 0][:, None, None] / nx)
        expy = jnp.exp(-2.0j * np.pi * self.ky[None]
                       * shifts[:, 1][:, None, None] / ny)

        return expx * expy

    def bFilter(self, bFactor: float, phaseOnly: bool = False) -> jnp.ndarray:
        """ The low pass the correlation is multiplied by, with DC set to zero.

        The odd denominator is the binary's: one B factor is shared by both axes,
        so the squared frequency is normalised by the area of the transform with
        one axis counted in complex columns. Keeping it exactly means the same B
        blurs the same physical resolution on the same movie in both programs,
        which is what makes the iteration counts comparable.
        """
        cmpY, cmpX = self.plane.cmp
        filt = jnp.exp(-0.25 * bFactor * self.k2 / ((cmpX - 1) * cmpY))

        if phaseOnly:
            filt = filt / (jnp.abs(filt) + 1e-20)
        # the DC term is not filtered, it is removed: a dose-saturated stack has a
        # pedestal there that would otherwise be the tallest thing in the image
        # and every frame would align to the exposure and not to the specimen.
        filt = filt.at[0, 0].set(0.0)

        return filt

    def centerOrigin(self) -> jnp.ndarray:
        """ (-1)^(kx + row): moves the peak of the correlation to the middle.

        A cross-correlation has its (wrap-around) peak at index 0, where a maximum
        search cannot refine it and a window search cannot find it. Flipping the
        sign of every other frequency translates it by half the image instead, so
        the search can be a window in the middle. Built once with the grids.
        """
        return self.origin


# ------------------------------------------------------------------ peak search
def peakShifts(seas: jnp.ndarray) -> jnp.ndarray:
    """ The shift of each correlation window of `seas` (n, seaY, seaX).

    Integer maximum, then a parabola through the three samples either side, per
    axis. Two details are load bearing: a correction bigger than one px is thrown
    away rather than trusted, because a parabola fitted across a peak the window
    only half contains says nothing about where the peak is; and the maximum is
    pulled off the border before the fit, which needs both neighbours.
    """
    seas = jnp.asarray(seas)
    n, seaY, seaX = seas.shape
    peak = jnp.argmax(seas.reshape(n, -1), axis=1)
    iy, ix = peak // seaX, peak % seaX
    iy = jnp.clip(iy, 1, seaY - 2)
    ix = jnp.clip(ix, 1, seaX - 2)
    r = jnp.arange(n)
    f0 = seas[r, iy, ix]
    fx1, fx2 = seas[r, iy, ix + 1], seas[r, iy, ix - 1]
    fy1, fy2 = seas[r, iy + 1, ix], seas[r, iy - 1, ix]
    # -b / 2a is the vertex of the parabola through the three samples. The sign
    # is the whole point: with +b/2a the sub-pixel correction is mirrored about
    # the integer peak, which costs at most one px per measurement - small
    # enough to hide inside the agreement on a real movie, large enough to make
    # the iteration oscillate instead of converge on clean synthetic ones.
    ax, bx = 0.5 * (fx1 + fx2) - f0, 0.5 * (fx1 - fx2)
    ay, by = 0.5 * (fy1 + fy2) - f0, 0.5 * (fy1 - fy2)
    dx = -bx / (2 * ax + 1e-30)
    dy = -by / (2 * ay + 1e-30)
    dx = jnp.where(jnp.abs(dx) > 1, 0.0, dx)
    dy = jnp.where(jnp.abs(dy) > 1, 0.0, dy)

    return jnp.stack([ix + dx - seaX // 2, iy + dy - seaY // 2], axis=-1)


# ---------------------------------------------------------------------- groups
def frameGroups(numFrames: int, binZ: int) -> List[Tuple[int, int]]:
    """ (start, size) of each alignment group, frames counted from the first kept.

    A group is a run of frames aligned as one: its sum is matched against the sum
    of everything else, so the shift it is given is the shift of that moment of
    the exposure. `binZ` is the number of frames per group - and with binZ = 1,
    which is what the global alignment runs with, every frame is a group of one
    and each frame is measured against the other 49. That is why "-Group 1" does
    not mean "one group", and why the reference of a group must have the group's
    own light taken out of it: a frame aligned against a sum that contains it is
    aligned against itself, and stays wherever the noise left it.
    """
    groups = []
    frame = 0

    while frame < numFrames:
        start = frame
        raw = 0

        while True:
            raw += 1
            frame += 1
            if frame >= numFrames or raw >= binZ:
                break

        groups.append((start, frame - start))

    return groups


# ---------------------------------------------------------------- post-process
def truncateDecimals(shifts: jnp.ndarray, decimals: int = 2) -> jnp.ndarray:
    """ Cut the trajectory off at `decimals`, towards zero and not nearest.

    The reference does this between the global alignment and everything that
    follows it, so the micrograph is built from shifts that are 0.01 px coarser
    than the ones that were measured. It is worth reproducing for exactly one
    reason: it is what makes two runs of the same movie agree with each other,
    and a difference of a hundredth of a pixel that appears only in the last
    decimal is the kind of thing that costs a day to find if it is not written
    down.
    """
    scale = 10.0 ** decimals

    return jnp.sign(shifts) * jnp.floor(jnp.abs(shifts) * scale) / scale


def makeRelative(shifts: jnp.ndarray, ref: Optional[int] = None) -> jnp.ndarray:
    """ Re-anchor the trajectory on one frame, the central one by default.

    The alignment measures every frame against the sum of all of them, which
    fixes the shape of the trajectory but not its position: adding a constant to
    every shift leaves every cross-correlation exactly as it was. The reference
    resolves that by putting the central frame at zero, and so do we, because the
    position is not free - it is where the corrected micrograph ends up sitting,
    and half a pixel of unexplained translation in a micrograph is a bug someone
    will spend a week on.
    """
    shifts = jnp.asarray(shifts)
    ref = shifts.shape[0] // 2 if ref is None else ref

    return shifts - shifts[ref]


def smoothShifts(shifts: jnp.ndarray, weight: float) -> jnp.ndarray:
    """ w * shift + (1 - w) / 2 * (the two neighbours), the ends left alone.

    A shift trajectory is smooth in reality and noisy in measurement, and this is
    the whole of that assumption: every frame is pulled towards the average of its
    neighbours. The ends are not touched because they have one neighbour, and
    averaging with it would shorten the drift the movie actually has.
    """
    shifts = jnp.asarray(shifts)

    if weight >= 1 or shifts.shape[0] < 3:
        return shifts
    w2 = 0.5 * (1.0 - weight)

    return shifts.at[1:-1].set(weight * shifts[1:-1] + w2 * (shifts[:-2] + shifts[2:]))


def despikeShifts(shifts: jnp.ndarray,
                  jumpTol: float = DESPIKE_JUMP_TOL,
                  edgeTol: float = DESPIKE_EDGE_TOL) -> jnp.ndarray:
    """ Remove the frames whose shift cannot be true.

    Two passes, each of them a claim about what a specimen can do. A frame that
    disagrees with BOTH neighbours by more than `jumpTol` is a measurement that
    failed - an ice crystal crossed the field, the correlation found the wrong
    peak - and is replaced by the midpoint of its neighbours. A frame at either
    end has only one neighbour to disagree with, so it is judged against a straight
    extrapolation of the start (or the end) of the trajectory instead, and with a
    wider tolerance. Both replacements happen only when the suspect frame is the
    larger of the two, so a genuine fast beginning is kept and a wild one is not.

    The reference does one more pass, a spline through the whole trajectory with
    knots every 15 frames, replacing anything more than 3 px off it. It catches a
    slow drift measured wrong, which the two passes above do not see, and it is
    the one part of this file that is deliberately not a copy: a spline basis is a
    dependency of its own, and on a trajectory as smooth as a good movie's it
    changes nothing.
    """
    shifts = jnp.asarray(shifts, dtype=jnp.float32)
    out = shifts.copy()

    if out.shape[0] < 3:
        return out
    prev, nxt = out[:-2], out[2:]

    for axis in range(2):
        mid = 0.5 * (prev[:, axis] + nxt[:, axis])
        bad = (jnp.abs(out[1:-1, axis] - prev[:, axis]) >= jumpTol) & \
              (jnp.abs(out[1:-1, axis] - nxt[:, axis]) >= jumpTol)
        out = out.at[1:-1, axis].set(jnp.where(bad, mid, out[1:-1, axis]))
    # the ends, against the straight line the trajectory was on
    out = out.at[0].set(jnp.where(
        (jnp.abs(out[0] - out[1]) > edgeTol) & (jnp.abs(out[0]) > jnp.abs(out[1])),
        2.0 * out[1] - out[2], out[0]))
    out = out.at[-1].set(jnp.where(
        (jnp.abs(out[-1] - out[-2]) > edgeTol) & (jnp.abs(out[-1]) > jnp.abs(out[-2])),
        2.0 * out[-2] - out[-3], out[-1]))

    return out


# ------------------------------------------------------------------- alignment
def _chunks(n: int, size: int) -> List[slice]:
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def _groupMembers(groups: Sequence[Tuple[int, int]]) -> np.ndarray:
    """ Frame index of each member of each group, in group order. """
    return np.concatenate([np.arange(start, start + size)
                           for start, size in groups]).astype(np.int64)


@partial(jax.jit, static_argnums=(2, 4, 5, 6))
def _alignOneIteration(fft: jnp.ndarray,
                       shifts: jnp.ndarray,
                       shape: Tuple[int, int],
                       bFactor: float,
                       phaseOnly: bool,
                       binZ: int,
                       chunkSize: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """ One iteration of the alignment, as a single compiled program.

    The whole iteration - the reference sum, every group's correlation, and every
    peak search - is built as one traced function and jitted, so the GPU runs it
    as a handful of kernels instead of a few hundred. That is the difference
    between a card that is busy and one that is waiting on Python: the arithmetic
    was never the slow part, the ~300 dispatches between the arithmetic were.

    Only `bFactor` is a runtime argument. The plane, the grouping and the chunk
    size are static, which is what lets the frequency grids be baked into the
    program and the chunk loops be unrolled at trace time - and it means one
    compiled program serves every iteration of every movie of the same shape,
    which is what a batch of movies of one size is.

    The two passes are the same as before (see alignStack); the chunking is kept
    so that peak memory stays bounded by a few frames' worth of transform and not
    the whole stack, which on a 6 GB card is the difference between running and
    a core dump.
    """
    plane = Plane.fromShape(shape)
    freqs = Frequencies.of(plane)
    n = fft.shape[0]
    groups = frameGroups(n, binZ)
    single = binZ == 1
    seaX = min(SEA_SIZE, plane.nx)
    seaY = min(SEA_SIZE, plane.ny)
    # the window is taken from the middle of the correlation, where the sign flip
    # put the peak
    y0 = (plane.ny - seaY) // 2
    x0 = (plane.nx - seaX) // 2

    # 1. the reference: everything, corrected by the current answer
    reference = jnp.zeros(plane.cmp, dtype=jnp.complex64)

    for part in _chunks(n, chunkSize):
        reference = reference + (fft[part] * freqs.ramp(-shifts[part])).sum(axis=0)

    # 2. every group, against that reference without itself
    found = jnp.zeros((n, 2), dtype=jnp.float32)
    groupPeaks = jnp.zeros((len(groups), 2), dtype=jnp.float32)
    filt = freqs.bFilter(bFactor, phaseOnly)
    origin = freqs.origin

    for part in _chunks(len(groups), chunkSize):
        chunk = groups[part]
        members = jnp.asarray(_groupMembers(chunk))
        # which group of this chunk each member belongs to
        owner = jnp.asarray(np.concatenate(
            [np.full(size, g, dtype=np.int64) for g, (_, size) in enumerate(chunk)]))
        moved = fft[members] * freqs.ramp(-shifts[members])

        if not single:
            # fold each group's frames onto one image
            folded = jnp.zeros((len(chunk),) + plane.cmp, dtype=moved.dtype)
            moved = folded.at[owner].add(moved)

        corr = jnp.fft.irfft2(moved * jnp.conj(reference[None] - moved)
                              * filt * origin, s=(plane.ny, plane.nx))
        peaks = peakShifts(corr[:, y0:y0 + seaY, x0:x0 + seaX])
        found = found.at[members].set(peaks[owner])
        groupPeaks = groupPeaks.at[part].add(peaks)

    return found, groupPeaks


def alignStack(fft: jnp.ndarray,
               plane: Plane,
               params: MotionParams,
               binZ: Optional[int] = None,
               tolerance: Optional[float] = None,
               chunkSize: int = CHUNK_SIZE) -> Tuple[jnp.ndarray, jnp.ndarray,
                                                     int, float]:
    """ The iterative alignment: per-frame shift, in px of `plane`.

    Each iteration asks the same question twice. First the whole stack is summed
    with the current best shifts, which is the reference picture - the movie as it
    would look if the current answer were right. Then every group is matched
    against that reference *minus its own light*, and the peak of the
    cross-correlation says how much further that group has to move. The B factor
    tightens by B_FACTOR_STEP every iteration, so the early iterations chase the
    drift and the last ones chase the detail, and the loop ends when the largest
    shift an iteration found is under the tolerance - never before the second
    iteration, because the first always finds everything.

    One iteration is `_alignOneIteration`, compiled once and run `iterations`
    times; the loop itself stays in Python because *when to stop* depends on the
    error the last iteration returned, which is data the compiled program cannot
    know while it is being built.

    The error is the largest shift found, as a distance and not per axis: a group
    that moved 0.3 px in x and 0.3 in y has not converged at a tolerance of 0.2
    however you read the axes.

    Returns (shift per frame, shift per group, iterations used, last error). The
    per-frame answer is what each group's shift was copied onto its frames with
    (the nearest thing a group can mean during the iteration, where the point is
    only to get the next reference picture roughly right); the per-group one is
    what the stage ends on, because a trajectory is finally read out against the
    *time* each group samples, and four frames averaged into a group sit at the
    middle of those four and not at their first.
    """
    n = fft.shape[0]
    binZ = params.group if binZ is None else binZ
    groups = frameGroups(n, binZ)
    tol = params.tolerance if tolerance is None else tolerance

    shifts = jnp.zeros((n, 2), dtype=jnp.float32)
    total = jnp.zeros((n, 2), dtype=jnp.float32)
    groupTotal = jnp.zeros((len(groups), 2), dtype=jnp.float32)
    bFactor = float(params.bFactor)
    error = 0.0
    iterations = 0

    for iteration in range(params.iterations):
        found, groupPeaks = _alignOneIteration(fft, shifts, (plane.ny, plane.nx),
                                               bFactor, params.phaseOnly, binZ,
                                               chunkSize)
        bFactor = max(B_FACTOR_FLOOR, bFactor - B_FACTOR_STEP)
        error = float(jnp.sqrt((found * found).sum(axis=1)).max())
        total = total + found
        shifts = shifts + found
        groupTotal = groupTotal + groupPeaks
        iterations += 1
        logger.debug('hermes alignment: iteration %2d  error %9.4f px  (tol '
                     '%.4f, B %.0f)', iterations, error, tol, bFactor)

        if error < tol and iteration > 0:
            break

    return total, groupTotal, iterations, error


def alignMovie(xcfFft: jnp.ndarray,
               rawShape: Sequence[int],
               params: MotionParams,
               chunkSize: int = CHUNK_SIZE) -> dict:
    """ The full-frame stage, end to end, for one movie.

    `xcfFft` is the transform of the frames cropped onto the alignment grid (see
    `Plane.xcf` and `cropFft`). The shifts come back in raw px, relative to the
    reference frame: the trajectory despiked, smoothed twice, converted off the
    alignment grid, cut off at two decimals and re-anchored, in that order, which
    is the order the reference does them in. Smoothing before scaling matters not
    at all (both are linear); despiking before scaling does, because a spike is
    judged against a tolerance in px and the two grids do not share a px.

    Returns the shifts, the same thing unreferenced, the reference frame, the
    iterations it took, the last error and the grid the measurement was made on.
    """
    raw = Plane.fromShape(rawShape)
    xcf = Plane.xcf(rawShape)
    binXcf = xcf.binFrom(raw)
    rawTraj, _, iterations, error = alignStack(
        xcfFft, xcf, params,
        # the tolerance is compared where the measurement happens, which is not
        # the unit the answer is given in
        tolerance=params.tolerance / max(binXcf), chunkSize=chunkSize)
    # `rawTraj` is the trajectory the iterative fit produced, frame by frame,
    # before it was made smooth. The smoothed answer is the drift model; the
    # two measures below are read off the difference between the two, so they
    # cost nothing but a couple of reductions over arrays already in hand.
    smooth = despikeShifts(rawTraj)
    smooth = smoothShifts(smooth, SMOOTH_WEIGHT_DESPIKED)
    # the second pass is wider the more frames were averaged into a group, because
    # a group of four is a smoother measurement and needs less smoothing
    smooth = smoothShifts(smooth, min(0.9, 0.3 + 0.1 * max(1, params.group)))
    binArr = jnp.array(binXcf, dtype=jnp.float32)
    ref = smooth.shape[0] // 2 if params.frameRef < 0 else params.frameRef - 1
    # Unmodelled motion: how far each frame sits from the smooth drift, in raw
    # px. A clean movie drifts smoothly and this is small; a contaminant, a dose
    # jump or a frame the model cannot fit shows up as a large spike here. This
    # is the number that separates a usable movie from a bad one.
    spike = (rawTraj - smooth) * binArr
    spikeRms = float(jnp.sqrt(jnp.mean(jnp.sum(spike * spike, axis=1))))
    # Total drift: how far the frames wander from the reference frame, in raw px.
    drift = (smooth - smooth[ref]) * binArr
    driftRms = float(jnp.sqrt(jnp.mean(jnp.sum(drift * drift, axis=1))))
    converged = bool(error < params.tolerance / max(binXcf))
    shifts = smooth * binArr

    return {'shifts': makeRelative(truncateDecimals(shifts), ref),
            'driftRms': driftRms, 'spikeRms': spikeRms, 'converged': converged,
            'absolute': shifts,
            # what the frames are actually moved by, on the grid the patch stage
            # will be cut from: untruncated, because the reference straightens the
            # stack with the shifts it measured and only afterwards cuts them off
            'xcfShifts': shifts / binArr,
            'ref': ref, 'iterations': iterations, 'error': error,
            'plane': xcf, 'binXcf': binXcf}


def correctMag(image, scaleMaj: float, scaleMin: float, angDeg: float):
    """ Anisotropic magnification: stretch the summed image and return it.

    This is what MotionCor3's -Mag <maj> <min> <ang> does, and like it it is
    applied to the final sum only - the alignment runs on the un-stretched
    frames. The image is stretched about its centre by scaleMaj/scaleMin along
    the axis at angDeg (degrees from the horizontal, counterclockwise as the
    movie is displayed). A no-op that returns None when the two scale factors
    agree, which is the default, so it costs nothing on a movie that does not
    ask for it.
    """
    import numpy as np
    from scipy import ndimage

    s = float(scaleMaj) / float(scaleMin)
    if abs(s - 1.0) < 1e-5:
        return None

    img = np.asarray(image, dtype=np.float32)
    ny, nx = img.shape
    # The axis of the stretch, in image index coordinates (row, col). The angle
    # is given in display coordinates (column right, row up); row index grows
    # downward, hence the sign on the row component.
    t = np.deg2rad(float(angDeg))
    axis = np.array([-np.sin(t), np.cos(t)])
    stretch = np.eye(2) + (s - 1.0) * np.outer(axis, axis)  # forward: out = S in
    centre = np.array([ny / 2.0, nx / 2.0])
    # affine_transform samples input[matrix @ out + offset], so matrix is the
    # inverse stretch about the centre.
    sInv = np.linalg.inv(stretch)
    out = ndimage.affine_transform(
        img, sInv, offset=centre - sInv @ centre,
        order=1, mode='constant', cval=0.0)

    return out


def _doseKvFactor(kV: float) -> float:
    """ MotionCor3's empirical kV scaling of the critical dose. """
    if kV >= 300:
        return 1.0
    if kV >= 200:
        return 0.002 * (kV - 200) + 0.8
    if kV >= 120:
        return 0.004375 * (kV - 120) + 0.45

    return 0.45


def doseWeights(frameIdx, nFrames: int, plane: Plane, rawShape: Sequence[int],
                pixelSize: float, dosePerFrame: float,
                kV: float) -> np.ndarray:
    """ Dose weighting of the Fourier frames, MotionCor3's -FmDose.

    Each frame is multiplied, per Fourier pixel, by
    exp(-0.5 * D_frame / D_crit(k)) - the Grant and Henderson critical dose
    law - so a late frame, more damaged by the beam, contributes less at high
    resolution, and the weights are normalised per frequency so the set of
    them has unit quadrature sum and the weighted sum keeps the noise of one
    unweighted frame. `frameIdx` is the 0-based index of each frame and
    `plane` a Fourier crop of the raw frames of `rawShape`, so a coefficient
    at column j carries j cycles of the RAW frame and its spatial frequency
    is j / (rawNx * pixelSize) 1/A.

    The accumulated dose is arithmetic in the frame index, so the normalising
    sum of the squares of the weights is a geometric series, computed, not
    accumulated. DC is unweighted, as the reference leaves it.
    """
    ny, nx = plane.ny, plane.nx
    rawNy, rawNx = rawShape
    cmpY, cmpX = plane.cmp
    kx = np.arange(cmpX, dtype=np.float64)[None, :] / (rawNx * pixelSize)
    kyRaw = np.arange(cmpY, dtype=np.float64)[:, None]
    ky = np.where(kyRaw > cmpY // 2, kyRaw - cmpY, kyRaw) / (rawNy * pixelSize)
    k = np.sqrt(kx * kx + ky * ky)
    dCrit = (0.24499 * np.power(k + 1e-12, -1.6649) + 2.8141
             ) * _doseKvFactor(kV)
    dCrit[0, 0] = np.inf
    a = dosePerFrame / dCrit
    # sum of exp(-a (i+1)) over the movie's frames: a geometric series. DC
    # carries a = 0, where the series sums to nFrames; the closed form would
    # divide 0 by 0 there, so its a is nudged to something tiny - its weight
    # is forced to one below anyway.
    aNorm = a.copy()
    aNorm[0, 0] = 1e-12
    norm = np.sqrt(np.exp(-aNorm) * (1.0 - np.exp(-aNorm * nFrames))
                   / (1.0 - np.exp(-aNorm)))
    dose = (np.asarray(frameIdx, dtype=np.float64) + 1.0) * dosePerFrame
    w = np.exp(-0.5 * dose[:, None, None] / dCrit[None, :, :]) / norm[None]
    w[..., 0, 0] = 1.0

    return w.astype(np.float32)


def doseWeightedStack(frames: jnp.ndarray, plane: Plane, rawShape: Sequence[int],
                      pixelSize: float, dosePerFrame: float,
                      kV: float) -> jnp.ndarray:
    """ The same frames, each one multiplied in Fourier by its dose weight.

    A weight is an amplitude in the spectrum and a shift is a phase, and the
    two commute, so weighting the straightened stack before the local sum
    gives the reference's weighted sum. One chunk at a time, as the memory
    allows; the arithmetic on the transform is float32 and the storage keeps
    the stack's own (half) precision.
    """
    n = frames.shape[0]
    out = []

    for part in _chunks(n, CHUNK_SIZE):
        w = doseWeights(np.arange(part.start, part.stop), n, plane, rawShape,
                        pixelSize, dosePerFrame, kV)
        moved = jnp.fft.irfft2(
            jnp.fft.rfft2(frames[part].astype(jnp.float32))
            * jnp.asarray(w), s=(plane.ny, plane.nx))

        out.append(moved.astype(frames.dtype))

    return jnp.concatenate(out)


def alignedSum(outFft: jnp.ndarray,
               shifts: jnp.ndarray,
               outShape: Sequence[int],
               rawShape: Sequence[int],
               scaling: str = 'mc3',
               chunkSize: int = CHUNK_SIZE,
               weights: Optional[jnp.ndarray] = None,
               split: bool = False):
    """ The corrected micrograph: the frames, moved back, and added.

    Cropping a transform and shifting it are both operations on the Fourier
    coefficients, so they commute: summing the frames on the output grid gives
    exactly the picture that summing them at full resolution and binning
    afterwards gives, for the band that grid carries, at a fraction of the memory.
    Hence `outFft` is expected to be cropped already and `outShape` to be much
    smaller than `rawShape`.

    `scaling` decides what the numbers in the image mean, and the two choices are
    not interchangeable:

        'mc3'  what MotionCor3 writes: the plain SUM of the frames, times the area
               ratio of the two grids, with the negatives clamped to zero. The
               area ratio is not a fudge - a Fourier crop keeps the DC coefficient
               and inverse-transforms it on the smaller grid, so the picture comes
               back with its mean scaled by the ratio of the two grid areas, and
               the reference's unnormalised inverse transform carries the same
               factor. The result is that its micrographs carry the exposure of
               the whole movie in units where a binned pixel is worth about a
               quarter of what a bin would make it. Anyone who compares intensities
               and not positions has to reproduce it, which is the entire reason
               it is the default here.
        'mean' the average frame: the same crop factor undone, divided by the
               number of frames, nothing clamped. The honest picture, and a
               different number.

    `weights`, when given, is the dose weight of every frame, on this grid, so
    the sum is the reference's dose-weighted one. `split` adds the sums of the
    odd and the even frames to the sum of all of them - the frames are aligned
    once, here, and only the adding splits, which is exactly what the reference
    does (0-based even index is the 1-based odd frame).
    """
    raw, out = Plane.fromShape(rawShape), Plane.fromShape(outShape)
    freqs = Frequencies.of(out)
    binFactor = jnp.array([raw.nx / float(out.nx), raw.ny / float(out.ny)],
                          dtype=jnp.float32)
    shifts = jnp.asarray(shifts, dtype=jnp.float32)
    total = jnp.zeros(out.cmp, dtype=jnp.complex64)
    totalOdd = totalEvn = None

    if split:
        totalOdd = jnp.zeros(out.cmp, dtype=jnp.complex64)
        totalEvn = jnp.zeros(out.cmp, dtype=jnp.complex64)

    for part in _chunks(outFft.shape[0], chunkSize):
        # a shift is a distance: on a coarser grid it is fewer pixels
        moved = outFft[part] * freqs.ramp(-shifts[part] / binFactor)

        if weights is not None:
            moved = moved * weights[part]

        total = total + moved.sum(axis=0)

        if split:
            # 0-based even index is the 1-based odd frame
            parity = (part.start + jnp.arange(part.stop - part.start)) % 2 == 0
            totalOdd = totalOdd + moved[parity].sum(axis=0)
            totalEvn = totalEvn + moved[~parity].sum(axis=0)

    def _finish(accum, count):
        image = jnp.fft.irfft2(accum, s=(out.ny, out.nx))
        # A Fourier crop keeps the DC coefficient and inverse-transforms it on
        # the smaller grid, so the picture comes back with its mean scaled by
        # the area ratio of the two grids - a crop is not a decimation, and the
        # unnormalised inverse of the reference does not fix it either. Both
        # scalings are on the right side of this: 'mc3' is what the reference
        # writes (the sum, times the same area ratio, negatives clamped), 'mean'
        # the honest average frame.
        area = (out.ny * out.nx) / float(raw.ny * raw.nx)
        image = image * area

        if scaling == 'mean':
            return image / count
        if scaling != 'mc3':
            raise ValueError('unknown scaling "%s", use "mc3" or "mean"'
                             % scaling)

        return jnp.maximum(image, 0.0)

    n = outFft.shape[0]

    if split:
        nOdd = (n + 1) // 2
        return (_finish(total, n), _finish(totalOdd, nOdd),
                _finish(totalEvn, n - nOdd))

    return _finish(total, n)


# --------------------------------------------------------------- patch stage
#: the B factor the patch stage starts at (-Bft's second value): the global stage
#: has already taken out the drift, so the patch stage can afford to look at finer
#: detail than it can
B_FACTOR_PATCH = 100.0
#: how fast a patch's influence dies with distance, on a radius measured in
#: fractions of the image. At 100, a patch is worth e^-1 twenty pixels from its
#: centre and nothing a hundred: the field is the nearest patch, with a seam.
PATCH_BLEND = 100.0
#: beyond this normalised radius a patch stops voting altogether
PATCH_CUT = 0.6
#: a patch is never called bad for disagreeing by less than this, in px
BAD_PATCH_FLOOR = 2.0


@dataclass(frozen=True)
class PatchGrid:
    """ The patch decomposition of a plane.

    A patch is `plane / patches`, rounded down to an even number of px on each
    axis (the same complex-array arithmetic that sizes every other grid here),
    and its nominal centre is the centre of the image cell it would occupy if the
    patches tiled the frame from its middle outward. The start is then truncated
    to an integer and pushed back inside the frame, and the centre the alignment
    actually uses is the centre of the patch WHERE IT LANDED and not where it was
    asked for - which matters because the blend between patches is measured from
    those centres, and a field built from the ideal ones while the pixels are cut
    from the clamped ones quietly disagrees at the two edges.
    """
    plane: Plane
    patches: Tuple[int, int]
    size: Tuple[int, int]
    starts: np.ndarray
    centres: np.ndarray

    @classmethod
    def of(cls, plane: Plane, patches: Sequence[int], overlap: int = 0
           ) -> 'PatchGrid':
        nx, ny = plane.nx, plane.ny
        # `overlap` is the percentage by which a patch overlaps its neighbour in
        # each dimension. MotionCor3 parses a third -Patch value for this and
        # ignores it, so this is a feature that program never shipped; here it
        # is real: the centres keep the tiling distance and the patch grows
        # around them, so coverage stays complete at any overlap and 0 gives
        # the non-overlapping grid back exactly.
        shrink = max(1.0 - overlap / 100.0, 0.1)
        patX = min(nx, int(nx // int(patches[0]) / shrink) // 2 * 2)
        patY = min(ny, int(ny // int(patches[1]) / shrink) // 2 * 2)
        starts, centres = [], []

        for j in range(int(patches[1])):
            startY = min(max(int((j + 0.5) * ny / patches[1] - patY / 2), 0),
                         ny - patY)

            for i in range(int(patches[0])):
                startX = min(max(int((i + 0.5) * nx / patches[0] - patX / 2), 0),
                             nx - patX)
                starts.append((startX, startY))
                centres.append((startX + patX // 2, startY + patY // 2))

        return cls(plane=plane, patches=(int(patches[0]), int(patches[1])),
                   size=(patY, patX), starts=np.array(starts),
                   centres=np.array(centres))


def interpGroups(groupShifts: jnp.ndarray, groups: Sequence[Tuple[int, int]],
                 numFrames: int) -> jnp.ndarray:
    """ Group shifts onto every frame, linearly in frame index.

    A group of four frames samples the middle of those four, so the trajectory
    between two groups is a straight line between their middles - and outside the
    first and last group's middles it stays flat, because there is nothing beyond
    them to interpolate against and inventing a slope would be inventing motion.
    """
    gs = np.asarray(groupShifts, dtype=np.float64)
    gc = np.array([start + (size - 1) / 2.0 for start, size in groups])
    frames = np.arange(numFrames, dtype=np.float64)
    out = np.stack([np.interp(frames, gc, gs[:, axis]) for axis in range(2)], axis=1)

    return jnp.asarray(out, dtype=jnp.float32)


def realStack(fft: jnp.ndarray, plane: Plane, shifts: Optional[jnp.ndarray] = None,
              chunkSize: int = CHUNK_SIZE,
              dtype=jnp.float16) -> jnp.ndarray:
    """ The frames themselves, each one moved back by its own shift.

    Kept in `dtype` (half precision by default): this is the largest array the
    patch stage holds for the whole movie, and halving it is the one place
    float16 pays - the GPU has no complex16, so the alignment transform cannot
    be halved, but the real stack can. The consumers (patchShifts, patchSum)
    cast the single patch or frame they transform back to float32, which jax's
    fft needs, so the storage is half and the arithmetic on the transform is
    full precision.
    """
    freqs = Frequencies.of(plane)
    out = []

    for part in _chunks(fft.shape[0], chunkSize):
        moved = fft[part] if shifts is None else fft[part] * freqs.ramp(-shifts[part])
        out.append(jnp.fft.irfft2(moved, s=(plane.ny, plane.nx)).astype(dtype))

    return jnp.concatenate(out)


def patchShifts(frames: jnp.ndarray, grid: PatchGrid, params: MotionParams,
                binXcf: Tuple[float, float],
                chunkSize: int = CHUNK_SIZE) -> jnp.ndarray:
    """ The residual shift of every patch of every frame, in px of `grid.plane`.

    The patches are cut out of a stack that the global stage has already
    straightened, so what is measured here is only what the single global shift
    could not account for: the part of the motion that is different at the two
    sides of the field, mostly the specimen bending under the beam. It is
    therefore a residual and never added to the global shifts afterwards - the
    frames it is measured on already carry them.

    One patch at a time, in turn, because that is what the memory allows and what
    the reference does too: a patch is small, and the whole of a stack of them is
    two gigabytes nobody needs.
    """
    n = frames.shape[0]
    groups = frameGroups(n, params.groupLocal)
    plane = Plane(grid.size[0], grid.size[1])
    out = np.empty((n, len(grid.starts), 2), dtype=np.float32)
    patchParams = replace(params, bFactor=B_FACTOR_PATCH)

    for p, (startX, startY) in enumerate(grid.starts):
        # the stack is stored in half precision to halve its memory; the one
        # patch being transformed is small, and jax's fft wants float32
        block = frames[:, startY:startY + grid.size[0], startX:startX + grid.size[1]]
        block = block.astype(jnp.float32)
        _, groupTotal, iterations, error = alignStack(
            jnp.fft.rfft2(block), plane, patchParams, binZ=params.groupLocal,
            # the patch grid is the alignment grid, so the tolerance needs no
            # conversion - binXcf is here to say that out loud
            tolerance=params.tolerance / max(binXcf), chunkSize=chunkSize)
        perFrame = interpGroups(groupTotal, groups, n)
        perFrame = despikeShifts(perFrame)
        perFrame = smoothShifts(perFrame, SMOOTH_WEIGHT_DESPIKED)
        perFrame = smoothShifts(perFrame,
                                min(0.9, 0.3 + 0.1 * max(1, params.groupLocal)))
        out[:, p] = np.asarray(perFrame)
        logger.debug('hermes patch %d: %d iterations, last error %.4f px',
                     p + 1, iterations, error)

    return jnp.asarray(out)


def relativePatchShifts(shifts: jnp.ndarray) -> jnp.ndarray:
    """ Anchor the patch field on the frame that needs the least explaining.

    The global stage anchors on the middle frame, which is a safe guess about
    nothing in particular. Here the choice is made from the measurements: the frame
    whose patches have the smallest average displacement, and among equals the
    smoothest, is taken as the one that is already where it belongs. That is a
    better anchor precisely because a bad frame is one whose patches disagree with
    everything, and this picks a frame that is not that.
    """
    shifts = jnp.asarray(shifts)
    magnitude = jnp.sqrt((shifts * shifts).sum(axis=2))
    score = magnitude.mean(axis=1) + magnitude.std(axis=1)

    return shifts - shifts[jnp.argmin(score)]


def badPatches(shifts: jnp.ndarray, grid: PatchGrid, floor: float = BAD_PATCH_FLOOR,
               decay: float = PATCH_BLEND) -> jnp.ndarray:
    """ Which of each frame's patch measurements to throw away.

    A patch that has found a large shift while all its neighbours have found small
    ones has not found the specimen. Each patch is compared against the neighbours
    around it - weighted by the same `exp(-decay * r)` on the same normalised
    radius that blends the field, so a patch is judged against the patches that
    actually contribute to the same piece of image - and is rejected when its own
    displacement is larger than their typical one. The floor is what stops a
    perfectly still frame, whose neighbours are all near zero, from condemning the
    one patch that measured a real two tenths of a pixel.
    """
    shifts = np.asarray(shifts, dtype=np.float64)
    centre = np.asarray(grid.centres, dtype=np.float64)
    w, h = float(grid.plane.nx), float(grid.plane.ny)
    dx = (centre[:, 0][:, None] - centre[:, 0][None, :]) / w
    dy = (centre[:, 1][:, None] - centre[:, 1][None, :]) / h
    weight = np.exp(-decay * np.sqrt(dx * dx + dy * dy))
    np.fill_diagonal(weight, 0.0)
    total = weight.sum(axis=1)
    total[total <= 0] = 1.0

    bad = np.zeros(shifts.shape[:2], dtype=bool)

    for f in range(shifts.shape[0]):
        power = (shifts[f] ** 2).sum(axis=1)
        local = np.sqrt(np.maximum((weight @ power) / total, floor ** 2))
        bad[f] = power > local ** 2

    return bad


@partial(jax.jit, static_argnames=('plane', 'out'))
def _patchFrameSum(frame, shiftsF, keepF, w0, xx, yy, plane, out):
    """ One frame of `patchSum`: the weighted shift field, the gather, the crop.

    The weights arrive precomputed (`w0` is the same for every frame; `keepF`
    switches the bad patches off for this one), which is what lets the whole
    frame be one dispatch instead of a hundred small ones.
    """
    w = w0 * keepF[:, None, None]
    weightSum = w.sum(axis=0)
    fieldX = (shiftsF[:, 0][:, None, None] * w).sum(axis=0)
    fieldY = (shiftsF[:, 1][:, None, None] * w).sum(axis=0)
    movedX = jnp.where(weightSum > 0, fieldX / weightSum, 0.0)
    movedY = jnp.where(weightSum > 0, fieldY / weightSum, 0.0)
    # truncation towards the pixel below, then wrap: the reference reflects
    # out-of-range coordinates through a multiplier, which only ever matters
    # within a shift's width of the border
    srcX = jnp.floor(xx - movedX).astype(jnp.int32) % plane.nx
    srcY = jnp.floor(yy - movedY).astype(jnp.int32) % plane.ny
    # the gather itself is exact at whatever precision the stack is stored in;
    # the transform the crop runs through wants float32
    resampled = frame[srcY, srcX].astype(jnp.float32)

    return cropFft(jnp.fft.rfft2(resampled)[None], out)[0]


def patchSum(frames: jnp.ndarray,
             shifts: jnp.ndarray,
             grid: PatchGrid,
             outPlane: Plane,
             rawShape: Sequence[int],
             bad: Optional[jnp.ndarray] = None,
             scaling: str = 'mc3',
             split: bool = False):
    """ The corrected micrograph, from a stack already straightened globally.

    The shift field is built per pixel as the weighted mean of the patch shifts,
    with the weights of patches that have been called bad set to zero - they are
    dropped, not replaced by the global shift, because the frames already carry
    that and adding it again would double it. Where no patch reaches (a corner
    further than PATCH_CUT from every centre) the pixel does not move.

    The resampling is NEAREST neighbour, on purpose and against the instinct: the
    field is a sub-pixel shift, an interpolation would filter the image by an
    amount that varies with where the shift happens to land, and a picture whose
    resolution depends on the motion is worse than one whose pixels are simply
    taken from the nearest place. This is also what the reference does.

    Doing this on the alignment grid rather than on the raw frames is the one
    place hermes is knowingly not MotionCor3: the reference resamples at full
    resolution and band limits afterwards, and here the resample happens on a grid
    that is already band limited to slightly wider than the output. The band the
    answer carries is the same; the aliasing the nearest-neighbour step generates
    outside it is not.

    `split` adds the sums of the odd and the even frames to the sum of all of
    them, as in `alignedSum`: one alignment, three sums.
    """
    plane = grid.plane
    out = Plane.fromShape(outPlane)
    raw = Plane.fromShape(rawShape)
    shifts = jnp.asarray(shifts, dtype=jnp.float32)
    keep = jnp.ones(shifts.shape[:2], dtype=jnp.float32) if bad is None \
        else jnp.asarray(~bad, dtype=jnp.float32)
    # The patch weights depend on the grid alone, so they are built once for the
    # whole stage instead of 50 times over. The per-frame part is then two
    # weighted sums, a gather and a transform - one compiled program per frame.
    yy, xx = jnp.meshgrid(jnp.arange(plane.ny, dtype=jnp.float32),
                          jnp.arange(plane.nx, dtype=jnp.float32), indexing='ij')
    r = jnp.sqrt(((xx[None] - jnp.asarray(grid.centres, dtype=jnp.float32)
                  [:, 0][:, None, None]) / plane.nx) ** 2
                 + ((yy[None] - jnp.asarray(grid.centres, dtype=jnp.float32)
                     [:, 1][:, None, None]) / plane.ny) ** 2)
    w0 = jnp.where(r <= PATCH_CUT, jnp.exp(-PATCH_BLEND * r), 0.0)
    total = jnp.zeros(out.cmp, dtype=jnp.complex64)
    totalOdd = totalEvn = None

    if split:
        totalOdd = jnp.zeros(out.cmp, dtype=jnp.complex64)
        totalEvn = jnp.zeros(out.cmp, dtype=jnp.complex64)

    for f in range(frames.shape[0]):
        part = _patchFrameSum(frames[f], shifts[f], keep[f], w0, xx, yy,
                              plane, out)
        total = total + part

        if split and f % 2 == 0:
            totalOdd = totalOdd + part
        elif split:
            totalEvn = totalEvn + part

    def _finish(accum, count):
        image = jnp.fft.irfft2(accum, s=(out.ny, out.nx))

        if scaling == 'mean':
            return image / count
        if scaling != 'mc3':
            raise ValueError('unknown scaling "%s", use "mc3" or "mean"'
                             % scaling)
        area = (out.ny * out.nx) / float(raw.ny * raw.nx)

        return jnp.maximum(image * area, 0.0)

    n = frames.shape[0]

    if split:
        nOdd = (n + 1) // 2
        return (_finish(total, n), _finish(totalOdd, nOdd),
                _finish(totalEvn, n - nOdd))

    return _finish(total, n)
