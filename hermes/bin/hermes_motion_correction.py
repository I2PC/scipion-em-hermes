#!/usr/bin/env python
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
""" hermes binary: align and sum a BATCH of movies.

 Launched by the protocol with runJob, never imported:

     python hermes_motion_correction.py --manifest movies.json --output-dir mc/
                                        --device gpu --gpus 0

 The protocol writes a manifest describing the movies of the block, this script
 aligns and sums them one at a time and leaves, in --output-dir, one aligned
 micrograph and one small json per movie. That pair is the contract between the
 two halves: the protocol never reads a pixel, and a movie that already has its
 json and its micrograph is not aligned again, which is what makes Continue
 cheap.

 One process for the whole block on purpose: the JAX context, the CUDA buffers
 and the gain reference are paid once and reused across the block, which is the
 cost a process-per-movie MotionCor3 pays every time. The block is aligned one
 movie at a time because the GPU memory is the per-movie limit, not the batch
 size.

 The shifts are reported as the physical displacement of every frame from the
 central one, in unbinned px and in the orientation the file was read in, and
 the x and the y component are the very same kind of quantity: a positive x is
 a frame content sitting further along the columns, a positive y further along
 the rows. The alignment measures and corrects with this one sign on both axes
 (it finds the correlation peak and puts the frame back with a phase ramp of
 -shift, and the micrograph comes out sharp). MotionCor3's log is the opposite
 - it reports the correction, and on TIFF it also reads the frames upside down -
 so its x and y do not carry the same physical meaning as each other; ours
 deliberately do, which is why the global-shifts plot can look x-mirrored
 against the motioncorr plugin's. How these become the shifts a downstream
 program applies is the protocol's decision, not the measurement's.
"""
import argparse
import json
import os
import sys
import traceback

# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib.constants import (DEFAULT_EER_FRAMES,
                                  DEFAULT_MC_GROUP, DEFAULT_MC_GROUP_LOCAL,
                                  DEFAULT_MC_ITERATIONS, DEFAULT_MC_PATCHES,
                                  DEFAULT_MC_TOLERANCE, DEFAULT_MEMORY_BUDGET_MB,
                                  DEFAULT_WORKERS, MC_DIR, MC_FILE_PATTERN,
                                  MC_MIC_SUFFIX, MC_MIC_SUFFIX_EVN,
                                  MC_MIC_SUFFIX_ODD, MC_PLOT_SUFFIX, READERS,
                                  READER_VITRIO)
from hermes.lib.readers import createReader, isEer

#: the B factor the patch stage starts at, overridable on the command line
B_FACTOR_PATCH = 100.0


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        prog='hermes_motion_correction',
        description='Align and sum a batch of movies on the GPU.')
    parser.add_argument('--manifest', required=True,
                        help='json file describing the movies of the block: a '
                             'list of {"id", "filename", "samplingRate", '
                             '"nFrames"}.')
    parser.add_argument('--output-dir', required=True,
                        help='directory where one micrograph and one json per '
                             'movie are written.')
    parser.add_argument('--mic-dtype', choices=['float16', 'float32'],
                        default='float16',
                        help='precision of the output micrographs (default: '
                             '%(default)s).')
    # the device, decided before jax is imported (see main)
    parser.add_argument('--device', choices=['auto', 'gpu', 'cpu'],
                        default='auto',
                        help='compute device (default: %(default)s).')
    parser.add_argument('--gpus', nargs='*', default=[],
                        help='the GPU ids pyworkflow handed to the step '
                             'through the %%(GPU)s placeholder.')
    parser.add_argument('--jax-cache', default='',
                        help='directory where the compiled GPU programs are '
                             'kept between runs, so a batch does not pay the '
                             'JIT compilation again (default: ~/.cache/hermes).')
    # the reference the frames are corrected by
    parser.add_argument('--gain', default='',
                        help='the gain reference to divide every frame by '
                             '(an MRC path); empty divides by nothing.)')
    parser.add_argument('--gain-rot', type=int, default=0,
                        help='rotations of 90 degrees the gain is turned '
                             'before it is used (0-3).')
    parser.add_argument('--gain-flip', type=int, default=0,
                        help='flip of the gain before it is used (0 none, '
                             '1 left-right, 2 up-down).')
    # the alignment
    parser.add_argument('--bin-factor', type=float, default=2.0,
                        help='the output micrograph is the movie binned by '
                             'this (default: %(default)s).')
    parser.add_argument('--super-resolution', type=int, default=1,
                        choices=(1, 2, 4),
                        help='post-acquisition super resolution (Burton-Smith & '
                             'Murata, IUCrJ 2026): every frame is pixel-doubled '
                             'by nearest-neighbour replication before the '
                             'alignment (each pixel becomes an N x N block of '
                             'identical sub-pixels), the working pixel is N '
                             'times smaller, and the frames are aligned and '
                             'summed on that finer grid - the sub-pixel '
                             'inter-frame drift diversifies the replicated '
                             'sub-pixels into real information in the summed '
                             'micrograph. 1 (the default) leaves the grid alone. '
                             'Composes with --eer-upsampling.')
    parser.add_argument('--tol', type=float, default=DEFAULT_MC_TOLERANCE,
                        help='convergence tolerance, in unbinned px '
                             '(default: %(default)s).')
    parser.add_argument('--group', type=int, default=DEFAULT_MC_GROUP,
                        help='frames per group of the global stage (default: '
                             '%(default)s).')
    parser.add_argument('--group-local', type=int,
                        default=DEFAULT_MC_GROUP_LOCAL,
                        help='frames per group of the patch stage (default: '
                             '%(default)s).')
    parser.add_argument('--patch', nargs=2, type=int,
                        default=list(DEFAULT_MC_PATCHES), metavar=('X', 'Y'),
                        help='the patch grid of the local stage; "0 0" runs '
                             'the full-frame alignment only (default: '
                             '%(default)s).')
    parser.add_argument('--patch-overlap', type=int, default=0,
                        help='percentage by which each patch overlaps its '
                             'neighbour, per dimension; 0 (the default) is the '
                             'non-overlapping grid. The centres keep the tiling '
                             'distance and the patches grow around them.')
    parser.add_argument('--iterations', type=int, default=DEFAULT_MC_ITERATIONS,
                        help='maximum alignment iterations (default: '
                             '%(default)s).')
    parser.add_argument('--b-factor', type=float, default=500.0,
                        help='the B factor the correlation filter starts at '
                             'in the global stage (default: %(default)s).')
    parser.add_argument('--b-factor-patch', type=float,
                        default=B_FACTOR_PATCH,
                        help='the B factor the patch stage starts at '
                             '(default: %(default)s).')
    parser.add_argument('--phase-only', action='store_true',
                        help='correlate the phases of the sums, not the '
                             'amplitudes.')
    # anisotropic magnification: a resample of the final sum (MotionCor3 -Mag).
    # Equal scale factors - the default - leave the image untouched.
    parser.add_argument('--mag-maj', type=float, default=1.0,
                        help='major scale factor of the magnification '
                             'correction (default: %(default)s).')
    parser.add_argument('--mag-min', type=float, default=1.0,
                        help='minor scale factor of the magnification '
                             'correction (default: %(default)s).')
    parser.add_argument('--mag-ang', type=float, default=0.0,
                        help='the major axis of the magnification correction, '
                             'in degrees from the horizontal '
                             '(default: %(default)s).')
    parser.add_argument('--split-even-odd', action='store_true',
                        help='besides the sum of all the frames, also write the '
                             'sums of the odd and the even frames. The frames '
                             'are aligned once, all together, and only the '
                             'summing splits (MotionCor3 -SplitSum).')
    parser.add_argument('--dose-per-frame', type=float, default=0.0,
                        help='beam dose per frame, in e/A^2; with a voltage '
                             'and a pixel size this dose-weights the summed '
                             'micrograph (MotionCor3 -FmDose). 0 turns it off.')
    parser.add_argument('--kv', type=float, default=0.0,
                        help='accelerating voltage, in kV, for the dose '
                             'weighting (MotionCor3 -kV). 0 turns it off.')
    # the frames
    parser.add_argument('--reader', choices=READERS, default=READER_VITRIO,
                        help='image IO back-end (default: %(default)s).')
    parser.add_argument('--eer-frames', type=int, default=DEFAULT_EER_FRAMES,
                        help='subframes of an EER movie grouped into one '
                             'fraction (default: %(default)s).')
    parser.add_argument('--eer-upsampling', type=int, choices=(1, 2, 4),
                        default=1,
                        help='render the events of an EER movie onto a grid '
                             'this many times finer than the detector '
                             '(MotionCor3 -EerSampling); the frames arrive '
                             'larger and their pixel is this many times '
                             'smaller. Files whose events are placed coarser '
                             'than that are rendered at the finest factor '
                             'they support.')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='cores the frames of a movie are decoded on: the '
                             'reader slices the frame range over this many '
                             'readers and threads (default: %(default)s).')
    parser.add_argument('--memory-budget-mb', type=int,
                        default=DEFAULT_MEMORY_BUDGET_MB,
                        help='pixels kept in flight by the batched reader '
                             '(default: %(default)s MB).')
    parser.add_argument('--stage', type=int, choices=(1, 2, 3, 4, 5, 6),
                        default=6,
                        help='stop the pipeline after this stage: 1 decode, '
                             '2 +fft and upload, 3 +global alignment, 4 +patch '
                             'alignment, 5 +sum, 6 +write the outputs '
                             '(default: %(default)s). Below 6 nothing is '
                             'written; the mean wall and CPU time of every '
                             'stage that ran is printed at the end.')
    parser.add_argument('--print-times', action='store_true',
                        help='print the wall and CPU time of every step, live '
                             'per movie and as a block mean. Off by default: a '
                             'run that is fast has nothing to diagnose, and the '
                             'lines are noise. The timing ladder turns it on.')
    parser.add_argument('--overwrite', action='store_true',
                        help='align again the movies that already have a '
                             'result.')
    parser.add_argument('--verbose', '-v', action='count', default=0,
                        help='report the alignment of every movie of the '
                             'block.')

    return parser.parse_args(argv)


def parseGpuIds(values):
    """ The ids pyworkflow left on the command line, numbers only. """
    ids, ignored = [], []

    for value in values or []:
        try:
            ids.append(int(value))
        except (TypeError, ValueError):
            ignored.append(str(value))

    if ignored:
        print('hermes: ignoring non-numeric GPU id(s): %s' % ', '.join(ignored),
              file=sys.stderr)

    return ids


def readManifest(path):
    """ Manifest entries, sorted by id so the results do not depend on the
    order the protocol happened to write them in.
    """
    with open(path) as f:
        entries = json.load(f)

    if isinstance(entries, dict):  # tolerate {"movies": [...]}
        entries = entries.get('movies', [])

    if not isinstance(entries, list):
        raise ValueError('The manifest must be a list of movie descriptions.')

    for entry in entries:
        for key in ('id', 'filename', 'samplingRate'):
            if key not in entry:
                raise ValueError('Manifest entry without "%s": %s'
                                 % (key, entry))

    return sorted(entries, key=lambda e: int(e['id']))


def resultPath(outputDir, movieId):
    return os.path.join(outputDir, MC_FILE_PATTERN % int(movieId))


def micPath(outputDir, filename):
    return os.path.join(outputDir, os.path.basename(filename).rsplit('.', 1)[0]
                        + MC_MIC_SUFFIX)


def writeResult(outputDir, movieId, result):
    """ One json per movie, written atomically.

    A half-written file would be trusted by a later Continue, so the content is
    fully on disk before the final name exists.
    """
    fn = resultPath(outputDir, movieId)
    tmpFn = fn + '.tmp'

    with open(tmpFn, 'w') as f:
        json.dump(result, f, indent=1, sort_keys=True)

    os.replace(tmpFn, fn)

    return fn


def loadGain(path):
    """ The gain reference, read once for the whole block, or None. """
    if not path:
        return None

    import mrcfile
    import numpy as np

    with mrcfile.open(path) as mrc:
        return np.asarray(mrc.data, dtype=np.float32)


def writeMrc(path, image, pixelSize, dtype='float32'):
    """ The corrected micrograph on disk.

    Half precision by default: the micrograph is a sum of tens of frames whose
    useful range is nowhere near the three extra digits of a float32, and half
    the file is half the output directory. mrcfile writes float16 as MRC mode
    12, which xmipp reads back as its own half type, so the viewer and every
    downstream protocol are unaffected; float32 is offered for the consumers
    that insist on it.
    """
    import mrcfile
    import numpy as np

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(image).astype(dtype))
        mrc.voxel_size = (pixelSize, pixelSize, 1.0)


def writePlot(path, shifts, pixelSize):
    """ The shift trajectory: the one picture that says what the alignment did.

    Anchored on the first frame, the way MotionCor3 plots it: the first frame
    sits at (0,0) and every other frame shows how far it wandered from there.
    The trajectory the sum uses is anchored on the reference frame instead,
    because that is where the corrected micrograph sits - but the picture is
    about the wander, and the wander starts where the movie started.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return  # a missing plotter is not a reason to fail an alignment

    import numpy as np
    shifts = np.asarray(shifts) - np.asarray(shifts)[0]
    angstrom = pixelSize * 10.0
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(shifts[:, 0] * angstrom, shifts[:, 1] * angstrom,
            marker='.', markersize=2, linewidth=0.7)
    ax.plot(0, 0, marker='+', color='r', markersize=6, mew=1.2,
            label='frame 1')
    ax.legend(frameon=False)
    ax.set_xlabel('x (A)')
    ax.set_ylabel('y (A)')
    ax.set_title('global shift trajectory')
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _prefetchBatches(reader, path, frames, gain=None, shards=1, pasr=1):
    """ Decode, gain-correct and stack the movie on side threads.

    Two kinds of parallelism, because the movie is decoded on the side and
    decoded on many cores:

    * The reader hands back a chunk only once it has decoded it, so pulling it
      on the main thread leaves the GPU idle while the next chunk is decoded -
      the decode and the transform run end to end, not together. The work
      therefore runs on background threads and passes finished batches through
      a queue, so the GPU transform of one chunk overlaps the decode of the
      next.
    * One reader decodes one movie at the speed of one core, whatever the
      format (a TIFF costs 5.4 s of LZW that falls to 1.4 s when its frames
      are split over eight readers; MRC and EER fall by the same factor).
      So the frame range is sliced and each shard gets a reader of its own
      (`newShardWorker`) and a thread, and the chunks arrive in whatever
      order their shards finish - the caller places them by frame number.

    The gain is divided on the shard threads rather than on the device on
    purpose: it is a whole chunk elementwise op, and doing it on the producer
    hides it under the GPU for free, whereas a device copy of the corrected
    chunk is another ~100 MB on a card that is already carrying the raw
    transform of the chunk being aligned.

    The queue is bounded by the number of shards, and every shard reader
    carries a slice of the memory budget, so the pipeline holds no more of
    the movie in flight than a single producer would.
    """
    import queue
    import threading

    import numpy as np

    frames = list(frames)
    if shards <= 1 or len(frames) == 1:
        ranges = [frames]
        workers = [reader]
    else:
        per = (len(frames) + shards - 1) // shards
        ranges = [frames[i * per:(i + 1) * per] for i in range(shards)]
        ranges = [r for r in ranges if r]
        workers = [reader.newShardWorker(len(ranges)) for _ in ranges]

    q = queue.Queue(maxsize=len(ranges) + 1)
    stop = threading.Event()

    def produce(worker, sub):
        try:
            for subFrames, buffer in worker.iterFrames(path, sub):
                if stop.is_set():
                    return
                batch = np.stack([frame / gain if gain is not None else frame
                                  for frame in
                                  (np.asarray(f, dtype=np.float32) for f in buffer)])
                # Post-acquisition super resolution (see --super-resolution):
                # nearest-neighbour pixel doubling, each detector pixel becoming
                # a pasr x pasr block of identical sub-pixels. It runs here, on
                # the producer thread and after the gain division, so the gain is
                # applied at the native resolution it belongs to and the
                # replication is hidden under the GPU like the decode is.
                if pasr > 1:
                    batch = np.repeat(np.repeat(batch, pasr, axis=1),
                                      pasr, axis=2)
                # put with a timeout, not forever: if the consumer has gone away
                # (it raised, the movie was interrupted) the producer must be
                # able to notice and leave, or it would sit on a full queue
                # decoding a movie nobody is aligning any more.
                while not stop.is_set():
                    try:
                        q.put((int(subFrames[0]), batch), timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except BaseException as exc:  # re-raised on the main thread
            try:
                q.put(exc, timeout=1.0)
            except queue.Full:
                # The consumer is busy draining, it will make room; if even
                # this fails the exception is lost, but the frame count check
                # in the consumer will notice the shard that never delivered.
                try:
                    q.put(exc, timeout=5.0)
                except queue.Full:
                    pass
        while not stop.is_set():
            try:
                q.put(None, timeout=0.1)  # one sentinel per shard, always
                break
            except queue.Full:
                pass

    threads = [threading.Thread(target=produce, args=(w, r), daemon=True)
               for w, r in zip(workers, ranges)]
    for thread in threads:
        thread.start()
    try:
        done = 0
        while done < len(threads):
            item = q.get()
            if item is None:
                done += 1
                continue
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        # On a normal finish the producers are already done; on an early exit
        # tell them to stop and drain whatever they left, so no second producer
        # ever shares a shard reader and no decoded chunk is held by the queue
        # of a movie that is over.
        stop.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        for thread in threads:
            thread.join(timeout=5.0)


def alignMovie(entry, reader, gain, gainRot, gainFlip, params, outDir,
               micDtype='float32', shards=1, stage=6, timings=None,
               printTimes=False):
    """ The aligned micrograph and the measurement of one movie.

    Returns (micrographName, resultDict) where resultDict holds the shifts and
    the numbers the protocol needs to build its outputs.

    `stage` cuts the pipeline after the given step (see --stage) and `timings`
    collects (name, wall, cpu) per step: the ladder the speed work is measured
    on, because the question "which stage is heavier than MotionCor3's" has to
    be answered with the box in the state it is in, not with the box as we
    wish it were. Below stage 6 nothing is written and the name is None.
    """
    import time

    import jax
    import jax.numpy as jnp
    import numpy as np

    from hermes.lib import motioncore as mc

    def _stamp(t):
        return time.strftime('%H:%M:%S', time.localtime(t))

    def now():
        # perf for the wall, process for the CPU, the clock for the stamps.
        return (time.perf_counter(), time.process_time(), time.time())

    def begin(name):
        t = now()
        # The start, as it happens: watching a run means knowing which step a
        # movie is in now. Off unless --print-times: a run that is fast has
        # nothing to diagnose, and the lines are the noise, not the news. The
        # timing ladder (--stage) turns them back on.
        if printTimes:
            print('hermes: movie %s  [%s]  %s start'
                  % (entry['id'], _stamp(t[2]), name), flush=True)
        return t

    def mark(name, t0):
        wall = time.perf_counter() - t0[0]
        if timings is not None:
            timings.append((name, wall, time.process_time() - t0[1]))
        if printTimes:
            print('hermes: movie %s  [%s]  %s %5.2f s'
                  % (entry['id'], _stamp(time.time()), name, wall),
                  flush=True)

    global B_FACTOR_PATCH
    mc.B_FACTOR_PATCH = B_FACTOR_PATCH

    path = entry['filename']
    # The grid the reader delivers: native, or the EER event grid rendered finer
    # by --eer-upsampling. The gain belongs to this grid (it is a detector
    # response), and the super-resolution replication happens to the frames after
    # the gain division - so the gain is matched to coreShape, not to the working
    # shape the alignment runs on.
    coreShape = reader.imageShape(path)
    nFrames = reader.numberOfFrames(path)

    if isEer(path):
        nFrames = min(nFrames, reader.eerFrames)

    frames = list(range(1, nFrames + 1))
    # Post-acquisition super resolution (see --super-resolution): the frames are
    # pixel-doubled by nearest-neighbour replication in _prefetchBatches, so the
    # alignment, the sum and the output all live on this finer grid. Its pixel is
    # params.pixelSize, already divided by the factor in main.
    pasr = max(1, int(params.superResolution))
    shape = coreShape if pasr == 1 else (coreShape[0] * pasr,
                                         coreShape[1] * pasr)
    xcf = mc.Plane.xcf(shape)
    out = mc.Plane.binned(shape, params.binFactor)

    # The two host grids are preallocated and filled chunk by chunk. Building a
    # list and concatenating it would hold the whole crop twice at once - the
    # parts and their copy - and on a box already near its memory limit that
    # transient is what tips the run into swap, which is far more expensive here
    # than any kernel. The output crop is only wanted by the path that sums it
    # (the global-only one); the patch stage never reads it, so it is not even
    # computed or stored when patches are on.
    needOut = stage >= 2 and not params.hasPatches
    planes = (xcf, out) if needOut else (xcf,)
    xcfHost = (np.empty((nFrames,) + xcf.cmp, dtype=np.complex64)
               if stage >= 2 else None)
    outHost = (np.empty((nFrames,) + out.cmp, dtype=np.complex64)
               if needOut else None)

    # 1 unless this is an EER rendered finer than its detector (see
    # --eer-upsampling): the frames are this many times larger, their pixel
    # this many times smaller.
    eerFactor = reader.eerFactorOf(path)
    gainT = gain

    if gain is not None:
        if gainRot:
            gainT = np.rot90(gain, gainRot)
        if gainFlip == 1:
            gainT = np.fliplr(gain)
        elif gainFlip == 2:
            gainT = np.flipud(gain)
        # An upsampled EER renders each detector pixel as a block of frames
        # pixels; the gain belongs to the detector pixel, so it grows the
        # same way - a nearest-neighbour repeat, no interpolation invented. The
        # super-resolution replication is deliberately NOT applied to the gain:
        # it happens to the frames after the division (see _prefetchBatches), so
        # the gain is only ever matched to the grid the reader delivers.
        if eerFactor > 1 and gainT.shape != coreShape:
            if gainT.shape[0] * eerFactor == coreShape[0]:
                gainT = np.repeat(np.repeat(gainT, eerFactor, axis=0),
                                  eerFactor, axis=1)
            else:
                raise ValueError(
                    'the gain reference (%s) does not match the frames (%s) '
                    'of the movie %s'
                    % (gainT.shape, coreShape, os.path.basename(path)))

    # The decode, the gain and the stack happen on shard threads (see
    # _prefetchBatches) so they overlap the GPU transform instead of queueing
    # in front of it, and they overlap each other: the frames of the movie are
    # decoded on `shards` readers at once. The batches arrive in shard order,
    # not frame order, so each one is written at the row of its first frame
    # instead of appended.
    #
    # The load and the transform are deliberately ONE timed step: they are
    # pipelined, so their honest cost together is the wall of the loop, not the
    # sum of their separate costs. Stage 1 runs the loop empty (decode, gain,
    # stack, no GPU) and that is the load measured alone.
    loadName = 'load' if stage < 2 else 'load+fft'
    t0 = begin(loadName)
    row = 0

    for first, batch in _prefetchBatches(reader, path, frames, gainT,
                                         shards=shards, pasr=pasr):
        if stage < 2:
            continue
        crops = mc.fftAndCrop(batch, *planes)
        xcfPart = crops[0]
        n = xcfPart.shape[0]
        xcfHost[first - 1:first - 1 + n] = np.asarray(xcfPart)

        if needOut:
            outHost[first - 1:first - 1 + n] = np.asarray(crops[1])

        row += n

    if stage >= 2 and row != nFrames:
        raise RuntimeError('the decoder delivered %d of %d frames.'
                           % (row, nFrames))

    mark(loadName, t0)

    if stage < 2:
        return None, {'nFrames': nFrames, 'error': None}

    t0 = begin('upload')
    xcfFft = jnp.asarray(xcfHost)
    jax.block_until_ready(xcfFft)
    xcfHost = None
    mark('upload', t0)

    if stage < 3:
        return None, {'nFrames': nFrames, 'error': None}

    t0 = begin('align')
    result = mc.alignMovie(xcfFft, shape, params)
    jax.block_until_ready(result['shifts'])
    mark('align', t0)

    if stage < 4:
        return None, {'nFrames': nFrames, 'error': None}

    image = None
    # Dose weighting, when the set carries the inputs: the dose per frame and
    # the voltage, together with the pixel size. A missing one skips it, as
    # the reference does. It only changes the summed micrographs, never the
    # alignment, which runs on the unweighted frames.
    dosePerFrame = params.dosePerFrame

    if isEer(path) and dosePerFrame > 0:
        # The acquisition's dose is per detector frame; a fraction of the
        # movie gathers several of them, and it is the fraction that ages.
        hwFrames = reader.hwFramesOf(path)

        if hwFrames and hwFrames > nFrames:
            dosePerFrame *= hwFrames / float(nFrames)

    hasDose = (dosePerFrame > 0 and params.kV > 0 and params.pixelSize > 0)

    if params.hasPatches:
        t0 = begin('patchAlign')
        framesReal = mc.realStack(xcfFft, xcf, result['xcfShifts'])
        # the patch stage works on the straightened real stack; the transform it
        # came from is another 900 MB it does not need to carry
        xcfFft = None
        grid = mc.PatchGrid.of(xcf, params.patches,
                               overlap=params.patchOverlap)
        patch = mc.relativePatchShifts(
            mc.patchShifts(framesReal, grid, params, result['binXcf']))
        bad = mc.badPatches(patch, grid)
        mark('patchAlign', t0)

        if hasDose:
            # a weight is an amplitude in the spectrum and a shift is a phase,
            # so the two commute: weight the straightened stack, then sum
            framesReal = mc.doseWeightedStack(framesReal, xcf, shape,
                                              params.pixelSize,
                                              dosePerFrame, params.kV)

        if stage >= 5:
            t0 = begin('sum')
            summed = mc.patchSum(framesReal, patch, grid, out, shape, bad,
                                 split=params.splitEvenOdd)
    else:
        if stage >= 5:
            t0 = begin('sum')
            weights = None

            if hasDose:
                weights = jnp.asarray(
                    mc.doseWeights(np.arange(nFrames), nFrames, out, shape,
                                   params.pixelSize, dosePerFrame,
                                   params.kV))

            summed = mc.alignedSum(jnp.asarray(outHost), result['shifts'],
                                   out, shape, weights=weights,
                                   split=params.splitEvenOdd)

    if stage < 5:
        return None, {'nFrames': nFrames, 'error': None}

    if params.splitEvenOdd:
        image, imageOdd, imageEvn = summed
    else:
        image = summed
    jax.block_until_ready(image)
    mark('sum', t0)

    if stage < 6:
        return None, {'nFrames': nFrames, 'error': None}

    t0 = begin('write')
    root = os.path.basename(path).rsplit('.', 1)[0]
    pixOut = params.pixelSize * params.binFactor
    sums = [(MC_MIC_SUFFIX, image)]

    if params.splitEvenOdd:
        sums += [(MC_MIC_SUFFIX_ODD, imageOdd), (MC_MIC_SUFFIX_EVN, imageEvn)]

    # Anisotropic magnification, if asked for: a resample of each final sum
    # (never of the frames or the shifts), so the output pixel size shrinks by
    # the stretch. Off by default - equal scale factors - and then this is a
    # no-op and the pixel size is the ordinary binned one.
    if abs(params.magMaj / params.magMin - 1.0) >= 1e-5:
        pixOut = pixOut / max(params.magMaj, params.magMin)

    for suffix, img in sums:
        stretched = mc.correctMag(img, params.magMaj, params.magMin,
                                  params.magAng)

        if stretched is not None:
            img = stretched

        writeMrc(os.path.join(outDir, root + suffix), img, pixOut, micDtype)

    # The trajectory is reported exactly as it was measured: the physical
    # displacement of every frame, the same sign on both axes (see the module
    # docstring). The correction above ran with this same sign.
    reportShifts = np.asarray(result['shifts'])

    # The drift plot is in angstroms of the input grid - how far the specimen
    # physically moved - which the resample does not change; it keeps the
    # ordinary binned pixel size.
    writePlot(os.path.join(outDir, root + MC_PLOT_SUFFIX),
              reportShifts,
              params.pixelSize * params.binFactor)
    mark('write', t0)

    result = {
        'nFrames': nFrames,
        'shifts': reportShifts.tolist(),
        'driftRms': float(result['driftRms']),
        'spikeRms': float(result['spikeRms']),
        'converged': bool(result['converged']),
        'ref': int(result.get('ref') or 0),
        'iterations': int(result['iterations']),
        'outShape': [int(out.ny), int(out.nx)],
        'micrographOdd': (os.path.basename(root + MC_MIC_SUFFIX_ODD)
                          if params.splitEvenOdd else None),
        'micrographEvn': (os.path.basename(root + MC_MIC_SUFFIX_EVN)
                          if params.splitEvenOdd else None),
        'error': None}

    # The local correction, kept so it can be reproduced downstream (the same
    # warp applied to extracted particles). It is the residual shift of every
    # patch of every frame, in px of the xcf grid, flattened frame-major as
    # (nFrames, nPatches, 2); `patchGrid` says how to read it back:
    # [patchX, patchY, patX, patY, planeNx, planeNy, nFrames, nPatches]. The
    # shifts are measured at the patch centres, so `patchCenters` stores them
    # too, flattened as (nPatches, 2) in the same xcf px: they are where the
    # displacements must be applied, and storing them frees the reader from
    # re-deriving the grid (which would need the overlap and the border
    # clamping rule). The bad-patch flags and the blend are not stored - both
    # are a deterministic function of these shifts and this grid, so
    # badPatches() rebuilds them.
    if params.hasPatches:
        # Reported exactly as measured, the same sign on both axes as the global
        # trajectory. The patch centres are positions, not displacements, so
        # they are not touched.
        result['patchShifts'] = np.asarray(patch).ravel().tolist()
        result['patchGrid'] = [int(grid.patches[0]), int(grid.patches[1]),
                               int(grid.size[1]), int(grid.size[0]),
                               int(grid.plane.nx), int(grid.plane.ny),
                               int(nFrames), int(len(grid.starts))]
        result['patchCenters'] = np.asarray(grid.centres,
                                           dtype=np.int64).ravel().tolist()

    return os.path.basename(root + MC_MIC_SUFFIX), result


def buildReader(args, cache=None):
    """ The reader asked for on the command line. """
    kwargs = {'eerFrames': args.eer_frames,
              'workers': args.workers,
              'cache': cache,
              'eerUpsampling': args.eer_upsampling,
              'memoryBudgetMb': args.memory_budget_mb}

    try:
        return createReader(args.reader, **kwargs)
    except ImportError as e:
        raise SystemExit(
            'hermes: the %s reader cannot be imported (%s). Reinstall the '
            'plugin, or pass --reader imagehandler to read without it.'
            % (args.reader, e))


def main(argv=None):
    args = parseArgs(argv)
    entries = readManifest(args.manifest)
    os.makedirs(args.output_dir, exist_ok=True)

    todo, skipped = [], 0

    for entry in entries:
        done = os.path.exists(resultPath(args.output_dir, entry['id'])) and \
            os.path.exists(micPath(args.output_dir, entry['filename']))

        if not args.overwrite and done:
            skipped += 1
        else:
            todo.append(entry)

    if not todo:
        print('hermes: %d movie(s) already aligned, nothing to do.' % skipped)

        return 0

    # The compiled GPU programs are kept on disk between runs. The protocol
    # launches one process per block, and each process would otherwise pay the
    # JIT compilation of the whole pipeline again; the cache is keyed by the
    # compiled program's signature, so a later process with the same movie shape
    # loads the executable instead of building it. It must be set before jax is
    # imported, which is why it sits here and not in the argument parsing.
    cacheDir = args.jax_cache or os.path.join(os.path.expanduser('~'), '.cache',
                                              'hermes', 'motioncorr')
    try:
        os.makedirs(cacheDir, exist_ok=True)
        os.environ['JAX_COMPILATION_CACHE_DIR'] = cacheDir
    except OSError:
        pass  # a cache is a convenience; a read-only home must not stop a run

    # The device is decided before jax is imported, because that is the only
    # time the selection can reach the CUDA context.
    from hermes.lib import gaincore as gc
    gc.selectBackend(args.device, parseGpuIds(args.gpus))

    # The B factor the patch stage uses, set before alignMovie imports the core.
    global B_FACTOR_PATCH
    B_FACTOR_PATCH = args.b_factor_patch

    from hermes.lib import motioncore as mc
    # The reader keeps its default cache of two open files: the movies of a
    # block are read one after another, and a cached reader pins its whole
    # file (a TIFF is mmapped), so a cache sized to the block held the block
    # in memory (measured: the RSS floor rose one file per movie).
    reader = buildReader(args)
    # An upsampled EER delivers frames whose pixel is the factor times finer
    # than the sampling rate the set declares, and the alignment, the dose
    # filter and the header all work in that pixel. The block is one format
    # and one sampling (as every Scipion set); entries[0] speaks for it, as
    # it already did for the pixel size.
    pixIn = float(entries[0]['samplingRate'])

    if args.eer_upsampling > 1 and isEer(entries[0]['filename']):
        pixIn /= reader.eerFactorOf(entries[0]['filename'])

    # Post-acquisition super resolution: the working pixel is the factor times
    # smaller (the frames are pixel-doubled), exactly as for an upsampled EER.
    pixIn /= args.super_resolution

    params = mc.MotionParams(
        pixelSize=pixIn,
        binFactor=args.bin_factor, tolerance=args.tol, group=args.group,
        groupLocal=args.group_local, patches=tuple(args.patch),
        patchOverlap=args.patch_overlap,
        iterations=args.iterations, bFactor=args.b_factor,
        phaseOnly=args.phase_only,
        magMaj=args.mag_maj, magMin=args.mag_min, magAng=args.mag_ang,
        splitEvenOdd=args.split_even_odd,
        dosePerFrame=args.dose_per_frame, kV=args.kv,
        superResolution=args.super_resolution)

    gain = loadGain(args.gain)
    aligned = 0
    timings = []
    # The mag resample (the same test as in alignMovie's write section) divides
    # the output pixel by the larger scale factor, and the database has to say
    # the pixel size the micrograph on disk actually carries.
    pixScale = (max(args.mag_maj, args.mag_min)
                if abs(args.mag_maj / args.mag_min - 1.0) >= 1e-5 else 1.0)

    for entry in todo:
        base = {'id': int(entry['id']),
                'filename': entry['filename'],
                'samplingRate': float(entry['samplingRate']),
                'binFactor': args.bin_factor,
                # the pixel the micrograph on disk really has: binned, mag
                # resampled, finer by the EER rendering factor and by the
                # post-acquisition super-resolution factor (MotionCor3's
                # GetFinalPixelSize, extended with the pixel doubling).
                'micSamplingRate': float(entry['samplingRate'])
                * args.bin_factor / pixScale
                / reader.eerFactorOf(entry['filename'])
                / args.super_resolution,
                'nFrames': 0, 'shifts': None, 'ref': None, 'iterations': None,
                'outShape': None, 'micrograph': None,
                'error': None, 'reader': reader.name}

        stageStart = len(timings)
        try:
            micName, result = alignMovie(entry, reader, gain, args.gain_rot,
                                         args.gain_flip, params,
                                         args.output_dir, args.mic_dtype,
                                         shards=args.workers, stage=args.stage,
                                         timings=timings,
                                         printTimes=args.print_times)
            base.update(result)
            base['micrograph'] = micName
            aligned += 1

            # The one-line total for the movie, only when the timing ladder is
            # on (--print-times); a fast run does not want it.
            if args.print_times:
                steps = timings[stageStart:]
                if steps:
                    total = sum(w for _n, w, _c in steps)
                    print('hermes: movie %s total %.2f s'
                          % (entry['id'], total), flush=True)

            if args.verbose and args.stage >= 6:
                print('movie_%06d aligned in %d iteration(s), %d frame(s)'
                      % (int(entry['id']), result['iterations'],
                         result['nFrames']))
        except Exception as e:
            base['error'] = '%s: %s' % (type(e).__name__, e)
            print('hermes: movie %s could not be aligned -> %s'
                  % (entry['id'], e), file=sys.stderr)

            if args.verbose:
                traceback.print_exc()

        if args.stage >= 6:
            writeResult(args.output_dir, entry['id'], base)

    if args.print_times and timings:
        # The stage ladder (see --stage): mean wall and mean CPU time of every
        # step that ran, over the movies of the block, with the load the block
        # saw - a timing without its load is an anecdote.
        agg = {}

        for name, wall, cpu in timings:
            a = agg.setdefault(name, [0.0, 0.0, 0])
            a[0] += wall
            a[1] += cpu
            a[2] += 1

        print('hermes: stage timings over %d movie(s), load %s:'
              % (len(todo), ' '.join('%.1f' % l for l in os.getloadavg())))

        for name, (wall, cpu, n) in agg.items():
            print('  %-9s wall %6.2f s   cpu %6.2f s' % (name, wall / n,
                                                         cpu / n))

    if args.stage >= 6:
        print('hermes: aligned %d movie(s), %d failed, %d already done, '
              'device=%s.' % (aligned, len(todo) - aligned, skipped,
                              args.device))
    else:
        print('hermes: stage %d ran on %d movie(s), %d failed, nothing '
              'written.' % (args.stage, aligned, len(todo) - aligned))

    return 0 if aligned else 1


if __name__ == '__main__':
    sys.exit(main())
