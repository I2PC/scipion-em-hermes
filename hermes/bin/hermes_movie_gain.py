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
""" hermes binary: the gain of a BATCH of movies, and the orientation of a gain.

 Launched by the protocol with runJob, never imported. Three modes, one per the
 thing the protocol is asked to do:

     estimate   --manifest movies.json --output-dir gains/ [--gain-image ...]
     match      --estimated a.mrc --external b.mrc --output orientedGain.mrc
     normalize  --input in.mrc --output out.mrc

 Like the dose program, the protocol writes a manifest describing the movies and
 this script leaves one mrc and one small json per movie in --output-dir. The
 json is the contract: the protocol never reads a pixel, and a movie that already
 has its two files is not estimated again, which is what makes Continue cheap.

 The arithmetic lives in hermes/gaincore.py and runs on jax when there is a GPU
 for it and on numpy when there is not; which of the two happened is written in
 every json, because a gain estimated on a card and a gain estimated on the CPU
 are the same number but not the same afternoon.

 Exit status is 0 when at least one movie was estimated, 1 when the whole batch
 failed. Individual failures are in the json files, not in the status.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

# Running from a devel checkout without the plugin installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib import gaincore as gc
from hermes.lib.constants import (DEFAULT_EER_FRAMES, DEFAULT_FRAME_STEP,
                              DEFAULT_GAIN_ITERATIONS, DEFAULT_MAX_SIGMA,
                              DEFAULT_MEMORY_BUDGET_MB, DEFAULT_SIGMA_STEP,
                              DEFAULT_WORKERS, GAIN_FILE_PATTERN,
                              GAIN_STATS_PATTERN, READERS, READER_VITRIO)
from hermes.lib.imageio import readImage, writeImage
from hermes.lib.readers import createReader, isEer


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def buildParser():
    parser = argparse.ArgumentParser(
        prog='hermes_movie_gain',
        description='Estimate the gain image of a batch of movies, or orient '
                    'an existing gain reference.')
    subparsers = parser.add_subparsers(dest='mode', required=True)

    estimate = subparsers.add_parser(
        'estimate', help='estimate the gain of every movie of a manifest.')
    estimate.add_argument('--manifest', required=True,
                          help='json file describing the movies of the batch: '
                               'a list of {"id", "filename", "nFrames", '
                               '"gainImage"}.')
    estimate.add_argument('--output-dir', required=True,
                          help='directory where one mrc and one json per movie '
                               'are written.')
    estimate.add_argument('--frame-step', type=int, default=DEFAULT_FRAME_STEP,
                          help='use every n-th frame of the movie '
                               '(default: %(default)s).')
    estimate.add_argument('--iterations', type=int,
                          default=DEFAULT_GAIN_ITERATIONS,
                          help='estimate the correction, apply it, estimate '
                               'again (default: %(default)s).')
    estimate.add_argument('--max-sigma', type=float, default=DEFAULT_MAX_SIGMA,
                          help='widest smoothing tried when sigma is searched '
                               '(default: %(default)s).')
    estimate.add_argument('--sigma-step', type=float,
                          default=DEFAULT_SIGMA_STEP,
                          help='step between the sigmas of the search '
                               '(default: %(default)s).')
    estimate.add_argument('--sigma', type=float, default=None,
                          help='fix the smoothing instead of searching it; '
                               'pass 0 for no smoothing, which is what the '
                               'xmipp plugin does.')
    smoothing = estimate.add_mutually_exclusive_group()
    smoothing.add_argument('--single-ref', dest='singleRef',
                           action='store_true', default=True,
                           help='one histogram for the whole image (default, '
                                'and what makes --sigma 0 do something).')
    smoothing.add_argument('--no-single-ref', dest='singleRef',
                           action='store_false',
                           help='keep one histogram per column and per row: '
                                'assumes nothing about the specimen, and '
                                'therefore estimates less.')
    addCommonArguments(estimate)

    match = subparsers.add_parser(
        'match', help='find the orientation of an external gain.')
    match.add_argument('--estimated', required=True,
                       help='gain estimated from the movies (the target).')
    match.add_argument('--external', required=True,
                       help='gain file to orient.')
    match.add_argument('--output', required=True,
                       help='mrc to write the oriented gain to.')
    match.add_argument('--stats', default='',
                       help='optional json with the decision (rotations, '
                            'mirror, shift, inversion, correlation).')

    normalize = subparsers.add_parser(
        'normalize', help='divide a gain by its own mean.')
    normalize.add_argument('--input', required=True)
    normalize.add_argument('--output', required=True)
    normalize.add_argument('--stats', default='')

    return parser


def addCommonArguments(parser):
    """ The arguments shared with the dose program, and the device ones. """
    parser.add_argument('--reader', choices=READERS, default=READER_VITRIO,
                        help='image IO back-end (default: %(default)s).')
    parser.add_argument('--eer-frames', type=int, default=DEFAULT_EER_FRAMES,
                        help='subframes of an EER movie grouped into one '
                             'fraction (default: %(default)s).')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='IO threads of the reader (default: %(default)s).')
    parser.add_argument('--memory-budget-mb', type=int,
                        default=DEFAULT_MEMORY_BUDGET_MB,
                        help='the sampled frames of a movie are kept in memory '
                             'while they fit in this many megabytes; beyond it '
                             'the movie is read again on every iteration '
                             '(default: %(default)s MB).')
    parser.add_argument('--device', choices=gc.DEVICES, default=gc.DEVICE_AUTO,
                        help='run the arithmetic on the GPU, on the CPU, or on '
                             'whichever is there (default: %(default)s).')
    # Strings and not ints on purpose: when the scheduler has no GPU left for
    # the step, pyworkflow leaves the %(GPU)s placeholder in the command, and an
    # argparse that cannot parse its own argument would kill a run that is
    # perfectly able to go on without a card. parseGpuIds sorts it out.
    parser.add_argument('--gpus', nargs='*', default=[],
                        help='physical GPU ids to use. Keep this the LAST '
                             'argument of the command line: pyworkflow expands '
                             '%%(GPU)s with the ids separated by spaces, so '
                             'anything written after it is swallowed.')
    parser.add_argument('--overwrite', action='store_true',
                        help='estimate again the movies that already have a '
                             'result.')
    parser.add_argument('--verbose', '-v', action='count', default=0,
                        help='report every movie as it is estimated.')


def parseGpuIds(values):
    """ The ids pyworkflow left on the command line, numbers only. """
    ids, ignored = [], []

    for value in values or []:
        try:
            ids.append(int(value))
        except (TypeError, ValueError):
            ignored.append(str(value))

    if ignored:
        print('hermes: ignoring the GPU argument %s: the scheduler assigned no '
              'GPU to this step. Estimating on whatever device is available.'
              % ' '.join(ignored), file=sys.stderr)

    return ids


# --------------------------------------------------------------------------
# manifest and results
# --------------------------------------------------------------------------
def readManifest(path):
    """ Manifest entries, sorted by id so the results do not depend on the order
    the protocol happened to write them in.
    """
    with open(path) as f:
        entries = json.load(f)

    if isinstance(entries, dict):  # tolerate {"movies": [...]}
        entries = entries.get('movies', [])

    if not isinstance(entries, list):
        raise ValueError('The manifest must be a list of movie descriptions.')

    for entry in entries:
        if 'id' not in entry or 'filename' not in entry:
            raise ValueError('Manifest entry without id or filename: %s'
                             % entry)

    return sorted(entries, key=lambda e: int(e['id']))


def gainPath(outputDir, movieId):
    return os.path.join(outputDir, GAIN_FILE_PATTERN % int(movieId))


def statsPath(outputDir, movieId):
    return os.path.join(outputDir, GAIN_STATS_PATTERN % int(movieId))


def writeJson(path, content):
    """ Written atomically: the protocol trusts every json it can open. """
    tmpPath = '%s.tmp' % path
    directory = os.path.dirname(tmpPath)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(tmpPath, 'w') as f:
        json.dump(content, f, indent=1, sort_keys=True)

    os.replace(tmpPath, path)

    return path


def writeResult(outputDir, movieId, result):
    return writeJson(statsPath(outputDir, movieId), result)


def isDone(outputDir, movieId):
    """ A movie is estimated when its json says so and the image is there. """
    fn = statsPath(outputDir, movieId)

    if not os.path.exists(fn):
        return False

    try:
        with open(fn) as f:
            result = json.load(f)
    except (OSError, ValueError):
        return False

    return not result.get('error') and os.path.exists(gainPath(outputDir,
                                                               movieId))


# --------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------
def frameSource(reader, path, frames, memoryBudgetBytes, verbose=False):
    """ A callable giving a fresh iterator over `frames` of `path`.

    The estimation goes over the sampled frames once per pass (the observed sum
    first, then one per iteration), so whether they fit in memory is the
    difference between reading a movie once and reading it three times. It is
    decided here, from the header, and reported in the result: a movie that did
    not fit is not a failure, it is only slower, and saying so is the difference
    between a user who understands a slow run and a user who files a bug about
    one.
    """
    rows, columns = reader.imageShape(path)
    frameBytes = int(rows) * int(columns) * np.dtype(np.float32).itemsize
    needed = frameBytes * max(1, len(frames))
    cache = needed <= memoryBudgetBytes

    if not cache and verbose:
        print('hermes: the %d sampled frame(s) of %s need %.1f MB, above the '
              'memory budget; the movie is read again on every iteration.'
              % (len(frames), os.path.basename(path), needed / 1024 ** 2),
              file=sys.stderr)

    cached = {'frames': None}

    def stream():
        for _, buffer in reader.iterFrames(path, frames):
            for index in range(buffer.shape[0]):
                yield buffer[index]

    def openFrames():
        if not cache:
            return stream()

        if cached['frames'] is None:
            # Copies: the reader reuses nothing, but a view of a chunk buffer
            # would keep the whole chunk alive for as long as the frame lives,
            # and the point of caching is to spend less, not more.
            cached['frames'] = [frame.copy() for frame in stream()]

        return iter(cached['frames'])

    openFrames.cached = cache
    openFrames.bytesNeeded = needed

    return openFrames


# --------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------
def estimateOne(entry, reader, args, sigmas, budget, backend, gainCache,
                outputDir):
    """ One movie, end to end: frames, correction, image, statistics. """
    path = entry['filename']
    nFrames = int(entry.get('nFrames') or 0)

    if nFrames <= 0:
        nFrames = reader.numberOfFrames(path)

    if isEer(path):
        # An EER is read in groups of eerFrames; asking for a frame beyond them
        # is asking for a frame that does not exist.
        nFrames = min(nFrames, reader.eerFrames)

    frames = gc.framesForStep(nFrames, args.frame_step)

    if not frames:
        raise ValueError('nothing to estimate with, the movie has %s frame(s)'
                         % nFrames)

    externalPath = entry.get('gainImage')
    external = None

    if externalPath:
        if externalPath not in gainCache:
            gainCache[externalPath] = readImage(externalPath)

        external = gainCache[externalPath]

    openFrames = frameSource(reader, path, frames, budget,
                             verbose=args.verbose > 0)
    started = time.time()
    correction, info = gc.estimateGain(openFrames, gain=external, sigmas=sigmas,
                                       singleRef=args.singleRef,
                                       iterations=args.iterations,
                                       backend=backend)
    chosen = [choice for iteration in info['iterations'] for choice in iteration]
    result = gc.gainStats(correction)
    result.update({'framesUsed': frames,
                   'nFrames': nFrames,
                   'framesCached': openFrames.cached,
                   'sigmaColumn': _meanSigma(chosen, 'sigmaColumn'),
                   'sigmaRow': _meanSigma(chosen, 'sigmaRow'),
                   'elapsedSec': round(time.time() - started, 2),
                   'gainFile': gainPath(outputDir, entry['id'])})
    writeImage(result['gainFile'], correction)

    return result


def _meanSigma(chosen, key):
    values = [c[key] for c in chosen if c.get(key) is not None]

    return round(float(np.mean(values)), 4) if values else None


def runEstimate(args):
    entries = readManifest(args.manifest)
    os.makedirs(args.output_dir, exist_ok=True)

    todo, skipped = [], 0

    for entry in entries:
        if not args.overwrite and isDone(args.output_dir, entry['id']):
            skipped += 1
        else:
            todo.append(entry)

    if not todo:
        print('hermes: %d movie(s) already estimated, nothing to do.' % skipped)

        return 0

    # Before any jax import: the device selection has to reach the CUDA context
    # before the first tensor does.
    backend = gc.selectBackend(args.device, parseGpuIds(args.gpus))
    print('hermes: estimating %d movie(s) on %s.' % (len(todo),
                                                     backend.describe()))

    try:
        reader = createReader(args.reader, eerFrames=args.eer_frames,
                              workers=args.workers, cache=len(todo),
                              memoryBudgetMb=args.memory_budget_mb)
    except ImportError as e:
        raise SystemExit('hermes: the %s reader cannot be imported (%s). '
                         'Reinstall the plugin, or pass --reader imagehandler '
                         'to read without it.' % (args.reader, e))

    sigmas = gc.sigmaList(args.max_sigma, args.sigma_step,
                          None if args.sigma is None else float(args.sigma))
    budget = max(1, args.memory_budget_mb) * 1024 * 1024
    gains = {}  # the same external gain is read once per batch
    measured = 0

    for entry in todo:
        movieId = int(entry['id'])
        result = {'id': movieId,
                  'filename': entry['filename'],
                  'frameStep': args.frame_step,
                  'iterations': args.iterations,
                  'sigmas': sigmas,
                  'singleRef': bool(args.singleRef),
                  'backend': backend.name,
                  'backendDevice': backend.device,
                  'externalGain': entry.get('gainImage') or None,
                  'reader': reader.name,
                  'error': None}

        try:
            result.update(estimateOne(entry, reader, args, sigmas, budget,
                                      backend, gains, args.output_dir))
            measured += 1

            if args.verbose:
                print('movie_%06d gain: mean=%.4f stdev=%.4f [min=%.4f, '
                      'max=%.4f] on %s'
                      % (movieId, result['mean'], result['std'], result['min'],
                         result['max'], backend.name))
        except Exception as e:
            result['error'] = '%s: %s' % (type(e).__name__, e)
            traceback.print_exc(file=sys.stderr)
            print('hermes: movie %s could not be estimated -> %s'
                  % (movieId, result['error']), file=sys.stderr)

        writeResult(args.output_dir, movieId, result)

    print('hermes: estimated %d movie(s), %d failed, %d already done, on %s.'
          % (measured, len(todo) - measured, skipped, backend.describe()))

    return 0 if measured else 1


def describeDecision(decision):
    parts = ['%d x 90 degrees counterclockwise' % decision['rotations']]

    if decision['mirror']:
        parts.append('mirrored horizontally')

    parts.append('shifted by %s' % (decision['shift'],))

    if decision['inverted']:
        parts.append('inverted')

    return ', '.join(parts)


def runMatch(args):
    started = time.time()
    estimated = readImage(args.estimated)
    external = readImage(args.external)
    oriented, decision = gc.matchOrientation(external, estimated)
    writeImage(args.output, oriented)
    decision.update({'estimated': args.estimated, 'external': args.external,
                     'output': args.output,
                     'elapsedSec': round(time.time() - started, 2)})

    if args.stats:
        writeJson(args.stats, decision)

    print(gc.orientationReport(decision))
    print('hermes: external gain oriented as %s (%s, correlation %.4f).'
          % (args.output, describeDecision(decision),
             decision['correlation']))

    return 0


def runNormalize(args):
    started = time.time()
    gain = readImage(args.input)
    normalized = gc.normalizeGain(gain)
    writeImage(args.output, normalized)

    if args.stats:
        writeJson(args.stats, {'input': args.input, 'output': args.output,
                               'meanBefore': float(np.mean(gain)),
                               'meanAfter': float(np.mean(normalized)),
                               'std': float(np.std(normalized)),
                               'elapsedSec': round(time.time() - started, 2)})

    print('hermes: gain normalized to mean 1 as %s.' % args.output)

    return 0


def main(argv=None):
    args = buildParser().parse_args(argv)

    try:
        if args.mode == 'estimate':
            return runEstimate(args)
        elif args.mode == 'match':
            return runMatch(args)

        return runNormalize(args)
    except SystemExit:
        raise
    except Exception as e:
        # A failure of the program itself (an unreadable manifest, a gain file
        # that is not an image) and not of one movie: the protocol reads the
        # status, and the movies it could not do stay undone.
        print('hermes: the gain program failed -> %s' % e, file=sys.stderr)
        traceback.print_exc(file=sys.stderr)

        return 1


if __name__ == '__main__':
    sys.exit(main())
