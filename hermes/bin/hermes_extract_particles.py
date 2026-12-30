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
""" hermes binary: extract the particles of a BLOCK of micrographs.

 Launched by the protocol with runJob, never imported:

     python hermes_extract_particles.py --manifest block.json --output-dir DIR

 The protocol writes a manifest describing the micrographs of the block - where
 each one is and which coordinates it has - and this script produces, for each
 of them, one stack of particles and one small json saying what came out. That
 json is the contract between the two halves: the protocol never reads a pixel,
 and a micrograph that already has its json is not extracted again, which is
 what makes Continue cheap.

 Everything between the micrograph and the stack happens here and in memory.
 xmipp runs the same work as four programs chained through temporary files, one
 set of them per micrograph; the four are in hermes/extractcore.py, they are
 applied to the same array, and the only thing written is the result. That is
 also why the whole block is one call instead of four per micrograph: a system
 call costs more than the arithmetic around it.

 The micrographs of the block are independent, so they are extracted on threads
 of their own; the blocks are independent too, and the protocol runs several of
 them as parallel steps.

 Exit status is 0 when at least one micrograph was extracted, 1 when the whole
 block failed; individual failures are in the json files, not in the status.
"""
import argparse
import json
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib.constants import (DEFAULT_DUST_THRESHOLD, DEFAULT_EER_FRAMES,
                              DEFAULT_MEMORY_CHUNK_MB, DEFAULT_OUTPUT_DTYPE,
                              DEFAULT_THREADS_PER_BLOCK, EXTRACT_DIR,
                              EXTRACT_FILE_PATTERN, OUTPUT_DTYPES,
                              READER_VITRIO, READERS, STACK_DIR,
                              STACK_FILE_PATTERN)
from hermes.lib.extractcore import MicrographExtractor
from hermes.lib.extractio import createExtractionIO

#: set by the main thread so the workers can report without racing on stdout
_lock = threading.Lock()


def report(message):
    with _lock:
        print(message, flush=True)


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        prog='hermes_extract_particles',
        description='Cut the particles of a block of micrographs out of them.')
    parser.add_argument('--manifest', required=True,
                        help='json file describing the micrographs of the '
                             'block: a list of {"id", "filename", '
                             '"coordinates"} with the positions already in '
                             'the pixels of the micrograph. A position may be '
                             'a whole number or carry a fraction, which is '
                             'rounded once, here.')
    parser.add_argument('--output-dir', required=True,
                        help='directory where one json per micrograph is '
                             'written (default: %s).' % EXTRACT_DIR)
    parser.add_argument('--stack-dir', default=None,
                        help='where the particle stacks go (default: a "stacks" '
                             'directory inside --output-dir).')
    parser.add_argument('--box-size', type=int, required=True,
                        help='edge of the extracted particle, in pixels of the '
                             'micrograph it is cut from.')
    parser.add_argument('--down-factor', type=float, default=1.0,
                        help='Fourier downsampling applied before the cut '
                             '(default: %(default)s, no downsampling).')
    parser.add_argument('--dust', type=float, default=DEFAULT_DUST_THRESHOLD,
                        help='pixels further than this many standard '
                             'deviations from the mean of the micrograph are '
                             'replaced by the median of their neighbours; zero '
                             'turns the repair off (default: %(default)s).')
    parser.add_argument('--no-invert', dest='invert', action='store_false',
                        help='keep the contrast of the micrograph instead of '
                             'inverting it.')
    parser.set_defaults(invert=True)
    parser.add_argument('--bg-radius', type=int, default=-1,
                        help='radius of the circle of background used by the '
                             'ramp normalization (default: half the box).')
    parser.add_argument('--dtype', choices=OUTPUT_DTYPES,
                        default=DEFAULT_OUTPUT_DTYPE,
                        help='data type of the stacks (default: %(default)s).')
    parser.add_argument('--io', dest='reader', choices=READERS,
                        default=READER_VITRIO,
                        help='image IO back-end (default: %(default)s).')
    parser.add_argument('--eer-frames', type=int, default=DEFAULT_EER_FRAMES,
                        help='subframes an EER micrograph is grouped into '
                             '(default: %(default)s).')
    parser.add_argument('--threads', type=int,
                        default=DEFAULT_THREADS_PER_BLOCK,
                        help='micrographs of the block extracted at the same '
                             'time (default: %(default)s).')
    parser.add_argument('--chunk-mb', type=int,
                        default=DEFAULT_MEMORY_CHUNK_MB,
                        help='pixels held at a time per micrograph '
                             '(default: %(default)s MB).')
    parser.add_argument('--overwrite', action='store_true',
                        help='extract again the micrographs that already have '
                             'a result file.')
    parser.add_argument('--verbose', '-v', action='count', default=0,
                        help='report every micrograph of the block.')

    return parser.parse_args(argv)


def readManifest(path):
    """ The manifest of a block: (entries, coordinates).

    The coordinates of a block are not in the json. Half a million of them is
    the largest thing a manifest would have to say, and json would spend a second
    and ten megabytes saying it; they go in one `.npy` next to it, which is read
    by mmap and sliced per micrograph, so the cost of handing them over is the
    cost of reading them, which is a memcpy.

    Whatever the array holds is what is cut at. A coordinate arrives whole -
    xmipp keeps one in an `int` (Particle_coords::X) and the protocol truncates
    to the same thing before writing it - and a position that has a shift folded
    into it arrives with its fraction, which the cut rounds once. Both are the
    number of pixels of the micrograph, and neither is adjusted here.
    """
    with open(path) as f:
        manifest = json.load(f)

    if isinstance(manifest, list):        # tolerate a bare list of micrographs
        manifest = {'micrographs': manifest}

    entries = manifest.get('micrographs', [])
    fnCoords = manifest.get('coordinates')
    coords = (np.load(fnCoords, mmap_mode='r') if fnCoords
              else np.zeros((0, 2), dtype=np.int32))

    for entry in entries:
        for key in ('id', 'filename'):
            if key not in entry:
                raise ValueError('Manifest entry without "%s"' % key)

        if 'coordinates' not in entry and 'count' not in entry:
            raise ValueError('Manifest entry without coordinates: micrograph '
                             '%s' % entry['id'])

    # Sorted by id so that the results do not depend on the order the protocol
    # happened to write them in.
    return sorted(entries, key=lambda e: int(e['id'])), coords


def entryCoordinates(entry, coords):
    """ The coordinates of one micrograph of the block.

    A slice of the array when the manifest points at one, which is the normal
    route; an inline list is accepted too, because a manifest is small enough to
    write by hand when something has to be reproduced.

    Read as doubles, which is what lets a position carry the fraction of a shift
    that has been folded into it: an int32 array would truncate it towards zero
    and move the particle half a pixel. Whole positions are unaffected, since
    rounding a whole number is leaving it alone.
    """
    if 'coordinates' in entry:
        return np.asarray(entry['coordinates'], dtype=np.float64)

    offset = int(entry.get('offset', 0))
    count = int(entry['count'])
    part = coords[offset:offset + count]

    if len(part) != count:
        # The manifest and its array are written together by one protocol, so
        # disagreeing means one of them was truncated or overwritten; cutting
        # the micrograph with fewer coordinates than it was told it had would
        # silently lose particles.
        raise ValueError('micrograph %s declares %d coordinate(s) at offset %d '
                         'and the array holds %d'
                         % (entry['id'], count, offset, len(part)))

    return np.asarray(part, dtype=np.float64)


def resultPath(outputDir, micId):
    return os.path.join(outputDir, EXTRACT_FILE_PATTERN % int(micId))


def stackPath(stackDir, micId):
    return os.path.join(stackDir, STACK_FILE_PATTERN % int(micId))


def writeResult(outputDir, micId, result):
    """ One json per micrograph, written atomically.

    A half-written file would be trusted by a later Continue as the record of a
    micrograph that was extracted, and the particles it describes would be
    missing forever without anyone noticing.
    """
    fn = resultPath(outputDir, micId)
    tmpFn = fn + '.tmp'

    with open(tmpFn, 'w') as f:
        json.dump(result, f)

    os.replace(tmpFn, fn)

    return fn


def extractOne(io, entry, args, stackDir, coords):
    """ The json content for one micrograph: what came out, or why not.

    The particles are described by two parallel arrays rather than by a copy of
    their coordinates: the protocol has the coordinates already, and what it
    cannot know is which of them survived the cut, so `kept` says it by index
    and nothing has to be matched by position afterwards.
    """
    micId = int(entry['id'])
    base = {'id': micId, 'filename': entry['filename'],
            'boxSize': int(args.box_size), 'dtype': args.dtype,
            'stack': os.path.basename(stackPath(stackDir, micId))}

    coordinates = entryCoordinates(entry, coords)

    if coordinates.size == 0:
        base.update({'error': None, 'count': 0, 'kept': [],
                     'localAverage': [], 'dropped': 0, 'repaired': 0,
                     'stack': None})

        return base

    stack = stackPath(stackDir, micId)
    image = io.read(entry['filename'])
    extractor = MicrographExtractor(
        image, coordinates, args.box_size, downFactor=args.down_factor,
        dustFactor=args.dust, invert=args.invert,
        bgRadius=None if args.bg_radius <= 0 else args.bg_radius,
        chunkBytes=args.chunk_mb * 1024 * 1024)
    del image

    base.update({'count': extractor.count, 'dropped': extractor.dropped,
                 'repaired': extractor.repaired,
                 'shape': list(extractor.shape),
                 'contrast': [extractor.dmin, extractor.dmax],
                 'kept': [int(i) for i in extractor.kept]})

    handle = io.openStack(stack, extractor.count, extractor.boxSize, args.dtype)
    localAverage = []

    try:
        for chunk in extractor:
            handle.write(chunk.boxes, chunk.start)
            localAverage.extend(float(v) for v in chunk.localAverage)

        if handle.written != extractor.count:
            raise RuntimeError('%d of the %d particle(s) were written'
                               % (handle.written, extractor.count))

        handle.close()
    except Exception:
        handle.abort()
        raise

    # The extractor is the arithmetic and it has said all it has to say; the
    # memory it holds is the micrograph, which is the largest thing here.
    del extractor

    base.update({'localAverage': localAverage, 'error': None})

    return base


def main(argv=None):
    args = parseArgs(argv)
    outputDir = args.output_dir
    stackDir = args.stack_dir or os.path.join(outputDir, STACK_DIR)
    os.makedirs(outputDir, exist_ok=True)
    os.makedirs(stackDir, exist_ok=True)

    try:
        entries, coords = readManifest(args.manifest)
    except Exception as e:
        print('hermes: cannot read the manifest %s -> %s' % (args.manifest, e),
              file=sys.stderr)

        return 1

    if not args.overwrite:
        done = [e for e in entries
                if os.path.exists(resultPath(outputDir, e['id']))]

        if done:
            report('Skipping %d micrograph(s) already extracted.' % len(done))
            entries = [e for e in entries
                        if not os.path.exists(resultPath(outputDir, e['id']))]

    if not entries:
        report('Nothing to extract, every micrograph of the block is done.')

        return 0

    try:
        io = createExtractionIO(args.reader, eerFrames=args.eer_frames,
                                workers=max(1, args.threads))
    except ImportError as e:
        print('hermes: %s' % e, file=sys.stderr)

        return 1

    report('Extracting %d micrograph(s), box %d, dtype %s, %s.'
           % (len(entries), args.box_size, args.dtype,
              '%d threads' % args.threads if args.threads > 1 else 'one thread'))

    def work(entry):
        micId = int(entry['id'])

        try:
            result = extractOne(io, entry, args, stackDir, coords)
        except Exception as e:
            # One unreadable micrograph is its own news and not the block's:
            # the protocol reads the json files to know what happened, so the
            # failure has to be in one of them.
            traceback.print_exc(file=sys.stderr)
            result = {'id': micId, 'filename': entry['filename'],
                      'error': '%s: %s' % (type(e).__name__, e), 'count': 0,
                      'kept': [], 'localAverage': [], 'dropped': 0,
                      'repaired': 0, 'stack': None}

        writeResult(outputDir, micId, result)

        if args.verbose:
            report('  %s: %d particle(s), %d coordinate(s) out of the '
                   'micrograph.' % (entry['filename'], result.get('count', 0),
                                    result.get('dropped', 0)))

        return result

    if len(entries) > 1 and args.threads > 1:
        with ThreadPoolExecutor(max_workers=min(args.threads,
                                                len(entries))) as pool:
            results = list(pool.map(work, entries))
    else:
        results = [work(entry) for entry in entries]

    failed = [r for r in results if r.get('error')]
    extracted = [r for r in results if not r.get('error')]
    particles = sum(r.get('count', 0) for r in extracted)
    dropped = sum(r.get('dropped', 0) for r in extracted)

    for result in failed:
        print('hermes: micrograph %s could not be extracted -> %s'
              % (result['id'], result['error']), file=sys.stderr)

    report('%d micrograph(s) extracted, %d particle(s); %d coordinate(s) '
           'dropped for going out of the micrograph; %d micrograph(s) failed.'
           % (len(extracted), particles, dropped, len(failed)))

    return 0 if extracted or not results else 1


if __name__ == '__main__':
    sys.exit(main())
