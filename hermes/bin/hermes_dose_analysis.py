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
""" hermes binary: measure the dose of a BATCH of movies.

 Launched by the protocol with runJob, never imported:

     python hermes_dose_analysis.py --manifest movies.json --output-dir dose/

 The protocol writes a manifest describing the movies of the batch, this
 script reads a few frames of each one and leaves one small json per movie in
 --output-dir. That file is the contract between the two halves: the protocol
 never reads a pixel, and a movie that already has its json is not measured
 again, which is what makes Continue cheap.

 Exit status is 0 when at least one movie was measured, 1 when the whole batch
 failed; individual failures are reported in the json files, not in the status.
"""
import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass

# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib.constants import (DEFAULT_EER_FRAMES, DEFAULT_FRAMES_PER_MOVIE,
                              DEFAULT_MEMORY_BUDGET_MB, DEFAULT_WORKERS,
                              DOSE_FILE_PATTERN, READERS, READER_VITRIO)
from hermes.lib.dosestats import computeStats, dosePerAngstrom2, sampleFrames
from hermes.lib.readers import (FrameMeans, FrameRequest, createReader, isEer)


@dataclass
class Plan:
    """ What will be read for one movie of the batch. """
    entry: dict
    request: FrameRequest
    nFrames: int


def parseArgs(argv=None):
    parser = argparse.ArgumentParser(
        prog='hermes_dose_analysis',
        description='Estimate the dose of a batch of movies from a few frames '
                    'of each one.')
    parser.add_argument('--manifest', required=True,
                        help='json file describing the movies of the batch: a '
                             'list of {"id", "filename", "samplingRate", '
                             '"nFrames"}.')
    parser.add_argument('--output-dir', required=True,
                        help='directory where one json per movie is written.')
    parser.add_argument('--reader', choices=READERS, default=READER_VITRIO,
                        help='image IO back-end (default: %(default)s).')
    parser.add_argument('--frames-per-movie', type=int,
                        default=DEFAULT_FRAMES_PER_MOVIE,
                        help='frames sampled per movie, evenly spread and '
                             'always including the first and the last '
                             '(default: %(default)s).')
    parser.add_argument('--frames', default='',
                        help='explicit 1-based frame numbers, as "1,20,40". '
                             'Overrides --frames-per-movie.')
    parser.add_argument('--eer-frames', type=int, default=DEFAULT_EER_FRAMES,
                        help='subframes of an EER movie grouped into one '
                             'fraction (default: %(default)s).')
    parser.add_argument('--workers', type=int, default=DEFAULT_WORKERS,
                        help='IO threads of the batched reader '
                             '(default: %(default)s).')
    parser.add_argument('--memory-budget-mb', type=int,
                        default=DEFAULT_MEMORY_BUDGET_MB,
                        help='pixels kept in flight by the batched reader '
                             '(default: %(default)s MB).')
    parser.add_argument('--overwrite', action='store_true',
                        help='measure again the movies that already have a '
                             'result file.')
    parser.add_argument('--verbose', '-v', action='count', default=0,
                        help='report the dose of every movie of the batch.')

    return parser.parse_args(argv)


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
    return os.path.join(outputDir, DOSE_FILE_PATTERN % int(movieId))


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


def planMovie(entry, reader, explicitFrames, framesPerMovie):
    """ Decide which frames of `entry` will be read.

    The frame count comes from the manifest when the protocol knows it, and
    otherwise from the file header: asking costs metadata, not pixels.
    """
    nFrames = int(entry.get('nFrames') or 0)

    if nFrames <= 0:
        nFrames = reader.numberOfFrames(entry['filename'])

    if isEer(entry['filename']):
        # An EER is read in groups of reader.eerFrames, so it cannot be read
        # past that many frames: a sample spread over more of them would land
        # in groups that do not exist and fail the whole movie.
        nFrames = min(nFrames, reader.eerFrames)

    frames = [f for f in (explicitFrames
                          or sampleFrames(nFrames, framesPerMovie)) if f >= 1]

    if not frames:
        raise ValueError('Nothing to read, the movie has %s frame(s).'
                         % nFrames)

    return Plan(entry=entry,
                request=FrameRequest(int(entry['id']), entry['filename'],
                                     tuple(frames)),
                nFrames=nFrames)


def measure(plan, frameMeans):
    """ The json content for one movie, from what the reader brought back. """
    entry = plan.entry
    base = {'id': int(entry['id']),
            'filename': entry['filename'],
            'samplingRate': float(entry['samplingRate']),
            'nFrames': plan.nFrames,
            'frames': list(plan.request.frames)}

    if frameMeans is None:
        frameMeans = FrameMeans(error='the reader returned no result')

    if frameMeans.failed:
        base['error'] = frameMeans.error

        return base

    try:
        doses = [dosePerAngstrom2(m, entry['samplingRate'])
                 for m in frameMeans.means]
        stats = computeStats(doses)
    except (ValueError, ZeroDivisionError) as e:
        base['error'] = '%s: %s' % (type(e).__name__, e)

        return base

    stats.update(base)
    stats.update({'frameMeans': [float(m) for m in frameMeans.means],
                  'frameDoses': [float(d) for d in doses],
                  'error': None})

    return stats


def buildPlans(entries, reader, explicitFrames, framesPerMovie, outputDir):
    """ Turn manifest entries into read plans, reporting up front the movies
    that cannot even be inspected so they do not hold up the batch.
    """
    plans = []

    for entry in entries:
        try:
            plans.append(planMovie(entry, reader, explicitFrames,
                                   framesPerMovie))
        except Exception as e:
            writeResult(outputDir, entry['id'],
                        {'id': int(entry['id']),
                         'filename': entry['filename'],
                         'error': '%s: %s' % (type(e).__name__, e)})
            print('hermes: cannot inspect movie %s -> %s'
                  % (entry['id'], e), file=sys.stderr)

    return plans


def buildReader(args, cache=None):
    """ The reader asked for on the command line.

    vitrio is a dependency of the plugin, so not finding it is a broken
    installation and is reported as one: quietly reading with another back-end
    would hide it. The image handler stays reachable through --reader as a
    reference for developers comparing the two, not as a supported setting.
    """
    kwargs = {'eerFrames': args.eer_frames,
              'workers': args.workers,
              'cache': cache,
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

    explicitFrames = [int(f) for f in args.frames.split(',') if f.strip()]

    todo, skipped = [], 0

    for entry in entries:
        if not args.overwrite and os.path.exists(resultPath(args.output_dir,
                                                            entry['id'])):
            skipped += 1
        else:
            todo.append(entry)

    if not todo:
        print('hermes: %d movie(s) already measured, nothing to do.' % skipped)
        return 0

    reader = buildReader(args, cache=len(todo))

    plans = buildPlans(todo, reader, explicitFrames, args.frames_per_movie,
                       args.output_dir)

    meansById = {}

    if plans:
        try:
            # One batched read for the whole batch: this is the only place in
            # hermes where pixels are touched.
            meansById = reader.readMeans([p.request for p in plans])
        except Exception as e:
            print('hermes: the %s reader failed for this batch -> %s'
                  % (reader.name, e), file=sys.stderr)
            traceback.print_exc()

    measured = 0

    for plan in plans:
        result = measure(plan, meansById.get(plan.request.key))
        result['reader'] = reader.name

        if result.get('error'):
            print('hermes: movie %s could not be measured -> %s'
                  % (plan.request.key, result['error']), file=sys.stderr)
        else:
            measured += 1

            if args.verbose:
                print('movie_%06d dose: mean=%.4f stdev=%.4f '
                      '[min=%.4f, max=%.4f] e/A2'
                      % (plan.request.key, result['mean'], result['std'],
                         result['min'], result['max']))

        writeResult(args.output_dir, plan.request.key, result)

    print('hermes: measured %d movie(s), %d failed, %d already done, '
          'reader=%s.' % (measured, len(plans) - measured, skipped,
                          reader.name))

    return 0 if measured else 1


if __name__ == '__main__':
    sys.exit(main())
