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
""" hermes binary: estimate the CTF of a BATCH of micrographs.

 Launched by the protocol with runJob, never imported:

     python hermes_ctf_estimation.py --manifest mics.json --output-dir ctf/ \
         --box-size 512 --min-res 30 --max-res 5 \
         --min-defocus 5000 --max-defocus 50000 --defocus-step 100

 The protocol writes a manifest describing the micrographs of the block; this
 script estimates them one at a time and leaves, in --output-dir, one small json
 per micrograph next to the diagnostic files of the ones that asked for them.
 That json is the contract between the two halves: the protocol never reads a
 pixel, and a micrograph that already has its json is not estimated again, which
 is what makes Continue cheap.

 One process for the whole block because the import of numpy/scipy, the reader
 and the first FFT are paid once and reused; the per-micrograph work is a couple
 of seconds, so a process per micrograph would spend most of its life starting
 up.  Estimation is CPU-only on purpose: it is fast enough that a GPU would only
 add a device synchronisation point, and it leaves the cards to the protocols
 that need them.

 The numbers written here are ctffind 4.1.14's numbers, in ctffind's units and
 conventions (defocus1 >= defocus2, azimuth in [-90, 90] degrees, phase shift in
 radians).  What Scipion wants them converted into is the protocol's decision,
 not this program's.
"""
import argparse
import json
import os
import sys
import time
import traceback

# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from hermes.lib.constants import (CTF_AVROT_FILE_PATTERN, CTF_FILE_PATTERN,
                                  CTF_PSD_FILE_PATTERN)
from hermes.lib.ctfcore import estimate_ctf, CtfError


def build_parser():
    parser = argparse.ArgumentParser(
        description='Estimate the CTF of a batch of micrographs.')
    parser.add_argument('--manifest', required=True,
                        help='json file describing the micrographs of the block')
    parser.add_argument('--output-dir', required=True,
                        help='where the per-micrograph results are written')
    parser.add_argument('--pixel-size', type=float, default=0.0,
                        help='fallback pixel size in A; the manifest wins '
                             'when it carries one')
    parser.add_argument('--voltage', type=float, default=300.0,
                        help='acceleration voltage in kV')
    parser.add_argument('--cs', type=float, default=2.7,
                        help='spherical aberration in mm')
    parser.add_argument('--amp-contrast', type=float, default=0.1,
                        help='fraction of amplitude contrast')
    parser.add_argument('--box-size', type=int, default=512,
                        help='size of the amplitude spectrum to compute, in px. '
                             'Keep it even: ctffind\'s fit mask indexes the '
                             'array with an even-box assumption.')
    parser.add_argument('--min-res', type=float, default=30.0,
                        help='lowest resolution used for the fit, in A')
    parser.add_argument('--max-res', type=float, default=5.0,
                        help='highest resolution used for the fit, in A')
    parser.add_argument('--min-defocus', type=float, default=5000.0,
                        help='lowest defocus of the search, in A')
    parser.add_argument('--max-defocus', type=float, default=50000.0,
                        help='highest defocus of the search, in A')
    parser.add_argument('--defocus-step', type=float, default=100.0,
                        help='step of the coarse defocus scan, in A')
    parser.add_argument('--astig-tolerance', type=float, default=-1.0,
                        help='tolerated astigmatism in A; negative means no '
                             'restraint, which is ctffind\'s own convention')
    parser.add_argument('--phase-shift', action='store_true',
                        help='search an additional phase shift (phase plate)')
    parser.add_argument('--min-phase-shift', type=float, default=0.0,
                        help='lower bound of the phase shift search, in rad')
    parser.add_argument('--max-phase-shift', type=float, default=3.14,
                        help='upper bound of the phase shift search, in rad')
    parser.add_argument('--phase-shift-step', type=float, default=0.087,
                        help='step of the phase shift search, in rad')
    parser.add_argument('--write-psd', action='store_true',
                        help='also write the diagnostic spectrum and the 1D '
                             'curves of every micrograph')
    parser.add_argument('--force', action='store_true',
                        help='re-estimate micrographs that already have a result')
    parser.add_argument('--verbose', action='store_true')
    return parser


def result_path(output_dir, item):
    """ The per-micrograph result, scoped by id so a name collision cannot
        make one micrograph answer for another. """
    return os.path.join(output_dir, CTF_FILE_PATTERN % int(item['id']))


def read_micrograph(path):
    """ Read one micrograph as float32. mrc, or anything PIL understands. """
    import numpy as np
    if path.lower().endswith(('.mrc', '.mrcs', '.rec', '.avg')):
        import mrcfile
        with mrcfile.open(path, mode='r', permissive=True) as mrc:
            return np.ascontiguousarray(mrc.data[0] if mrc.data.ndim == 3
                                        else mrc.data, dtype=np.float32)
    from PIL import Image
    with Image.open(path) as image:
        return np.ascontiguousarray(np.array(image, dtype=np.float32))


def pixel_size_of(path, manifest_value, fallback):
    """ The pixel size of the micrograph, preferring what the file says.

    A micrograph written by a motion correction carries its own voxel size, and
    trusting it beats trusting a value copied from the set: the two disagree
    whenever the micrographs were binned after the fact, and a wrong pixel size
    biases every defocus proportionally.
    """
    if manifest_value:
        return float(manifest_value)
    if path.lower().endswith(('.mrc', '.mrcs', '.rec', '.avg')):
        try:
            import mrcfile
            with mrcfile.open(path, mode='r', permissive=True) as mrc:
                cell = float(mrc.voxel_size.x)
                if cell > 0.0:
                    return cell
        except Exception:  # a header without a usable voxel size is not fatal
            pass
    if fallback <= 0.0:
        raise CtfError('no pixel size for %s' % path)
    return float(fallback)


def write_diagnostics(output_dir, item, result):
    """ The spectrum and the 1D curves, for the viewer and for debugging. """
    import numpy as np
    micId = int(item['id'])
    try:
        import mrcfile
        with mrcfile.new(os.path.join(output_dir,
                                      CTF_PSD_FILE_PATTERN % micId),
                         overwrite=True) as mrc:
            mrc.set_data(np.asarray(result['spectrum'], dtype=np.float32))
            mrc.voxel_size = result['pixelSizeForFitting']
    except Exception:
        pass
    curve = np.asarray(result['curve'], dtype=np.float64)
    frequencies = (np.arange(curve.size, dtype=np.float64)
                   / float(result['boxSize']) / result['pixelSizeForFitting'])
    try:
        with open(os.path.join(output_dir,
                               CTF_AVROT_FILE_PATTERN % micId), 'w') as out:
            out.write('# hermes ctf estimation, 2 lines per micrograph: '
                      '#1 - spatial frequency (1/Angstroms), '
                      '#2 - 1D rotational average of the spectrum\n')
            out.write(' '.join('%.8f' % value for value in frequencies) + '\n')
            out.write(' '.join('%.8f' % value for value in curve) + '\n')
    except Exception:
        pass


def estimate_one(item, args):
    """ Estimate one micrograph and write its json. Never raises. """
    started = time.time()
    path = item['path']
    payload = {'id': int(item['id']), 'name': item['name'], 'path': path}
    try:
        image = read_micrograph(path)
        pixel_size = pixel_size_of(path, item.get('pixelSize'), args.pixel_size)
        result = estimate_ctf(
            image, pixel_size, args.voltage, args.cs, args.amp_contrast,
            box_size=args.box_size, min_resolution=args.min_res,
            max_resolution=args.max_res, min_defocus=args.min_defocus,
            max_defocus=args.max_defocus, defocus_step=args.defocus_step,
            astigmatism_tolerance=args.astig_tolerance,
            find_phase_shift=args.phase_shift,
            min_phase_shift=args.min_phase_shift,
            max_phase_shift=args.max_phase_shift,
            phase_shift_step=args.phase_shift_step,
            return_diagnostics=args.write_psd)
        payload.update({
            'defocus1': result['defocus1'],
            'defocus2': result['defocus2'],
            'azimuth': result['azimuth'],
            'phaseShift': result['phaseShift'],
            'crossCorrelation': result['crossCorrelation'],
            'resolution': result['resolution'],
            'pixelSizeForFitting': result['pixelSizeForFitting'],
            'usedPixelSize': pixel_size,
            'error': None,
        })
        if args.write_psd:
            write_diagnostics(args.output_dir, item, result)
    except CtfError as error:
        payload.update({'defocus1': -999.0, 'defocus2': -1.0, 'azimuth': -999.0,
                        'phaseShift': 0.0, 'crossCorrelation': -999.0,
                        'resolution': -999.0, 'error': str(error)})
    except Exception as error:  # a broken file must not sink the block
        payload.update({'defocus1': -999.0, 'defocus2': -1.0, 'azimuth': -999.0,
                        'phaseShift': 0.0, 'crossCorrelation': -999.0,
                        'resolution': -999.0,
                        'error': '%s: %s' % (type(error).__name__, error),
                        'traceback': traceback.format_exc()})
    payload['seconds'] = round(time.time() - started, 3)
    destination = result_path(args.output_dir, item)
    # Write-then-rename: a block killed half way must not leave a half-written
    # json that a later Continue would trust as a finished estimation.
    temporary = destination + '.tmp'
    with open(temporary, 'w') as out:
        json.dump(payload, out)
    os.replace(temporary, destination)
    return payload


def main(argv=None):
    args = build_parser().parse_args(argv)
    with open(args.manifest) as handle:
        manifest = json.load(handle)
    items = manifest.get('micrographs', manifest) if isinstance(manifest, dict) \
        else manifest
    os.makedirs(args.output_dir, exist_ok=True)

    if args.box_size % 2:
        print('hermes ctf estimation: the box size must be even, using %d'
              % (args.box_size + 1), file=sys.stderr)
        args.box_size += 1

    todo, done = [], 0
    for item in items:
        if not args.force and os.path.exists(result_path(args.output_dir, item)):
            done += 1
        else:
            todo.append(item)
    print('hermes ctf estimation: %d micrographs, %d already estimated, %d to go'
          % (len(items), done, len(todo)), file=sys.stderr)

    results = []
    for position, item in enumerate(todo, start=1):
        payload = estimate_one(item, args)
        results.append(payload)
        if args.verbose or payload['error']:
            print('  [%d/%d] %s: defocus %.1f / %.1f  angle %.2f  cc %.5f%s'
                  % (position, len(todo), item['name'], payload['defocus1'],
                     payload['defocus2'], payload['azimuth'],
                     payload['crossCorrelation'],
                     '' if not payload['error'] else '  ERROR ' + payload['error']),
                  file=sys.stderr)

    failed = sum(1 for payload in results if payload['error'])
    print('hermes ctf estimation: %d estimated, %d failed' % (len(results), failed),
          file=sys.stderr)
    # A block in which nothing at all could be estimated is a real error; one
    # bad micrograph among twenty is data, and the protocol decides what to do
    # with it.
    if results and failed == len(results):
        print('hermes ctf estimation: every micrograph of the block failed; the first '
              'error was: %s' % results[0]['error'], file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
