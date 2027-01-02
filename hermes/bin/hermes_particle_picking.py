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
""" Unsupervised particle picking of a block of micrographs.

Called from the protocol's runJob. It reads a manifest of micrographs, downsamples
each to the working pixel size, runs the shared numerical core (hermes.lib.picking)
on GPU (jax) or CPU, and writes one JSON per micrograph with its coordinates.

Three coordinate sets are written per micrograph so a later consensus protocol can
combine them: `candidates` (the recall-first null-calibrated detections),
`population` (the subset that also passes the block's population/size evidence)
and `coordinates` (the final, contamination-filtered set). All are in the
micrograph's own native pixels.

The first block of a run may carry --build-model: it then fits the dataset-level
model (size distribution + populations) from the block and saves it, and applies
it to the block as well. Later blocks carry --model and only apply it.
"""
import argparse
import json
import os
import sys
import time

# Single-threaded BLAS before numpy: the model fit may use a process pool and a
# forked numpy with live BLAS threads can deadlock (same rule as the CTF program).
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_var] = '1'

# GPU selection must precede the jax import.
_DEVICE = 'auto'
#: JAX reserves three quarters of every visible card for itself at import, which is
#: the right default for a training process that will want it all and the wrong one
#: for a picker whose working set is one downsampled micrograph. Without this a
#: second hermes process on the same machine cannot even start its context, and the
#: first has no intention of giving anything back.
os.environ.setdefault('XLA_PYTHON_CLIENT_MEM_FRACTION', '.4')
#: XLA spends ~40 s compiling the detection pipeline for a given image shape, and
#: the picker is a fresh process per block, so without a disk cache every block
#: pays that compilation again. The cache is keyed by op graph and shape: warm it
#: once and later blocks on same-sized micrographs start picking immediately.
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',
                      os.path.join(os.path.expanduser('~'), '.cache', 'hermes_xla'))


def _selectDevice():
    global _DEVICE
    if _DEVICE == 'auto':
        import shutil
        _DEVICE = 'cuda' if shutil.which('nvidia-smi') else 'cpu'
    if _DEVICE == 'cuda':
        os.environ['JAX_PLATFORMS'] = 'cuda'
    elif _DEVICE == 'cpu':
        os.environ['JAX_PLATFORMS'] = 'cpu'
    return _DEVICE


def _resolveWorkers(requested, device):
    """How many micrographs to detect at once.

    The GPU is one device that a process pool would only oversubscribe, so it
    always runs with 1. On the CPU the default is a conservative fraction of the
    cores (the detection is single-threaded per worker, so one worker per core
    until the block is too small to fill them all); a positive `requested`
    overrides it for a run that knows its neighbours.
    """
    if device == 'cuda':
        return 1
    if requested and requested > 0:
        return max(1, int(requested))
    return max(1, min(os.cpu_count() or 1, 8))


# Running from a devel checkout without the package installed.
_HERE = os.path.dirname(os.path.abspath(__file__))
try:
    import hermes  # noqa: F401
except ImportError:  # pragma: no cover - depends on the installation
    sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

import numpy as np  # noqa: E402
import mrcfile  # noqa: E402
from scipy import ndimage  # noqa: E402

#: the shape of an empty column, so that a failed micrograph's record has every
#: key a good one has
_EMPTY_COLUMN = {'x': [], 'y': [], 'score': [], 'diameter': [], 'population': []}


def _errorPayload(params, message):
    """The record a micrograph gets when it could not be picked. It carries
    every key a good record has - a protocol that has to guess which keys an
    error left out is a protocol that will one day publish nothing and say
    nothing - and the reason, so the run log and the protocol's failed count
    both have something to point at."""
    return {'n': 0, 'n_candidates': 0, 'n_population': 0, 'n_before_border': 0,
            'box_size': params.get('box_size', 0) or 0, 'border_margin': 0.0,
            'characteristic_diameters': [], 'error': message,
            'candidates': _EMPTY_COLUMN, 'population': _EMPTY_COLUMN,
            'coordinates': _EMPTY_COLUMN}

PICK_FILE_PATTERN = 'micrograph_%06d.json'
MODEL_FILE = 'picking_model.npz'


def build_parser():
    p = argparse.ArgumentParser(description='Unsupervised particle picking.')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--model', default='', help='saved model to apply; empty to build')
    p.add_argument('--build-model', action='store_true')
    p.add_argument('--working-pixel-size', type=float, default=3.0,
                   help='internal pixel size in A (default 3.0)')
    p.add_argument('--fp-target', type=float, default=1000.0,
                   help='null-calibrated false-peak target per Mpx (candidate rate)')
    p.add_argument('--n-surrogates', type=int, default=2)
    p.add_argument('--n-populations', type=int, default=4)
    p.add_argument('--border-margin', type=float, default=0.0,
                   help='drop boxes that do not fit: margin in native px (0 = box/2)')
    p.add_argument('--box-size', type=int, default=0,
                   help='extraction box in native px (0 = 1.5 x characteristic diameter)')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    p.add_argument('--gpu-id', type=int, default=-1,
                   help='which GPU, when device is cuda (-1 = the driver\'s choice)')
    p.add_argument('--n-workers', type=int, default=0,
                   help='CPU micrographs detected in parallel; 0 = min(cores, 8). '
                        'The GPU is one device, so it always runs with 1.')
    p.add_argument('--particle-size', type=int, default=0,
                   help='particle diameter in the NATIVE pixels of the micrographs, '
                        'as measured by a previous protocol (e.g. the estimated '
                        'width of cryoLO picking). >0 selects the simple known-size '
                        'blob picking: no model is learned or needed, no shape '
                        'analysis, and the detection is robust to the number of '
                        'particles. 0 = the unsupervised mode, which learns the '
                        'size and shape from the teaching block.')
    p.add_argument('--polarity', default='dark', choices=['dark', 'bright'],
                   help='which polarity the particles have: dark (the cryo-EM '
                        'convention, particles darker than the surrounding ice) '
                        'or bright (inverted data). The detector keeps the LoG '
                        'maxima of this polarity; the wrong choice makes it pick '
                        'noise instead of particles.')
    p.add_argument('--force', action='store_true')
    return p


def read_micrograph(path):
    with mrcfile.open(path, mode='r', permissive=True) as m:
        data = np.asarray(m.data, np.float32)
        if data.ndim == 3:
            data = data[0]
        try:
            vx, vy = float(m.voxel_size.x), float(m.voxel_size.y)
        except Exception:
            vx = vy = 0.0
    if vx <= 0 or vy <= 0:
        vx = vy = 0.0
    return data, (vx or None)


def downsample(img, shrink):
    """Shrink the image by `shrink` (>1). Returns (image, shrink) where `shrink`
    converts working px back to native px. A bilinear zoom is a mild low-pass,
    enough anti-aliasing for picking at a coarser pixel size."""
    if shrink <= 1.002:
        return img, 1.0
    out = ndimage.zoom(img, (1.0 / shrink, 1.0 / shrink), order=1)
    return out, shrink


def result_path(output_dir, item):
    return os.path.join(output_dir, PICK_FILE_PATTERN % int(item['id']))


def _say(message):
    """Progress on stderr, flushed. The run log is read WHILE the step runs, and
    a buffered line is a line that arrives after it was useful; the stages are
    named so that a slow run says out loud which one is slow."""
    sys.stderr.write('hermes picking: %s\n' % message)
    sys.stderr.flush()


def _detect(work, params, model, useGpu):
    """ Run the detection on the best backend available for this micrograph.

    The two backends are the same code and have been verified to agree to a
    hundredth of a pixel, so falling back is a change of speed and never of result.
    It is not a hypothetical path: a long block re-JITs a shape per micrograph size
    on a card that is also running the desktop, and a CUDA allocator that has run
    out is an ordinary Tuesday. Losing the micrograph over it is not.
    """
    from hermes.lib.picking import pipeline, model as modelmod

    if useGpu:
        try:
            import jax
            import jax.numpy as jnp
            pixels = jnp.asarray(work.astype(np.float32))
            out = (modelmod.apply(model, pixels, xp=jnp) if model is not None
                   else pipeline.detect_candidates(jnp, pixels, _picker(params)))
            jax.block_until_ready(out['x'])
            return out
        except Exception as error:
            sys.stderr.write('hermes picking: the GPU could not pick this '
                             'micrograph (%s: %s); continuing on the cpu\n'
                             % (type(error).__name__, error))
            try:
                import jax
                jax.clear_caches()
            except Exception:
                pass

    out = (modelmod.apply(model, work.astype(np.float32)) if model is not None
           else pipeline.detect_candidates(np, work.astype(np.float32), _picker(params)))
    return out


def _picker(params):
    from hermes.lib.picking import pipeline
    return pipeline.PickerParams(
        working_pixel_size=params['working_pixel_size'],
        fp_target_per_mpx=params['fp_target'],
        n_surrogates=params['n_surrogates'],
        fp_output_per_mpx=params.get('fp_output', 50.0),
        polarity=params.get('polarity', 'dark'))


def _detect_one(item, params, device):
    """Read, downsample and detect ONE micrograph, without a model.

    Top-level and taking only picklable arguments, so it runs in a worker
    process of a CPU process pool: the GIL makes *threads* the wrong tool for
    numpy, and a block of N micrographs is N independent problems, so a separate
    interpreter per micrograph is what actually splits the wall clock across
    cores (24 mics / 8 cores runs ~8x shorter than the serial loop). It returns
    `(out, factor, W, H)`: the candidate table on the host, the working->native
    scale factor, and the native (width, height). Detection is model-independent
    - the model only re-judges the table at publish time - so the teaching block
    and every apply block pay exactly the same one-detection-each cost.
    """
    tStart = time.time()
    data, header_px = read_micrograph(item['filename'])
    # the protocol knows the sampling rate, so the manifest wins; the MRC header is
    # the fallback for ad-hoc runs.
    native_px = item.get('samplingRate') or header_px or 1.0
    if native_px <= 0:
        native_px = 1.0
    # shrink so that one working pixel is the target pixel size
    factor = params['working_pixel_size'] / native_px
    work, factor = downsample(data, factor)
    # factor now converts working px back to native px
    W, H = data.shape[1], data.shape[0]
    del data

    out = _detect(work, params, None, useGpu=(device == 'cuda'))
    # the elapsed is measured INSIDE the worker (the compute of this one micrograph,
    # not the queue wait), so the run log can attribute time per micrograph and per
    # stage even when a whole block is detected across cores at once
    return {k: np.asarray(v) for k, v in out.items()}, float(factor), \
        int(W), int(H), time.time() - tStart


def _detect_fixed_one(item, params, device):
    """ The simple known-size mode: read, downsample and detect ONE micrograph at
    the told particle size. Top-level and picklable like _detect_one, so it runs
    in the same worker pool. The size is in the native pixels of THIS micrograph
    (it came from a previous protocol measuring them), so it is converted to the
    working pixels through this micrograph's own sampling rate. It returns the
    same `(out, factor, W, H, secs)` shape as _detect_one so main() can treat the
    two modes alike. """
    from hermes.lib.picking import pipeline as _pl

    tStart = time.time()
    data, header_px = read_micrograph(item['filename'])
    native_px = item.get('samplingRate') or header_px or 1.0
    if native_px <= 0:
        native_px = 1.0
    factor = params['working_pixel_size'] / native_px
    work, factor = downsample(data, factor)
    W, H = data.shape[1], data.shape[0]
    del data

    # native px -> working px, the one the detection runs at
    diameter_working = params['particle_size'] * native_px / max(factor, 1e-9)
    picker = _pl.PickerParams(
        working_pixel_size=params['working_pixel_size'],
        fp_target_per_mpx=params['fp_target'], n_surrogates=params['n_surrogates'],
        polarity=params.get('polarity', 'dark'))
    useGpu = device == 'cuda'
    if useGpu:
        try:
            import jax
            import jax.numpy as jnp
            pixels = jnp.asarray(work.astype(np.float32))
            out = _pl.detect_fixed_size(jnp, pixels, picker, diameter_working)
            jax.block_until_ready(out['x'])
        except Exception as error:
            sys.stderr.write('hermes picking: the GPU could not pick this '
                             'micrograph (%s: %s); continuing on the cpu\n'
                             % (type(error).__name__, error))
            useGpu = False
    if not useGpu:
        out = _pl.detect_fixed_size(np, work.astype(np.float32), picker,
                                    diameter_working)
    return {k: np.asarray(v) for k, v in out.items()}, float(factor), \
        int(W), int(H), time.time() - tStart


def _publish_one(item, out, factor, W, H, model, params):
    """Apply the model to a detected table and build the three output sets.
    Kept in-process: it is a few hundred rows of numpy and never the bottleneck
    (the teaching block's table is published from the very detection it was
    learned from, so a micrograph is detected once, not twice)."""
    from hermes.lib.picking import model as modelmod
    out = modelmod.apply(model, pool=out)

    x = np.asarray(out['x'], np.float64)
    y = np.asarray(out['y'], np.float64)
    # back to native pixels of the micrograph (working px * shrink = native px)
    x = x * factor
    y = y * factor
    diam = np.asarray(out['diameter'], np.float64) * factor
    score = np.asarray(out['score'], np.float64)
    pop = np.asarray(out.get('population', np.zeros(len(x), int)), int)
    pw = np.asarray(out.get('particle_weight', np.ones(len(x))), np.float64)
    # True when the candidate clears the OPERATING-POINT null (a far stricter
    # calibration of the same null than the pool's) with a contamination penalty
    # low enough to trust. This, and not the score, is what makes the definitive
    # set a bound on what is published rather than a ranking of it.
    definitive = np.asarray(out.get('definitive', np.ones(len(x), bool)), bool)
    # The OPERATING-POINT null z (the strict, 50-false-peaks-per-Mpx calibration of
    # the same null that produced the pool's looser one). `>= 1.0` means "this peak
    # stands above the noise field at the rate we are willing to publish at", which
    # is the floor every EXPOSED set sits on: the 1000/Mpx pool is a fitting
    # substrate for the model, not something a user should ever be shown.
    out_sig = np.asarray(out.get('output_significance',
                                 np.full(len(x), np.inf)), np.float64)

    n = len(x)
    # border margin (native px): a coordinate whose extraction box would run off the
    # micrograph is unextractable, so it is dropped from every set. This is the
    # specific failure of the reference (cryoEF) picking the user asked us to beat.
    box = params.get('box_size', 0) or 0
    if box <= 0 and n:
        # No size mode crossed the significance the model asks for, and the user
        # asked for no box either. The measurements this micrograph just produced
        # still say how big its particles are, and a box is 1.5 diameters: the
        # alternative - box 0 - silently disables the border margin and is the
        # exact defect the reference picking has (coordinates whose extraction
        # box runs off the micrograph). main() adopts the first value published
        # here, so one dataset ends up with one box.
        # The median is taken over the DEFINITIVE candidates, not the pool: the
        # pool is calibrated to a thousand false peaks per megapixel and on real
        # data those are small, so the pool's median measured the noise (16 px
        # for 130 px particles) and quietly disarmed the border rule.
        d = diam[definitive] if np.any(definitive) else diam
        box = int(round(1.5 * float(np.median(d))))
    margin = params.get('border_margin', 0) or 0
    if margin <= 0 and box > 0:
        margin = 0.5 * box
    border_ok = np.ones(n, bool)
    if margin > 0:
        border_ok = (x >= margin) & (x <= W - margin) & (y >= margin) & (y <= H - margin)

    # Three sets, deliberately nested (coordinates ⊆ population ⊆ candidates) and
    # all sitting on the OPERATING null, so that each is a coherent quality tier of
    # the same reasonable peaks rather than the raw 1000/Mpx pool wearing three
    # names. The pool is the model's fitting substrate; what a user or a consensus
    # protocol is shown is the detector's confident peaks, then the model's opinion
    # of them, then the confident subset of that opinion:
    #   candidates  peaks that clear the operating null - the detector's honest
    #               recall-first set at the publish rate, no model veto;
    #   population  those the model assigns to a particle population, at any
    #               strength - the model's opinion, unreduced;
    #   coordinates the definitive estimate: a particle population at half its
    #               full weight or better, clean enough and far enough above the
    #               null that publishing it costs a bounded number of false points.
    # A later consensus protocol combines these per-micrograph sets across runs.
    clears_null = out_sig >= 1.0
    cand_mask = border_ok & clears_null
    pop_mask = border_ok & clears_null & (pw > 0.0)
    main_mask = border_ok & definitive & (pw >= 0.5)
    modes = model.size_modes if model is not None else ()
    return {
        'n': int(main_mask.sum()),
        'n_candidates': int(cand_mask.sum()),
        'n_population': int(pop_mask.sum()),
        'n_before_border': n,
        'box_size': box,
        'border_margin': float(margin),
        'characteristic_diameters': [float(d) * factor for d in modes],
        'candidates': _col(x, y, score, diam, pop, cand_mask),
        'population': _col(x, y, score, diam, pop, pop_mask),
        'coordinates': _col(x, y, score, diam, pop, main_mask),
    }


def _publish_fixed_size(item, out, factor, W, H, params):
    """ The simple known-size mode's three sets, all at the told size and nested by
    significance against the micrograph's own null:

      candidates  every peak of this size the permissive rate kept (recall first);
      population  those at the geometric-mean rate - a middle tier of confidence;
      coordinates those at the strict rate, which on a micrograph with no blobs of
                  this size bounds the false points it can be asked to publish.

    There is no model here, so the tiers are cuts of one detection at three
    calibrated rates, and the population column is -1 (no populations were
    learned). The score is the significance at the strict rate. The border rule
    is the same as the model mode, and the box comes from the told size when the
    user gave none: 1.5 times the diameter, which is the usual extraction box.
    """
    x = np.asarray(out['x'], np.float64) * factor
    y = np.asarray(out['y'], np.float64) * factor
    diam = np.asarray(out['diameter'], np.float64) * factor
    score = np.asarray(out['score'], np.float64)
    mid_sig = np.asarray(out['mid_significance'], np.float64)
    out_sig = np.asarray(out['output_significance'], np.float64)
    n = len(x)

    size = params.get('particle_size', 0) or 0
    box = params.get('box_size', 0) or 0
    if box <= 0 and size > 0:
        # The box is the particle size itself, not 1.5x it: the size here usually
        # came from the previous picking's box size (cryolo), whose box IS its
        # extraction box, so matching it keeps the two pickers' outputs extractable
        # at the same box. A larger box is still available as an explicit choice.
        box = int(round(size))
    margin = params.get('border_margin', 0) or 0
    if margin <= 0 and box > 0:
        margin = 0.5 * box
    border_ok = np.ones(n, bool)
    if margin > 0:
        border_ok = ((x >= margin) & (x <= W - margin)
                     & (y >= margin) & (y <= H - margin))

    pop = np.full(n, -1, int)
    cand_mask = border_ok
    pop_mask = border_ok & (mid_sig >= 1.0)
    main_mask = border_ok & (out_sig >= 1.0)
    return {
        'n': int(main_mask.sum()),
        'n_candidates': int(cand_mask.sum()),
        'n_population': int(pop_mask.sum()),
        'n_before_border': n,
        'box_size': box,
        'border_margin': float(margin),
        'characteristic_diameters': [float(size)] if size > 0 else [],
        'candidates': _col(x, y, score, diam, pop, cand_mask),
        'population': _col(x, y, score, diam, pop, pop_mask),
        'coordinates': _col(x, y, score, diam, pop, main_mask),
    }


def _col(x, y, score, diam, pop, mask):
    m = np.asarray(mask, bool)
    return {'x': [float(v) for v in x[m]],
            'y': [float(v) for v in y[m]],
            'score': [float(v) for v in score[m]],
            'diameter': [float(v) for v in diam[m]],
            'population': [int(v) for v in pop[m]]}


def pick_item(item, params, model, device, cached=None):
    """Detect one micrograph (reusing `cached` when it was already detected while
    teaching) and publish it. The direct entry point for callers and the tests;
    the binary drives `_detect_one`/`_publish_one` itself so it can detect the
    whole block in parallel first and publish afterwards."""
    if (params.get('particle_size', 0) or 0) > 0:
        if cached is not None:
            out, factor, W, H, _secs = cached
        else:
            out, factor, W, H, _secs = _detect_fixed_one(item, params, device)
        return _publish_fixed_size(item, out, factor, W, H, params)
    if cached is not None:
        out, factor, W, H, _secs = cached
    else:
        out, factor, W, H, _secs = _detect_one(item, params, device)
    return _publish_one(item, out, factor, W, H, model, params)


def load_model(path):
    """Read a saved model; the picker params are set by the caller from the CLI."""
    from hermes.lib.picking import model as modelmod
    d = np.load(path)
    m = modelmod.Model()
    m.size_modes = tuple(float(v) for v in d['size_modes'].tolist())
    m.size_z = tuple(float(v) for v in d['size_z'].tolist()) if 'size_z' in d else ()
    m.centroids = d['centroids'] if 'centroids' in d else None
    m.covariances = d['covariances'] if 'covariances' in d else None
    m.weights = d['weights'] if 'weights' in d else None
    m.population_scores = d['population_scores'] if 'population_scores' in d else None
    m.particle_pops = tuple(int(v) for v in d['particle_pops']) if 'particle_pops' in d else ()
    m.particle_amplitude = float(d['particle_amplitude']) if 'particle_amplitude' in d else 0.0
    m.feature_mean = d['feature_mean'] if 'feature_mean' in d else None
    m.feature_std = d['feature_std'] if 'feature_std' in d else None
    m.params = modelmod.ModelParams()
    return m


def save_model(model, path):
    np.savez_compressed(
        path, size_modes=np.asarray(list(model.size_modes), float),
        size_z=np.asarray(list(model.size_z), float),
        centroids=np.asarray(model.centroids, float) if model.centroids is not None else np.zeros((1, 4)),
        covariances=np.asarray(model.covariances, float) if model.covariances is not None else np.zeros((1, 4)),
        weights=np.asarray(model.weights, float) if model.weights is not None else np.zeros(1),
        population_scores=np.asarray(model.population_scores, float) if model.population_scores is not None else np.zeros(1),
        particle_pops=np.asarray(list(model.particle_pops), int),
        particle_amplitude=np.asarray(float(model.particle_amplitude), float),
        feature_mean=np.asarray(model.feature_mean, float) if model.feature_mean is not None else np.zeros(4),
        feature_std=np.asarray(model.feature_std, float) if model.feature_std is not None else np.ones(4),
        # the model's sizes are WORKING PIXELS, so it is meaningless at any other
        # pixel size; recording it lets a protocol refuse a mismatched reuse
        # instead of silently rescaling every particle it recognises.
        working_pixel_size=np.asarray(
            float(getattr(getattr(model.params, 'picker', None),
                          'working_pixel_size', 0.0) or 0.0), float))


def main():
    args = build_parser().parse_args()
    # the flag decides the platform, and `auto` decides it back: without this
    # hand-back, auto never resolved to cuda and an auto run picked on the cpu
    # while the card sat there (the protocol's default device is auto).
    global _DEVICE
    _DEVICE = args.device
    args.device = _selectDevice()

    with open(args.manifest) as f:
        manifest = json.load(f)
    items = manifest['micrographs'] if isinstance(manifest, dict) else manifest
    items = sorted(items, key=lambda it: it['id'])
    os.makedirs(args.output_dir, exist_ok=True)

    params = dict(
        working_pixel_size=args.working_pixel_size,
        fp_target=args.fp_target, n_surrogates=args.n_surrogates,
        n_populations=args.n_populations, pixel_size=0.0,
        box_size=args.box_size, border_margin=args.border_margin,
        particle_size=args.particle_size, polarity=args.polarity)

    # the two modes. known-size: the diameter is told (by a previous protocol),
    # so nothing is learned, no model file is read or written, and a micrograph
    # can be picked the moment it is read; unsupervised: the teaching block
    # learns the size and the shape, and every micrograph is judged by it.
    fixedMode = (args.particle_size or 0) > 0

    from hermes.lib.picking import pipeline as _pl
    from hermes.lib.picking import model as modelmod

    picker = _pl.PickerParams(
        working_pixel_size=args.working_pixel_size,
        fp_target_per_mpx=args.fp_target, n_surrogates=args.n_surrogates,
        polarity=args.polarity)

    # which GPU, chosen before jax is imported anywhere in this process
    if args.device == 'cuda' and args.gpu_id >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)

    nWorkers = _resolveWorkers(args.n_workers, args.device)

    # What this run is about, on screen, before any of the slow work: the size of
    # the micrographs and the resolution the detection will actually run at are the
    # two numbers a user needs to judge every other number that follows (a
    # particle "40 px" means nothing until you know 40 px of WHAT), and the two
    # thresholds say how hard the detector is being asked to work. Reading the
    # first micrograph's header is cheap and says it all.
    if items:
        try:
            first = items[0]
            with mrcfile.open(first['filename'], mode='r', permissive=True) as m:
                nW, nH = int(m.header.nx), int(m.header.ny)
                try:
                    nPx = float(first.get('samplingRate') or m.voxel_size.x or 0)
                except Exception:
                    nPx = float(first.get('samplingRate') or 0)
            if nPx <= 0:
                nPx = args.working_pixel_size
            shrink = max(args.working_pixel_size / nPx, 1.0)
            if fixedMode:
                _say('%d micrograph(s) of %dx%d px at %.3f A -> %dx%d px at '
                     '%.2f A (shrink %.2fx); particle size %d px (told); '
                     'candidate pool %.0f/Mpx, publish %.0f/Mpx'
                     % (len(items), nW, nH, nPx,
                        int(round(nW / shrink)), int(round(nH / shrink)),
                        args.working_pixel_size, shrink, args.particle_size,
                        args.fp_target, _picker(params).fp_output_per_mpx))
            else:
                _say('%d micrograph(s) of %dx%d px at %.3f A -> %dx%d px at '
                     '%.2f A (shrink %.2fx); candidate pool %.0f/Mpx, publish '
                     '%.0f/Mpx'
                     % (len(items), nW, nH, nPx,
                        int(round(nW / shrink)), int(round(nH / shrink)),
                        args.working_pixel_size, shrink,
                        args.fp_target, _picker(params).fp_output_per_mpx))
        except Exception as probeError:  # never let a cosmetic line stop a run
            _say('could not summarise the micrographs: %s: %s'
                 % (type(probeError).__name__, probeError))

    # ------------------------------------------------------------------ detect
    # Every micrograph detected once, model-free. On the CPU this is a process
    # pool - a separate interpreter per micrograph, the GIL making threads the
    # wrong tool for numpy - and the block is N independent problems, so the
    # wall clock divides across cores. On the GPU it is one device, so it runs
    # in sequence. `detections` maps id to (out, factor, W, H), or ('error',
    # message) for a micrograph that could not be read: an error is data, and the
    # model and the rest of the block go on without it.
    _say('detecting %d micrograph(s), device=%s, %d worker(s), working pixel '
         'size %.2f A%s' % (len(items), args.device, nWorkers,
                            args.working_pixel_size,
                            ', particle size %d px (told)' % args.particle_size
                            if fixedMode else ''))
    detections = {}
    t0 = time.time()
    done = [0]
    detectFn = _detect_fixed_one if fixedMode else _detect_one

    def _recordDetection(it, res):
        done[0] += 1
        if isinstance(res, tuple) and isinstance(res[0], dict):
            _say('[detect %d/%d] %s: %.1fs -> %d candidates'
                 % (done[0], len(items), os.path.basename(it['filename']),
                    res[4], len(res[0]['x'])))
        else:
            _say('[detect %d/%d] %s: %s'
                 % (done[0], len(items), os.path.basename(it['filename']), res[1]))

    if nWorkers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=nWorkers) as pool:
            futures = {pool.submit(detectFn, it, params, 'cpu'): it
                       for it in items}
            for fut in cf.as_completed(futures):
                it = futures[fut]
                try:
                    detections[it['id']] = fut.result()
                except Exception as exc:
                    detections[it['id']] = ('error', '%s: %s'
                                           % (type(exc).__name__, exc))
                _recordDetection(it, detections[it['id']])
    else:
        for it in items:
            try:
                detections[it['id']] = detectFn(it, params, args.device)
            except Exception as exc:
                detections[it['id']] = ('error', '%s: %s'
                                       % (type(exc).__name__, exc))
            _recordDetection(it, detections[it['id']])
    detectSecs = time.time() - t0
    _say('detected %d micrograph(s) in %.1fs' % (len(items), detectSecs))

    # -------------------------------------------------------------------- model
    model = None
    fitSecs = 0.0
    if fixedMode:
        # the size is told, so there is nothing to learn and nothing to apply
        _say('known-size mode: no model, the particles are %d px'
             % args.particle_size)
    elif args.model and os.path.exists(args.model):
        model = load_model(args.model)
        model.params.picker = picker
        _say('applying the model to %d micrograph(s)' % len(items))
    elif args.build_model:
        tables = [detections[it['id']][0] for it in items
                  if isinstance(detections[it['id']], tuple)
                  and isinstance(detections[it['id']][0], dict)]
        mp = modelmod.ModelParams()
        mp.picker = picker
        mp.n_populations = args.n_populations
        _say('fitting the model on %d micrograph(s), %d candidate(s)...'
             % (len(tables), sum(len(t['x']) for t in tables)))
        t1 = time.time()
        model = modelmod.fit(None, mp, tables=tables)
        save_model(model, os.path.join(args.output_dir, MODEL_FILE))
        fitSecs = time.time() - t1
        _say('model built from %d micrograph(s) in %.1fs (size modes %s, '
             'particle populations %s)' % (len(tables), fitSecs,
                                            model.size_modes, model.particle_pops))
    else:
        raise SystemExit('hermes picking: give --model or --build-model')

    # ---------------------------------------------------------------------- box
    box_size = args.box_size
    if box_size <= 0 and model is not None and model.size_modes:
        # extraction box is at native resolution: 1.5 x the characteristic
        # diameter (working px) converted to native px via the first micrograph
        first = items[0]
        native_px = first.get('samplingRate') or 1.0
        shrink = args.working_pixel_size / max(native_px, 1e-9)
        box_size = int(round(1.5 * model.size_modes[0] * max(shrink, 1.0)))
    params['box_size'] = box_size
    #: the box a SetOfCoordinates carries is one number for the whole set, so the
    #: box a micrograph had to measure for itself (see _publish_one) is adopted
    #: here and shared by every micrograph after it, rather than each set arriving
    #: with the box of whichever micrograph happened to be picked first.
    adoptBox = box_size <= 0

    # ----------------------------------------------------------------- publish
    # In-process and cheap: the model re-judges a table already in hand. The
    # teaching block's micrographs are published from the very detection it was
    # learned from, so nothing in a block is detected twice.
    ok = 0
    totalCoords = 0
    tPub = time.time()
    for idx, item in enumerate(items, 1):
        dest = result_path(args.output_dir, item)
        if os.path.exists(dest) and not args.force:
            continue
        res = detections[item['id']]
        t1 = time.time()
        if isinstance(res, tuple) and isinstance(res[0], dict):
            out, factor, W, H, _secs = res
            try:
                payload = (_publish_fixed_size(item, out, factor, W, H, params)
                           if fixedMode
                           else _publish_one(item, out, factor, W, H, model,
                                             params))
            except Exception as exc:  # per-item errors become data, never a crash
                payload = _errorPayload(params, '%s: %s'
                                        % (type(exc).__name__, exc))
        else:  # the detection itself failed; publish the empty record, with the reason
            payload = _errorPayload(params, res[1])
        if adoptBox and payload.get('box_size'):
            params['box_size'] = int(payload['box_size'])
            _say('extraction box %d px, border margin %.1f px (measured from '
                 'the particles themselves)' % (params['box_size'],
                                                payload['border_margin']))
            adoptBox = False
        tmp = dest + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f)
        os.replace(tmp, dest)
        ok += 1
        totalCoords += payload.get('n', 0)
        _say('[publish %d/%d] %s: %.1fs -> %d coordinates (%d candidates, '
             '%d population)%s'
             % (idx, len(items), os.path.basename(item['filename']),
                time.time() - t1, payload.get('n', 0),
                payload.get('n_candidates', 0), payload.get('n_population', 0),
                '  ERROR: %s' % payload['error'] if payload.get('error') else ''))

    # The stage breakdown, on one line, so a run that is slower than expected says
    # which stage is the one to look at rather than making the user time it by hand.
    publishSecs = time.time() - tPub
    _say('done: %d micrograph(s), %d coordinate(s). stages: detect %.1fs, '
         'model %.1fs, publish %.1fs, total %.1fs'
         % (ok, totalCoords, detectSecs, fitSecs, publishSecs,
            detectSecs + fitSecs + publishSecs))

    return 0 if ok or len(items) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
