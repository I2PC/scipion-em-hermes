""" The picker pipeline, assembled (Section 5).

`detect_candidates` runs the detection on a single, already-downsampled micrograph
and `pick_image` is the answer, its definitive subset; both are written against
`xp` (numpy or jax.numpy) and return host numpy arrays, so the research harness and
the GPU binary share one implementation. Stages that are still under study (size
estimation, populations, contamination) are switched by `PickerParams` flags so each
can be ablated independently (Section 17).

The research harness feeds images already at the working resolution; downsampling
from the native pixel size happens in the binary, not here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hermes.lib.picking import centering, detection, null, preprocess, refinement


@dataclass
class PickerParams:
    working_pixel_size: float = 3.0
    background_block: int = 0          # 0 -> auto (fraction of the smaller side)
    smin: float = 1.5
    smax: float = 0.0                  # 0 -> auto from the image (covers big particles)
    per_octave: int = 3
    operator: str = "log"              # "log" or "dog"
    #: Which polarity the particles have. 'dark' (the cryo-EM convention: particles
    #: darker than the surrounding ice) makes the detector keep the maxima of the
    #: LoG where a dark blob sits; 'bright' is the inverted case. Getting this
    #: backwards makes the detector pick noise instead of particles, which is the
    #: bug this field exists to avoid.
    polarity: str = "dark"
    #: Candidate rate the null model calibrates to, per megapixel. Detection is
    #: recall-first and the population stage does the rejecting, so this is a pool
    #: size and not a promise about the output. It is 1000 and not the 50 an
    #: absolute-threshold intuition would pick, for a measured reason: the null is
    #: built from the micrograph's own power spectrum, and a crowded micrograph has
    #: no particle-free angular sector left at the particle frequencies, so its
    #: surrogate carries particle power and the threshold it calibrates to is far
    #: above the level a real particle reaches. On 165-particle micrographs at 3 A
    #: the same ranking scored 0.12 recall at 50/Mpx and 0.29-0.46 at 1000/Mpx, at
    #: precision 1.00 and 0.95 - the extra candidates were true particles, not
    #: noise. Empty micrographs are unaffected: their surrogate is their own
    #: spectrum, so the abstention comes from the population stage either way.
    fp_target_per_mpx: float = 1000.0
    #: The operating point, calibrated against the same null as the pool but at a
    #: far lower false-peak rate. Two calibrations of one null, because the two
    #: questions are different: "which peaks should the model be shown" wants a
    #: generous pool, "which coordinates should be published" wants a bound on
    #: what is published, and a single threshold cannot answer both. This is what
    #: an empty micrograph is measured against - the pool may hold a few hundred
    #: noise peaks per megapixel and the output still holds almost none.
    fp_output_per_mpx: float = 50.0
    #: A contamination penalty this high keeps a candidate out of the definitive
    #: set. It does not remove it from the pool: contamination is evidence about
    #: how much to trust a detection, not proof that it is not there, and the
    #: permissive set exists precisely so that a later consensus can overrule it.
    penalty_ceiling: float = 0.5
    n_surrogates: int = 2
    seed: int = 0
    #: Refine each detected centre by local correlation with a template built
    #: from the detections themselves (refinement.refine_coordinates). Off only to
    #: study the raw detector or on a micrograph too sparse for a template.
    refine: bool = True
    #: half-width of the refinement's local search window, in working pixels
    refine_search: int = 3
    use_size_estimation: bool = False
    use_populations: bool = False
    use_contamination: bool = True
    nms_radius_factor: float = 1.2
    # filled by size estimation
    characteristic_diameters: tuple = ()


def _auto_background_block(shape):
    return max(24, int(min(shape) // 12))


def _auto_smax(shape):
    """Upper detection scale from the image size, not from any prior on the particle.

    A particle wider than roughly a quarter of the micrograph is not plausible, so
    the largest diameter is min/4 and the corresponding sigma is min/4/2.355 ~ min/10.
    We use min/12 (a little headroom over that); FFT blurs make the large end of the
    range cheap, so the margin is free. The diameter is 2.355*sigma, so this covers
    diameters up to ~2.355*min/12 ~ min/5, a little beyond the quarter.
    """
    return max(8.0, float(min(shape)) / 12.0)


def detect_candidates(xp, img, params: PickerParams, np_img=None):
    """The detection stage on one micrograph: the CANDIDATE POOL, not the answer.

    What comes back in `x`/`y` is everything that cleared the permissive threshold,
    calibrated to a false-peak rate per megapixel and deliberately generous - it is
    the material the model judges, and `definitive` marks the subset that may be
    published. Feed a model or study the detector with this. Call `pick_image` for
    the particles.

    One name used to cover both, and a consumer that read `x` and published it was
    reading the pool. That is the most expensive kind of mistake to notice - it
    looks like the detector got worse - so the two jobs now have two names.

    `img` is on backend `xp`; `np_img` is its numpy copy, used to build the
    phase-randomised surrogates, and defaults to img when img is numpy already.
    """
    np_img = np.asarray(img) if np_img is None else np_img
    smax = params.smax if params.smax > 0 else _auto_smax(img.shape)
    sigmas = detection.scale_list(params.smin, smax, params.per_octave)

    # the background support must be well beyond the LARGEST detectable diameter,
    # or the median background eats into the big particles and inverts their LoG
    # response (measured: block 51 on a 66px particle turned its centre concave-up).
    # 1.5x the largest diameter keeps the particles out of the median support.
    block = params.background_block or max(32, int(1.5 * 2.355 * smax))
    J, sigma = preprocess.preprocess(xp, img, block)

    rng = np.random.default_rng(params.seed)
    surrogates = [xp.asarray(s) for s in null.background_surrogates(
        np_img, rng, params.n_surrogates)]
    # the two calibrations of the same null share one ladder: the surrogates
    # stacked, every scale, one FFT and one jit
    nullLadder = detection.log_response_stack(xp, xp.stack(surrogates), sigmas,
                                              params.operator, params.polarity)
    ladders = [nullLadder[i] for i in range(len(surrogates))]
    thresholds = detection.null_thresholds(
        xp, surrogates, sigmas, params.fp_target_per_mpx, params.operator,
        ladders=ladders, polarity=params.polarity)

    thresholdsOut = detection.null_thresholds(
        xp, surrogates, sigmas, params.fp_output_per_mpx, params.operator,
        ladders=ladders, polarity=params.polarity)
    cand = detection.detect_peaks(xp, J, sigmas, thresholds, params.operator,
                                  polarity=params.polarity)
    if len(cand["x"]) == 0:
        return _empty(smax)

    kept = centering.nms(cand["x"], cand["y"], cand["response"], cand["sigma"],
                         params.nms_radius_factor)
    x = cand["x"][kept]; y = cand["y"][kept]
    sg = cand["sigma"][kept]; resp = cand["response"][kept]
    scaleIndex = cand["scale_index"][kept]
    rsig = cand["refined_sigma"][kept]
    coh = cand.get("coherence", np.zeros(len(x)))[kept]
    dim = cand.get("dimension", np.zeros(len(x)))[kept]
    sharp = cand.get("sharpness", np.zeros(len(x)))[kept]

    # localise the LoG peaks to the particle centres by matching them to a template
    # of the detections themselves (no-op when too few to build one)
    if params.refine:
        x, y = refinement.refine_coordinates(np.asarray(J), x, y, 2.355 * rsig,
                                              search=params.refine_search)

    # How far above its own null each candidate sits, at the two rates the method
    # asks it for. Both are divided by the threshold OF THE SCALE THE CANDIDATE WAS
    # FOUND AT, which is what makes one number comparable across scales and across
    # micrographs - unlike a response normalised by the brightest response of the
    # image, which rates a particle by how good the neighbours in the same
    # micrograph happen to be and calls the best particle of a sparse micrograph
    # its worst.
    pool = np.asarray(thresholds, np.float64)[scaleIndex]
    output = np.asarray(thresholdsOut, np.float64)[scaleIndex]
    significance = resp / np.maximum(pool, 1e-9)
    outputSignificance = resp / np.maximum(output, 1e-9)
    diameter = 2.355 * rsig
    penalty = np.zeros(len(x))
    gold = np.zeros(len(x)); edge = np.zeros(len(x))
    if params.use_contamination and len(x):
        from hermes.lib.picking import contamination
        penalty, gold, edge = contamination.contamination_penalty(
            coh, dim, resp, sharp, sg)

    # Contamination weights the score and gates the definitive set; it deletes
    # nothing. A candidate is never dropped here, because the pool is the record of
    # what was seen and the three output sets are the ladder of judgement over it.
    score = significance * (1.0 - penalty)
    definitive = (outputSignificance >= 1.0) & (penalty < params.penalty_ceiling)

    return dict(x=x, y=y, score=score, diameter=diameter, sigma=sg, response=resp,
                significance=significance, output_significance=outputSignificance,
                definitive=definitive,
                coherence=coh, dimension=dim, sharpness=sharp,
                penalty=penalty, gold=gold, edge=edge,
                n_pixels=int(img.size), smax_used=float(smax))


def detect_fixed_size(xp, img, params: PickerParams, diameter, np_img=None):
    """ Detect blobs of ONE known diameter, `diameter` in working pixels.

    The simple mode: the size is told, not learned. It looks for blobs of exactly
    this size at a narrow ladder of three scales around the told sigma (the size a
    previous protocol measured is right within a few percent, not exact, and the
    Laplacian amplitude falls off quickly as its scale misses the blob), calibrates
    the threshold at each scale against the phase-randomised null of the
    micrograph's own power spectrum, and keeps the local maxima above it. That
    null threshold IS the protection against picking noise: on a micrograph with
    no blobs of this size the number of points it returns is bounded by the
    calibrated rate, not by whatever the image happens to contain. There is no
    model, no teaching block, no shape analysis, and nothing that depends on how
    many blobs are present, so it cannot break when the number of particles
    changes from micrograph to micrograph, and an acquisition that has no blobs
    of this size at all answers with a bounded few noise points rather than a
    population.

    It returns the pool (the permissive rate) with one significance column per
    tier, so a caller can cut it into a nested ladder at any of the rates:
    `pool_significance`, `mid_significance` (the geometric mean of the two
    rates) and `output_significance` (the strict rate); a column at or above 1.0
    is the tier at its own rate. `score` is the significance at the strict rate,
    which is what makes the points comparable across micrographs: each was
    measured against its own noise.
    """
    np_img = np.asarray(img) if np_img is None else np_img
    sigma = max(0.8, float(diameter) / 2.355)
    sigmas = [0.75 * sigma, sigma, 1.25 * sigma]
    smax = sigmas[-1]

    block = params.background_block or max(32, int(1.5 * 2.355 * smax))
    J, _ = preprocess.preprocess(xp, img, block)

    rng = np.random.default_rng(params.seed)
    surrogates = [xp.asarray(s) for s in null.background_surrogates(
        np_img, rng, params.n_surrogates)]
    # one ladder for the whole null, shared by all three rates
    nullLadder = detection.log_response_stack(xp, xp.stack(surrogates), sigmas,
                                              params.operator, params.polarity)
    ladders = [nullLadder[i] for i in range(len(surrogates))]
    lo = params.fp_target_per_mpx
    hi = params.fp_output_per_mpx
    mid = float(np.sqrt(lo * hi))
    thrPool = detection.null_thresholds(xp, surrogates, sigmas, lo,
                                        params.operator, ladders=ladders,
                                        polarity=params.polarity)
    thrMid = detection.null_thresholds(xp, surrogates, sigmas, mid,
                                       params.operator, ladders=ladders,
                                       polarity=params.polarity)
    thrOut = detection.null_thresholds(xp, surrogates, sigmas, hi,
                                       params.operator, ladders=ladders,
                                       polarity=params.polarity)

    # the permissive tier finds everything the strict tiers keep, since a peak
    # above a higher threshold is above the lower one with the same footprint
    cand = detection.detect_peaks(xp, J, sigmas, thrPool, params.operator,
                                  with_features=False, polarity=params.polarity)
    if len(cand["x"]) == 0:
        return _fixed_empty(smax)

    kept = centering.nms(cand["x"], cand["y"], cand["response"], cand["sigma"],
                         params.nms_radius_factor)
    x = cand["x"][kept]; y = cand["y"][kept]
    sg = cand["sigma"][kept]; resp = cand["response"][kept]
    scaleIndex = cand["scale_index"][kept]
    rsig = cand["refined_sigma"][kept]

    # localise the LoG peaks to the particle centres by matching them to a template
    # of the detections themselves (no-op when too few to build one)
    if params.refine:
        x, y = refinement.refine_coordinates(np.asarray(J), x, y, 2.355 * rsig,
                                              search=params.refine_search)

    pool = np.asarray(thrPool, np.float64)[scaleIndex]
    midT = np.asarray(thrMid, np.float64)[scaleIndex]
    outT = np.asarray(thrOut, np.float64)[scaleIndex]
    return dict(x=x, y=y,
                response=resp, sigma=sg,
                diameter=2.355 * rsig,
                score=np.asarray(resp) / np.maximum(outT, 1e-9),
                pool_significance=np.asarray(resp) / np.maximum(pool, 1e-9),
                mid_significance=np.asarray(resp) / np.maximum(midT, 1e-9),
                output_significance=np.asarray(resp) / np.maximum(outT, 1e-9),
                n_pixels=int(img.size), smax_used=float(smax))


def _fixed_empty(smax=8.0):
    return dict(x=np.zeros(0), y=np.zeros(0), response=np.zeros(0),
                sigma=np.zeros(0), diameter=np.zeros(0), score=np.zeros(0),
                pool_significance=np.zeros(0), mid_significance=np.zeros(0),
                output_significance=np.zeros(0),
                n_pixels=0, smax_used=float(smax))


def pick_image(xp, img, params: PickerParams, np_img=None):
    """ The picker's answer for one micrograph: the definitive subset only.

    `x`/`y` here are the coordinates that clear the operating point of the null -
    the strict calibration - with a contamination penalty low enough to trust, which
    is what a caller that intends to publish should be holding. `detect_candidates`
    returns the same dict with the gate lifted; this one returns it with the gate
    applied, and `definitive` is then all ones.

    This is the per-image picker. It is calibrated to a RATE of false coordinates per
    megapixel and cannot go below it, so on an empty micrograph it still returns a
    few; the abstention that returns nothing at all is the block's, in model.apply,
    which is the path a real run takes.
    """
    out = detect_candidates(xp, img, params, np_img=np_img)
    keep = out["definitive"]
    # Only the per-candidate columns shrink; n_pixels and smax_used are scalars
    # about the micrograph and are copied through.
    per_candidate = ("x", "y", "score", "diameter", "sigma", "response",
                     "significance", "output_significance", "definitive",
                     "coherence", "dimension", "sharpness", "penalty", "gold", "edge")
    for key in per_candidate:
        out[key] = out[key][keep]
    return out


def _empty(smax=8.0):
    return dict(x=np.zeros(0), y=np.zeros(0), score=np.zeros(0),
                diameter=np.zeros(0), sigma=np.zeros(0), response=np.zeros(0),
                significance=np.zeros(0), output_significance=np.zeros(0),
                definitive=np.zeros(0, bool),
                coherence=np.zeros(0), dimension=np.zeros(0), sharpness=np.zeros(0),
                penalty=np.zeros(0), gold=np.zeros(0), edge=np.zeros(0),
                n_pixels=0, smax_used=float(smax))
