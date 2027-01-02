""" Scale-space blob detection with null-calibrated thresholds (Sections 5.2-5.3, 5.8).

Detection is deliberately permissive: it favours recall, and the population and
contamination stages downstream do the rejecting. What makes it safe on an empty
micrograph is that the threshold at each scale is not a percentile of the image
(that would invent detections where there are none) but the response level at
which *phase-randomised noise of the same power spectrum* is measured to produce
at most a target number of peaks per megapixel. Empty micrographs therefore
return ~nothing, by construction.
"""
from __future__ import annotations

import functools
import math

import numpy as np

from hermes.lib.picking import ops


def scale_list(smin, smax, per_octave=3):
    """Log-spaced sigmas from smin to smax, `per_octave` per octave."""
    if smin <= 0:
        smin = 0.5
    n = max(1, int(math.ceil(math.log2(smax / smin) * per_octave)) + 1)
    return list(np.exp(np.linspace(np.log(smin), np.log(smax), n)))


def log_response(xp, img, sigma, operator="log"):
    """Scale-normalised blob response at one scale, POSITIVE at a bright blob.

    The Laplacian of a bright blob is negative at its centre (concave), so it is
    negated here — the same polarity convention skimage's blob_log uses. DoG
    (G_sigma - G_k*sigma) is already positive at a bright blob. Detection keeps the
    upper tail, so both operators must peak positive on particles.
    """
    if operator == "dog":
        return ops.difference_of_gaussians(xp, img, sigma)
    return -ops.gaussian_laplace(xp, img, sigma)


def _responseStackBody(xp, img, sigmas, operator, polarity="dark"):
    # The raw LoG/DoG below is written BRIGHT-positive: a bright blob gives a
    # positive peak (this is `-gaussian_laplace`, and gaussian_laplace is positive
    # at a DARK blob, so its negative is positive at a bright one). Cryo-EM
    # particles are DARK, so the default polarity negates it and the maxima the
    # detector keeps are the particles. This was the picker's bug: it detected the
    # bright polarity, so on real (dark-particle) micrographs its maxima were noise.
    if operator == "dog":
        k = 1.6  # classic DoG ratio, same as difference_of_gaussians
        allS = list(sigmas) + [k * s for s in sigmas]
        b = ops.gaussian_blur_stack(xp, img, allS)
        n = len(sigmas)
        s = xp.asarray(sigmas, dtype=b.dtype)
        resp = (b[..., :n, :, :] - b[..., n:, :, :]) \
            * (s ** 2).reshape((n,) + (1,) * (img.ndim - 1))
    else:
        resp = -ops.gaussian_laplace_stack(xp, img, sigmas)
    return -resp if polarity == "dark" else resp


@functools.lru_cache(maxsize=32)
def _jittedStack(sigmas, operator, polarity):
    """One compiled kernel for the whole ladder, keyed by its scales and polarity.

    The eager pipeline paid ~35 ms of XLA compilation per primitive the first
    time it saw them: ~1200 of them, ~50 s, EVERY process, and the picker is a
    fresh process per block. Jitting the ladder makes it a single compilation
    keyed by shape and scales - and a single compilation is what the XLA disk
    cache (JAX_COMPILATION_CACHE_DIR, set by the binary) can hand to the next
    block for free.
    """
    import jax
    return jax.jit(lambda img: _responseStackBody(jax.numpy, img, sigmas,
                                                  operator, polarity))


def log_response_stack(xp, img, sigmas, operator="log", polarity="dark"):
    """The whole scale ladder of one image (or a batch), (..., S, H, W).

    Same response as log_response at each scale, but one reflect pad, one FFT
    and one batched inverse for all of them; on jax the whole ladder is also
    one jit. Leading dims of `img` are batch dims. `polarity` is 'dark' (the
    cryo-EM convention: particles darker than ice, the detector's maxima are the
    particles) or 'bright' (inverted data).
    """
    sig = tuple(float(s) for s in sigmas)
    if xp.__name__.startswith("jax"):
        return _jittedStack(sig, operator, polarity)(img)
    return _responseStackBody(xp, img, sig, operator, polarity)


def _peak_footprint(sigma):
    return max(3, int(round(1.6 * sigma)) | 1)


def _apply_border_mask(xp, resp, margin):
    """Set a band of width `margin` at the image edge to -inf.

    A reflect-padded maximum filter treats the outermost row/col as a plateau and
    flags it as a peak; those detections are unwanted regardless (the box-margin
    rule drops them later), and leaving them in poisons the null statistics. Built
    with indices+where so it is identical on numpy and jax (no in-place writes).
    """
    if margin <= 0:
        return resp
    h, w = resp.shape
    yy, xx = xp.indices((h, w))
    border = (yy < margin) | (yy >= h - margin) | (xx < margin) | (xx >= w - margin)
    return xp.where(border, -xp.inf, resp)


def null_thresholds(xp, surrogates, sigmas, fp_target_per_mpx=1.0,
                    operator="log", ladders=None, polarity="dark"):
    """Per-scale response threshold giving <= fp_target false peaks / megapixel.

    `surrogates` are phase-randomised images (already on the working backend).
    For each scale we measure, over the surrogates, how many local maxima exceed
    mean + z*std for a grid of z, and take the smallest z whose measured false-
    peak density is under target. Only elementwise ops and sums are used, so this
    runs unchanged on numpy and jax.
    """
    area_mpx = surrogates[0].size * 1e-6
    # The grid reaches down to the mean, not up from z=2: the permissive CANDIDATE
    # pool is calibrated to a high false-peak rate (1000/Mpx), and on a small
    # micrograph that rate sits below mean+2std, so a floor of 2.0 starved the pool
    # to a few dozen peaks and capped all three tiers with it. The mean is the floor
    # because a peak below the noise mean is background, not a false peak, so there
    # is no honest threshold further down. The strict coordinate tier still lands
    # high on this grid (its 50/Mpx is far above the noise), so only the pool gets
    # looser - which is what a recall-first tier is for.
    zgrid = np.arange(0.0, 9.01, 0.25)
    # One batched ladder for the whole null: the surrogates stacked, every scale,
    # one FFT and one jit. The null used to run the per-scale response loop for
    # each surrogate separately, and the two threshold calibrations (pool and
    # operating) of the same micrograph computed it twice; `ladders` lets the
    # caller pay it once.
    if ladders is None:
        ladder = log_response_stack(xp, xp.stack(list(surrogates)), sigmas,
                                    operator, polarity)
        ladders = [ladder[i] for i in range(len(surrogates))]
    thresholds = []
    for k, s in enumerate(sigmas):
        mf = _peak_footprint(s)
        margin = mf // 2 + 1
        resp, masks = [], []
        for ladder in ladders:
            r = ladder[k]
            resp.append(r)
            masks.append(ops.local_maxima(xp, _apply_border_mask(xp, r, margin), mf))
        mean = float(np.mean([float(xp.mean(r)) for r in resp]))
        var = float(np.mean([float(xp.var(r)) for r in resp]))
        std = math.sqrt(var) + 1e-9
        chosen = zgrid[-1]
        for z in zgrid:
            thr = mean + z * std
            cnt = 0.0
            for r, m in zip(resp, masks):
                cnt += float(xp.sum((r > thr) & m))
            cnt /= len(surrogates)
            if cnt / area_mpx <= fp_target_per_mpx:
                chosen = z
                break
        thresholds.append(mean + chosen * std)
    return thresholds


def detect_peaks(xp, img, sigmas, thresholds, operator="log", with_features=True,
                 polarity="dark"):
    """Local maxima above the per-scale threshold, with per-peak descriptors.

    Returns a dict of numpy arrays in image pixel coordinates. Each candidate's
    coherence / local-dimension / sharpness is measured at the scale where it was
    found, so the feature maps never leave the device — only the small candidate
    table does. `xp.nonzero` is the device->host boundary.
    """
    from hermes.lib.picking import features
    # the whole ladder in one batched (and on jax, one jitted) call: the same
    # pixels, transformed once, seen at every scale
    responses = log_response_stack(xp, img[None, ...], sigmas, operator,
                                   polarity)[0]
    xs, ys, sg, rs, si = [], [], [], [], []
    cohs, dims, sharps = [], [], []
    for k, (s, thr) in enumerate(zip(sigmas, thresholds)):
        r = responses[k]
        mf = _peak_footprint(s)
        rm = _apply_border_mask(xp, r, mf // 2 + 1)
        mask = ops.local_maxima(xp, rm, mf) & (rm > thr)
        idx = xp.nonzero(mask)
        yy = np.asarray(idx[0]); xx = np.asarray(idx[1])
        vals = np.asarray(r[idx])
        xs.append(xx); ys.append(yy)
        rs.append(vals)
        sg.append(np.full(len(xx), s)); si.append(np.full(len(xx), k))
        if with_features and len(xx):
            # coherence and radial sharpness both blur img at this scale; compute
            # that one blur once and hand it to both (identical result, one fewer
            # full-image FFT per scale — the features are the bulk of the detection)
            g = ops.gaussian_filter(xp, img, s)
            coh, _ = features.coherence(xp, img, s, blurred=g)
            # integrate only EXCESS energy (above the null threshold): a positive
            # noise floor otherwise makes enclosed mass grow with area and biases
            # the dimension up everywhere. Radii 2s->4s so the blob is enclosed by r1.
            energy = xp.maximum(r - thr, 0.0)
            dim = features.local_dimension(xp, energy, 2.0 * s, 4.0 * s)
            sharp = features.radial_sharpness(xp, img, s, peak=g)
            cohs.append(features.sample(coh, xx, yy))
            dims.append(features.sample(dim, xx, yy))
            sharps.append(features.sample(sharp, xx, yy))
        elif with_features:
            cohs.append(np.zeros(0)); dims.append(np.zeros(0)); sharps.append(np.zeros(0))
    if not xs:
        return {k: np.zeros(0) for k in
                ("x", "y", "sigma", "response", "scale_index", "coherence",
                 "dimension", "sharpness")}
    X = np.concatenate(xs).astype(np.float64); Y = np.concatenate(ys).astype(np.float64)
    out = dict(x=X, y=Y,
               sigma=np.concatenate(sg),
               response=np.concatenate(rs),
               scale_index=np.concatenate(si).astype(np.int64))
    if with_features:
        out["coherence"] = np.concatenate(cohs)
        out["dimension"] = np.concatenate(dims)
        out["sharpness"] = np.concatenate(sharps)
    # response profile of every candidate across all scales (small table), used to
    # refine the scale sub-quantum by parabolic interpolation
    prof = np.stack([features.sample(rk, X, Y) for rk in responses], axis=1)
    out["profile"] = prof
    out["refined_sigma"] = refine_scale(prof, np.asarray(sigmas))
    return out


def refine_scale(profile, sigmas):
    """Sub-quantum scale by parabolic interpolation of log-response vs log-scale.

    The scale grid is coarse (a few per octave) for speed; the true response peak
    lies between grid points. Fitting a parabola through the peak and its two
    neighbours in log-scale recovers it, which is what turns a ~25% diameter error
    into ~7% (the diameter is 2.355*sigma). Falls back to the grid peak at the edges.
    """
    n, m = profile.shape
    k = np.argmax(profile, axis=1)
    logs = np.log(sigmas)
    refined = sigmas[np.clip(k, 0, m - 1)].astype(np.float64).copy()
    inner = (k > 0) & (k < m - 1)
    ki = k[inner]
    rows = np.where(inner)[0]
    y0 = profile[rows, ki - 1]; y1 = profile[rows, ki]; y2 = profile[rows, ki + 1]
    denom = y0 - 2 * y1 + y2
    d = np.where(np.abs(denom) > 1e-12, 0.5 * (y0 - y2) / (denom + 1e-30), 0.0)
    d = np.clip(d, -1.0, 1.0)
    step = logs[1] - logs[0]
    refined[rows] = np.exp(logs[ki] + d * step)
    return refined
