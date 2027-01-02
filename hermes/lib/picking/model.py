""" The dataset-level model: size distribution, populations, particle evidence.

This is what the user asked to be *learned on a block of N micrographs and then
applied to the whole dataset in streaming*. It is also the principled answer to the
two hardest requirements:

* Empty micrographs must not yield detections. A real particle population shows up
  as a significant EXCESS of candidate sizes over what the noise null produces (the
  null-corrected size histogram, Section 6). A micrograph set with no such excess has
  no evidence of particles, and the model abstains — returning nothing rather than
  its top-K noise peaks.
* Contamination must be separated from detection. Gold, carbon and aggregates each
  form their own cluster in feature space; the particle evidence (a tight size mode,
  compactness, isotropy, recurrence across micrographs) is applied to whole
  populations, so a compact, isotropic, reproducible, high-contrast gold cluster is
  rejected on its *contrast relative to the particle mode*, not mistaken for the
  particle population.

The particle evidence deliberately does NOT reward abundance or brightness alone
(Sections 7, 8): the largest or brightest cluster is not assumed to be the particle.

Clustering is a small numpy EM Gaussian mixture (the programs environment has no
scikit-learn), run on the small pooled candidate table, so cost is negligible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hermes.lib.picking import pipeline


@dataclass
class ModelParams:
    picker: pipeline.PickerParams = field(default_factory=pipeline.PickerParams)
    n_populations: int = 4          # max clusters tried (BIC picks the effective one)
    size_bins: int = 40
    size_z_threshold: float = 3.0   # significance of a size mode over the null
    min_recurrence: float = 0.34    # a particle population recurs across mics
    particle_score_floor: float = 0.35
    n_null_images: int = 3          # block images used to build the size null
    n_null_surrogates: int = 3


@dataclass
class Model:
    size_modes: tuple = ()          # characteristic diameters (working px)
    size_z: tuple = ()              # their significance
    centroids: np.ndarray = None    # (k, n_features)
    covariances: np.ndarray = None
    weights: np.ndarray = None
    population_scores: np.ndarray = None
    particle_pops: tuple = ()
    #: the response of a normal particle of THIS dataset, learned over the block.
    #: Gold is "far brighter than a particle", and this is the particle half of
    #: that sentence; nothing else in the pipeline can supply it (see
    #: contamination.contamination_penalty for what happens when it is guessed at
    #: from a single micrograph instead).
    particle_amplitude: float = 0.0
    feature_mean: np.ndarray = None
    feature_std: np.ndarray = None
    params: ModelParams = None


# --------------------------------------------------------------------------- #
# candidate extraction over a block
# --------------------------------------------------------------------------- #
def block_candidates(images, params: ModelParams, xp=np, progress=None):
    """Detect on each image, return per-image candidate tables (host numpy).

    `xp` is the backend the DETECTION runs on, exactly as in `apply`: a teaching
    block fitted from a GPU run must not silently cost 24 CPU detections, and
    the tables come back on the host either way because the mixture that reads
    them is a few thousand rows of numpy arithmetic. `progress(i, n, table)` is
    called after each micrograph so a caller can say where the time is going.
    """
    tables = []
    n = len(images)
    for i, img in enumerate(images):
        out = pipeline.detect_candidates(xp, img, params.picker,
                                         np_img=np.asarray(img, np.float32))
        out = {k: np.asarray(v) for k, v in out.items()}
        tables.append(out)
        if progress is not None:
            progress(i, n, out)
    return tables


def _feature_matrix(tables):
    """Per-candidate features: log-diameter, coherence, dimension, log-rel-contrast.

    Also returns the raw response of each row, in the same order: the amplitude a
    particle of this dataset has is learned from the same table the mixture is, and
    the two have to stay row-aligned to mean anything.
    """
    rows, mics, amps = [], [], []
    for mi, t in enumerate(tables):
        n = len(t["x"])
        if n == 0:
            continue
        amp = t["response"]
        ref = np.quantile(amp, 0.4) if n else 1.0
        feats = np.column_stack([
            np.log(np.maximum(t["diameter"], 1e-3)),
            t["coherence"], t["dimension"],
            np.log(np.maximum(amp, 1e-6) / max(ref, 1e-6)),
        ])
        rows.append(feats); mics.append(np.full(n, mi))
        amps.append(np.asarray(amp, np.float64))
    if not rows:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    return np.vstack(rows), np.concatenate(mics), np.concatenate(amps)


# --------------------------------------------------------------------------- #
# null-corrected size distribution (Section 6)
# --------------------------------------------------------------------------- #
def _size_histogram(diameters, lo, hi, bins):
    edges = np.exp(np.linspace(np.log(lo), np.log(hi), bins + 1))
    hist, _ = np.histogram(np.log(np.clip(diameters, lo, hi)), bins=edges)
    return hist.astype(float), edges


def size_distribution(tables, params: ModelParams):
    """Characteristic diameters as excesses over the noise null (Section 6).

    The null is the one the per-scale threshold already enforces: exactly
    fp_target_per_mpx local maxima per megapixel at EVERY scale. It is therefore
    flat in log-scale, and the expected noise count in a bin is proportional to how
    much of the scale range the bin covers. A real population appears as a
    statistically significant EXCESS over that flat expectation; micrographs with
    no excess contribute no modes, which is what lets the picker abstain on an empty
    set. `tables` are the per-image candidate dicts from detect_candidates.
    """
    obs = np.concatenate([t["diameter"] for t in tables if len(t["x"])]) \
        if any(len(t["x"]) for t in tables) else np.zeros(0)
    if obs.size == 0:
        return (), ()

    # the histogram spans the whole detectable diameter range (smin..smax), not the
    # observed percentiles: a percentile window would be set by whatever dominates
    # (small-scale noise, or a contaminant), hiding the real mode.
    smin_d = 2.355 * params.picker.smin
    smax = params.picker.smax if params.picker.smax > 0 else \
        max(t.get("smax_used", 0) for t in tables)
    smax_d = 2.355 * smax
    h_obs, edges = _size_histogram(obs, smin_d, smax_d, params.size_bins)

    # null: because detection is scale-normalised and the per-scale threshold is
    # identical at every scale, pure noise yields a FLAT distribution of candidate
    # diameters (equal counts per unit log-diameter). So the expected count in a bin
    # is the observed total times the fraction of the log range it covers. A real
    # particle population is a statistically significant excess over that uniform
    # null; a noise-only set is flat, finds no excess, and abstains.
    N = float(obs.size)
    total_log = max(math.log(smax_d / smin_d), 1e-9)
    exp_null = np.array([max(math.log(edges[i + 1] / edges[i]), 1e-9)
                         for i in range(len(h_obs))])
    exp_null = N * exp_null / exp_null.sum()
    return _modes_from_z(h_obs, exp_null, edges, params.size_z_threshold)


def _modes_from_z(h_obs, exp_null, edges, z_threshold):
    var = np.maximum(exp_null, 1.0)
    z = (h_obs - exp_null) / np.sqrt(var)
    k = np.array([0.25, 0.5, 0.25])
    zs = np.convolve(np.pad(z, 1, mode="edge"), k, mode="valid")
    centres = np.sqrt(edges[:-1] * edges[1:])
    modes = []
    for i in range(1, len(zs) - 1):
        if zs[i] >= z_threshold and zs[i] >= zs[i - 1] and zs[i] >= zs[i + 1]:
            modes.append((centres[i], zs[i]))
    modes.sort(key=lambda t: -t[1])
    return tuple(round(float(m[0]), 2) for m in modes), tuple(round(float(m[1]), 2) for m in modes)


# --------------------------------------------------------------------------- #
# Gaussian mixture (numpy EM, diagonal-covariance for stability on few features)
# --------------------------------------------------------------------------- #
def _gmm_em(X, k, iters=60, seed=0):
    n, d = X.shape
    if n < k + 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=k, replace=False)
    mu = X[idx].copy()
    cov = np.tile(np.var(X, axis=0) + 1e-3, (k, 1))
    w = np.full(k, 1.0 / k)
    for _ in range(iters):
        # E-step (diagonal covariance)
        logp = np.zeros((n, k))
        for j in range(k):
            var = np.maximum(cov[j], 1e-4)
            logp[:, j] = (-0.5 * np.sum((X - mu[j]) ** 2 / var, axis=1)
                          - 0.5 * np.sum(np.log(var)) + np.log(w[j] + 1e-12))
        m = logp.max(axis=1, keepdims=True)
        r = np.exp(logp - m)
        tot = r.sum(axis=1, keepdims=True) + 1e-12
        r = r / tot
        # M-step
        Nk = r.sum(axis=0) + 1e-9
        w = Nk / n
        mu = (r.T @ X) / Nk[:, None]
        for j in range(k):
            diff = X - mu[j]
            cov[j] = (r[:, j:j + 1] * diff * diff).sum(axis=0) / Nk[j] + 1e-3
    # BIC
    ll = np.log((np.exp(logp - m).sum(axis=1) * np.exp(m).ravel()) + 1e-300).sum()
    npar = k * (2 * d + 1)
    bic = -2 * ll + npar * np.log(n)
    return dict(mu=mu, cov=cov, w=w, resp=r, bic=bic, ll=ll)


def fit(images, params: ModelParams = None, xp=np, tables=None):
    """Learn the dataset model from a teaching block.

    `tables` are precomputed candidate tables (from `block_candidates`); when
    given, `images` may be None and no detection is repeated - the binary
    teaches from the very pools it is about to publish, so a block costs one
    detection per micrograph and not two. `xp` is the backend to detect on
    when the tables are not given yet.
    """
    params = params or ModelParams()
    if tables is None:
        if images is None:
            raise ValueError('fit needs images, or tables to learn from')
        tables = block_candidates(images, params, xp=xp)
    if images is None:
        images = tables
    X, mics, amps = _feature_matrix(tables)
    model = Model(params=params)
    if X.shape[0] < 5:
        model.size_modes, model.size_z = size_distribution(tables, params)
        return model

    model.feature_mean = X.mean(0); model.feature_std = X.std(0) + 1e-6
    Z = (X - model.feature_mean) / model.feature_std

    best = None
    for k in range(1, params.n_populations + 1):
        g = _gmm_em(Z, k)
        if g and (best is None or g["bic"] < best["bic"]):
            best = g
    if best is None:
        return model
    model.centroids = best["mu"] * model.feature_std + model.feature_mean
    model.covariances = best["cov"] * model.feature_std ** 2
    model.weights = best["w"]
    assign = best["resp"].argmax(1)

    # per-population particle evidence
    n_mics = len(images)
    logd = X[:, 0]
    scores = []
    recs = []
    for j in range(len(model.weights)):
        sel = assign == j
        if sel.sum() < 2:
            scores.append(0.0); recs.append(0.0); continue
        # recurrence: fraction of micrographs this population appears in
        rec = len(np.unique(mics[sel])) / n_mics
        # size concentration: a real population has a tight diameter spread
        conc = 1.0 / (1.0 + np.std(logd[sel]) * 2.0)
        # compactness (feature 2 = dimension): low is particle-like
        compact = 1.0 / (1.0 + max(np.mean(X[sel, 2]), 0.0))
        # isotropy (feature 1 = coherence): low is particle-like, softly
        iso = 1.0 / (1.0 + max(np.mean(X[sel, 1]), 0.0))
        # gold penalty: a population far brighter than the bulk is suspect
        bright = np.mean(X[sel, 3])          # mean log-rel-contrast
        gold_pen = 1.0 / (1.0 + max(bright - 1.0, 0.0) ** 2)
        scores.append(rec * conc * compact * iso * gold_pen)
        recs.append(rec)
    model.population_scores = np.asarray(scores)
    # The score already rewards recurrence, but a high-contrast noise blip can
    # still clear it; the floor is a hard gate, so a population that does not recur
    # across a clear fraction of the teaching micrographs is not a particle.
    recurring = np.asarray(recs) >= params.min_recurrence
    model.particle_pops = tuple(int(j) for j in np.where(
        (model.population_scores >= params.particle_score_floor)
        & recurring)[0])
    # What a particle of this dataset is worth in response units, measured over
    # the block rather than guessed per micrograph. Gold is judged against it.
    inParticle = np.isin(assign, list(model.particle_pops)) if len(model.particle_pops)         else np.zeros(len(assign), bool)
    if inParticle.sum() >= 3:
        model.particle_amplitude = float(np.median(amps[inParticle]))

    model.size_modes, model.size_z = size_distribution(tables, params)
    return model


def _size_mode_weight(diameters, modes, width=0.25):
    """How close each candidate's diameter is to a characteristic size mode."""
    if not len(modes):
        return np.ones(len(diameters))
    logd = np.log(np.maximum(diameters, 1e-3))[:, None]
    logm = np.log(np.asarray(modes))[None, :]
    w = np.exp(-0.5 * ((logd - logm) / width) ** 2)
    return w.max(1)


def apply(model: Model, image=None, strict_score_floor=0.0, xp=np, pool=None):
    """Pick one micrograph with the learned model. Returns the pipeline output dict
    augmented with population id and a model-weighted score; abstains (empty) when
    the block showed no evidence of a particle population.

    `image` may live on any backend; `xp` is the backend the DETECTION runs on, so
    a GPU caller gets its pixels back as a device array (passing numpy here used to
    pull the whole detection back to the CPU, which is the slowest thing a GPU run
    can do). Everything after detection - the GMM assignment, the size weight - is
    arithmetic on a few hundred candidates and stays on the host.

    `pool` short-circuits the detection: it is a candidate table this image was
    already detected into (the teaching block's own, from `block_candidates`),
    and re-detecting it to publish it would be the second detection of the same
    pixels. The table is copied, never mutated in place.
    """
    if pool is not None:
        out = dict(pool)
    else:
        out = pipeline.detect_candidates(xp, image, model.params.picker,
                                np_img=np.asarray(image, np.float32))
        for key in list(out.keys()):
            out[key] = np.asarray(out[key])
    n = len(out["x"])
    out["population"] = np.full(n, -1, int)
    out["particle_weight"] = np.ones(n)
    if n == 0:
        return out

    # no size mode and no particle population -> the block gave no evidence: abstain.
    # Only the per-candidate columns empty: n_pixels and smax_used are scalars,
    # and slicing one is the TypeError that once hid behind the binary's per-item
    # error handler (the same trap pick_image documents).
    if not model.particle_pops and not model.size_modes:
        for k, v in out.items():
            v = np.asarray(v)
            if v.ndim >= 1:
                out[k] = v[:0]
        return out

    amp = out["response"]
    ref = np.quantile(amp, 0.4) if n else 1.0
    feats = np.column_stack([
        np.log(np.maximum(out["diameter"], 1e-3)), out["coherence"],
        out["dimension"], np.log(np.maximum(amp, 1e-6) / max(ref, 1e-6))])

    if model.centroids is not None:
        Z = (feats - model.feature_mean) / model.feature_std
        d2 = np.zeros((n, len(model.weights)))
        for j in range(len(model.weights)):
            var = np.maximum(model.covariances[j] / model.feature_std ** 2, 1e-4)
            d2[:, j] = np.sum((Z - (model.centroids[j] - model.feature_mean)
                               / model.feature_std) ** 2 / var, axis=1)
        assign = d2.argmin(1)
        out["population"] = assign
        pscore = model.population_scores
        pw = np.array([pscore[j] if j in model.particle_pops else 0.0 for j in assign])
        # normalise so a confident particle population is weight ~1
        pw = pw / (pscore.max() + 1e-9) if pscore.max() > 0 else pw
    else:
        pw = np.ones(n)

    # The contamination is re-judged now that there is a reference to judge the
    # brightness against: detect_candidates ran without one, because the micrograph on its
    # own does not know what a particle of this dataset costs.
    if model.particle_amplitude > 0:
        from hermes.lib.picking import contamination
        penalty, gold, edge = contamination.contamination_penalty(
            out["coherence"], out["dimension"], out["response"], out["sharpness"],
            out["sigma"], amp_ref=model.particle_amplitude)
        out["penalty"] = penalty
        out["gold"] = gold
        out["edge"] = edge
        out["score"] = out["significance"] * (1.0 - penalty)
        out["definitive"] = ((out["output_significance"] >= 1.0)
                             & (penalty < model.params.picker.penalty_ceiling))

    size_w = _size_mode_weight(out["diameter"], model.size_modes)
    # a candidate is trusted if it belongs to a particle population AND sits at a
    # characteristic size; either alone is only partial evidence
    out["particle_weight"] = 0.5 * pw + 0.5 * size_w
    # The definitive set is the calibrated one AND the model's: a candidate has to
    # clear the null at the operating rate, be clean enough to trust and belong to
    # a population the block declared a particle.
    out["score"] = out["score"] * out["particle_weight"]
    out["definitive"] = out["definitive"] & (out["particle_weight"] >= 0.5)
    if strict_score_floor > 0:
        keep = out["score"] > strict_score_floor
        for k in list(out.keys()):
            out[k] = out[k][keep]
    return out
