""" Null model for significance thresholds (Sections 5.8, 6, 8).

To decide whether a bright blob is real we need to know how often *background
noise alone* would produce a blob that bright. The naive surrogate — keep the
image's amplitude spectrum, scramble the phases — is wrong when the image is full
of particles: it recycles the particles' own power as "noise", inflating the
threshold exactly where there is most signal (crowded or contaminated micrographs),
so real particles fall below it.

Instead we estimate the BACKGROUND power spectrum directly. A localised object
(a particle, a gold bead, a carbon edge) contributes excess power at only a few
directions of the Fourier plane at each frequency, whereas the background fills
them all. So a low quantile of the power across angles, per radial frequency, is a
robust estimate of the noise floor that ignores the objects. Surrogates drawn from
that spectrum, with random phases, contain the true coloured noise and no signal —
which is the null we actually want.

Randomness is generated with numpy on the host; the picker stays deterministic
given a seed.
"""
from __future__ import annotations

import numpy as np


def phase_randomize(np_img, rng, n=1):
    """Plain phase randomisation (kept for controls and the size estimator)."""
    spec = np.fft.rfft2(np_img)
    amp = np.abs(spec)
    ny, nx = np_img.shape
    out = []
    for _ in range(n):
        phase = rng.uniform(0.0, 2.0 * np.pi, size=spec.shape)
        sur = np.fft.irfft2(amp * np.exp(1j * phase), s=(ny, nx)).astype(np.float32)
        out.append(sur)
    return out


def _radial_frequency(shape):
    ny, nx = shape
    fy = np.fft.fftfreq(ny)[:, None]
    fx = np.fft.rfftfreq(nx)[None, :]
    return np.sqrt(fx * fx + fy * fy)


def background_spectrum(np_img, quantile=0.2, n_bins=48):
    """Robust background power spectrum: low angular quantile per radial bin.

    Returns the model power evaluated on the full rfft frequency grid (same shape
    as rfft2 output).
    """
    power = np.abs(np.fft.rfft2(np_img)) ** 2
    f = _radial_frequency(np_img.shape)
    fmax = f.max()
    edges = np.linspace(0.0, fmax, n_bins + 1)
    centres, levels = [], []
    for i in range(n_bins):
        sel = (f >= edges[i]) & (f < edges[i + 1])
        if sel.sum() < 4:
            continue
        centres.append(0.5 * (edges[i] + edges[i + 1]))
        levels.append(np.quantile(power[sel], quantile))
    centres = np.asarray(centres); levels = np.asarray(levels)
    good = (centres > 1e-4) & (levels > 0)
    if good.sum() < 2:
        return np.full(f.shape, np.median(power))
    return np.exp(np.interp(np.log(np.clip(f, 1e-4, None)),
                            np.log(centres[good]), np.log(levels[good])))


def background_surrogates(np_img, rng, n=3, quantile=0.2):
    """Surrogate micrographs with the estimated background spectrum, no signal."""
    model = background_spectrum(np_img, quantile)
    amp = np.sqrt(np.maximum(model, 0.0))
    ny, nx = np_img.shape
    out = []
    for _ in range(n):
        phase = rng.uniform(0.0, 2.0 * np.pi, size=amp.shape)
        sur = np.fft.irfft2(amp * np.exp(1j * phase), s=(ny, nx)).astype(np.float32)
        # renormalise to the standardised scale of J so the LoG null matches
        sur = sur / (sur.std() + 1e-9)
        out.append(sur)
    return out
