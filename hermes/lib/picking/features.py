""" Per-candidate descriptors (Sections 5.4-5.7).

Feature maps are computed on the working backend and sampled at the candidate
locations, so only a small table leaves the device. Each descriptor is a
independent measurement; the contamination stage combines them with soft
penalties, and none of them is allowed to reject on its own (Section 5.6: "do not
reject candidates exclusively because of their local anisotropy").
"""
from __future__ import annotations

import numpy as np

from hermes.lib.picking import ops


def gradients(xp, img, sigma, blurred=None):
    """Central differences of the image blurred at sigma.

    `blurred` lets a caller that already computed gaussian_filter(img, sigma) for
    another descriptor hand it over instead of paying the FFT again — the LoG ladder
    and radial sharpness blur the very same image at the very same scale, so the
    blur is shared, never recomputed. The result is identical either way.
    """
    g = ops.gaussian_filter(xp, img, sigma) if blurred is None else blurred
    gy = 0.5 * (xp.roll(g, -1, axis=0) - xp.roll(g, 1, axis=0))
    gx = 0.5 * (xp.roll(g, -1, axis=1) - xp.roll(g, 1, axis=1))
    return gx, gy


def coherence(xp, img, sigma, rho=2.0, blurred=None):
    """Structure-tensor directional coherence C = (l1-l2)/(l1+l2) in [0,1].

    High where the structure is locally one-directional (a carbon edge, a
    filament), low where it is isotropic (a blob). The tensor is integrated over a
    window rho*sigma so it measures the dominant orientation of the neighbourhood,
    not per-pixel noise. `blurred` is gaussian_filter(img, sigma) if the caller has
    it already (see gradients).
    """
    gx, gy = gradients(xp, img, sigma, blurred=blurred)
    jxx = ops.gaussian_filter(xp, gx * gx, rho * sigma)
    jyy = ops.gaussian_filter(xp, gy * gy, rho * sigma)
    jxy = ops.gaussian_filter(xp, gx * gy, rho * sigma)
    tr = jxx + jyy
    det = jxx * jyy - jxy * jxy
    # analytic eigenvalues of the 2x2 symmetric tensor
    disc = xp.sqrt(xp.maximum(tr * tr - 4.0 * det, 0.0))
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    return (l1 - l2) / (l1 + l2 + 1e-9), l1 + l2


def excess_variance(xp, img, sigma):
    """Scale-normalised local excess variance V = G_s*J^2 - (G_s*J)^2 (Section 5.4)."""
    g = ops.gaussian_filter(xp, img, sigma)
    g2 = ops.gaussian_filter(xp, img * img, sigma)
    return g2 - g * g


def local_dimension(xp, energy, r1, r2):
    """Local fractal dimension D = (log E_{r2} - log E_{r1}) / log(r2/r1).

    E_r is the *enclosed mass* (unnormalised box sum of the energy within radius
    r), not a weighted average — the average measures amplitude decay and gives the
    wrong sign. With enclosed mass: a compact object is enclosed by r1 so E stops
    growing and D~0; a thin line grows E~r so D~1; uniform area grows E~r^2 so D~2.
    `energy` must be a non-negative signal-energy estimate.
    """
    e1 = ops.sum_filter(xp, energy, 2 * int(r1) + 1)
    e2 = ops.sum_filter(xp, energy, 2 * int(r2) + 1)
    e1 = xp.maximum(e1, 1e-9)
    e2 = xp.maximum(e2, 1e-9)
    return (xp.log(e2) - xp.log(e1)) / np.log(r2 / r1)


def radial_sharpness(xp, img, sigma, peak=None):
    """Edge sharpness: peak-to-surround ratio of the smoothed blob.

    A gold bead has a hard edge (high ratio); a soft particle projection a lower
    one. Measured as the DoG at a fine scale over the blob amplitude. `peak` is
    gaussian_filter(img, sigma) if the caller has it already (coherence blurs the
    same image at the same scale), so the shared blur is done once per scale.
    """
    peak = ops.gaussian_filter(xp, img, sigma) if peak is None else peak
    surround = ops.gaussian_filter(xp, img, sigma * 2.0)
    return (peak - surround) / (xp.abs(peak) + 1e-9)


def sample(map_xp, xs, ys):
    """Sample a 2D map at integer candidate locations (host numpy out)."""
    h, w = map_xp.shape
    yy = np.clip(np.asarray(ys).astype(np.int64), 0, h - 1)
    xx = np.clip(np.asarray(xs).astype(np.int64), 0, w - 1)
    return np.asarray(map_xp[yy, xx])
