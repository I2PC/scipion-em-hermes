""" Background estimation and noise normalisation (Section 5.1).

The goal is a standardised micrograph J = (I - b) / sigma in which a fixed
detection statistic means the same thing everywhere. Two constraints shape the
choices:

* The background must be estimated with a support *larger than the largest
  particle*, or the high-pass suppresses the particles themselves. We use a
  coarse grid of block medians (block ~ 3 particle diameters), interpolated back
  up — median so the sparse particles barely move it, large support so big
  particles survive.
* sigma does not have to be an unbiased noise estimate. Detection thresholds are
  set against a null measured on phase-randomised surrogates of the *same*
  normalised image, so any consistent scaling cancels. We use a robust MAD, which
  strong contaminants cannot drag around.
"""
from __future__ import annotations

from hermes.lib.picking import ops


def _block_reduce_median(xp, img, block):
    """Robustly downsample by `block` using a median (median of medians)."""
    h, w = img.shape
    by, bx = h // block, w // block
    if by < 1 or bx < 1:
        return xp.median(img) * xp.ones((1, 1), dtype=img.dtype)
    crop = img[:by * block, :bx * block]
    blocks = xp.reshape(crop, (by, block, bx, block))
    m = xp.median(blocks, axis=3)     # (by, block, bx)
    m = xp.median(m, axis=1)          # (by, bx)
    return m


def _upsample(xp, coarse, block, shape):
    """Expand a coarse grid back to `shape` and smooth the blockiness away."""
    up = xp.repeat(xp.repeat(coarse, block, axis=0), block, axis=1)
    # trim/pad to the exact shape
    h, w = shape
    up = up[:h, :w]
    if up.shape[0] < h or up.shape[1] < w:
        pad = ((0, h - up.shape[0]), (0, w - up.shape[1]))
        up = xp.pad(up, pad, mode="edge")
    return ops.gaussian_filter(xp, up, block / 2.0)


def estimate_background(xp, img, block):
    coarse = _block_reduce_median(xp, img, block)
    return _upsample(xp, coarse, block, img.shape)


def robust_sigma(xp, residual):
    """Robust scale of the residual via MAD (median absolute deviation)."""
    med = xp.median(residual)
    mad = xp.median(xp.abs(residual - med))
    return 1.4826 * mad + 1e-9


def preprocess(xp, img, background_block):
    """Return the standardised micrograph J and the estimated sigma."""
    b = estimate_background(xp, img, background_block)
    residual = img - b
    sigma = robust_sigma(xp, residual)
    return residual / sigma, sigma
