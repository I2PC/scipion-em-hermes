""" Non-maximum suppression and centre refinement (Section 10).

A particle lights up at several neighbouring scales and, because the peak
footprint is small, sometimes at a couple of adjacent pixels. NMS merges those
into one detection. The exclusion radius is *not* a single global constant: it
scales with the candidate's own estimated size, so a small particle does not get
swallowed by a large neighbour and vice versa.
"""
from __future__ import annotations

import numpy as np


def nms(x, y, score, sigma, radius_factor=1.2):
    """Greedy NMS, candidates kept in descending score.

    A candidate is suppressed if it lies within radius_factor * (its sigma + the
    neighbour's sigma) / 2 of an already-kept, higher-scoring candidate.
    """
    x = np.asarray(x); y = np.asarray(y); score = np.asarray(score)
    sigma = np.asarray(sigma)
    order = np.argsort(-score)
    kept = []
    kx, ky = [], []
    for i in order:
        if kx:
            dx = np.asarray(kx) - x[i]
            dy = np.asarray(ky) - y[i]
            rad = radius_factor * 0.5 * (sigma[i] + np.asarray(sigma[kept]))
            if np.any(dx * dx + dy * dy < rad * rad):
                continue
        kept.append(i); kx.append(x[i]); ky.append(y[i])
    kept = np.asarray(kept, np.int64)
    return kept


def subpixel_centroids(x, y, response_at):
    """Refine centres by the local intensity-weighted centroid.

    `response_at(dx, dy)` returns, for the array of candidates, the response value
    at integer offsets (dx, dy) in each candidate's own scale map. The centre is
    moved to the centroid of the 3x3 response neighbourhood, which is subpixel and
    — unlike a pure quadratic fit — stable when the peak is flat.
    """
    n = len(x)
    if n == 0:
        return x, y
    w = {}
    tot = np.zeros(n)
    cx = np.zeros(n); cy = np.zeros(n)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            v = np.maximum(response_at(dy, dx), 0.0)
            w[(dy, dx)] = v
            tot += v
            cx += v * dx
            cy += v * dy
    ok = tot > 0
    sx = np.zeros(n); sy = np.zeros(n)
    sx[ok] = cx[ok] / tot[ok]
    sy[ok] = cy[ok] / tot[ok]
    return x + sx, y + sy
