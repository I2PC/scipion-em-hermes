""" Backend-agnostic array primitives for the picker.

Every function takes `xp`, an array module that is either `numpy` or
`jax.numpy`. The two share enough of the API that the *same* numerical code runs
on the CPU (research harness, tests) and the GPU (the binary under jax), which is
what lets us verify the GPU result against a CPU reference rather than trusting
it. Only operations present in both are used: no scipy, no skimage, no in-place
numpy tricks. Loops are over kernel taps, not pixels, so they trace cleanly into
a jax kernel.

Boundary handling is `reflect` everywhere: a particle half off the edge should
still see a plausible local background, and the border-margin rule (drop boxes
that do not fit) is applied later, in the caller's frame, not here.
"""
from __future__ import annotations

import math


def _gaussian_kernel(xp, sigma, dtype):
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = xp.arange(-radius, radius + 1, dtype=dtype)
    k = xp.exp(-(xs * xs) / (2.0 * sigma * sigma))
    return k / xp.sum(k), radius


def gaussian_filter1d(xp, img, sigma, axis):
    """Separable Gaussian along one axis, reflect-padded. `img` is 2D. Kept as the
    CPU reference for the boundary behaviour of gaussian_filter."""
    if sigma <= 1e-3:
        return img
    k, radius = _gaussian_kernel(xp, sigma, img.dtype)
    pad = [(radius, radius) if a == axis else (0, 0) for a in range(2)]
    padded = xp.pad(img, pad, mode="reflect")
    n = img.shape[axis]
    out = xp.zeros_like(img)
    for i in range(2 * radius + 1):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out = out + k[i] * padded[tuple(sl)]
    return out


def gaussian_filter(xp, img, sigma):
    """Isotropic Gaussian blur, reflect boundary, fast at large sigma.

    Small sigmas use the exact separable reflect tap-loop (cheaper than an FFT at
    that size). Large sigmas use an FFT on a reflect-padded image: the padding keeps
    the periodic wrap 3*sigma away from the interior, so the boundary behaves like
    reflect while the cost is O(N log N) instead of O(sigma*N). A plain (unpadded)
    FFT is wrong here: it is exactly periodic, and the surrogate's strong
    low-frequency power then wraps into the interior and inflates the large-scale
    LoG null threefold (measured), pushing real particles below threshold.
    """
    if sigma <= 1e-3:
        return img
    if sigma < 3.0:
        return gaussian_filter1d(xp, gaussian_filter1d(xp, img, sigma, 0), sigma, 1)
    p = int(math.ceil(3.0 * sigma))
    padded = xp.pad(img, ((p, p), (p, p)), mode="reflect")
    ph, pw = padded.shape
    fy = xp.fft.fftfreq(ph)[:, None]
    fx = xp.fft.rfftfreq(pw)[None, :]
    g = xp.exp(-2.0 * (math.pi ** 2) * (sigma ** 2) * (fy * fy + fx * fx))
    out = xp.fft.irfft2(xp.fft.rfft2(padded) * g, s=(ph, pw))
    ny, nx = img.shape
    return out[p:p + ny, p:p + nx]


def gaussian_blur_stack(xp, img, sigmas):
    """One image blurred at MANY scales, returned as (..., S, H, W), one FFT.

    This is the shared frequency ladder: gaussian_filter transforms the image
    once per scale, and a ladder of ~15 scales pays 15 forward and 15 inverse
    transforms of the same pixels. Here the image is reflect-padded ONCE (for
    the widest scale, which only pushes the periodic wrap further than a
    per-scale pad would), transformed ONCE, and every scale is a transfer
    function multiplied against the same spectrum; one batched inverse brings
    the whole ladder back. The leading dims of `img` are batch dims: pass
    (H, W) for one image or (N, H, W) to ladder N images together.
    """
    sigmas = [max(float(s), 1e-3) for s in sigmas]
    p = int(math.ceil(3.0 * max(sigmas)))
    pad = [(0, 0)] * (img.ndim - 2) + [(p, p), (p, p)]
    padded = xp.pad(img, pad, mode="reflect")
    ph, pw = padded.shape[-2:]
    ny, nx = padded.shape[-2] - 2 * p, padded.shape[-1] - 2 * p
    F = xp.fft.rfft2(padded)                       # (..., ph, pw//2+1)
    fy = xp.fft.fftfreq(ph)[:, None]
    fx = xp.fft.rfftfreq(pw)[None, :]
    f2 = fy * fy + fx * fx                         # (ph, pw//2+1)
    s = xp.asarray(sigmas, dtype=padded.dtype)
    g = xp.exp(-2.0 * (math.pi ** 2) * (s ** 2)[:, None, None] * f2[None])
    out = xp.fft.irfft2(F[..., None, :, :] * g, s=(ph, pw))
    return out[..., p:p + ny, p:p + nx]


def gaussian_blur_each(xp, stack, sigmas):
    """Blur slice i of `stack` (S, H, W) at sigmas[i]: S images, S scales, one FFT."""
    sigmas = [max(float(s), 1e-3) for s in sigmas]
    p = int(math.ceil(3.0 * max(sigmas)))
    pad = [(0, 0)] * (stack.ndim - 2) + [(p, p), (p, p)]
    padded = xp.pad(stack, pad, mode="reflect")
    ph, pw = padded.shape[-2:]
    ny, nx = padded.shape[-2] - 2 * p, padded.shape[-1] - 2 * p
    F = xp.fft.rfft2(padded)                       # (S, ph, pw//2+1)
    fy = xp.fft.fftfreq(ph)[:, None]
    fx = xp.fft.rfftfreq(pw)[None, :]
    f2 = fy * fy + fx * fx
    s = xp.asarray(sigmas, dtype=padded.dtype)
    g = xp.exp(-2.0 * (math.pi ** 2) * (s ** 2)[:, None, None] * f2[None])
    out = xp.fft.irfft2(F * g, s=(ph, pw))
    return out[..., p:p + ny, p:p + nx]


def gaussian_laplace_stack(xp, img, sigmas):
    """Scale-normalised LoG at many scales, (..., S, H, W): the blur stack plus
    the same reflect-padded 5-point stencil and s^2 normalisation as
    gaussian_laplace, applied slice-wise on the batched ladder."""
    blurred = gaussian_blur_stack(xp, img, sigmas)
    q = xp.pad(blurred, [(0, 0)] * (blurred.ndim - 2) + [(1, 1), (1, 1)],
               mode="reflect")
    lap = (-4.0 * blurred
           + q[..., :-2, 1:-1] + q[..., 2:, 1:-1]
           + q[..., 1:-1, :-2] + q[..., 1:-1, 2:])
    s = xp.asarray(sigmas, dtype=blurred.dtype)
    # the scale axis sits just before the image (axis -3 of the stack), and
    # broadcasts over any batch
    shape = [1] * blurred.ndim
    shape[blurred.ndim - 3] = len(sigmas)
    return lap * (s ** 2).reshape(shape)


def gaussian_laplace(xp, img, sigma):
    """Scale-normalised Laplacian of Gaussian, s^2 * div grad (G_s * img).

    Blur then a 5-point Laplacian. The s^2 factor is what makes the response
    comparable across scales (Lindeberg scale normalisation). The stencil is
    evaluated on a reflect-padded copy rather than with a wrap-around roll: a
    periodic Laplacian invents a huge spurious edge where the two borders meet,
    and that single artefact dominates the noise statistics downstream.
    """
    blurred = gaussian_filter(xp, img, sigma)
    p = xp.pad(blurred, ((1, 1), (1, 1)), mode="reflect")
    lap = (-4.0 * blurred
           + p[:-2, 1:-1] + p[2:, 1:-1]
           + p[1:-1, :-2] + p[1:-1, 2:])
    return (sigma * sigma) * lap


def difference_of_gaussians(xp, img, sigma):
    """DoG ~ scale-normalised LoG, at a fraction of the cost (one extra blur)."""
    k = 1.6  # classic DoG ratio
    g1 = gaussian_filter(xp, img, sigma)
    g2 = gaussian_filter(xp, img, sigma * k)
    return (g1 - g2) * (sigma * sigma)


def _max_filter_axis(xp, img, size, axis):
    """Max over a window of `size` along one axis, edge-padded, in log steps.

    The direct separable loop costs one operation per pixel of the footprint,
    and the footprint of the largest scale is ~80 px wide: on the eager GPU
    that was hundreds of kernel launches per response map, per micrograph.
    This builds the maxima over power-of-two windows by doubling
    (p[k+1][i] = max(p[k][i], p[k][i + 2^k])) and combines the set bits of
    `size`, so any footprint costs ~2*log2(size) operations. The result is
    exact, not an approximation of the box maximum.
    """
    nd = img.ndim
    ax = axis % nd
    n = img.shape[ax]
    pad = [(0, 0)] * nd
    pad[ax] = (size // 2, size // 2)
    a = xp.pad(img, pad, mode="edge")
    tables = [a]
    for k in range(size.bit_length() - 1):
        prev = tables[-1]
        half = 1 << k
        sl1 = [slice(None)] * nd
        sl2 = [slice(None)] * nd
        sl1[ax] = slice(0, prev.shape[ax] - half)
        sl2[ax] = slice(half, prev.shape[ax])
        tables.append(xp.maximum(prev[tuple(sl1)], prev[tuple(sl2)]))
    acc = None
    offset = 0
    for k in range(size.bit_length()):
        if (size >> k) & 1:
            sl = [slice(None)] * nd
            sl[ax] = slice(offset, offset + n)
            piece = tables[k][tuple(sl)]
            acc = piece if acc is None else xp.maximum(acc, piece)
            offset += 1 << k
    return acc


def maximum_filter(xp, img, size):
    """Box maximum filter, separable (max along rows, then columns).

    Leading dims are batch dims. For an even `size` the window is size+1 wide,
    as before: the picker only ever asks for the odd footprints its scales
    produce.
    """
    if size <= 1:
        return img
    size = size if size % 2 else size + 1
    out = _max_filter_axis(xp, img, size, -2)
    return _max_filter_axis(xp, out, size, -1)


def local_maxima(xp, img, size):
    """Boolean mask of pixels that are the maximum of their `size` neighbourhood."""
    mx = maximum_filter(xp, img, size)
    return img >= mx


def sum_filter(xp, img, size):
    """Unnormalised box sum (enclosed mass), O(1) per pixel via an integral image.
    Unlike a Gaussian blur this does NOT divide by the window area, so it grows as
    r^dimension — which is what the local-dimension estimator needs."""
    if size <= 1:
        return img
    r = size // 2
    n, m = img.shape
    padded = xp.pad(img, ((r, r), (r, r)), mode="constant")
    # prefix sums P[i,j] = sum of padded[0:i, 0:j], with a leading zero row/col
    P = xp.cumsum(xp.cumsum(padded, axis=0), axis=1)
    P = xp.pad(P, ((1, 0), (1, 0)), mode="constant")
    A = P[2 * r + 1:2 * r + 1 + n, 2 * r + 1:2 * r + 1 + m]
    B = P[0:n, 2 * r + 1:2 * r + 1 + m]
    C = P[2 * r + 1:2 * r + 1 + n, 0:m]
    D = P[0:n, 0:m]
    return A - B - C + D


def robust_stats(xp, x):
    """Median and 1.4826*MAD of a 1D array (a robust (location, scale) pair)."""
    med = xp.median(x)
    mad = xp.median(xp.abs(x - med))
    return med, 1.4826 * mad
