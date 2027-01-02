""" Template-based local refinement of detected particle centres (Section 11).

The LoG peak is a good first position but not the particle centre: the response is
a smooth hill and the peak lands a pixel or so off, and at a working pixel size of
3 A one working pixel is ~3 native pixels of localisation error. This refines each
detected centre by matching it to a TEMPLATE of the particles themselves:

  1. build a template by averaging the patches the detections cut out of the
     micrograph, at the median detected diameter;
  2. centre the template with the self-correlation the brief describes - the shift
     that best aligns a blob with its up-down (and left-right) flip is twice the
     distance from the blob centre to the flip axis, so the centre is
     (middle - peak / 2);
  3. correlate the centred template with the whole micrograph (one FFT), and move
     each detection to the LOCAL peak of that map within a small window around it.

It is a local refinement: the search never leaves a few pixels of the detection, so
a coordinate cannot jump to a distant, similar-looking spot. It needs only the
micrograph and the detections, no model, and it works for either polarity because
the template is built from the actual (polarity-carrying) image. With too few
particles to build a template it is a no-op, so a sparse micrograph keeps its
unrefined centres.
"""
from __future__ import annotations

import numpy as np


def _flip_center_1d(profile):
    """The index a blob is centred on, from its correlation with its own flip.

    For a 1-D signal `p` of length N with a mass blob centred at index c, its
    vertical flip is centred at N-1-c, and the linear cross-correlation of the two
    peaks at the shift d = (N-1-c) - c = N-1-2c. Solving gives c = (N-1-d)/2. This
    is the brief's "self correlation with the mirrored images give the right amount
    to center": the flip-correlation places the centre at the point that best
    self-overlaps, which for an asymmetric blob is the correlation centroid rather
    than the raw peak.
    """
    n = len(profile)
    p = profile - profile.mean()
    if n < 3:
        return n / 2.0
    pad = np.zeros(2 * n)
    pad[:n] = p
    pf = np.zeros(2 * n)
    pf[:n] = p[::-1]
    corr = np.real(np.fft.ifft(np.fft.fft(pad) * np.conj(np.fft.fft(pf))))
    shift = int(corr.argmax())
    return (n - 1 - shift) / 2.0


def _center_template(tpl):
    """Roll the blob in `tpl` to the template middle via its flip-correlation."""
    n = tpl.shape[0]
    middle = (n - 1) / 2.0
    cy = _flip_center_1d(tpl.sum(axis=1))  # profile along y, blob at row cy
    cx = _flip_center_1d(tpl.sum(axis=0))  # profile along x, blob at column cx
    dy = int(round(middle - cy))
    dx = int(round(middle - cx))
    if dy == 0 and dx == 0:
        return tpl
    return np.roll(np.roll(tpl, dy, axis=0), dx, axis=1)


def _correlate(img, tpl):
    """2-D cross-correlation of `img` with `tpl` (one FFT), template top-left at
    (i, j). The template CENTRE therefore sits at (i + (th-1)/2, j + (tw-1)/2)."""
    H, W = img.shape
    F = np.fft.rfft2(img)
    G = np.fft.rfft2(tpl, s=(H, W))
    return np.real(np.fft.irfft2(F * np.conj(G), s=(H, W)))


def refine_coordinates(J, x, y, diameter, search=3, min_particles=10,
                       template_factor=0.6):
    """Refine `x`/`y` (in the working space `J` is in) by local template
    correlation. Returns (x, y) as new arrays; unchanged when there are too few
    particles to build a template.

    `diameter` is the per-candidate detected diameter in the same units as `J`;
    the template is cut at its median. `search` is the half-width of the local
    window, in pixels.
    """
    x = np.asarray(x, float).copy()
    y = np.asarray(y, float).copy()
    d = np.asarray(diameter, float)
    n = len(x)
    H, W = J.shape

    if n < min_particles or n == 0:
        return x, y

    med_d = float(np.median(d))
    hw = max(2, int(round(template_factor * med_d)))
    ts = 2 * hw + 1

    # average the patches the detections cut out of the micrograph
    acc = np.zeros((ts, ts), float)
    cnt = np.zeros((ts, ts), int)
    xi = np.clip(np.round(x).astype(int), 0, W - 1)
    yi = np.clip(np.round(y).astype(int), 0, H - 1)
    for cy, cx in zip(yi, xi):
        y0, x0 = cy - hw, cx - hw
        if y0 < 0 or x0 < 0 or y0 + ts > H or x0 + ts > W:
            continue
        acc += J[y0:y0 + ts, x0:x0 + ts]
        cnt += 1
    if int((cnt > 0).sum()) < min_particles:
        return x, y

    tpl = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    tpl = tpl - tpl.mean()
    tpl = _center_template(tpl)
    corr = _correlate(J, tpl)

    r = max(1, int(round(search)))
    for i in range(n):
        cy, cx = int(round(y[i])), int(round(x[i]))
        # template centre (Y, X) near (cy, cx): the correlation index is (Y-hw,
        # X-hw), so the search window in corr-indices is (cy/cx +- r) - hw.
        ilo = max(0, cy - r - hw)
        ihi = min(H - 1, cy + r - hw) + 1
        jlo = max(0, cx - r - hw)
        jhi = min(W - 1, cx + r - hw) + 1
        if ihi <= ilo or jhi <= jlo:
            continue
        patch = corr[ilo:ihi, jlo:jhi]
        a, b = np.unravel_index(patch.argmax(), patch.shape)
        y[i] = ilo + a + hw
        x[i] = jlo + b + hw
    return x, y
