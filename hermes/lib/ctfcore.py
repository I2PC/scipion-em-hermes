"""Numerical core of the hermes CTF estimation: a python transcription of ctffind 4.1.14.

Everything here exists to reproduce one thing: the defocus pair, the astigmatism
angle and the cross-correlation that ``ctffind`` 4.1.14 reports for a micrograph.
Not "a CTF estimation" -- *that* one, including the parts of it that look like
mistakes and are load-bearing:

* the spectrum is ``|F|``, not ``|F|**2``;
* the coarse scan scores an *uncentered* cosine similarity while the refinement
  scores a *mean-subtracted* Pearson correlation -- two different figures of
  merit, on purpose;
* the 2D search keeps the frequency window it was given at set-up,
  ``[1/min_res, 1/max(max_res, 5.0)]``, even when the caller asked for a higher
  ``max_res`` (``ctffind.cpp:1237``; the ``SetHighestFrequencyForFitting`` at
  ``:1351`` is never consulted by the 2D score);
* ``PI`` is ``3.14159265359`` and the wavelength uses ``12.26``/``0.9784``;
* the CTF is evaluated in float32, because every member of cisTEM's ``CTF`` is
  a float.

Units follow the binary: defocus and astigmatism tolerance in pixels, spatial
frequency in reciprocal pixels, angles in radians.  Only the boundary with the
caller is in Angstroms and degrees.

The one deliberate departure is the optimiser.  ctffind refines with the Harwell
VA04A subroutine, whose tolerances are loose (+/- 10 px of defocus, +/- 0.14 deg
of azimuth) and whose exact path through the search is part of its answer.  We
use ``scipy.optimize.minimize(method='Powell')`` -- the same method family,
maintained and well tested -- with the variables scaled by ctffind's per
dimension accuracy so that its default convergence means what VA04A's ``aaa <=
0.1`` means.  Expect to land within a few tens of Angstroms of ctffind on a good
micrograph and to differ arbitrarily where ctffind itself is guessing.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

#: src/core/defines.h:6 -- 12 significant digits, deliberately not np.pi.
PI = 3.14159265359
PIf = np.float32(PI)

#: ctffind.cpp:837 -- the cap on the initial search, and on the 2D score forever.
MAXIMUM_RESOLUTION_FOR_INITIAL_SEARCH = 5.0

#: ctffind.cpp:824-825 -- resample when the pixel is finer than this.
TARGET_NYQUIST_AFTER_RESAMPLING = 2.8
TARGET_PIXEL_SIZE_AFTER_RESAMPLING = 0.5 * TARGET_NYQUIST_AFTER_RESAMPLING

#: image_trim.cpp:2214 -- the central cross dropped from the 2D fit mask.
CENTRAL_CROSS_HALF_WIDTH = 10

#: ctffind.cpp:1576-1583 -- VA04A's per-dimension accuracies, which we reuse as
#: Powell's variable scaling: defocus in pixels, azimuth in radians.
ACCURACY_DEFOCUS_PX = 100.0
ACCURACY_AZIMUTH_RAD = 0.025
ACCURACY_PHASE_SHIFT_RAD = 0.05

#: VA04A stops a round when the total axial movement is within 0.1 * accuracy.
CONVERGENCE_FRACTION = 0.1

#: ctffind.cpp:1815-1817 -- the thresholds behind the reported resolution.
FRC_LOW_THRESHOLD = 0.1
FRC_SIGNIFICANCE_THRESHOLD = 0.5
FRC_HIGH_THRESHOLD = 0.66


class CtfError(Exception):
    """Raised when the estimation cannot produce a defocus at all."""


# --------------------------------------------------------------------------
# the CTF itself  (src/core/ctf.cpp)
# --------------------------------------------------------------------------

def wavelength_angstroms(voltage_kv):
    """Relativistic wavelength in Angstroms -- ctf.cpp:453-456, in float32.

    Note ``12.26`` and ``0.9784``; ctffind does not use the precise constants.
    """
    u = np.float32(1000.0) * np.float32(voltage_kv)
    denom = np.sqrt(u + np.float32(0.9784) * u * u / np.float32(1.0e6))
    return np.float32(12.26) / denom


class Ctf:
    """cisTEM's ``CTF``, float32, in pixels.

    ``__init__`` mirrors ``ctf.cpp:87-142``: the Angstrom values the caller
    passes are divided by the pixel size once, here, and everything downstream
    is in pixels and reciprocal pixels.
    """

    __slots__ = ("pixel_size", "wavelength", "squared_wavelength",
                 "cubed_wavelength", "spherical_aberration", "defocus_1",
                 "defocus_2", "astigmatism_azimuth", "additional_phase_shift",
                 "amplitude_contrast", "precomputed_amplitude_contrast_term",
                 "lowest_frequency_for_fitting",
                 "highest_frequency_for_fitting", "astigmatism_tolerance",
                 "bfactor")

    def __init__(self, voltage_kv, cs_mm, amplitude_contrast,
                 defocus_1_angstroms, defocus_2_angstroms, azimuth_degrees,
                 min_resolution, max_resolution,
                 astigmatism_tolerance_angstroms, pixel_size,
                 additional_phase_shift=0.0, bfactor=0.0):
        f32 = np.float32
        self.pixel_size = f32(pixel_size)
        self.wavelength = wavelength_angstroms(voltage_kv) / self.pixel_size
        self.squared_wavelength = self.wavelength * self.wavelength
        self.cubed_wavelength = self.squared_wavelength * self.wavelength
        # ctf.cpp:106 -- 1 mm = 1e7 A.  Getting this to 1e6 is a classic slip.
        self.spherical_aberration = f32(cs_mm) * f32(1.0e7) / self.pixel_size
        self.defocus_1 = f32(defocus_1_angstroms) / self.pixel_size
        self.defocus_2 = f32(defocus_2_angstroms) / self.pixel_size
        self.astigmatism_azimuth = f32(azimuth_degrees) / f32(180.0) * PIf
        self.additional_phase_shift = f32(additional_phase_shift)
        self.amplitude_contrast = f32(amplitude_contrast)
        # ctf.cpp:116-118 -- amplitude contrast enters as a constant phase
        # offset, not as an amplitude weight.
        if abs(float(amplitude_contrast) - 1.0) < 1e-3:
            self.precomputed_amplitude_contrast_term = PIf / f32(2.0)
        else:
            a = self.amplitude_contrast
            self.precomputed_amplitude_contrast_term = np.arctan(
                a / np.sqrt(f32(np.float64(1.0) - a * a)))
        self.lowest_frequency_for_fitting = f32(1.0 / min_resolution) * self.pixel_size
        self.highest_frequency_for_fitting = f32(1.0 / max_resolution) * self.pixel_size
        self.astigmatism_tolerance = f32(astigmatism_tolerance_angstroms) / self.pixel_size
        # The decay of the envelope, in A^2.  0.0 (the default) is no decay at
        # all, and it is what keeps the model identical to the ctffind 4.1.14
        # one the defoci were verified against.
        self.bfactor = f32(bfactor)

    # -- state -------------------------------------------------------------
    def set_defocus(self, defocus_1_px, defocus_2_px, azimuth_rad):
        self.defocus_1 = np.float32(defocus_1_px)
        self.defocus_2 = np.float32(defocus_2_px)
        self.astigmatism_azimuth = np.float32(azimuth_rad)

    def set_additional_phase_shift(self, phase_shift_rad):
        """ctf.cpp:325-328 -- ``fmodf`` by **pi**, not 2 pi, sign preserving."""
        self.additional_phase_shift = np.float32(
            np.fmod(np.float32(phase_shift_rad), PIf))

    def set_highest_frequency_for_fitting(self, frequency_per_pixel):
        self.highest_frequency_for_fitting = np.float32(frequency_per_pixel)

    def copy(self):
        clone = Ctf.__new__(Ctf)
        for name in self.__slots__:
            setattr(clone, name, getattr(self, name))
        return clone

    # -- the model ---------------------------------------------------------
    def defocus_given_azimuth(self, azimuth_rad):
        """ctf.cpp:435-438."""
        return np.float32(0.5) * (
            self.defocus_1 + self.defocus_2
            + np.cos(np.float32(2.0)
                     * (np.float32(azimuth_rad) - self.astigmatism_azimuth))
            * (self.defocus_1 - self.defocus_2))

    def phase_shift_given_squared_frequency_and_defocus(self, s2_px, defocus_px):
        """ctf.cpp:390-398 -- chi."""
        return (PIf * self.wavelength * s2_px
                * (np.float32(defocus_px)
                   - np.float32(0.5) * self.squared_wavelength * s2_px
                   * self.spherical_aberration)
                + self.additional_phase_shift
                + self.precomputed_amplitude_contrast_term)

    def phase_shift_given_squared_frequency_and_azimuth(self, s2_px, azimuth_rad):
        return self.phase_shift_given_squared_frequency_and_defocus(
            s2_px, self.defocus_given_azimuth(azimuth_rad))

    def envelope(self, s2_px):
        """ The decay of the CTF, ``exp(-B * s^2 / 4)``, with ``s`` in 1/A and
        ``B`` in A^2 (the convention of ``volume_correct_bfactor.h`` and of the
        B-factor reports of the single-particle refinements).

        Radial: a B-factor does not know about astigmatism.  With the default
        ``bfactor = 0`` it is exactly 1 everywhere, which is what keeps this
        model the ctffind 4.1.14 one the defoci were verified against.
        """
        if self.bfactor == np.float32(0.0):
            return np.ones_like(np.asarray(s2_px, dtype=np.float64))
        # s2_px is in (cycles/pixel)^2; the envelope is written in 1/Angstrom,
        # and a frequency in cycles/pixel is a frequency in 1/Angstrom divided
        # by the pixel size (A/pixel).
        ps = float(self.pixel_size)
        s2_a2 = np.asarray(s2_px, dtype=np.float64) / (ps * ps)
        return np.exp(-float(self.bfactor) * s2_a2 / np.float64(4.0))

    def evaluate(self, s2_px, azimuth_rad):
        """ctf.cpp:378-381 -- ``-sin(chi)``, times the envelope when a
        B-factor is set.  The *fit* never calls this (its figures of merit use
        ``|sin(chi)|`` directly, exactly as the C does), so a B-factor changes
        what the model *predicts*, never what the fit *measures*."""
        return (-np.sin(
            self.phase_shift_given_squared_frequency_and_azimuth(
                s2_px, azimuth_rad))
            * self.envelope(s2_px))

    # -- the shape of chi  (ctf.cpp:147-243) ---------------------------------
    #
    # The three methods below are what the diagnostic stage of ctffind needs to
    # know about chi besides its value: where chi turns over, how high it gets
    # there, and how many times it has crossed a multiple of pi before a given
    # frequency.  They are written to take either a scalar or an array of
    # float32, because the equi-phase average asks for them over every pixel of
    # the spectrum at once.

    def return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(
            self, defocus_px):
        """ctf.cpp:223-243 -- where chi stops growing, in reciprocal pixels squared.

        Two sentinels come straight from the C: a defocus that is not positive
        returns ``0.0`` (overfocus: the parabola peaks at a squared frequency
        that does not exist, so every real frequency is "past the maximum"), and
        zero spherical aberration returns ``9999.999`` rather than infinity.
        """
        defocus = np.asarray(defocus_px, dtype=np.float32)
        if self.spherical_aberration == np.float32(0.0):
            extremum = np.float32(9999.999)
        else:
            extremum = defocus / (self.squared_wavelength * self.spherical_aberration)
        turned_over = np.where(defocus <= np.float32(0.0), np.float32(0.0), extremum)
        return np.float32(turned_over) if turned_over.ndim == 0 else turned_over

    def return_squared_spatial_frequency_of_phase_shift_extremum_given_azimuth(
            self, azimuth_rad):
        """ctf.cpp:219-222."""
        return self.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(
            self.defocus_given_azimuth(azimuth_rad))

    def return_phase_aberration_maximum_given_defocus(self, defocus_px):
        """ctf.cpp:214-217 -- the height of chi at the frequency it turns over."""
        return self.phase_shift_given_squared_frequency_and_defocus(
            self.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(defocus_px),
            defocus_px)

    def return_phase_aberration_maximum(self):
        """ctf.cpp:206-212 -- the highest chi anywhere on the spectrum.

        The maximum is taken over the two principal defoci only, which is right:
        chi at the turnover grows with defocus, and every azimuth sits between
        ``defocus_2`` and ``defocus_1``.
        """
        return np.maximum(
            self.return_phase_aberration_maximum_given_defocus(self.defocus_1),
            self.return_phase_aberration_maximum_given_defocus(self.defocus_2))

    def return_squared_spatial_frequency_of_a_zero(self, which_zero, azimuth_rad):
        """ctf.cpp:175-196 -- the squared frequency of the n-th zero of |CTF|.

        Solves the phase aberration for chi = n*pi (or -n*pi at negative
        defocus): the quadratic ``a s^4 + b s^2 + c = 0`` in the squared
        frequency, smaller positive root when both are.  Valid only between the
        origin and the turnover of chi, which is why the diagnostic block that
        uses it for the third and fourth zeros tolerates a zero answer.
        """
        azimuth = np.float32(azimuth_rad)
        defocus = self.defocus_given_azimuth(azimuth)
        phase_shift = PIf * np.float32(which_zero)
        if defocus <= np.float32(0.0):
            phase_shift = -phase_shift
        a = np.float32(-0.5) * PIf * self.cubed_wavelength * self.spherical_aberration
        b = PIf * self.wavelength * defocus
        c = self.additional_phase_shift + self.precomputed_amplitude_contrast_term
        if self.spherical_aberration == np.float32(0.0):
            return np.float32((phase_shift - c) / b)
        det = b * b - np.float32(4.0) * a * (c - phase_shift)
        if det < np.float32(0.0):
            return np.float32(0.0)
        root = np.sqrt(det)
        one = (-b + root) / (np.float32(2.0) * a)
        two = (-b - root) / (np.float32(2.0) * a)
        if one > np.float32(0.0) and two > np.float32(0.0):
            return np.minimum(one, two)
        if one > np.float32(0.0):
            return one
        if two > np.float32(0.0):
            return two
        return np.float32(0.0)

    def return_number_of_extrema_before_squared_spatial_frequency(
            self, s2_px, azimuth_rad):
        """ctf.cpp:147-170 -- how many half-periods of the CTF lie below ``s2``.

        Past the turnover the count does not run backwards: ctffind folds the
        excursion back onto itself with an ``abs`` of the difference, so a
        frequency beyond the maximum is credited with as many extrema as the
        equivalent frequency on the way up.  Drop that and the extrema profile
        -- which drives the window widths of the FRC and the segment boundaries
        of the rank normalisation -- collapses at high frequency.

        The division by ``PI`` is done in double, as in the C: ``1.0 / PI`` is a
        double literal there, so the ``floor`` sees a double too.
        """
        s2 = np.asarray(s2_px, dtype=np.float32)
        azimuth = np.asarray(azimuth_rad, dtype=np.float32)
        sq_sf_of_chi_extremum = \
            self.return_squared_spatial_frequency_of_phase_shift_extremum_given_azimuth(azimuth)

        def half_periods(squared_frequency):
            chi = self.phase_shift_given_squared_frequency_and_azimuth(
                squared_frequency, azimuth)
            return np.floor(np.float64(1.0) / PI * np.float64(chi) + 0.5)

        before_chi_extremum = half_periods(sq_sf_of_chi_extremum)
        at_frequency = half_periods(s2)
        counted = np.where(s2 <= sq_sf_of_chi_extremum, at_frequency,
                           before_chi_extremum + np.abs(at_frequency - before_chi_extremum))
        counted = np.abs(counted)
        return int(counted) if counted.ndim == 0 else counted.astype(np.int64)

    # -- conventions -------------------------------------------------------
    def enforce_convention(self):
        """ctf.cpp:516-527: df1 >= df2, azimuth folded into [-90, 90] degrees."""
        if self.defocus_1 < self.defocus_2:
            self.defocus_1, self.defocus_2 = self.defocus_2, self.defocus_1
            self.astigmatism_azimuth += PIf * np.float32(0.5)
        self.astigmatism_azimuth -= PIf * np.round(self.astigmatism_azimuth / PIf)

    @property
    def astigmatism(self):
        return self.defocus_1 - self.defocus_2


# --------------------------------------------------------------------------
# from micrograph to the two spectra ctffind fits
# --------------------------------------------------------------------------

def _central_crop(array, size):
    """``Image::ClipInto`` onto a smaller box, anchored on the array centre.

    cisTEM anchors both real and Fourier crops on
    ``physical_address_of_box_center_*``, which is ``logical_dimension / 2`` by
    integer division.
    """
    size = int(size)
    y_dim, x_dim = array.shape
    start_y = y_dim // 2 - size // 2
    start_x = x_dim // 2 - size // 2
    return array[start_y:start_y + size, start_x:start_x + size]


def _make_square(image, fill):
    """``ClipIntoLargerRealSpace2D`` (ctffind.cpp:1080-1089).

    The micrograph is padded to a square whose side is the larger dimension,
    rounded up when odd, and the padding is the *mean of the micrograph*, not
    zero.
    """
    y_dim, x_dim = image.shape
    side = max(x_dim, y_dim)
    if side % 2:
        side += 1
    if (x_dim, y_dim) == (side, side):
        return image
    out = np.full((side, side), fill, dtype=np.float32)
    offset_y = (side - y_dim) // 2
    offset_x = (side - x_dim) // 2
    out[offset_y:offset_y + y_dim, offset_x:offset_x + x_dim] = image
    return out


def _amplitude_spectrum(image, pixel_size, box_size):
    """|F| of the micrograph, cropped and possibly resampled to ``box_size``.

    Returns ``(spectrum, pixel_size_for_fitting)``.  The resampling branch
    (ctffind.cpp:1113-1134) is taken whenever the pixel is finer than 1.4 A --
    which includes most direct detectors -- and it *changes the pixel size the
    defocus is reported in*.  An implementation that skips it will not agree
    with ctffind on fine-pixel data.
    """
    image = _make_square(image, float(image.mean()))
    amplitude = np.abs(np.fft.fftshift(np.fft.fft2(image))).astype(np.float32)
    centre = image.shape[0] // 2
    amplitude[centre, centre] = 0.0              # ctffind.cpp:1104

    if pixel_size < TARGET_PIXEL_SIZE_AFTER_RESAMPLING:
        temporary_box = int(np.round(
            np.float32(box_size) / np.float32(pixel_size)
            * np.float32(TARGET_PIXEL_SIZE_AFTER_RESAMPLING)))
        if temporary_box % 2:
            temporary_box += 1
        # Band-limit |F| by transforming it, cropping the centre of its own
        # spectrum and transforming back: that is how ctffind resamples onto a
        # coarser grid.  The overall scale is irrelevant -- both figures of
        # merit are invariant to it.
        inner = np.fft.fftshift(np.fft.fft2(amplitude))
        inner = _central_crop(inner, temporary_box)
        resampled = np.fft.ifft2(np.fft.ifftshift(inner)).real.astype(np.float32)
        return _central_crop(resampled, box_size), float(
            np.float32(pixel_size) * np.float32(temporary_box) / np.float32(box_size))

    if amplitude.shape != (box_size, box_size):
        inner = _central_crop(np.fft.fftshift(np.fft.fft2(amplitude)), box_size)
        return np.fft.ifft2(np.fft.ifftshift(inner)).real.astype(np.float32), \
            float(pixel_size)
    return amplitude, float(pixel_size)


def _average_and_sigma_in_spectrum(spectrum, inner_radius, cross_half_width,
                                   outer_radius=None):
    """``ComputeAverageAndSigmaOfValuesInSpectrum`` over an annulus.

    The pixels inside a cross of ``2 * cross_half_width + 1`` rows and columns
    are left out of both the mean and the sigma, and the squared radius must
    be **strictly** between the two radii (image_trim.cpp:1495's companion at
    the annulus rules).  With ``outer_radius`` None the annulus runs to the
    corner of the box.
    """
    y_dim, x_dim = spectrum.shape
    centre_y, centre_x = y_dim // 2, x_dim // 2
    rows, cols = np.mgrid[0:y_dim, 0:x_dim]
    x_sq = (cols - centre_x).astype(np.float32) ** 2
    y_sq = (rows - centre_y).astype(np.float32) ** 2
    cross_sq = np.float32(cross_half_width) ** 2
    keep = (x_sq > cross_sq) & (y_sq > cross_sq)
    rad_sq = x_sq + y_sq
    keep &= rad_sq > np.float32(inner_radius) ** 2
    if outer_radius is not None:
        keep &= rad_sq < np.float32(outer_radius) ** 2
    values = spectrum[keep]
    if values.size == 0:
        values = spectrum.ravel()
    return float(values.mean()), float(values.std())


def _set_maximum_value_on_central_cross(spectrum, value):
    """``SetMaximumValueOnCentralCross`` (image_trim.cpp:2116): a **cap**.

    The mean padding of the non-square micrograph puts an axial diffraction
    cross in the spectrum, and the cap holds it at ``value`` instead of letting
    it dominate the background and the fit.
    """
    y_dim, x_dim = spectrum.shape
    centre_y, centre_x = y_dim // 2, x_dim // 2
    spectrum[centre_y, :] = np.minimum(spectrum[centre_y, :], np.float32(value))
    spectrum[:, centre_x] = np.minimum(spectrum[:, centre_x], np.float32(value))


def _interior_maximum(spectrum, distance_from_center, distance_from_edge):
    """``ReturnMaximumValue`` (image_trim.cpp:1707).

    The maximum over the pixels at least ``distance_from_center`` from the
    centre and at least ``distance_from_edge`` from every edge -- the
    threshold the whole buffer is then clamped to.  It is a maximum, not a
    percentile, and it is a no-op except where the cross or the border
    exceeds it.
    """
    y_dim, x_dim = spectrum.shape
    centre_y, centre_x = y_dim // 2, x_dim // 2
    rows, cols = np.mgrid[0:y_dim, 0:x_dim]
    keep = (np.abs(rows - centre_y) >= distance_from_center) \
        & (np.abs(cols - centre_x) >= distance_from_center)
    keep &= (rows >= distance_from_edge) \
        & (rows <= y_dim - distance_from_edge - 1)
    keep &= (cols >= distance_from_edge) \
        & (cols <= x_dim - distance_from_edge - 1)
    values = spectrum[keep]
    if values.size == 0:
        return float(spectrum.max())
    return float(values.max())


def _spectrum_box_convolution(spectrum, box_size, minimum_radius):
    """ The background ctffind subtracts to flatten the radial slope.

    ``SpectrumBoxConvolution`` (image_trim.cpp:2765-2925), transcribed exactly:

    * horizontal line sums over the wrapped arc ``[i-half, i+half]``, with the
      three central **columns** trimmed out -- but only when the arc does not
      wrap (the C's ``else if`` gives wrapping priority);
    * the vertical accumulation skips the three central **rows** after the
      wrap, so they are excluded whenever the wrapped arc contains them;
    * the divisor is ``numInLineSum[i] * (2*half+1 - cross rows in arc)``,
      i.e. it counts only the pixels actually summed;
    * the identity for every pixel within ``minimum_radius`` of the centre.

    The cross exclusion is what keeps the capped central cross out of the
    background everywhere it reaches; getting its extent wrong leaves a
    pedestal of a few tenths under the whole spectrum, and with it a 1D score
    inflated toward 1.
    """
    size = spectrum.shape[0]
    half = (int(box_size) - 1) // 2
    centre = size // 2
    positions = np.arange(size, dtype=np.int64)

    # ---- horizontal line sums, per output column i, for every row ----
    # Wrapped arc sums via cumulative sums.  The arc [i-half, i+half] must
    # stay centred on i, so it lives at [i-half+size, i+half+size] of a
    # triple-tiled array (a double tile would shift the window by half a box).
    tiled = np.tile(spectrum, (1, 3))
    prefix = np.concatenate([np.zeros((size, 1), dtype=np.float64),
                             np.cumsum(tiled, axis=1, dtype=np.float64)],
                            axis=1)
    lo = positions - half + size                     # arc start, tiled coords
    hi = positions + half + size                     # inclusive end
    line_sums = prefix[:, hi + 1] - prefix[:, lo]    # (row, i)
    counts = np.full(size, 2 * half + 1, dtype=np.int64)

    # Trim the central columns when the arc neither wraps nor misses them.
    wrapping = (positions - half < 0) | (positions + half >= size)
    starts = positions - half
    ends = positions + half
    for column in (centre - 1, centre, centre + 1):
        inside = (~wrapping) & (starts <= column) & (column <= ends)
        # (row, 1) * (1, i): the cross column leaves every row's line sum.
        line_sums -= spectrum[:, column][:, np.newaxis] * inside[np.newaxis, :]
        counts[inside] -= 1

    # ---- vertical accumulation, skipping the central rows after the wrap ----
    # Circular box sum of the line sums along rows (the arcs wrap).
    total = np.zeros_like(line_sums)
    for offset in range(-half, half + 1):
        total += np.roll(line_sums, offset, axis=0)
    rows_in_box = np.full(size, 2 * half + 1, dtype=np.int64)
    for row in (centre - 1, centre, centre + 1):
        # The C skips the row whenever its wrapped index lands in the arc.
        distance = np.abs((row - positions + size) % size)
        distance = np.minimum(distance, (positions - row + size) % size)
        inside = distance <= half
        total -= line_sums[row][np.newaxis, :] * inside[:, np.newaxis]
        rows_in_box[inside] -= 1

    voxels = counts[np.newaxis, :] * rows_in_box[:, np.newaxis]
    # The C's guard: a box that sums nothing falls back to the input.
    background = np.where(voxels > 0, total / np.maximum(voxels, 1),
                          spectrum.astype(np.float64))

    # ---- the identity branch: r <= minimum_radius keeps the input ----
    rows_grid, cols_grid = np.mgrid[0:size, 0:size]
    radius_sq = (rows_grid - centre).astype(np.float64) ** 2 \
        + (cols_grid - centre).astype(np.float64) ** 2
    background = np.where(radius_sq <= float(minimum_radius) ** 2,
                          spectrum.astype(np.float64), background)
    return background.astype(np.float32)


def _cosine_mask(spectrum, mask_radius_parameter, mask_edge):
    """ ``CosineMask(radius, edge, invert = true)`` (image_trim.cpp:262-400).

    Read carefully this is **not** the low-pass edge taper one would write
    first:

        mask_radius        = radius - edge / 2      (clamped to 0)
        mask_radius_outer  = mask_radius + edge
        fill               = mean of the pixels with
                             mask_radius <= r <= mask_radius_outer

    and then, with ``invert = true``:

        r <= mask_radius:        v <- fill
        r <= mask_radius_outer:  v <- v * (1 - edge) + edge * fill,
                                 edge = (1 + cos(pi (r - mask_radius) / edge)) / 2
        r >  mask_radius_outer:  unchanged

    With the arguments ctffind passes -- ``radius = N psf / max(max_res, 8)``
    and ``edge = N psf / max(max_res, 4)`` -- the midpoint lands at 0, so the
    centre of the spectrum is replaced by the mean of the inner disc and the
    original spectrum is recovered at ``r = edge``.  In plain words: the
    low-resolution end of the curve is filled in and the high-resolution end
    is kept.  It is inverted with respect to the obvious implementation, and
    reproducing the inversion is what keeps the score comparable to ctffind's.
    """
    y_dim, x_dim = spectrum.shape
    centre_y, centre_x = y_dim // 2, x_dim // 2
    rows, cols = np.mgrid[0:y_dim, 0:x_dim]
    r_sq = (rows - centre_y).astype(np.float64) ** 2 \
        + (cols - centre_x).astype(np.float64) ** 2

    mask_edge = float(mask_edge)
    mask_radius = max(float(mask_radius_parameter) - 0.5 * mask_edge, 0.0)
    mask_outer = mask_radius + mask_edge
    inner_sq = mask_radius * mask_radius
    outer_sq = mask_outer * mask_outer

    band = (r_sq >= inner_sq) & (r_sq <= outer_sq)
    fill = float(spectrum[band].mean())

    out = spectrum.astype(np.float64).copy()
    if np.any(band):
        # The C divides by wanted_mask_edge, not by the outer radius: that is
        # what puts the cosine back to zero exactly at r = mask_outer.
        r = np.sqrt(r_sq[band])
        edge = (1.0 + np.cos(PI * (r - mask_radius) / mask_edge)) / 2.0
        out[band] = spectrum[band].astype(np.float64) * (1.0 - edge) + edge * fill
    out[r_sq < inner_sq] = fill
    return out.astype(np.float32)


def renormalize_spectrum_for_diagnostics(spectrum, ctf, box_size):
    """ The renormalisation the C runs between the fit and the avrot curves.

    ctffind.cpp:1689-1720.  Three things happen, in this order:

    1. the mean of the array's **edges** (first and last rows and columns) is
       subtracted -- always, even when the block below is skipped;
    2. the annulus between the 3rd and 4th zero of the fitted CTF along its
       azimuth defines the "regular Thon rings" band; if either zero falls
       outside the fitting window, the band becomes the upper half of the
       window;
    3. when that band is wider than 2 px, the spectrum is re-centred on it:
       mean and sigma over the band, the central 5 px disc filled with the mean
       of the ring just outside it (``CircleMask(5, true)``), the cross capped
       at the band mean, everything clipped to mean +- 4 sigma, mean and sigma
       recomputed, and finally the whole spectrum put back as
       ``(v - mean) / sigma + mean``.

    The diagnostic curves -- the avrot lines and the resolution -- are computed
    on **this** spectrum, not on the one the fit saw.  Skipping this is how an
    otherwise faithful port ends up with a flat zero curve where ctffind shows
    a pedestal.
    """
    spec = np.asarray(spectrum, dtype=np.float32)
    size = int(box_size)
    centre = size // 2

    # (1) the edge mean, subtracted unconditionally.
    edges = np.concatenate([spec[0, :], spec[-1, :],
                            spec[1:-1, 0], spec[1:-1, -1]])
    spec = (spec - np.float32(edges.mean())).astype(np.float32)

    # (2) the band: between the 3rd and 4th CTF zeros on the fitted azimuth.
    azimuth = ctf.astigmatism_azimuth
    start_zero = float(np.sqrt(
        ctf.return_squared_spatial_frequency_of_a_zero(3, azimuth)))
    finish_zero = float(np.sqrt(
        ctf.return_squared_spatial_frequency_of_a_zero(4, azimuth)))
    band_min = start_zero * size
    band_max = finish_zero * size
    low = float(ctf.lowest_frequency_for_fitting)
    high = float(ctf.highest_frequency_for_fitting)
    if (start_zero > high or start_zero < low
            or finish_zero > high or finish_zero < low):
        band_max = high * size
        band_min = max(0.5 * band_max, low * size)

    if band_max - band_min > 2.0:
        average, sigma = _average_and_sigma_in_spectrum(
            spec, band_min, 2, outer_radius=band_max)

        # CircleMask(5.0, invert=true): the 5 px disc takes the mean of the
        # band |r^2 - 25| <= 4.
        rows, cols = np.mgrid[0:size, 0:size]
        rad_sq = (rows - centre).astype(np.float32) ** 2 \
            + (cols - centre).astype(np.float32) ** 2
        ring = np.abs(rad_sq - np.float32(25.0)) <= np.float32(4.0)
        fill = float(spec[ring].mean()) if np.any(ring) else 0.0
        spec = np.where(rad_sq <= np.float32(25.0), np.float32(fill),
                        spec).astype(np.float32)

        _set_maximum_value_on_central_cross(spec, average)
        spec = np.clip(spec, average - 4.0 * sigma,
                       average + 4.0 * sigma).astype(np.float32)
        average, sigma = _average_and_sigma_in_spectrum(
            spec, band_min, 2, outer_radius=band_max)
        if sigma > 0.0:
            spec = ((spec - np.float32(average)) / np.float32(sigma)
                    + np.float32(average)).astype(np.float32)

    return spec


# --------------------------------------------------------------------------
# the B-factor and the four micrograph-quality numbers of the SetOfCTF
# --------------------------------------------------------------------------

def maximum_bfactor(pixel_size, max_resolution):
    """ The B-factor that would make the envelope exactly 0.1 at ``1/max_resolution``.

    The estimator is clamped to this so that the *predicted* CTF -- the one the
    diagnostic PSD draws -- cannot have decayed below a tenth of its height
    before the worst resolution the fit is asked to reach: a too-high B-factor
    would otherwise pull the whole predicted PSD down to zero.
    """
    return float(np.log(10.0)) * 4.0 * float(max_resolution) ** 2


def envelope_resolution_angstroms(bfactor):
    """ The resolution at which ``exp(-B s^2 / 4)`` has dropped to 10 % of its
    maximum: ``sqrt(B / (4 ln 10))``.  0.0 when there is no decay to speak of,
    the same "no value" sentinel the FRC resolution uses.
    """
    bfactor = float(bfactor)

    if bfactor <= 1.0e-6:
        return 0.0
    return float(np.sqrt(bfactor / (4.0 * np.log(10.0))))


def _j0(x):
    """ J0 by its defining series.  The crossing this module needs sits in
    the first lobe, where the series converges in a handful of terms, and
    staying inside numpy is what the plugin's dependency list asks for. """
    total, term, q = 1.0, 1.0, (0.5 * x) ** 2

    for k in range(1, 60):
        term *= -q / float(k * k)
        total += term
        if abs(term) < 1.0e-15 * abs(total):
            break
    return total


def _first_j0_tenth():
    """ The first frequency at which J0 has fallen to a tenth of its maximum.
    In the first lobe J0 only goes down, from 1 to its first zero at
    2.4048, so a bisection there finds it for good. """
    lo, hi = 0.0, 2.4048

    for _ in range(200):
        mid = 0.5 * (lo + hi)

        if _j0(mid) > 0.1:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_J0_TENTH = _first_j0_tenth()


def astigmatism_resolution_angstroms(delta_defocus_angstroms,
                                     wavelength_angstroms):
    """ The resolution at which the astigmatism alone has faded the Thon rings
    of the radially averaged CTF to a tenth of their height.

    Averaging the CTF over azimuth folds the cos(2 phi) of the astigmatism
    into a Bessel factor: the azimuthal average of ``-sin(a + b cos 2phi)``
    is exactly ``-J0(b) sin(a)``, ``a`` the phase of the circular CTF at the
    mean defocus and ``b = pi lambda deltaD s^2``.  Astigmatism therefore
    multiplies the whole ring pattern of the averaged curve - the curve the
    1D search fits - by J0, and the frequency at which that factor first
    falls to a tenth of its maximum (the 10 % convention of the envelope
    resolution) is where the astigmatism has limited the resolution.

    0.0 when the defocus is circular: no astigmatism, no limit, the same
    "no value" sentinel the envelope resolution uses.
    """
    delta = abs(float(delta_defocus_angstroms))
    wavelength = float(wavelength_angstroms)

    if delta <= 1.0e-6 or wavelength <= 0.0:
        return 0.0
    # b(s) = pi * lambda * delta * s^2; s in 1/A when lambda is in 1/A
    # (the wavelength in A, so) and delta in A; the resolution is 1/s where
    # b has first reached _J0_TENTH.
    return float(np.sqrt(np.pi * wavelength * delta / _J0_TENTH))


def consensus_resolution_angstroms(ctf1, ctf2, x_dim=256):
    """ The resolution at which two CTF models' phases diverge by 90 degrees.

    The port of xmipp's ``errorMaxFreqCTFs2D`` (ctf.cpp): over a square
    ``x_dim x x_dim`` of the 2D frequency plane the two CTFs' wave aberration
    functions are compared pixel by pixel, and the pixels where the phase
    difference is below 90 degrees are counted. The count is normalised by
    the area of the inscribed disk (``pi*x_dim^2/4``) and multiplied by the
    Nyquist frequency - the heuristic assumes the region of agreement is a
    disk centred on the optical axis, so the number is the effective
    frequency out to which the two CTFs still agree - and inverted to a
    resolution in Angstroms.

    Small means the two estimations agree well down to high resolution (for
    identical CTFs it reaches the Nyquist, ``2*pixel_size``); large means
    they diverge early.  ``inf`` when they disagree at the very centre (the
    xmipp sentinel for an uncomputable consensus is 9999, the effect is the
    same: the criterion discards).  The shared terms (wavelength, Cs,
    amplitude contrast, the constant phase) cancel in the difference, so
    only what the two estimations actually disagree on - defocus, astigmatism,
    phase shift - is measured.
    """
    n = int(x_dim)
    pixel_size = float(ctf1.pixel_size)
    max_frequency = 0.5 / pixel_size  # Nyquist, in cycles/A
    index = np.arange(n, dtype=np.float64)
    signed = np.where(index <= n // 2, index, index - n)
    fx = signed / n  # digital frequencies, -1/2 to 1/2, cycles/pixel
    fy = signed / n
    grid_x, grid_y = np.meshgrid(fx, fy)
    s2 = grid_x * grid_x + grid_y * grid_y
    azimuth = np.arctan2(grid_y, grid_x)
    phase1 = ctf1.phase_shift_given_squared_frequency_and_azimuth(s2, azimuth)
    phase2 = ctf2.phase_shift_given_squared_frequency_and_azimuth(s2, azimuth)
    agreeing = int((np.abs(phase2 - phase1) < np.pi / 2).sum())
    disk = np.pi * n * n / 4.0

    if agreeing > disk:
        effective_frequency = max_frequency
    else:
        effective_frequency = agreeing * max_frequency / disk
        if effective_frequency <= 0.0:
            return float('inf')

    return 1.0 / effective_frequency


def estimate_bfactor_from_power(power, pixel_size, min_resolution,
                                max_resolution):
    """ The effective B-factor of a power spectrum, in A^2.

    The radial mean of the power is fitted, in the log, against the squared
    frequency, ``log P = a + b s^2``: a decaying envelope ``exp(-B s^2 / 4)``
    makes the *power* decay as ``exp(-B s^2 / 2)``, so ``b = -B/2`` and
    ``B = -2b``.  The fit is a straight line in ``s^2`` over the fitting
    window, which is what makes it the *average* decay there (an "effective"
    B-factor): a sample whose power decays as a power law rather than a
    Gaussian does not have a true B-factor at all, and this is the number that
    describes it the way the single-particle refinements would.

    A non-decaying spectrum gives 0.0, and the answer is never allowed past
    :func:`maximum_bfactor`, which is what keeps the predicted PSD from
    collapsing to zero.
    """
    power = np.asarray(power, dtype=np.float64)
    size = int(power.shape[0])
    centre = size // 2
    rows, cols = np.mgrid[0:size, 0:size]
    radius_px = np.sqrt((rows - centre).astype(np.float64) ** 2
                        + (cols - centre).astype(np.float64) ** 2)
    bins = np.clip(np.floor(radius_px).astype(np.int64), 0, size)
    counts = np.bincount(bins.ravel(), minlength=size + 1)
    total = np.bincount(bins.ravel(), weights=power.ravel(), minlength=size + 1)
    radial = np.where(counts > 0, total / np.maximum(counts, 1), 0.0)

    # Bin k holds the frequency k / size in cycles/pixel; a frequency in
    # cycles/pixel is a frequency in 1/Angstrom times the pixel size, so
    # dividing by it takes you to 1/Angstrom.
    frequency = (np.arange(size + 1, dtype=np.float64)
                 / float(size)) / float(pixel_size)
    keep = (frequency >= 1.0 / float(min_resolution)) \
        & (frequency <= 1.0 / float(max_resolution))
    keep &= radial > 0.0

    if np.count_nonzero(keep) < 8:
        return 0.0

    s2 = (frequency[keep] ** 2).astype(np.float64)
    log_power = np.log(radial[keep])
    slope = float(np.polyfit(s2, log_power, 1)[0])
    bfactor = -2.0 * slope

    return float(np.clip(bfactor, 0.0,
                         maximum_bfactor(pixel_size, max_resolution)))


def iciness_of_power(power, pixel_size):
    """ The energy ratio of the two rings next to 4 A, as xmipp's
    ``evaluateIceness`` computes it: the mean power of the 4.0-3.6 A ring over
    the mean power of the 4.4-4.0 A ring, on the raw (power) spectrum.

    The power of a clean micrograph decays with the frequency, so the ratio
    is below 1; a diffraction (ice) crystal adds energy at the high-frequency
    ring and pushes it above 1 -- xmipp rejects its own micrographs at 1.03.
    0.0 when the pixel is too coarse to even hold the 3.6 A ring
    (``pixel_size > 1.8``), -1 when a ring is empty.
    """
    power = np.asarray(power, dtype=np.float64)
    pixel_size = float(pixel_size)

    if pixel_size > 1.8:
        return 0.0

    size = int(power.shape[0])
    centre = size // 2
    radius_44 = int(np.floor(size * pixel_size / 4.4))
    radius_40 = int(np.floor(size * pixel_size / 4.0))
    radius_36 = int(np.floor(size * pixel_size / 3.6))

    rows, cols = np.mgrid[0:size, 0:size]
    radius_sq = (rows - centre).astype(np.float64) ** 2 \
        + (cols - centre).astype(np.float64) ** 2
    # The 4.4-4.0 A ring, then the 4.0-3.6 A one, both strictly inside the
    # outer radius of the one below -- the exact if/else of the C.
    lower_ring = (radius_sq > radius_44 ** 2) & (radius_sq < radius_40 ** 2)
    upper_ring = (radius_sq >= radius_40 ** 2) & (radius_sq < radius_36 ** 2)

    if not np.any(lower_ring) or not np.any(upper_ring):
        return -1.0

    lower_mean = float(power[lower_ring].mean())
    upper_mean = float(power[upper_ring].mean())

    if lower_mean <= 0.0:
        return -1.0
    return upper_mean / lower_mean


def correlation_first_to_third_zero(spectrum, ctf, box_size):
    """ The 2-D Pearson correlation of the fitted spectrum with the *squared*
    (damped) CTF, over the annulus between the first and the third CTF zero --
    xmipp's ``ctfCritCorr13``.

    The zeros are where the undamped CTF of the astigmatism azimuth crosses
    zero; the annulus is radial (the per-direction version of the C sits
    behind a dead ``#ifdef``).  The model is squared, as in the C, and it
    carries the envelope, so a decaying micrograph is measured against the
    decayed prediction.  0.0 when the annulus is degenerate or empty.
    """
    spectrum = np.asarray(spectrum, dtype=np.float64)
    size = int(box_size)
    centre = size // 2
    rows, cols = np.mgrid[0:size, 0:size]
    i = (cols - centre).astype(np.float64) / float(size)
    j = (rows - centre).astype(np.float64) / float(size)
    s2 = i * i + j * j
    azimuth = float(ctf.astigmatism_azimuth)

    first = float(np.sqrt(ctf.return_squared_spatial_frequency_of_a_zero(
        1, np.float32(azimuth))))
    third = float(np.sqrt(ctf.return_squared_spatial_frequency_of_a_zero(
        3, np.float32(azimuth))))

    if first <= 0.0 or third <= first:
        return 0.0

    keep = (s2 >= first * first) & (s2 <= third * third)
    values = spectrum[keep]

    if values.size < 16:
        return 0.0

    model = (ctf.evaluate(s2[keep],
                          np.arctan2(j[keep], i[keep])) ** 2).astype(np.float64)
    value_mean = float(values.mean())
    model_mean = float(model.mean())
    value_sigma = float(np.sqrt(np.abs((values ** 2).mean()
                                       - value_mean * value_mean)))
    model_sigma = float(np.sqrt(np.abs((model ** 2).mean()
                                       - model_mean * model_mean)))

    if value_sigma <= 1.0e-8 or model_sigma <= 1.0e-8:
        return 0.0
    return float(((values * model).mean() - value_mean * model_mean)
                 / (value_sigma * model_sigma))


def ctf_margin(psd, ctf, box_size):
    """ How much the first Thon ring stands above the noise, xmipp's
    ``ctfCritCtfMargin``.

    The power spectrum is enhanced the way ``xmipp_ctf_enhance_psd`` does
    - ``log10(1 + PSD)``, a 3x3 median, a 1%-99% clip, a z-score whose
    reference is the outer annulus at 0.405-0.45 cycles/pixel (pure noise),
    everything outside 0.405 zeroed - and the margin is measured on it,
    the way ``ProgPSDSort::processImage`` does (ctf_sort_psds.cpp): along
    181 directions of the half-circle, the enhanced PSD is sampled
    bilinearly at the first CTF zero (CTF = 0: pure noise) and at the first
    Thon ring after it (|CTF| = 1: noise + signal), and

    ``margin = mean(ring - zero) / std(zero)``

    over the directions.  A margin of 1.5 says the first ring stands one
    and a half angular standard deviations of the zero ring above that
    ring; below 1 the first oscillation is not distinguishable from the
    scatter of the noise, and the defocus fit rests on nothing.  Astigmatic
    and contaminated micrographs inflate the zero ring's angular scatter
    and drive the margin down, which is what makes it a *fit* criterion
    and not a *contrast* one.

    Two deliberate differences from the C, both because the C was written
    for PSDs at a resampled 3-4 A/pixel and hermes measures at the native
    ~1 A/pixel:

    * the C's enhancement band is fixed at 0.02-0.2 cycles/pixel with a
      0.01 floor, written for PSDs resampled to 3-4 A/pixel.  At a native
      ~1 A/pixel the first zero of a realistic defocus (5-50 kA at 300 kV)
      sits at 0.03-0.10 cycles/pixel, above that floor, so the C's value
      would serve here too; the floor is nevertheless anchored to the
      micrograph's own first zero - 60 % of the innermost one, never above
      the C's 0.01 - which only bites for the pathological defoci whose
      zero would otherwise fall inside the zeroed centre.
    * the sentinel for a degenerate measurement is 0 (the hermes
      convention for "not measured", the default of the model field)
      rather than the C's 1000.

    The pure CTF (no envelope) of this very model locates the zero and the
    ring, so the margin agrees with what the fit itself saw.
    """
    psd = np.asarray(psd, dtype=np.float64)
    size = int(box_size)
    centre = size // 2
    ps = float(ctf.pixel_size)

    # The innermost first zero, at the largest defocus, in cycles/pixel.
    zero_inner = float(np.sqrt(
        ctf.return_squared_spatial_frequency_of_a_zero(
            1, np.float32(float(ctf.astigmatism_azimuth)))))

    # The first ring inside the ice blob: the margin would measure the
    # blob, not a Thon ring.
    if zero_inner < 0.006:
        return 0.0

    # -- the enhancement ------------------------------------------------------
    # log10(1 + x): the high-frequency noise of a power spectrum is
    # log-normal, and the log is what makes it a stationary background to
    # z-score against.
    z = np.log10(1.0 + np.maximum(psd, 0.0))
    # The 3x3 median, the single-pixel outliers: the 5th-smallest of the
    # 9 neighbours, clamped at the edges.
    padded = np.pad(z, 1, mode='edge')
    shifted = np.stack([padded[di:di + size, dj:dj + size]
                        for di in (0, 1, 2) for dj in (0, 1, 2)], axis=0)
    z = np.partition(shifted, 4, axis=0)[4]
    # reject_outliers(PSD, 2): the 1%-99% clip.
    z = np.clip(z, *np.percentile(z, (1.0, 99.0)))

    # The reference annulus, at 0.405-0.45 cycles/pixel: pure noise, the
    # same 0.81-0.9 of the Nyquist the C uses.
    rows, cols = np.mgrid[0:size, 0:size]
    i = (cols - centre).astype(np.float64) / float(size)
    j = (rows - centre).astype(np.float64) / float(size)
    w = np.sqrt(i * i + j * j)
    reference = (w >= 0.405) & (w < 0.45)

    if not np.any(reference):
        return 0.0

    z_mean = float(z[reference].mean())
    z_std = float(z[reference].std())

    if z_std <= 1.0e-12:
        return 0.0

    z = (z - z_mean) / z_std
    # The kept band: the C's 0.405 upper bound, the floor anchored to the
    # micrograph's own first zero.
    floor = min(0.01, 0.6 * zero_inner)
    z[(w < floor) | (w >= 0.405)] = 0.0

    # -- the sampling, over the directions ------------------------------------
    # The pure CTF of the model, along each direction: -sin(chi), no
    # envelope.  The zero is the first sign change (refined by linear
    # interpolation, as the C's lookFor does) and the ring the first
    # extremum after it.
    n_directions = 181
    alpha = np.deg2rad(np.arange(n_directions, dtype=np.float64))
    cos_a = np.cos(alpha)
    sin_a = np.sin(alpha)
    defocus = np.array([
        float(ctf.defocus_given_azimuth(a)) for a in alpha])

    w_max = 1.0 / (2.0 * ps)
    n_steps = 4000
    w = np.linspace(0.0, w_max, n_steps)

    def pure_ctf(direction):
        chi = ctf.phase_shift_given_squared_frequency_and_defocus(
            w * w, np.float32(defocus[direction]))
        return -np.sin(chi)

    zeros = np.zeros(n_directions)
    rings = np.zeros(n_directions)

    for d in range(n_directions):
        c = pure_ctf(d)
        # The first sign change.
        change = np.where((c[:-1] < 0.0) & (c[1:] >= 0.0)
                          | ((c[:-1] > 0.0) & (c[1:] <= 0.0)))[0]

        if change.size == 0:
            zeros[d] = 0.0
            rings[d] = 0.0
            continue

        k = int(change[0])
        zeros[d] = w[k] + (w[k + 1] - w[k]) * abs(c[k]) / abs(c[k] - c[k + 1])
        # The first extremum after the zero: the CTF's local minimum or
        # maximum, the |CTF| = 1 of the first Thon ring past the zero.
        tail = c[k + 1:]
        if tail.size < 3:
            rings[d] = 0.0
            continue
        extreme = np.where((tail[1:-1] < tail[:-2]) & (tail[1:-1] <= tail[2:])
                           | ((tail[1:-1] > tail[:-2])
                              & (tail[1:-1] >= tail[2:])))[0]

        if extreme.size == 0:
            rings[d] = 0.0
            continue

        # extreme[0] indexes tail[1:-1], so the extremum sits at
        # extreme[0] + 1 within the tail, and k + 1 more in the full curve.
        base = k + 1 + int(extreme[0]) + 1

        if base + 1 >= n_steps:
            # An extremum on the last grid point: nothing to the right to
            # take the parabola from.
            rings[d] = w[base]
            continue

        # A parabolic step on the extremum, the C backs off one step.
        a_, b_, c_ = c[base - 1], c[base], c[base + 1]
        denom = (a_ - 2.0 * b_ + c_)

        if abs(denom) > 1e-12:
            shift = 0.5 * (a_ - c_) / denom
        else:
            shift = 0.0
        rings[d] = w[min(max(base + int(round(shift)), 0), n_steps - 1)]

    valid = (zeros > 0.0) & (rings > 0.0) & (rings > zeros)

    if np.count_nonzero(valid) < 16:
        return 0.0

    def sample(at):
        """ The enhanced PSD, bilinear, at ``at`` pixels from the centre,
        0 outside the box. """
        x = centre + at * cos_a[valid] * float(size)
        y = centre + at * sin_a[valid] * float(size)
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        fx = x - x0
        fy = y - y0
        inside = ((x0 >= 0) & (x0 < size - 1) & (y0 >= 0) & (y0 < size - 1)
                  & (x0 + 1 < size) & (y0 + 1 < size))
        out = np.zeros(x.size)

        if np.any(inside):
            xi, yi, fxi, fyi = (x0[inside], y0[inside], fx[inside],
                                fy[inside])
            out[inside] = ((1 - fxi) * (1 - fyi) * z[yi, xi]
                           + fxi * (1 - fyi) * z[yi, xi + 1]
                           + (1 - fxi) * fyi * z[yi + 1, xi]
                           + fxi * fyi * z[yi + 1, xi + 1])

        return out

    zero_values = sample(zeros[valid])
    ring_values = sample(rings[valid])

    # A sample that fell in the zeroed centre (a direction whose zero or
    # ring is below the floor) is a 0 of the mask, not a measurement.
    both = (zero_values != 0.0) | (ring_values != 0.0)

    if np.count_nonzero(both) < 16:
        return 0.0

    zero_values = zero_values[both]
    ring_values = ring_values[both]
    zero_mean = float(zero_values.mean())
    zero_std = float(np.sqrt(abs((zero_values ** 2).mean()
                                 - zero_mean * zero_mean)))

    if zero_std <= 1.0e-6:
        return 0.0
    return float((ring_values - zero_values).mean() / zero_std)


def _savgol_centre(points_x, points_y, width=7, order=2):
    """ ctffind's ``FitSavitzkyGolayToData`` (sg_width 7, sg_order 2), reduced
    to what the diagnostic needs: each point replaced by a local degree-2
    least-squares fit through its ``width`` neighbours, evaluated at the
    point's own x.  Fewer neighbours than the window keeps the window
    anchored, as the sliding fit in the C does at the ends. """
    y = np.asarray(points_y, dtype=np.float64)

    if len(y) < width:
        return y.copy()

    x = np.asarray(points_x, dtype=np.float64)
    half = width // 2
    out = np.empty_like(y)

    for i in range(len(y)):
        hi = min(len(y), i + half + 1)
        lo = max(0, hi - width)
        xi = x[lo:hi]
        yi = y[lo:hi]

        if len(yi) <= order:
            out[i] = float(yi.mean())
        else:
            out[i] = float(np.polyval(np.polyfit(xi, yi, order), x[i]))

    return out


def build_diagnostic_psd(spectrum, ctf, box_size):
    """ The PSD image ctffind writes to its ``*_ctf.mrc`` (ctffind.cpp:1867-1883).

    The fitted spectrum pushed through the three display steps, in order:

    1. ``RescaleSpectrumAndRotationalAverage`` with ``rescale_peaks = false``:
       the background envelope of the Thon rings (the CTF minima, Savitzky-
       Golay smoothed, linearly interpolated between them) is subtracted from
       every pixel, up to ``last_bin_to_rescale`` and held flat beyond it;
    2. ``SetMinimumAndMaximumValues(average - sigma, average + 2 sigma)``:
       the contrast clip on the annulus between the 3rd and 4th CTF zero,
       which ctffind 5 then rescales to fill [0, 1];
    3. ``OverlayCTF``: the four-panel diagnostic -- top right the 1D
       rotational average, top left the theoretical |CTF| inside the fitting
       range, bottom half the background-subtracted experimental spectrum,
       the centre disc (below the lowest fitting frequency) zero.

    The background is taken per radial bin here instead of per equiphase bin
    (ctffind's ``ReturnSpectrumBinNumber``); the envelope is smooth on a scale
    of several Thon rings, so the two are not distinguishable in the image.
    The fit itself is untouched -- this only shapes the diagnostic picture.
    """
    size = int(box_size)
    spec = np.asarray(spectrum, dtype=np.float64)
    cy, cx = size // 2, size // 2

    rows, cols = np.mgrid[0:size, 0:size]
    i_logi = (cols - cx).astype(np.float64) / size
    j_logi = (rows - cy).astype(np.float64) / size
    s2 = i_logi * i_logi + j_logi * j_logi
    azimuth = np.arctan2(j_logi, i_logi)
    r_px = np.sqrt(s2) * size

    # Radial pixel bins, out to the corner of the box (ctffind's
    # number_of_bins_in_1d_spectra = ceil of the maximum diagonal radius).
    n_bins = int(np.ceil(size * np.sqrt(2.0) / 2.0)) + 1
    bin_idx = np.clip(np.floor(r_px).astype(np.int64), 0, n_bins - 1)

    # Experimental 1D average and the |CTF| model, in the same bins.
    b1d = bin_idx.ravel()
    counts = np.bincount(b1d, minlength=n_bins)
    total = np.bincount(b1d, weights=spec.ravel(), minlength=n_bins)
    radial = np.where(counts > 0, total / np.maximum(counts, 1), 0.0)
    ctf_abs = np.abs(ctf.evaluate(s2, azimuth)).astype(np.float64)
    total_ctf = np.bincount(b1d, weights=ctf_abs.ravel(), minlength=n_bins)
    fit = np.where(counts > 0, total_ctf / np.maximum(counts, 1), 0.0)

    # Local extrema of the fit curve, with the C's hysteresis (ctffind.cpp:
    # 2468-2511): a bin that is both a min and a max keeps its previous state.
    k = np.arange(1, n_bins - 1)
    at_min = (fit[k] <= fit[k - 1]) & (fit[k] <= fit[k + 1])
    at_max = (fit[k] >= fit[k - 1]) & (fit[k] >= fit[k + 1])
    mins, maxs, norm_bin = [], [], None
    at_a_min, at_a_max = True, False
    counted_max = 0

    for ki, is_min, is_max in zip(k, at_min, at_max):
        prev_max = at_a_max

        if is_min and is_max:
            is_min, is_max = at_a_min, at_a_max

        at_a_min, at_a_max = is_min, is_max

        if is_min:
            mins.append(int(ki))
        if is_max:
            maxs.append(int(ki))
            # The second maximum above 0.7 is the normalisation reference.
            if not prev_max and fit[ki] > 0.7 and counted_max < 2:
                counted_max += 1
                norm_bin = int(ki)

    def envelope(locs):
        """ The SG-smoothed envelope through the extrema at ``locs``, held flat
        out to the ends of the bin range. """
        if len(locs) < 2:
            return None
        smooth = _savgol_centre(np.asarray(locs, dtype=np.float64),
                                np.asarray([radial[i] for i in locs],
                                           dtype=np.float64))
        x = np.asarray([0] + list(locs) + [n_bins - 1], dtype=np.float64)
        y = np.asarray([smooth[0]] + list(smooth) + [smooth[-1]],
                       dtype=np.float64)

        return np.interp(np.arange(n_bins, dtype=np.float64), x, y)

    background = envelope(mins)
    peak = envelope(maxs)

    # Where the background subtraction stops: the fitting window is the honest
    # upper bound available here (ctffind refines it with the FRC significance).
    last_bin = int(min(size // 2, max(1, int(ctf.highest_frequency_for_fitting
                                            * size))))
    do_rescale = (norm_bin is not None
                  and peak is not None and background is not None
                  and peak[norm_bin] - background[norm_bin] > 0.0)

    if do_rescale:
        spec = spec - background[np.minimum(bin_idx, last_bin)].reshape(size, size)

    # (2) the contrast clip, on the 3rd-to-4th-zero annulus (the same band the
    # renormalisation block used), extended to last_bin like ctffind.cpp:1876.
    az = ctf.astigmatism_azimuth
    start_zero = float(np.sqrt(
        ctf.return_squared_spatial_frequency_of_a_zero(3, az)))
    finish_zero = float(np.sqrt(
        ctf.return_squared_spatial_frequency_of_a_zero(4, az)))
    low = float(ctf.lowest_frequency_for_fitting)
    high = float(ctf.highest_frequency_for_fitting)
    band_min = start_zero * size
    band_max = finish_zero * size

    if (start_zero > high or start_zero < low
            or finish_zero > high or finish_zero < low):
        band_max = high * size
        band_min = max(0.5 * band_max, low * size)

    annulus_max = max(band_max, float(last_bin))

    if annulus_max - band_min > 2.0:
        average, sigma = _average_and_sigma_in_spectrum(
            spec.astype(np.float32), band_min, 2, outer_radius=annulus_max)
        spec = np.clip(spec, average - sigma, average + 2.0 * sigma)
        # ctffind 5 ends the clip by rescaling the whole spectrum through the
        # band, so the experimental part always fills [0, 1] whatever the
        # micrograph's contrast; 4.1.14 left the raw band in place (measured
        # on one micrograph: 4.1.14 bottom half [-0.80, 2.09], 5.0.2 the same
        # structure mapped to [0.00, 1.00], correlation between them 0.997).
        if sigma > 0.0:
            spec = (spec - np.float32(average - sigma)) / np.float32(3.0 * sigma)
    else:
        low_value, high_value = float(spec.min()), float(spec.max())
        if high_value > low_value:
            spec = (spec - low_value) / (high_value - low_value)

    # The 1D average drawn in the top-right quadrant is rescaled by its own
    # rule (ctffind.cpp:2575-2585), not by the clip band: the height of the
    # second strong Thon ring maps it up to 0.95.
    radial_plot = radial
    if do_rescale:
        height = peak[norm_bin] - background[norm_bin]
        if height > 0.0:
            radial_plot = (radial - background) / height * 0.95

    # (3) OverlayCTF (ctffind.cpp:2296-2417), one assignment per quadrant.
    out = spec.astype(np.float32).copy()
    # Top right: the experimental 1D average at the pixel's bin.
    top_right = (rows < cy) & (cols >= cx)
    out[top_right] = radial_plot[bin_idx[top_right]].astype(np.float32)
    # Top left, inside the fitting range: the theoretical |CTF|.
    tl = ((s2 > low * low) & (s2 <= high * high)
          & (rows < cy) & (cols < cx))
    out[tl] = ctf_abs[tl].astype(np.float32)
    # The centre disc, below the lowest fitting frequency: zero.
    out[s2 <= low * low] = 0.0

    return out


def compute_average_spectrum(micrograph, pixel_size, box_size, min_resolution,
                             max_resolution):
    """Reproduce the spectrum ctffind fits against (ctffind.cpp:1079-1212).

    Returns ``(average_spectrum, average_spectrum_masked, pixel_size_for_fitting,
    raw_power)``: the first two are ``box_size`` x ``box_size`` float32 arrays
    with the origin at ``(N//2, N//2)``, the second cosine-masked for the 1D
    stage; ``raw_power`` is the plain ``|F|^2`` before any background
    subtraction or normalisation, which is what the B-factor and the iciness
    are measured from (both of them characterise the *whole* power spectrum,
    not the contrast the fit is left with).

    There is **no tiling** in 4.1.14 -- the whole micrograph is transformed and
    the central ``box_size`` of its amplitude spectrum is used.
    """
    image = np.ascontiguousarray(micrograph, dtype=np.float32)
    if float(image.max() - image.min()) == 0.0:
        raise CtfError("the micrograph is constant")

    spectrum, pixel_size_for_fitting = _amplitude_spectrum(
        image, pixel_size, box_size)
    box = spectrum.shape[0]
    # The raw power, before the sigma normalisation and the background
    # subtraction below: the B-factor and the iciness are read off it.
    raw_power = (spectrum.astype(np.float32) ** 2)

    minimum_radius = box * pixel_size_for_fitting / min_resolution
    average, sigma = _average_and_sigma_in_spectrum(
        spectrum, minimum_radius, cross_half_width=12, outer_radius=box)
    if not np.isfinite(sigma) or sigma <= 0.0:
        raise CtfError("the amplitude spectrum has no variance")
    spectrum = (spectrum / np.float32(sigma)).astype(np.float32)
    _set_maximum_value_on_central_cross(spectrum, average / sigma + 10.0)

    convolution_box = int(np.float32(box) * np.float32(pixel_size_for_fitting)
                          / np.float32(min_resolution) * np.float32(np.sqrt(2.0)))
    if convolution_box % 2 == 0:
        convolution_box += 1
    background = _spectrum_box_convolution(spectrum, convolution_box,
                                           minimum_radius)
    spectrum = (spectrum - background).astype(np.float32)

    # Threshold the spots (ctffind.cpp:1198).
    spectrum = np.minimum(spectrum,
                          np.float32(_interior_maximum(spectrum, 3, 3))).astype(np.float32)

    masked = _cosine_mask(
        spectrum.copy(),
        box * pixel_size_for_fitting / max(max_resolution, 8.0),
        box * pixel_size_for_fitting / max(max_resolution, 4.0))
    return spectrum, masked, float(pixel_size_for_fitting), raw_power


# --------------------------------------------------------------------------
# the two figures of merit
# --------------------------------------------------------------------------

class Spectrum2DComparison:
    """The masked-pixel Pearson correlation against ``|CTF|``.

    ``SetupQuickCorrelationWithCTF`` (image_trim.cpp:2267-2333) fixes the pixel
    set once.  Two properties of that set are easy to get wrong and both move
    the answer: only the **left half-plane** is used (the Friedel mates are
    ignored), and every row within ``CENTRAL_CROSS_HALF_WIDTH`` of the centre is
    dropped.

    ``image_mean`` and ``norm_image`` belong to the spectrum, not to the trial
    CTF, so they are computed once and reused for every probe.
    """

    def __init__(self, spectrum, ctf):
        y_dim, x_dim = spectrum.shape
        centre_x, centre_y = x_dim // 2, y_dim // 2
        reciprocal = np.float32(1.0) / np.float32(x_dim)

        rows, cols = np.mgrid[0:y_dim, 0:x_dim]
        i_logi = (cols - centre_x).astype(np.float32) * reciprocal
        j_logi = (rows - centre_y).astype(np.float32) * reciprocal
        s2 = i_logi * i_logi + j_logi * j_logi

        low = np.float32(ctf.lowest_frequency_for_fitting) ** 2
        high = np.float32(ctf.highest_frequency_for_fitting) ** 2
        keep = (s2 > low) & (s2 < high)                      # strict, both ends
        keep &= cols <= centre_x - CENTRAL_CROSS_HALF_WIDTH - 1
        keep &= (rows < centre_y - CENTRAL_CROSS_HALF_WIDTH) \
            | (rows > centre_y + CENTRAL_CROSS_HALF_WIDTH)

        self.values = spectrum[keep].astype(np.float32)
        self.squared_frequencies = s2[keep].astype(np.float32)
        # atan2f(j_logi, i_logi): j is the row, so the frame is left-handed.
        # Self-consistent with DefocusGivenAzimuth; do not "correct" the sign.
        self.azimuths = np.arctan2(j_logi[keep], i_logi[keep]).astype(np.float32)
        self.number_of_values = int(self.values.size)
        if self.number_of_values < 16:
            raise CtfError(
                "the fitting window selects only %d pixels; widen the resolution "
                "range or enlarge the FFT box" % self.number_of_values)

        values = self.values.astype(np.float64)
        self.image_mean = float(values.sum()) / self.number_of_values
        diff = values - self.image_mean
        self.norm_image = float((diff * diff).sum())

    def score(self, ctf):
        """``QuickCorrelationWithCTF`` (image_trim.cpp:2337-2368): maximise this."""
        chi = ctf.phase_shift_given_squared_frequency_and_azimuth(
            self.squared_frequencies, self.azimuths)
        ctf_values = np.abs(np.sin(chi)).astype(np.float64)
        values = self.values.astype(np.float64)

        cross_product = float((values * ctf_values).sum())
        norm_ctf = float((ctf_values * ctf_values).sum())
        ctf_sum = float(ctf_values.sum())

        # The astigmatism restraint is worth ~1e-5 and cannot move the argmax,
        # but it *is* subtracted from the reported score, so keep it.
        tolerance = float(ctf.astigmatism_tolerance)
        penalty = ((float(ctf.astigmatism) ** 2) * 0.5 / tolerance ** 2
                   / self.number_of_values) if tolerance > 0.0 else 0.0

        denominator = np.sqrt(self.norm_image
                              * (norm_ctf - ctf_sum * ctf_sum / self.number_of_values))
        if not np.isfinite(denominator) or denominator <= 0.0:
            return np.float32(-1.0e6)
        return np.float32((cross_product - self.image_mean * ctf_sum) / denominator
                          - penalty)


class CurveComparison:
    """The uncentered cosine similarity of the 1D average against |CTF|.

    ``CtffindCurveObjectiveFunction`` (ctffind.cpp:216-263) deliberately does
    *not* subtract the mean -- the C comment says the CTF's average power should
    not change much with defocus.  Confusing this with the 2D score changes the
    coarse optimum, and with it the final answer.
    """

    def __init__(self, curve, number_of_bins, reciprocal_pixel_size):
        self.curve = np.asarray(curve, dtype=np.float32)
        self.number_of_bins = int(number_of_bins)
        self.reciprocal_pixel_size = np.float32(reciprocal_pixel_size)
        bins = np.arange(self.number_of_bins, dtype=np.float32)
        # The coarse stage evaluates the CTF at bin * fvs while the curve's own
        # axis is spaced by n/(n-1) * fvs -- a 0.28 % frequency-scale bias that
        # ctffind carries into its coarse optimum.  Reproduced, not corrected.
        self.squared_frequencies = (bins * self.reciprocal_pixel_size) ** 2

    def score(self, ctf, defocus_px, phase_shift_rad=0.0):
        low = np.float32(ctf.lowest_frequency_for_fitting) ** 2
        high = np.float32(ctf.highest_frequency_for_fitting) ** 2
        inside = (self.squared_frequencies > low) \
            & (self.squared_frequencies < high)
        if not np.any(inside):
            return np.float32(-1.0e6)
        s2 = self.squared_frequencies[inside]
        chi = ctf.phase_shift_given_squared_frequency_and_defocus(
            s2, np.float32(defocus_px))
        if phase_shift_rad:
            chi = chi + np.float32(phase_shift_rad)
        ctf_values = np.abs(-np.sin(chi)).astype(np.float64)
        curve = self.curve[inside].astype(np.float64)

        cross_product = float((curve * ctf_values).sum())
        norm_curve = float((curve * curve).sum())
        norm_ctf = float((ctf_values * ctf_values).sum())
        denominator = np.sqrt(norm_ctf * norm_curve)
        if not np.isfinite(denominator) or denominator <= 0.0:
            return np.float32(-1.0e6)
        return np.float32(cross_product / denominator)


# --------------------------------------------------------------------------
# the 1D radial average
# --------------------------------------------------------------------------

def rotational_average(spectrum):
    """``Compute1DRotationalAverage`` with ``fractional_radius_in_real_space``.

    Each pixel is deposited *linearly across the two bins bracketing its radius*,
    not into the nearest one, and the curve is divided by the matching count
    curve (image_trim.cpp:2519-2627).  All N*N pixels contribute -- both Friedel
    halves, out to the diagonal -- unlike the 2D fit mask.  Nearest-bin averaging
    differs enough at low frequency to move the coarse optimum, which is why
    this uses ``np.add.at`` rather than a faster rounded ``bincount``.

    The deposition coordinate is the radius **in pixels of the spectrum**, which
    is what makes bin ``k`` mean the frequency ``k / N`` in reciprocal pixels --
    the same scale as ``spatial_frequency[k]`` below and in ctffind's own output.
    Depositing in reciprocal pixels instead piles every pixel into bins 0 and 1.

    Returns ``(average, number_of_bins)``.
    """
    y_dim, x_dim = spectrum.shape
    centre_x, centre_y = x_dim // 2, y_dim // 2

    rows, cols = np.mgrid[0:y_dim, 0:x_dim]
    radius = np.sqrt((cols - centre_x).astype(np.float32) ** 2
                     + (rows - centre_y).astype(np.float32) ** 2)
    number_of_bins = int(np.ceil(np.sqrt(np.float32(centre_x * centre_x
                                                   + centre_y * centre_y))))

    flat = radius.ravel()
    lower = np.floor(flat).astype(np.int64)
    upper = lower + 1
    weight_upper = (flat - lower).astype(np.float64)
    values = spectrum.ravel().astype(np.float64)

    total = np.zeros(number_of_bins + 2, dtype=np.float64)
    counts = np.zeros(number_of_bins + 2, dtype=np.float64)
    inside = upper < total.size
    np.add.at(total, lower[inside], values[inside] * (1.0 - weight_upper[inside]))
    np.add.at(total, upper[inside], values[inside] * weight_upper[inside])
    np.add.at(counts, lower[inside], 1.0 - weight_upper[inside])
    np.add.at(counts, upper[inside], weight_upper[inside])

    average = np.zeros(number_of_bins, dtype=np.float64)
    usable = counts[:number_of_bins] > 0.0
    average[usable] = total[:number_of_bins][usable] / counts[:number_of_bins][usable]
    return average.astype(np.float32), number_of_bins


# --------------------------------------------------------------------------
# the astigmatism azimuth, by the mirror trick
# --------------------------------------------------------------------------

def estimate_astigmatism_azimuth(spectrum, pixel_size, min_resolution,
                                 max_resolution):
    """Half of the rotation that best aligns the spectrum with its own mirror.

    ctffind.cpp:1268-1279 and 3039-3130: 37 probes from -90 to +90 degrees in
    steps of 5, each scored with an *uncentered* correlation over the annulus,
    first tie wins scanning upwards, and the winner is halved -- 19 distinct
    azimuths at 2.5 degrees over [-45, +45].  This is the only coarse azimuth
    determination; the refinement starts from it, so a micrograph whose rings
    fool this probe usually fools the whole estimation.
    """
    y_dim, x_dim = spectrum.shape
    centre_x, centre_y = x_dim // 2, y_dim // 2

    # ApplyMirrorAlongY: swap row j with row N-j for j = 1..cy-1, leave row cy
    # alone, and overwrite row 0 with the mean of row 0.
    mirrored = spectrum.copy()
    if centre_y > 1:
        mirrored[1:centre_y] = spectrum[y_dim - 1:y_dim - centre_y:-1]
    mirrored[0] = spectrum[0].mean()

    min_radius = pixel_size / min_resolution
    max_radius = pixel_size / max(max_resolution,
                                  MAXIMUM_RESOLUTION_FOR_INITIAL_SEARCH)

    rows, cols = np.mgrid[0:y_dim, 0:x_dim]
    dy = (rows - centre_y).astype(np.float64)
    dx = (cols - centre_x).astype(np.float64)
    # ctffind compares in reciprocal pixels (it passes ps/min_res and
    # ps/max_res), so the pixel radius has to be divided by N first.  Leaving it
    # in pixels makes the annulus the whole array and the azimuth meaningless.
    reciprocal = 1.0 / float(x_dim)
    radius_sq = (dy * dy + dx * dx) * (reciprocal * reciprocal)
    annulus = (radius_sq >= min_radius ** 2) & (radius_sq <= max_radius ** 2)
    reference = mirrored[annulus].astype(np.float64)
    reference_norm = float((reference * reference).sum())
    if reference_norm <= 0.0:
        return 0.0

    best_angle, best_score = 0.0, -1.0e30
    for rotation in np.arange(-90.0, 90.0 + 5.0, 5.0):
        theta = np.deg2rad(rotation)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        sample_y = centre_y + cos_t * dy - sin_t * dx
        sample_x = centre_x + sin_t * dy + cos_t * dx
        inside = annulus & (sample_y >= 0) & (sample_y <= y_dim - 2) \
            & (sample_x >= 0) & (sample_x <= x_dim - 2)
        if not np.any(inside):
            continue
        y0 = np.floor(sample_y[inside]).astype(np.int64)
        x0 = np.floor(sample_x[inside]).astype(np.int64)
        wy = sample_y[inside] - y0
        wx = sample_x[inside] - x0
        interpolated = (spectrum[y0, x0] * (1 - wy) * (1 - wx)
                        + spectrum[y0 + 1, x0] * wy * (1 - wx)
                        + spectrum[y0, x0 + 1] * (1 - wy) * wx
                        + spectrum[y0 + 1, x0 + 1] * wy * wx).astype(np.float64)
        numerator = float((interpolated * reference).sum())
        denominator = np.sqrt(float((interpolated * interpolated).sum())
                              * reference_norm)
        if denominator <= 0.0:
            continue
        score = numerator / denominator
        if score > best_score:
            best_score, best_angle = score, float(rotation)
    return 0.5 * best_angle


# --------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------

def brute_force_1d(objective, minimum, maximum, step):
    """``BruteForceSearch`` over one dimension (brute_force_search.cpp:94-157).

    The grid starts at ``minimum``, steps by ``step``, and the **last point is
    clamped exactly to ``maximum``** rather than accumulated.  Ties resolve to
    the lowest value, because the C scan uses a strict ``<``; ``argmax`` over
    the array we build here has the same first-wins behaviour.
    """
    minimum, maximum, step = float(minimum), float(maximum), float(step)
    if step <= 0.0 or maximum <= minimum:
        value = 0.5 * (minimum + maximum)
        return value, float(objective(value))
    count = int(np.ceil((maximum - minimum) / step)) + 1
    values = minimum + step * np.arange(count, dtype=np.float64)
    values = np.minimum(values, maximum)
    scores = np.array([objective(v) for v in values], dtype=np.float64)
    best = int(np.argmax(scores))
    return float(values[best]), float(scores[best])


def _refine(objective, start, accuracies, max_iterations=200):
    """Powell refinement, scaled so its tolerance means what VA04A's does.

    Each variable is divided by ctffind's per-dimension accuracy (100 px of
    defocus, 0.025 rad of azimuth, 0.05 rad of phase shift) and Powell is asked
    to converge to 0.1 in those units -- the same stopping rule as VA04A's
    ``aaa <= 0.1``.  Unbounded, as the C is.
    """
    accuracies = np.asarray(accuracies, dtype=np.float64)
    start = np.asarray(start, dtype=np.float64) / accuracies

    def scaled(unit_values):
        return -float(objective(np.asarray(unit_values) * accuracies))

    result = minimize(scaled, start, method="Powell",
                      options={"maxiter": max_iterations,
                               "maxfev": 8000,
                               "xtol": CONVERGENCE_FRACTION,
                               "ftol": 1e-8})
    return np.asarray(result.x, dtype=np.float64) * accuracies


def estimate_ctf(micrograph, pixel_size, voltage_kv, cs_mm, amplitude_contrast,
                 box_size=512, min_resolution=30.0, max_resolution=5.0,
                 min_defocus=5000.0, max_defocus=50000.0, defocus_step=100.0,
                 astigmatism_tolerance=-100.0, find_phase_shift=False,
                 min_phase_shift=0.0, max_phase_shift=0.0, phase_shift_step=0.5,
                 estimate_bfactor=True, return_diagnostics=False):
    """Estimate the CTF of one micrograph the way ctffind 4.1.14 does.

    ``astigmatism_tolerance`` is in Angstroms; a negative value is ctffind's own
    signal for "no restraint".

    Returns defocus1/defocus2 in Angstroms with ``defocus1 >= defocus2``, the
    azimuth in degrees within [-90, 90], the phase shift in radians, the
    cross-correlation and the fitted resolution -- the same seven numbers, in the
    same order and conventions, as ctffind's result line.

    ``estimate_bfactor`` (default true) adds four more: the effective
    B-factor of the power spectrum (A^2) and the three quality numbers built
    on it -- the resolution at which the envelope has dropped to a tenth, the
    correlation of the fit between the first and the third CTF zero, and the
    4.0-3.6 / 4.4-4.0 A energy ratio.  The B-factor is read off the power
    spectrum *after* the ctffind fit, so it never moves the defoci: with it on,
    the defoci are the very same ctffind would report, and it only changes what
    the model then *predicts* (the diagnostic PSD is drawn with the decay).
    """
    spectrum, masked, pixel_size_for_fitting, raw_power = \
        compute_average_spectrum(
            micrograph, pixel_size, box_size, min_resolution, max_resolution)
    ps = pixel_size_for_fitting

    # Step 0: the CTF, and the frequency window the 2D score keeps forever.
    ctf = Ctf(voltage_kv, cs_mm, amplitude_contrast, min_defocus, min_defocus,
              0.0, min_resolution,
              max(max_resolution, MAXIMUM_RESOLUTION_FOR_INITIAL_SEARCH),
              astigmatism_tolerance, ps, min_phase_shift)
    ctf.set_defocus(min_defocus / ps, min_defocus / ps, 0.0)
    ctf.set_additional_phase_shift(min_phase_shift)
    comparison_2d = Spectrum2DComparison(masked, ctf)

    # Step 1: the azimuth by the mirror trick.
    azimuth_estimate = estimate_astigmatism_azimuth(
        spectrum, ps, min_resolution, max_resolution)

    # Step 2: the coarse 1D scan on the masked spectrum.
    curve, number_of_bins = rotational_average(masked)
    comparison_1d = CurveComparison(
        curve, number_of_bins, np.float32(1.0) / np.float32(box_size))

    def coarse_objective(defocus_px):
        return comparison_1d.score(ctf, defocus_px)

    best_defocus_px, _ = brute_force_1d(
        coarse_objective, min_defocus / ps, max_defocus / ps, defocus_step / ps)

    # Step 3: refine in 1D, with the window widened to the requested range.
    ctf.set_highest_frequency_for_fitting(ps / max_resolution)

    def curve_target(values):
        probe = ctf.copy()
        probe.set_defocus(values[0], values[0], 0.0)
        if find_phase_shift:
            probe.set_additional_phase_shift(values[1])
        return comparison_1d.score(probe, values[0],
                                   values[1] if find_phase_shift else 0.0)

    accuracies = [ACCURACY_DEFOCUS_PX] + (
        [ACCURACY_PHASE_SHIFT_RAD] if find_phase_shift else [])
    start = [best_defocus_px] + ([min_phase_shift] if find_phase_shift else [])
    refined = _refine(curve_target, start, accuracies)
    refined_defocus_px = float(refined[0])
    phase_shift = float(refined[1]) if find_phase_shift else min_phase_shift
    score_after_initial = float(comparison_1d.score(ctf, refined_defocus_px,
                                                    phase_shift))

    # Step 4: the 2D refinement, which is what produces the reported answer.
    # Astigmatism is never scanned in this path -- it is seeded circular at the
    # 1D defocus with the mirror azimuth and found in one Powell run.
    azimuth_seed = np.deg2rad(azimuth_estimate)
    ctf.set_defocus(refined_defocus_px, refined_defocus_px, azimuth_seed)
    ctf.set_additional_phase_shift(phase_shift)

    def two_d_target(values):
        probe = ctf.copy()
        probe.set_defocus(values[0], values[1], values[2])
        if find_phase_shift:
            probe.set_additional_phase_shift(values[3])
        return comparison_2d.score(probe)

    accuracies = [ACCURACY_DEFOCUS_PX, ACCURACY_DEFOCUS_PX, ACCURACY_AZIMUTH_RAD]
    start = [float(ctf.defocus_1), float(ctf.defocus_2), azimuth_seed]
    if find_phase_shift:
        accuracies.append(ACCURACY_PHASE_SHIFT_RAD)
        start.append(phase_shift)
    refined = _refine(two_d_target, start, accuracies)
    ctf.set_defocus(refined[0], refined[1], refined[2])
    if find_phase_shift:
        ctf.set_additional_phase_shift(refined[3])
    ctf.enforce_convention()

    bfactor = 0.0
    if estimate_bfactor:
        bfactor = estimate_bfactor_from_power(raw_power, ps, min_resolution,
                                              max_resolution)

    # Step 5: the reported resolution.  The diagnostics run on the spectrum
    # *after* the renormalisation block (ctffind.cpp:1689-1720), which runs
    # after the fit and before any of the avrot curves are computed, and on
    # the *undamped* model: the reported resolution stays ctffind's number,
    # the envelope's own resolution is reported separately.  Imported lazily
    # because ctfdiagnose builds on this module.
    diag_spectrum = renormalize_spectrum_for_diagnostics(spectrum, ctf,
                                                         int(box_size))
    from hermes.lib import ctfdiagnose
    resolution, diagnostics = ctfdiagnose.estimated_resolution(
        diag_spectrum, ctf, ps, int(box_size))

    # The B-factor is read off the raw power after the fit, and it is applied
    # only after the resolution is measured: it never feeds back into the
    # defoci or into the reported resolution (both stay ctffind's), it only
    # changes what the model *predicts* from here on -- the diagnostic PSD is
    # drawn damped, and the correlation between the first and the third zero
    # is measured against the decayed CTF.
    ctf.bfactor = np.float32(bfactor)

    result = {
        "defocus1": float(ctf.defocus_1) * ps,
        "defocus2": float(ctf.defocus_2) * ps,
        "azimuth": float(np.rad2deg(float(ctf.astigmatism_azimuth))),
        "phaseShift": float(ctf.additional_phase_shift),
        "crossCorrelation": float(comparison_2d.score(ctf)),
        "scoreAfterInitialSearch": score_after_initial,
        "resolution": resolution,
        "pixelSizeForFitting": ps,
        "azimuthEstimate": float(azimuth_estimate),
        "boxSize": int(box_size),
        "pixelsInFit": comparison_2d.number_of_values,
        "bfactor": bfactor,
        "envelopeResolution": envelope_resolution_angstroms(bfactor),
        "astigmatismResolution": astigmatism_resolution_angstroms(
            abs(float(ctf.defocus_1) * ps - float(ctf.defocus_2) * ps),
            wavelength_angstroms(voltage_kv)),
        "corr13": correlation_first_to_third_zero(spectrum, ctf, int(box_size)),
        "iciness": iciness_of_power(raw_power, ps),
        "ctfMargin": ctf_margin(raw_power, ctf, int(box_size)),
    }
    if return_diagnostics:
        result.update({"spectrum": spectrum, "maskedSpectrum": masked,
                       "curve": curve, "numberOfBins": number_of_bins,
                       "ctf": ctf, "diagnostics": diagnostics,
                       "psd": build_diagnostic_psd(diag_spectrum, ctf,
                                                   int(box_size))})
    return result
