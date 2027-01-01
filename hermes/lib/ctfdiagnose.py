# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * GNU General Public License v3 (GPLv3)
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# ******************************************************************************
""" The diagnostic stage of ctffind 4.1.14: equi-phase averaging and the reported resolution.

 Once the defocus is known, ctffind does one more pass over the spectrum and
 answers a second question: *up to what resolution do the Thon rings actually
 agree with the CTF I just fitted?*  That answer is the number in the "CTF rings
 were fit successfully up to X Angstroms" column, and it is the only part of the
 diagnostic anyone acts on.  This module ports the chain that produces it.

 The chain, in the order ctffind runs it (``ctffind.cpp:1753-1780``):

 1. ``ComputeRotationalAverageOfPowerSpectrum`` lays out the bins, evaluates the
    CTF and counts its extrema along the mid-defocus azimuth, and bins the
    spectrum by zero counting -- each pixel joins the bin whose CTF value is
    nearest among those with the same number of preceding extrema
    (``zero_count_rotational_average`` below; the source's fallback path).
 2. ``ComputeEquiPhaseAverageOfPowerSpectrum`` (:2609) bins the *same* spectrum
    by phase aberration instead of by radius, and its result **overwrites** the
    zero-count curve for every bin but the first (:1758-1780).  The replacement
    is live: ``ctffind.cpp:4`` defines ``use_epa_rather_than_zero_counting``.
    Equi-phase averaging is the reason an astigmatic micrograph still gets a
    sane curve: rings of different defocus smear into each other along a
    radius, but they land on distinct values of chi, so averaging along chi
    keeps them apart.
 3. ``Renormalize1DSpectrumForFRC`` (:2092) throws the amplitudes away and keeps
    only the ranks, so that a fit which has the zeros and extrema in the right
    places scores well even where the spectrum has decayed to nothing.
 4. ``ComputeFRCBetween1DSpectrumAndFit`` (:2190) slides a window whose width
    follows the CTF's own half-periods and correlates curve against |CTF|.
 5. A collapse of that correlation, after enough good bins behind it, is the
    reported resolution (:1815-1864).

 **The oddities below are load-bearing and are reproduced on purpose.**  Each is
 marked at the line that reproduces it:

 * the extrema count folds back on itself past the turnover of chi instead of
   running backwards (``ctf.cpp:163``, in ``Ctf`` next door);
 * the FRC window is set where the extrema count *changes*, so the bins inside
   the last half-period inherit the width of the previous one, and the tail of
   the array is filled from ``half_window_width[previous - 1]``;
 * the number of points in the FRC window stays the *nominal* ``2h+1`` even when
   the window has been clipped at an edge, so the two means are taken over fewer
   samples than they are divided by.  That is not a rounding detail: the algebra
   otherwise cancels exactly into a Pearson correlation -- the ``/ n`` against
   the two ``sqrt(sigma / n)`` is what makes it one -- and only the means remember
   that ``n`` was a lie.  Near both ends of the spectrum the bias is large enough
   to trigger or delay the collapse the resolution is read from, which is to say
   it is part of the number;
 * the resolution criterion counts the bins *after* testing for a collapse, so
   "more than 3 bins above threshold" really means four preceding ones;
 * ``first_bin_to_check`` is ``int(0.1 * number_of_bins)``, and the two special
   cases at the end (everything above significance, nothing above significance)
   can override a scan that already stopped -- including the second one, where a
   spectrum with not a single significant bin reports bin 1, a resolution near
   the corner of the box that means "nothing", not "excellent".

 **Where ctffind is broken, this does not follow it.**  Three places read memory
 they should not, and no "faithful" answer exists there, so they get a documented
 sentinel instead:

 * ``last_bin_with_good_fit`` can stay ``-1`` (the guard at ``ctffind.cpp:1861``
   reads ``if (x < 1 && x >= n)``, which is never true), and ctffind then reads
   ``spatial_frequency[-1]`` -- the last element, through a negative index.  We
   report a resolution of ``0.0``, which is ctffind's own "no answer" value;
 * ``half_window_width`` is an uninitialised VLA and slot 1 is copied into slot 0
   before any pass has written it (``ctffind.cpp:2222``).  We start the array at
   zero, so a spectrum whose CTF never changes its extrema count gets windows of
   width 1 instead of somebody's stack garbage;
 * the same array's tail is filled from ``half_window_width[-1]`` when no
   extremum boundary was found at all (``ctffind.cpp:2225``).  We leave the tail
   at zero.

 Units are the binary's: the spectrum is ``box_size`` x ``box_size`` with its
 origin at ``(box_size//2, box_size//2)``, spatial frequency is in reciprocal
 pixels (``spatial_frequency[k] = k / box_size``), defocus in pixels.  Only the
 reported resolution comes out in Angstroms.
"""

from __future__ import annotations

import numpy as np

from .ctfcore import CtfError, PI, rotational_average

#: ctffind.cpp:2617 -- how many curve points per pixel of diagonal radius.  The
#: comment above it calls the whole heuristic "one of the messiest parts of the
#: code" and warns that too many points and too few both make worse curves.
CURVE_OVERSAMPLING_FACTOR = 3

#: ctffind.cpp:2730 -- keep the azimuth of the 1D plots this far off the axes,
#: which the central-cross artefact suppression may have blanked.
MINIMUM_ANGULAR_DISTANCE_FROM_AXES_RADIANS = 10.0 / 180.0 * PI

#: A ceiling on the curve the heuristic above may ask for, in points.  Nothing in
#: ctffind bounds it -- it mallocs whatever ``myroundint`` returns -- but a few
#: million points is already hundreds of megabytes, and the only CTF that asks for
#: them is one this plugin should refuse rather than allocate.  A 4k box needs
#: under 40 000 at any defocus ctffind is pointed at.
MAX_CURVE_POINTS = 1 << 20

#: ctffind.cpp:1815-1817 -- the thresholds behind the reported resolution.
#: ``low`` and ``high`` drive the collapse test; the middle one decides the two
#: special cases and is what "successfully fit" is taken to mean.
LOW_THRESHOLD = 0.1
FRC_SIGNIFICANCE_THRESHOLD = 0.5
HIGH_THRESHOLD = 0.66

#: ctffind.cpp:1821 -- the scan ignores the first tenth of the spectrum.
FRACTION_OF_BINS_TO_SKIP = 0.1

#: ctffind.cpp:2107 -- a jump of about one extremum between neighbouring bins;
#: outside it the CTF is oscillating faster than the bins can follow.
#: ctffind.cpp:2115 -- once the seventh extremum is behind us, ranking gives way
#: to a plain min-max normalisation.
#: ctffind.cpp:2174 -- below this spread the min-max fallback does not divide.
EXTREMA_DELTA_MINIMUM = 0.9
EXTREMA_DELTA_MAXIMUM = 1.9
MAXIMUM_EXTREMA_FOR_RANKING = 7
MINIMUM_RANGE_FOR_NORMALISATION = 0.0001


# --------------------------------------------------------------------------
# the Curve of the C, restricted to what the diagnostic uses
# --------------------------------------------------------------------------

class _LinearCurve:
    """``Curve`` with a linear x axis, as ``SetupXAxis`` lays one out.

    Four of its methods matter here, and each keeps the C's arithmetic.
    ``SetupXAxis`` (curve.cpp:247-261) stores ``counter * (upper-lower)/(n-1) +
    lower``, and both the deposit and the read-back index off the *stored* first
    interval rather than a recomputed one, so the stored array is what we keep.
    """

    __slots__ = ("x", "y", "number_of_points")

    def __init__(self, lower_bound=None, upper_bound=None, number_of_points=None,
                 x=None):
        if x is not None:
            # Re-adopt an axis that ``SetupXAxis`` has already laid out.
            self.x = np.asarray(x, dtype=np.float32)
            self.number_of_points = self.x.size
        else:
            number_of_points = int(number_of_points)
            if number_of_points < 2:
                raise CtfError("the equi-phase curve needs more than one point")
            lower = np.float32(lower_bound)
            upper = np.float32(upper_bound)
            counters = np.arange(number_of_points, dtype=np.float32)
            self.x = (counters * (upper - lower) / np.float32(number_of_points - 1)
                      + lower).astype(np.float32)
            self.number_of_points = number_of_points
        if not self.x[1] > self.x[0]:
            # curve.cpp:559 divides by data_x[1] - data_x[0].  A CTF with no
            # positive defocus and no amplitude contrast makes that zero; the C
            # would divide by it, and there is no curve to build in its place.
            raise CtfError("the equi-phase curve has a degenerate x axis: the CTF "
                           "never accumulates phase aberration")
        # SetYToConstant(0.0), ctffind.cpp:2653.  float64 rather than the C's
        # float32 data_y: the deposit loop adds every pixel of the spectrum into
        # a few hundred buckets, and float32 loses a digit doing that.
        self.y = np.zeros(self.number_of_points, dtype=np.float64)

    def copy(self):
        """``CopyFrom`` (curve.cpp:610-613) -- the axis, and y reset to the constant."""
        return _LinearCurve(x=self.x)

    def _split_at(self, x):
        """The two bins a value falls between, and the weight of the upper one.

        ``int((wanted_x - data_x[0]) / (data_x[1] - data_x[0]))`` (curve.cpp:559):
        ``int()`` truncates towards zero, so a value just below the axis still
        lands in bin 0 with a negative distance, which is also what the read-back
        ends up doing through ``ReturnIndexOfNearestPreviousBin``.  Further out
        than one interval the C indexes outside the curve -- it asserts against
        that in a debug build and walks off the end in a release one -- so we
        clamp to the end bins instead.
        """
        index_m = np.trunc((x - self.x[0]) / (self.x[1] - self.x[0])).astype(np.int64)
        index_m = np.clip(index_m, 0, self.number_of_points - 1)
        at_last = index_m == self.number_of_points - 1
        # A value landing exactly on the last point is deposited whole there
        # rather than half past the end (curve.cpp:521-526).
        index_n = np.minimum(index_m + 1, self.number_of_points - 1)
        span = self.x[index_n] - self.x[index_m]
        distance = (x - self.x[index_m]) / np.where(at_last, np.float32(1.0), span)
        return index_m, index_n, np.where(at_last, 0.0, distance)

    def add_value_at_x_using_linear_interpolation(self, x, value):
        """curve.cpp:540-550, via curve.cpp:502-534."""
        index_m, index_n, weight_n = self._split_at(x)
        # bincount accumulates sequentially, which is what the C's loop does;
        # np.add.at would too, fifty times slower over a quarter of a million
        # pixels.
        self.y += (np.bincount(index_m, weights=value * (1.0 - weight_n),
                               minlength=self.number_of_points)
                   + np.bincount(index_n, weights=value * weight_n,
                                 minlength=self.number_of_points))

    def divide_by(self, counts):
        """curve.cpp:289-299 -- only where the count is non-zero; elsewhere 0/0 stays 0."""
        filled = counts.y != 0.0
        self.y[filled] /= counts.y[filled]

    def return_linear_interpolation_from_x(self, x):
        """curve.cpp:375-394."""
        index_m, index_n, distance = self._split_at(np.asarray(x, dtype=np.float32))
        value = ((1.0 - distance) * self.y[index_m] + distance * self.y[index_n])
        return np.where(index_m == self.number_of_points - 1,
                        self.y[self.number_of_points - 1], value)


# --------------------------------------------------------------------------
# the azimuth the 1D curves are drawn at
# --------------------------------------------------------------------------

def return_azimuth_to_use_for_1d_plots(ctf):
    """``ReturnAzimuthToUseFor1DPlots`` (ctffind.cpp:2728-2762), in radians.

    The rings of an astigmatic CTF are only clean along the azimuth where the
    defocus is the mean of the two principal ones, so that is where the 1D curve
    and its fit are evaluated -- but that azimuth may land on the x or the y axis,
    and the central cross of the spectrum has been propped up there to hide
    diffraction spikes.  Both clamps push it 10 degrees off the nearest axis.

    The subtlety is that ``angular_distance_from_axes`` is computed *once*, from
    the unclamped azimuth, and both branches test that same value.  The second
    clamp therefore does not refine the first: the two are halves of one rule, one
    for each side of an axis, and the distance that decides which half applies is
    the distance you started with.  An azimuth that the first clamp moves is, by
    construction, nowhere near the 80 degrees the second one looks for.
    """
    azimuth = np.float32(ctf.astigmatism_azimuth) + np.float32(PI) * np.float32(0.25)
    # fmod, not Python's %: the C keeps the sign of the dividend, so the distance
    # lands in (-pi/2, +pi/2) and its sign says which side of the axis we are on.
    # Python's remainder would fold everything into [0, pi/2) and the negative
    # branches of both clamps would never fire.
    distance_from_axes = np.float32(np.fmod(float(azimuth), float(np.float32(PI)) * 0.5))
    minimum = np.float32(MINIMUM_ANGULAR_DISTANCE_FROM_AXES_RADIANS)
    half_turn = np.float32(PI) * np.float32(0.5)

    if abs(distance_from_axes) < minimum:
        azimuth = minimum if distance_from_axes > 0.0 else -minimum
    if abs(distance_from_axes) > half_turn - minimum:
        azimuth = (half_turn - minimum) if distance_from_axes > 0.0 else -half_turn + minimum
    return np.float32(azimuth)


# --------------------------------------------------------------------------
# equi-phase averaging
# --------------------------------------------------------------------------

def number_of_bins_for(box_size):
    """``int(ceil(ReturnMaximumDiagonalRadius()))`` -- ctffind.cpp:1728.

    Bins run from the origin to the corner of the box, so the outermost ones see
    a thinning crescent of pixels.  That is why the curve is divided by a matching
    count curve rather than trusted outright.
    """
    centre_x = centre_y = int(box_size) // 2
    if centre_x < 2:
        raise CtfError("a box of %s pixels has no spectrum to bin" % box_size)
    return int(np.ceil(np.sqrt(np.float32(centre_x * centre_x + centre_y * centre_y))))


def spatial_frequency_axis(number_of_bins, box_size):
    """``spatial_frequency[]`` as ``ComputeRotationalAverageOfPowerSpectrum`` fills it.

    Returns ``(spatial_frequency, squared_spatial_frequency)``.  ctffind.cpp:2802-2803
    squares the frequency in float32 and takes the root back in double: a no-op in
    value, kept because it is where the array is defined and because everything
    downstream compares against the float32 square.
    """
    squared = (np.arange(number_of_bins, dtype=np.float32)
               * (np.float32(1.0) / np.float32(int(box_size)))) ** 2
    return np.sqrt(squared.astype(np.float64)), squared


def _equi_phase_average_curves(spectrum, ctf):
    """The body of ``ComputeEquiPhaseAverageOfPowerSpectrum``, as two ``_LinearCurve``."""
    spectrum = np.asarray(spectrum, dtype=np.float32)
    if spectrum.ndim != 2:
        raise CtfError("the equi-phase average needs a 2D spectrum")
    y_dim, x_dim = spectrum.shape
    if min(y_dim, x_dim) < 4:
        raise CtfError("a %s spectrum is too small to average" % (spectrum.shape,))
    centre_x, centre_y = x_dim // 2, y_dim // 2

    # Two broadcast axes rather than a meshgrid of integer indices: the products
    # below are the same, and the box can be big enough that two int64 grids are
    # the largest thing in memory.
    voxel_x = np.float32(1.0) / np.float32(x_dim)
    voxel_y = np.float32(1.0) / np.float32(y_dim)
    j_logi = ((np.arange(y_dim, dtype=np.float32) - np.float32(centre_y))
              * voxel_y)[:, np.newaxis]
    i_logi = ((np.arange(x_dim, dtype=np.float32) - np.float32(centre_x))
              * voxel_x)[np.newaxis, :]
    squared_frequency = (j_logi * j_logi + i_logi * i_logi).ravel()
    # atan2f of the row coordinate first: the frame is left-handed, and self-
    # consistent with DefocusGivenAzimuth.  See Spectrum2DComparison.
    azimuth = np.arctan2(j_logi, i_logi).ravel()
    defocus = ctf.defocus_given_azimuth(azimuth)
    chi = ctf.phase_shift_given_squared_frequency_and_defocus(squared_frequency, defocus)

    # -- the two x axes (ctffind.cpp:2636-2652) ------------------------------
    maximum_aberration = float(ctf.return_phase_aberration_maximum())
    # The corner of the spectrum in reciprocal pixels squared: the logical lower
    # bound of a full complex image is -N/2 along each dimension.
    maximum_sq_frequency_in_spectrum = float(
        (voxel_x * np.float32(-centre_x)) ** 2 + (voxel_y * np.float32(-centre_y)) ** 2)
    chi_at_corner_1 = float(ctf.phase_shift_given_squared_frequency_and_defocus(
        np.float32(maximum_sq_frequency_in_spectrum), ctf.defocus_1))
    chi_at_corner_2 = float(ctf.phase_shift_given_squared_frequency_and_defocus(
        np.float32(maximum_sq_frequency_in_spectrum), ctf.defocus_2))
    maximum_abs_aberration_in_spectrum = max(abs(chi_at_corner_1), abs(chi_at_corner_2))
    minimum_aberration_at_edges = min(chi_at_corner_1, chi_at_corner_2)

    if not np.isfinite(maximum_abs_aberration_in_spectrum) \
            or maximum_abs_aberration_in_spectrum <= 0.0:
        # ctffind.cpp:2646 divides the number of points by this.  A CTF that is
        # flat over the whole spectrum has no equi-phase average to speak of.
        raise CtfError("the CTF accumulates no phase aberration over the spectrum")

    maximum_diagonal_radius = float(np.sqrt(np.float32(centre_x * centre_x
                                                       + centre_y * centre_y)))
    number_of_points_pre_max = max(2, _round_int(
        maximum_diagonal_radius * CURVE_OVERSAMPLING_FACTOR * maximum_aberration
        / maximum_abs_aberration_in_spectrum))
    number_of_points_post_max = max(2, _round_int(
        maximum_diagonal_radius * CURVE_OVERSAMPLING_FACTOR))
    if number_of_points_pre_max > MAX_CURVE_POINTS:
        # The pre-max curve is sized by how far the turnover of chi sits past the
        # corner of the box, which is unbounded -- and with zero spherical
        # aberration ``ReturnSquaredSpatialFrequencyOfPhaseShiftExtremumGiven-
        # Defocus`` answers with the 9999.999 sentinel of ctf.cpp:241 instead of
        # infinity, which makes it twenty thousand.  ctffind would allocate the
        # few hundred megabytes that follows; a streaming protocol should not.
        raise CtfError(
            "the equi-phase curve would need %d points: the CTF has no spherical "
            "aberration, or its turnover is far beyond the corner of the box"
            % number_of_points_pre_max)

    pre_max = _LinearCurve(ctf.additional_phase_shift, maximum_aberration,
                           number_of_points_pre_max)
    # The post-max curve starts below the lowest chi it will ever see: the corner
    # is the far side of the parabola, and going half again as far down as the
    # corner happens to be keeps the axis from ending exactly on its own extreme.
    post_max = _LinearCurve(
        min(maximum_aberration,
            minimum_aberration_at_edges - 0.5 * abs(minimum_aberration_at_edges)),
        maximum_aberration, number_of_points_post_max)
    counts_pre_max = pre_max.copy()
    counts_post_max = post_max.copy()

    # -- deposit every pixel at its own chi (ctffind.cpp:2672-2709) ----------
    sq_sf_of_maximum = \
        ctf.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(defocus)
    before_maximum = squared_frequency <= sq_sf_of_maximum
    values = spectrum.ravel()
    for curve, counts, keep in ((pre_max, counts_pre_max, before_maximum),
                                (post_max, counts_post_max, ~before_maximum)):
        if not np.any(keep):
            continue
        # The C adds 1.0 per pixel to the count curve, so the quotient is the
        # mean spectrum value at that phase aberration.
        curve.add_value_at_x_using_linear_interpolation(chi[keep], values[keep])
        counts.add_value_at_x_using_linear_interpolation(
            chi[keep], np.ones(int(np.count_nonzero(keep))))

    pre_max.divide_by(counts_pre_max)
    post_max.divide_by(counts_post_max)
    return pre_max, post_max


def _round_int(value):
    """``myroundint`` (functions.h:223-231): half away from zero, not half to even."""
    return int(value + 0.5) if value > 0.0 else int(value - 0.5)


def equi_phase_average(spectrum, ctf):
    """``ComputeEquiPhaseAverageOfPowerSpectrum`` (ctffind.cpp:2609-2726).

    Returns ``(pre_max_curve, post_max_curve)``, each an ``(x, y)`` pair of
    float64 arrays whose x axis is the phase aberration chi in radians, laid out
    as ``SetupXAxis`` would lay it out.

    Every pixel of the spectrum is deposited at its own chi instead of at its own
    radius.  Two curves come out because chi is a downward parabola in the squared
    frequency: it climbs to a maximum at ``df / (lambda^2 Cs)`` and falls after
    that once the spherical aberration takes over.  A single curve would average a
    low frequency and a high one that merely happen to share a phase, which is
    exactly the smearing the whole exercise exists to avoid -- so pixels before
    the turnover go into ``pre_max`` and the ones after it into ``post_max``.

    ``spectrum`` is the fitted (not cosine-masked) average spectrum, float32, with
    its origin at ``(N//2, N//2)``.  All N*N pixels contribute, both Friedel
    halves and the origin included, exactly as the C's double loop over the whole
    image does.
    """
    pre_max, post_max = _equi_phase_average_curves(spectrum, ctf)
    return ((pre_max.x.astype(np.float64), pre_max.y),
            (post_max.x.astype(np.float64), post_max.y))


def curve_from_equi_phase_average(spectrum, ctf, number_of_bins, box_size,
                                  bin_zero_value=0.0):
    """The curve-replacement block (ctffind.cpp:1758-1780).

    Returns ``(curve, azimuth, defocus, sq_sf_of_maximum, pre_max, post_max)``:
    the 1D spectrum as ctffind plots and FRCs it, read back off the two equi-phase
    curves at the chi the mid-defocus azimuth has at each bin.

    Bin 0 is left at ``bin_zero_value`` because ctffind leaves it alone: the loop
    starts at 1, so bin 0 keeps whatever the zero-counting pass put there.  It
    cannot matter -- bin 0 is below ``first_fit_bin`` for any real fitting window
    and outside every interval the rank normalisation touches -- but it is the one
    value here that is not ours, so it is a parameter rather than a guess.
    """
    azimuth = return_azimuth_to_use_for_1d_plots(ctf)
    defocus = np.float32(ctf.defocus_given_azimuth(azimuth))
    sq_sf_of_maximum = \
        ctf.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(defocus)

    _, squared_frequencies = spatial_frequency_axis(number_of_bins, box_size)
    pre_max, post_max = _equi_phase_average_curves(spectrum, ctf)

    curve = np.zeros(number_of_bins, dtype=np.float64)
    curve[0] = float(bin_zero_value)
    chi_of_bins = ctf.phase_shift_given_squared_frequency_and_defocus(
        squared_frequencies[1:], defocus)
    is_before = squared_frequencies[1:] <= sq_sf_of_maximum
    # The switch is made on the defocus of the *plot*, not per azimuth: one curve
    # is drawn, so one turnover decides which half of the spectrum is pre-max.
    for before, source in ((is_before, pre_max), (~is_before, post_max)):
        if np.any(before):
            curve[1:][before] = source.return_linear_interpolation_from_x(
                chi_of_bins[before])
    return curve, azimuth, defocus, sq_sf_of_maximum, pre_max, post_max


# --------------------------------------------------------------------------
# zero counting -- the curve 4.1.14 actually reports
# --------------------------------------------------------------------------

def zero_count_rotational_average(spectrum, ctf, number_of_bins, box_size):
    """``ComputeRotationalAverageOfPowerSpectrum`` (ctffind.cpp:2765-2856).

    Each spectrum pixel is matched to the bins whose number of preceding
    extrema equals the pixel's own (``ReturnSpectrumBinNumber``, :2860-2927):
    within 0.01 of the profile, or a local minimum of the extrema difference
    straddling an extremum boundary.  Among those candidates the C then walks
    the bins in order and takes one whenever its CTF value is nearer than the
    previous candidate's -- not the global nearest, the last descent of a
    chain of pairwise comparisons (its ``ctf_diff_from_current_bin`` carries
    the predecessor's distance, not the best so far).  Pixels whose extrema
    count passes the last bin's go to the last bin; a pixel with no candidate
    at all is dropped (the C's ``chosen_bin = -1`` path, whose TODO never got
    a return).

    The whole point is that pixels are **not** binned by radius: every pixel
    sharing a CTF value with a given frequency bin -- wherever it sits in the
    box -- averages into it.  That is what keeps the curve readable under
    astigmatism without an explicit phase-aberration axis, and it is the curve
    the FRC, the renormalisation and the reported resolution are computed from
    in this version.

    Returns ``(average, ctf_values_profile, number_of_extrema_profile,
    azimuth_of_mid_defocus)``.
    """
    spectrum = np.asarray(spectrum, dtype=np.float32)
    n_bins = int(number_of_bins)
    size = int(box_size)
    centre = size // 2
    reciprocal = np.float32(1.0) / np.float32(size)

    # Where every pixel sits (ComputeImagesWithNumberOfExtremaAndCTFValues,
    # ctffind.cpp:2993-3031): radius in reciprocal pixels, azimuth atan2(y, x),
    # the origin itself taking azimuth 0.
    rows, cols = np.mgrid[0:size, 0:size]
    i_logi = (cols - centre).astype(np.float32) * reciprocal
    j_logi = (rows - centre).astype(np.float32) * reciprocal
    squared_frequency = (i_logi * i_logi + j_logi * j_logi).astype(np.float32)
    azimuth = np.where(squared_frequency > 0.0,
                       np.arctan2(j_logi, i_logi),
                       np.float32(0.0)).astype(np.float32)
    pixel_extrema = ctf.return_number_of_extrema_before_squared_spatial_frequency(
        squared_frequency.ravel(), azimuth.ravel()).reshape(size, size)
    pixel_ctf = ctf.evaluate(squared_frequency.ravel(),
                             azimuth.ravel()).reshape(size, size)

    # The profile the pixels are matched against, along the mid-defocus azimuth.
    azimuth_of_mid_defocus = return_azimuth_to_use_for_1d_plots(ctf)
    _, squared_axis = spatial_frequency_axis(n_bins, size)
    profile_ctf = ctf.evaluate(squared_axis, azimuth_of_mid_defocus).astype(np.float32)
    profile_extrema = ctf.return_number_of_extrema_before_squared_spatial_frequency(
        squared_axis, azimuth_of_mid_defocus).astype(np.float32)

    extrema_before = np.concatenate(([profile_extrema[0]], profile_extrema[:-1]))
    extrema_after = np.concatenate((profile_extrema[1:], [profile_extrema[-1]]))
    straddles_boundary = extrema_before != extrema_after

    total = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    values = spectrum.ravel().astype(np.float64)
    extrema_flat = pixel_extrema.ravel()
    ctf_flat = pixel_ctf.ravel()

    # Chunked so the (pixels x bins) temporaries stay a few tens of megabytes.
    chunk = 16384
    for start in range(0, extrema_flat.size, chunk):
        stop = min(start + chunk, extrema_flat.size)
        e = extrema_flat[start:stop, np.newaxis]
        c = ctf_flat[start:stop, np.newaxis]
        difference = np.abs(e - profile_extrema[np.newaxis, :])
        previous = np.full(difference.shape, np.inf, dtype=np.float32)
        previous[:, 1:] = np.abs(e - profile_extrema[np.newaxis, :-1])
        following = np.full(difference.shape, np.inf, dtype=np.float32)
        following[:, :-1] = np.abs(e - profile_extrema[np.newaxis, 1:])
        candidates = (difference <= 0.01) | ((difference < previous)
                                             & (difference <= following)
                                             & straddles_boundary[np.newaxis, :])
        distance = np.abs(c - profile_ctf[np.newaxis, :]).astype(np.float32)
        # Not an argmin: the C keeps the *previous candidate's* distance, not
        # the best so far (ctffind.cpp:2908-2913), so a candidate is taken
        # whenever it beats its predecessor and the last such descent wins.
        # The first candidate always starts against FLT_MAX.
        bin_indices = np.arange(n_bins)[np.newaxis, :]
        last_candidate = np.maximum.accumulate(np.where(candidates, bin_indices, 0),
                                               axis=1)
        previous_candidate = np.concatenate(
            [np.full((last_candidate.shape[0], 1), -1, dtype=np.int64),
             last_candidate[:, :-1]], axis=1)
        has_previous = previous_candidate >= 0
        previous_distance = np.where(
            has_previous,
            distance[np.arange(distance.shape[0])[:, np.newaxis],
                     np.maximum(previous_candidate, 0)],
            np.float32(np.finfo(np.float32).max))
        taken = candidates & (distance < previous_distance)
        chosen = np.max(np.where(taken, bin_indices, -1), axis=1)
        chosen[e[:, 0] > profile_extrema[-1]] = n_bins - 1

        keep = chosen >= 0
        if np.any(keep):
            total += np.bincount(chosen[keep], weights=values[start:stop][keep],
                                 minlength=n_bins)
            counts += np.bincount(chosen[keep], minlength=n_bins)

    average = np.zeros(n_bins, dtype=np.float64)
    filled = counts > 0
    average[filled] = total[filled] / counts[filled]
    return average, profile_ctf, profile_extrema, azimuth_of_mid_defocus


# --------------------------------------------------------------------------
# rank normalisation
# --------------------------------------------------------------------------

def rank_sort(values):
    """``rankSort`` (functions.cpp:657-676): 0-based ranks, ties take the lowest.

    The C sorts ``pair<value, index>`` and walks the sorted list, updating the
    running rank only when the value *changes*; every later element of an equal
    run therefore inherits the position of the first.  Equal inputs come out with
    equal, lowest-available ranks -- which is what makes a flat stretch of the
    spectrum collapse onto one value instead of spreading over the interval.
    """
    values = np.asarray(values, dtype=np.float32)
    # Pair ordering is by value then by index, which a stable sort of the values
    # alone reproduces exactly.
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=np.int64)
    current_value = None
    current_rank = 0
    for position, index in enumerate(order):
        if current_value is None or values[index] != current_value:
            current_value = values[index]
            current_rank = position
        ranks[index] = current_rank
    return ranks


def renormalize_1d_spectrum_for_frc(average, fit, number_of_extrema_profile):
    """``Renormalize1DSpectrumForFRC`` (ctffind.cpp:2092-2187), returned modified.

    Between two consecutive extrema of the CTF there is exactly one zero, and the
    spectrum between them should rise to one extremum, fall through the zero and
    rise to the next.  Each leg is ranked separately and pushed through a ``sin``,
    so the curve keeps the *shape* of |CTF| and loses every other amplitude
    information.  The FRC that follows then measures whether the fit puts its
    zeros and extrema in the right places, which is the only thing a CTF fit can
    be judged on once the Thon rings have faded into the background.

    ``fit`` is |CTF| over the bins, used only to locate the zero; it is not
    modified.  ``average`` is modified in place and returned.
    """
    average = np.asarray(average, dtype=np.float64)
    fit = np.asarray(fit)
    profile = np.asarray(number_of_extrema_profile, dtype=np.float64)
    number_of_bins = average.size

    bin_of_previous_extremum = 0
    bin_of_current_extremum = 0
    for bin_counter in range(1, number_of_bins):
        delta = profile[bin_counter] - profile[bin_counter - 1]
        if not EXTREMA_DELTA_MINIMUM <= delta <= EXTREMA_DELTA_MAXIMUM:
            continue
        bin_of_current_extremum = bin_counter - 1
        # The very first interval starts at bin 0, which this test excludes --
        # bin 0 is the origin, where the spectrum is a Thon ring in name only.
        if bin_of_previous_extremum > 0:
            # ctffind.cpp:2115: the "short interval" half of this condition is
            # `&& false`'d out in the C, so the only thing that selects the
            # fallback is having the seventh extremum behind us.
            if profile[bin_counter] < MAXIMUM_EXTREMA_FOR_RANKING:
                _rank_interval(average, fit, bin_of_previous_extremum,
                               bin_of_current_extremum)
            else:
                _normalise_interval(average, bin_of_previous_extremum,
                                    bin_of_current_extremum)
        bin_of_previous_extremum = bin_of_current_extremum
    return average


def _find_zero_bin(fit, bin_of_previous_extremum, bin_of_current_extremum):
    """ctffind.cpp:2121-2126 -- the local minimum of |CTF| between two extrema.

    The starting guess is the midpoint of the interval; the scan takes a strict
    local minimum of the fit, and the *last* one wins.  With no local minimum at
    all -- a badly aliased half-period, say -- the midpoint stands.
    """
    bin_of_zero = (bin_of_current_extremum - bin_of_previous_extremum) // 2 \
        + bin_of_previous_extremum
    for i in range(bin_of_previous_extremum, bin_of_current_extremum):
        if fit[i] < fit[i - 1] and fit[i] < fit[i + 1]:
            bin_of_zero = i
    return bin_of_zero


def _rank_interval(average, fit, bin_of_previous_extremum, bin_of_current_extremum):
    """ctffind.cpp:2128-2156 -- rank each leg of the interval through a sine."""
    bin_of_zero = _find_zero_bin(fit, bin_of_previous_extremum, bin_of_current_extremum)

    # The downslope, the zero included: rank 0 of the segment is the zero itself,
    # and sin(0) puts it exactly there.
    downslope = average[bin_of_previous_extremum:bin_of_zero + 1]
    ranks = rank_sort(downslope)
    if downslope.size > 1:
        normalised = ranks.astype(np.float64) / float(downslope.size - 1)
    else:
        # ctffind.cpp:2142 divides by size-1, which is zero for a one-bin
        # downslope: 0/0, and a NaN straight into the curve.  The value the
        # formula is reaching for is the bottom of the range -- which is also
        # what the debug assertion a line later demands of the zero bin.
        normalised = np.zeros(1, dtype=np.float64)
    average[bin_of_previous_extremum:bin_of_zero + 1] = np.sin(normalised * PI * 0.5)

    # The upslope excludes both ends -- the far extremum belongs to the next
    # interval -- and shifts its ranks up by one so that no bin reaches 0 or 1.
    upslope = average[bin_of_zero + 1:bin_of_current_extremum]
    if upslope.size:
        ranks = rank_sort(upslope)
        normalised = (ranks + 1).astype(np.float64) / float(upslope.size + 1)
        average[bin_of_zero + 1:bin_of_current_extremum] = np.sin(normalised * PI * 0.5)


def _normalise_interval(average, bin_of_previous_extremum, bin_of_current_extremum):
    """ctffind.cpp:2157-2177 -- the fallback once the CTF oscillates too fast.

    Plain min-max over the interval, with the C's two quirks intact.  The running
    min and max start at 1.0 and 0.0 rather than at infinity, so an interval
    lying entirely above 1 is scaled against a minimum of 1 it never saw, and one
    entirely below 0 against a maximum of 0.  And the division is skipped when the
    spread is under 1e-4, leaving the interval merely shifted.  Both are harmless
    where the curve is already in [0, 1], which is the case ctffind was written
    for; outside it they are surprises, and they are ctffind's.
    """
    stop = bin_of_current_extremum
    segment = average[bin_of_previous_extremum:stop]
    minimum = np.float32(1.0)
    maximum = np.float32(0.0)
    for value in segment:
        value = np.float32(value)
        if value > maximum:
            maximum = value
        if value < minimum:
            minimum = value
    range_of_segment = maximum - minimum
    normalised = segment - minimum
    if range_of_segment > np.float32(MINIMUM_RANGE_FOR_NORMALISATION):
        normalised = normalised / range_of_segment
    average[bin_of_previous_extremum:stop] = normalised


# --------------------------------------------------------------------------
# the sliding correlation against the fit
# --------------------------------------------------------------------------

def half_window_widths(number_of_bins, number_of_extrema_profile):
    """The window widths of ctffind.cpp:2208-2226, one per bin.

    The window tracks the CTF's own half-period: everywhere inside a half-period
    the width is set from the length of the *next* one, widened as the extrema pile
    up (the ``1.0 + 0.1 * number_of_extrema`` factor), never narrower than
    ``number_of_bins / 40`` and never wider than half the spectrum.  Correlating
    over a single half-period would measure nothing; over a handful of them is a
    measurement.

    Two documented departures, both where the C reads memory it has not written:
    the array starts at zero instead of at stack garbage (its slot 1 is copied
    into slot 0 before any pass has filled it, ctffind.cpp:2222), and the tail
    fill is skipped when no extremum boundary was found at all, because ctffind
    would then read ``half_window_width[-1]``.
    """
    profile = np.asarray(number_of_extrema_profile, dtype=np.float64)
    widths = np.zeros(number_of_bins, dtype=np.int64)
    minimum_half_width = number_of_bins // 40

    bin_of_previous_extremum = 0
    for bin_counter in range(1, number_of_bins):
        if profile[bin_counter] != profile[bin_counter - 1]:
            width = max(minimum_half_width, int(
                (1.0 + 0.1 * profile[bin_counter])
                * (bin_counter - bin_of_previous_extremum + 1)))
            widths[bin_of_previous_extremum:bin_counter] = min(width, number_of_bins // 2 - 1)
            bin_of_previous_extremum = bin_counter
    widths[0] = widths[1]
    if bin_of_previous_extremum > 0:
        widths[bin_of_previous_extremum:] = widths[bin_of_previous_extremum - 1]
    return widths


def compute_frc_between_1d_spectrum_and_fit(average, fit, number_of_extrema_profile,
                                            first_fit_bin):
    """``ComputeFRCBetween1DSpectrumAndFit`` (ctffind.cpp:2190-2290).

    Returns ``(frc, frc_sigma)``.  Bins before ``first_fit_bin`` are outside the
    fitting window and are reported as a perfect correlation with no error, which
    is also why the resolution scan starts well to the right of them.

    The window is centred on the bin and, when it runs off either end, is slid
    back inside *while keeping its nominal width in the divisor*: the means are
    then taken over fewer samples than they are divided by, come out too small,
    and the correlation is pulled away from what a true Pearson correlation of the
    same window would be.  See the module docstring for why that is kept.
    """
    average = np.asarray(average, dtype=np.float64)
    fit = np.asarray(fit, dtype=np.float64)
    number_of_bins = average.size
    widths = half_window_widths(number_of_bins, number_of_extrema_profile)

    frc = np.zeros(number_of_bins, dtype=np.float64)
    frc_sigma = np.zeros(number_of_bins, dtype=np.float64)
    frc[:min(first_fit_bin, number_of_bins)] = 1.0

    for bin_counter in range(max(first_fit_bin, 0), number_of_bins):
        half_width = int(widths[bin_counter])
        first_bin = bin_counter - half_width
        last_bin = bin_counter + half_width
        if first_bin < first_fit_bin:
            first_bin = first_fit_bin
            last_bin = first_bin + 2 * half_width + 1
        if last_bin >= number_of_bins:
            last_bin = number_of_bins - 1
            first_bin = last_bin - 2 * half_width - 1
        if not 0 <= first_bin < number_of_bins:
            # The window arithmetic above cannot reach this for a legal
            # half-width (it is capped at n/2 - 1), so a hit means the caller
            # passed something else.  The C asserts here and then reads out of
            # bounds.
            raise CtfError("the FRC window fell outside the spectrum at bin %d"
                           % bin_counter)

        # The nominal width, deliberately not the number of samples the window
        # really holds -- ctffind.cpp:2249.
        number_of_bins_in_window = float(2 * half_width + 1)
        window_average = average[first_bin:last_bin + 1]
        window_fit = fit[first_bin:last_bin + 1]
        average_of_spectrum = window_average.sum() / number_of_bins_in_window
        average_of_fit = window_fit.sum() / number_of_bins_in_window

        difference_average = window_average - average_of_spectrum
        difference_fit = window_fit - average_of_fit
        cross_product = float((difference_average * difference_fit).sum())
        sigma_spectrum = float((difference_average * difference_average).sum())
        sigma_fit = float((difference_fit * difference_fit).sum())

        if sigma_spectrum > 0.0 and sigma_fit > 0.0:
            frc[bin_counter] = cross_product \
                / (np.sqrt(sigma_spectrum / number_of_bins_in_window)
                   * np.sqrt(sigma_fit / number_of_bins_in_window)) \
                / number_of_bins_in_window
        else:
            # A flat window correlates with nothing.  The C asserts against this
            # too, which says it was not expected to happen.
            frc[bin_counter] = 0.0
        frc_sigma[bin_counter] = 2.0 / np.sqrt(number_of_bins_in_window)
    return frc, frc_sigma


def first_fit_bin_for(spatial_frequency, lowest_frequency_for_fitting):
    """ctffind.cpp:1783-1787 -- the first bin inside the fitting window.

    The C scans the bins *downwards* and assigns on every hit, so what survives is
    its last assignment: the **smallest** bin whose frequency reaches
    ``lowest_frequency_for_fitting``.  (A descending scan that kept the largest
    would have to stop at the first hit; this one does not, and the name says what
    it means.)  Reading it as "the last write wins" is the safe way to keep it.
    """
    first_bin = 0
    for bin_counter in range(len(spatial_frequency) - 1, -1, -1):
        if spatial_frequency[bin_counter] >= lowest_frequency_for_fitting:
            first_bin = bin_counter
    return first_bin


# --------------------------------------------------------------------------
# the reported resolution
# --------------------------------------------------------------------------

def last_bin_with_good_fit(frc, number_of_bins):
    """``last_bin_with_good_fit`` (ctffind.cpp:1815-1852), or ``-1``.

    The rule is a change of heart rather than a threshold: the resolution is where
    the correlation *was* good and is no longer, and "was good" needs four
    preceding bins over the relevant threshold (the counters are incremented after
    the test, so ``> 3`` has seen four by the time the fifth is examined).  Which
    threshold applies depends on how good it had been -- a run of bins over
    ``high`` must fall under ``significance`` for that to count as a collapse, a
    run that only cleared ``low`` need only fall under ``low`` -- so a mediocre fit
    is held to a lower standard than a good one, and gives a more optimistic
    resolution.

    The two special cases afterwards are ctffind's, including the second one: a
    spectrum with not a single bin above significance still reports bin 1.
    """
    first_bin_to_check = int(FRACTION_OF_BINS_TO_SKIP * number_of_bins)
    above_low = above_significance = above_high = 0
    last_bin = -1
    for bin_counter in range(first_bin_to_check, number_of_bins):
        at_last = ((above_low > 3 and frc[bin_counter] < LOW_THRESHOLD)
                   or (above_high > 3
                       and frc[bin_counter] < FRC_SIGNIFICANCE_THRESHOLD))
        if at_last:
            last_bin = bin_counter
            break
        if frc[bin_counter] > LOW_THRESHOLD:
            above_low += 1
        if frc[bin_counter] > FRC_SIGNIFICANCE_THRESHOLD:
            above_significance += 1
        if frc[bin_counter] > HIGH_THRESHOLD:
            above_high += 1
    if above_significance == number_of_bins - first_bin_to_check:
        last_bin = number_of_bins - 1
    if above_significance == 0:
        last_bin = 1
    return min(last_bin, number_of_bins)


def last_bin_without_aliasing(number_of_extrema_profile, number_of_bins):
    """ctffind.cpp:1791-1806 -- where the CTF rings start crowding each other.

    Two extrema less than four bins apart cannot both be measured, and everything
    past that is aliasing rather than information.  ``0`` means "not apparent",
    which is ctffind's convention as much as it is a radius.
    """
    profile = np.asarray(number_of_extrema_profile, dtype=np.float64)
    location_of_previous_extremum = 0
    for bin_counter in range(1, number_of_bins):
        if profile[bin_counter] - profile[bin_counter - 1] >= 0.9:
            if bin_counter - location_of_previous_extremum < 4:
                return location_of_previous_extremum
            location_of_previous_extremum = bin_counter
    return 0


def resolution_from_last_bin(last_bin, spatial_frequency, pixel_size):
    """``pixel_size / spatial_frequency[last_bin_with_good_fit]``, or nothing.

    ctffind computes that quotient unconditionally, so when the scan leaves
    ``last_bin_with_good_fit`` at ``-1`` it reads ``spatial_frequency[-1]`` -- the
    *last* element of the array, through a negative index -- and prints a
    resolution of about two times the pixel size as if it were a measurement.  The
    guard a few lines earlier that was meant to stop this, ``if (last_bin < 1 &&
    last_bin >= number_of_bins)``, is never true.  Here a missing answer is a
    missing answer: ``0.0``, the value ctffind itself uses for "not estimated"
    everywhere else.
    """
    if last_bin < 1 or last_bin >= len(spatial_frequency):
        return 0.0
    frequency = float(spatial_frequency[last_bin])
    return float(pixel_size) / frequency if frequency > 0.0 else 0.0


def estimated_resolution(spectrum, ctf, pixel_size, box_size, bin_zero_value=0.0,
                         use_equi_phase=True):
    """The "CTF rings were fit successfully up to X Angstroms" number.

    Returns ``(resolution_angstroms, diagnostics)``.  The resolution is
    ``pixel_size / spatial_frequency[last_bin_with_good_fit]``, and ``0.0`` when
    ctffind would have no answer at all -- see the module docstring for why that is
    a sentinel here and an out-of-bounds read in the C.

    ``use_equi_phase = True`` (the default) follows 4.1.14 as shipped: the
    equi-phase curve replaces the zero-count one (``ctffind.cpp:4`` defines
    ``use_epa_rather_than_zero_counting``).  ``False`` gives the zero-count
    curve -- the fallback path of the source, kept for comparison.

    ``diagnostics`` holds the six lines ctffind writes to its ``_avrot`` file,
    under the names of its header line at ctffind.cpp:1975, plus the intermediates
    a caller needs to explain or plot the answer:

    ``spatial_frequency``
        line 1, in reciprocal Angstroms.
    ``rotational_average``
        line 2, the plain radial average, which assumes no astigmatism.
    ``rotational_average_astig``
        line 3, the equi-phase curve -- the one the fit is judged against.
    ``rotational_average_astig_fit``
        line 4, |CTF| at the mid-defocus azimuth.
    ``fit_frc``, ``fit_frc_sigma``
        lines 5 and 6, the correlation and its 2-sigma for pure noise.
    """
    spectrum = np.asarray(spectrum, dtype=np.float32)
    if spectrum.shape != (int(box_size), int(box_size)):
        raise CtfError("the spectrum is %s but the box size was given as %d"
                       % (spectrum.shape, box_size))

    number_of_bins = number_of_bins_for(box_size)
    spatial_frequency, squared_frequencies = spatial_frequency_axis(number_of_bins, box_size)

    if use_equi_phase:
        curve, azimuth, defocus_for_plots, sq_sf_of_maximum, pre_max, post_max = \
            curve_from_equi_phase_average(spectrum, ctf, number_of_bins, box_size,
                                          bin_zero_value=bin_zero_value)
        # The profile the whole diagnostic is measured against: the CTF and its
        # extrema, counted along the same azimuth the curve was read back at.
        ctf_values_profile = ctf.evaluate(squared_frequencies, azimuth)
        number_of_extrema_profile = \
            ctf.return_number_of_extrema_before_squared_spatial_frequency(
                squared_frequencies, azimuth)
    else:
        # 4.1.14's compiled path: the curve and its profile come from the same
        # zero-counting pass.
        curve, ctf_values_profile, number_of_extrema_profile, azimuth = \
            zero_count_rotational_average(spectrum, ctf, number_of_bins, box_size)
        defocus_for_plots = ctf.defocus_given_azimuth(azimuth)
        sq_sf_of_maximum = \
            ctf.return_squared_spatial_frequency_of_phase_shift_extremum_given_defocus(
                defocus_for_plots)
        pre_max = post_max = None

    fit = np.abs(np.asarray(ctf_values_profile, dtype=np.float64))
    number_of_extrema_profile = np.asarray(number_of_extrema_profile,
                                           dtype=np.float64)

    renormalised = renormalize_1d_spectrum_for_frc(curve.copy(), fit,
                                                   number_of_extrema_profile)
    first_fit_bin = first_fit_bin_for(spatial_frequency,
                                      float(ctf.lowest_frequency_for_fitting))
    frc, frc_sigma = compute_frc_between_1d_spectrum_and_fit(
        renormalised, fit, number_of_extrema_profile, first_fit_bin)

    last_bin = last_bin_with_good_fit(frc, number_of_bins)
    resolution = resolution_from_last_bin(last_bin, spatial_frequency, pixel_size)

    radial, _ = rotational_average(spectrum)
    diagnostics = {
        # The six lines of the avrot file, in the order it writes them.
        "spatial_frequency": spatial_frequency / float(pixel_size),
        "rotational_average": radial.astype(np.float64),
        "rotational_average_astig": curve,
        "rotational_average_astig_fit": fit,
        "fit_frc": frc,
        "fit_frc_sigma": frc_sigma,
        # Intermediates, not part of the avrot file.
        "rotational_average_astig_renormalized": renormalised,
        "number_of_extrema_profile": number_of_extrema_profile,
        "azimuth_for_1d_plots": float(azimuth),
        "defocus_for_1d_plots": float(defocus_for_plots),
        "sq_sf_of_phase_shift_maximum": float(sq_sf_of_maximum),
        "first_fit_bin": int(first_fit_bin),
        "last_bin_with_good_fit": int(last_bin),
        "last_bin_without_aliasing": int(last_bin_without_aliasing(
            number_of_extrema_profile, number_of_bins)),
        "number_of_bins": int(number_of_bins),
        "equiphase_average_pre_max":
            None if pre_max is None else (pre_max.x.astype(np.float64), pre_max.y),
        "equiphase_average_post_max":
            None if post_max is None else (post_max.x.astype(np.float64),
                                           post_max.y),
    }
    return resolution, diagnostics
