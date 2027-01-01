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
""" Viewer of the hermes CTF estimation: the CTFs of the run as a table with
 the numbers of the estimation, plots of those numbers (a defocus U-V scatter
 and a histogram of every quality parameter), and - for one micrograph - its
 image, its PSD and the 1D radial fit of the CTF model.

 The radial fit is drawn from what the run left on disk (the avrot file, the
 1D rotational average of the background-subtracted spectrum) and from the CTF
 the model predicts: ctfcore's -sin(chi) with the B-factor envelope, written
 in Angstroms so the pixel size cancels and the curve lands on the avrot's own
 axis whether or not the fit binned the spectrum.
"""
import math
import os

import numpy as np

from pyworkflow.viewer import DESKTOP_TKINTER, WEB_DJANGO
from pyworkflow.protocol.params import EnumParam, IntParam, LabelParam
from pwem.viewers import EmProtocolViewer, ImageView, ObjectView, showj

from ..protocols.protocol_ctf_estimation import (OUTPUT_CTF,
                                                 HermesProtCtfEstimation)
from ..protocols.protocol_ctf_consensus import HermesProtCtfConsensus

#: The columns of the CTF table, in the order they are shown: what a
#: micrograph is (its id is the row itself, the set is built one CTF per
#: micrograph), the defoci, the resolutions and the quality numbers.
CTF_COLUMNS = ('_micObj._micName id _defocusU _defocusV _defocusRatio '
               '_defocusAngle _resolution _envelopeResolution '
               '_astigmatismResolution _consensusResolution _bfactor '
               '_corr13 _iciness _ctfMargin _fitQuality _phaseShift')

#: The defocus U-V scatter; a histogram is asked as 'hist:<parameter>'.
PLOT_UV = 'defocusUV'

#: The histograms the viewer draws: label, the parameter it is of, and what
#: the axis means (for the title).
HISTOGRAMS = (
    ('Histogram of defocus U', 'defocusU', 'um'),
    ('Histogram of defocus V', 'defocusV', 'um'),
    ('Histogram of astigmatism', 'astigmatism', 'A'),
    ('Histogram of astigmatism ratio', 'ratio', ''),
    ('Histogram of resolution', 'resolution', 'A'),
    ('Histogram of envelope resolution', 'envelopeResolution', 'A'),
    ('Histogram of astigmatism resolution', 'astigmatismResolution', 'A'),
    ('Histogram of consensus resolution', 'consensusResolution', 'A'),
    ('Histogram of B factor', 'bfactor', 'A2'),
    ('Histogram of corr13', 'corr13', ''),
    ('Histogram of iciness', 'iciness', ''),
    ('Histogram of CTF margin', 'ctfMargin', ''),
    ('Histogram of fit quality', 'fitQuality', ''),
)

#: The dropdown of the Plots section: PLOT_CHOICES is what it shows (a flat
#: tuple of strings, so the web can preview the form without running the
#: viewer), PLOT_KEYS the value behind every choice - an EnumParam stores the
#: index of the choice, not its text.
PLOT_KEYS = (PLOT_UV,) + tuple('hist:%s' % key for _, key, _ in HISTOGRAMS)
PLOT_CHOICES = ('Defocus U - V',) + tuple(label for label, _, _ in HISTOGRAMS)


# ----------------------- The CTF model, in Angstroms ------------------------
def electronWavelengthAngstroms(voltageKv):
    """ The relativistic electron wavelength, in Angstroms - ctffind's
    constants (12.26, 0.9784), not the precise ones, because the model whose
    zeros are on the plot was measured with these (ctfcore's
    wavelength_angstroms). """
    volts = 1000.0 * voltageKv
    return 12.26 / math.sqrt(volts + 0.9784 * volts * volts / 1.0e6)


def amplitudeContrastPhase(amplitudeContrast):
    """ The constant phase the amplitude contrast adds to chi - ctf.cpp:116-118:
    it enters as a phase, not as an amplitude weight. """
    if abs(amplitudeContrast - 1.0) < 1e-3:
        return math.pi / 2.0

    return math.atan(amplitudeContrast
                     / math.sqrt(1.0 - amplitudeContrast * amplitudeContrast))


def radialCtfCurve(frequencies, defocusU, defocusV, azimuthDeg, phaseShiftDeg,
                   voltageKv, csAngstroms, amplitudeContrast, bfactor,
                   angleSteps=24):
    """ The CTF the model predicts at every frequency (1/Angstrom), averaged
    over the astigmatism angles: ctfcore's -sin(chi) with the B-factor
    envelope, with the defocus of every direction

        df(t) = (dfU + dfV + cos(2(t - az)) * (dfU - dfV)) / 2

    so that the result can be compared with a radial average of the spectrum.
    """
    lam = electronWavelengthAngstroms(voltageKv)
    lam2 = lam * lam
    chiOffset = (math.radians(phaseShiftDeg or 0.0)
                 + amplitudeContrastPhase(amplitudeContrast))
    azimuth = math.radians(azimuthDeg or 0.0)
    curve = np.zeros(len(frequencies), dtype=np.float64)

    for i, s in enumerate(frequencies):
        if s <= 0:
            continue

        s2 = s * s
        envelope = math.exp(-bfactor * s2 / 4.0) if bfactor > 0 else 1.0
        total = 0.0

        for k in range(angleSteps):
            angle = math.pi * k / angleSteps
            defocus = 0.5 * (defocusU + defocusV
                             + math.cos(2.0 * (angle - azimuth))
                             * (defocusU - defocusV))
            chi = (math.pi * lam * s2
                   * (defocus - 0.5 * lam2 * s2 * csAngstroms)
                   + chiOffset)
            total += -math.sin(chi) * envelope

        curve[i] = total / angleSteps

    return curve


def scaleCtf2ToPower(power, ctf2):
    """ The scale that puts the squared CTF on the power's units: a least
    squares fit over the bins where the CTF has real amplitude - the zeros
    carry no signal, and including them would drag the scale toward nothing.
    Zero when there is nothing to scale. """
    power = np.asarray(power, dtype=np.float64)
    ctf2 = np.asarray(ctf2, dtype=np.float64)
    peak = float(ctf2.max()) if ctf2.size else 0.0

    if peak <= 0:
        return 0.0

    keep = (ctf2 >= peak * 1e-3) & np.isfinite(power) & (power >= 0)

    if not keep.any():
        return 0.0

    den = float((ctf2[keep] * ctf2[keep]).sum())
    return float((power[keep] * ctf2[keep]).sum()) / den if den > 0 else 0.0


def readAvrot(path):
    """ The two lines of an avrot file - the spatial frequency (1/Angstrom)
    and the rotational average of the background-subtracted power - or None
    when the file is missing or is not what it should be. """
    if not os.path.exists(path):
        return None

    frequencies = None
    power = None

    try:
        with open(path) as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                values = [float(value) for value in line.split()]
                if frequencies is None:
                    frequencies = values
                else:
                    power = values
                    break
    except ValueError:
        return None

    if (frequencies is None or power is None or len(frequencies) < 2
            or len(frequencies) != len(power)):
        return None

    return frequencies, power


# ------------------------------- The viewer ---------------------------------
class HermesProtCtfEstimationViewer(EmProtocolViewer):
    """ The CTFs of a hermes CTF estimation (or consensus): their numbers in
    a table, the plots of the estimation, and the 1D radial fit of one
    micrograph against its PSD. """
    _label = 'Hermes CTF estimation'
    _environments = [DESKTOP_TKINTER, WEB_DJANGO]
    _targets = [HermesProtCtfEstimation, HermesProtCtfConsensus]

    def _defineParams(self, form):
        form.addSection(label='CTF table')
        form.addParam('visualizeCtfs', LabelParam,
                      label='Visualize the CTFs',
                      help='The CTFs of the run with the defoci, the '
                           'resolutions and the quality numbers of the '
                           'estimation.')

        form.addSection(label='Plots')
        form.addParam('plotType', EnumParam, choices=PLOT_CHOICES,
                      default=0, label='Plot',
                      help='The defocus U-V scatter or the histogram of one '
                           'of the parameters of the estimation.')
        form.addParam('visualizePlot', LabelParam,
                      label='Visualize the plot',
                      help='Draw the plot selected above.')

        form.addSection(label='One micrograph')
        form.addParam('micrographId', IntParam, default=0,
                      label='Micrograph id',
                      help='The id of the micrograph: the number in the id '
                           'column of the CTF table.')
        form.addParam('visualizeMicrograph', LabelParam,
                      label='Visualize the micrograph and its PSD',
                      help='The micrograph and the power spectrum of the '
                           'estimation (when it was written).')
        form.addParam('visualizeRadial', LabelParam,
                      label='Visualize the 1D radial fit',
                      help='The background-subtracted PSD against the CTF '
                           'the model predicts, with the resolution limits '
                           'of the estimation marked.')

    def _getVisualizeDict(self):
        # Every handler may be called with the name of the action (the web
        # API does, the desktop passes the event or nothing): accept it.
        return {'visualizeCtfs': self._visualizeCtfs,
                'visualizePlot': self._visualizePlot,
                'visualizeMicrograph': self._visualizeMicrograph,
                'visualizeRadial': self._visualizeRadial}

    # ------------------------------ the data --------------------------------
    def _ctfSet(self):
        ctfSet = getattr(self.protocol, OUTPUT_CTF, None)

        if ctfSet is None or not ctfSet.getSize():
            return None

        return ctfSet

    def _ctfRows(self):
        """ Every CTF of the run as plain values, read at once: the set
        reuses one object for every item it iterates. """
        ctfSet = self._ctfSet()

        if ctfSet is None:
            return []

        rows = []

        for ctf in ctfSet.iterItems():
            defocusU = ctf.getDefocusU()
            defocusV = ctf.getDefocusV()
            mic = ctf.getMicrograph()
            acquisition = mic.getAcquisition() if mic is not None else None

            rows.append({
                'id': ctf.getObjId(),
                'name': (mic.getMicName() if mic is not None
                         else 'CTF %s' % ctf.getObjId()),
                # A failed CTF carries the wrong-defocus markers
                'failed': (defocusU or 0) < 0 or (defocusV or 0) < 0,
                'defocusU': defocusU,
                'defocusV': defocusV,
                'defocusRatio': ctf.getDefocusRatio(),
                'defocusAngle': ctf.getDefocusAngle(),
                'phaseShift': ctf.getPhaseShift(),
                'resolution': ctf.getResolution(),
                'fitQuality': ctf.getFitQuality(),
                'bfactor': ctf.getBfactor(),
                'corr13': ctf.getCorr13(),
                'iciness': ctf.getIciness(),
                'ctfMargin': ctf.getCtfMargin(),
                'envelopeResolution': ctf.getEnvelopeResolution(),
                'astigmatismResolution': ctf.getAstigmatismResolution(),
                'consensusResolution': self._consensusResolution(ctf),
                # The acquisition, what the CTF the model predicts is drawn
                # from
                'voltage': (acquisition.getVoltage()
                            if acquisition is not None else None),
                'cs': (acquisition.getSphericalAberration()
                       if acquisition is not None else None),
                'amplitudeContrast': (acquisition.getAmplitudeContrast()
                                      if acquisition is not None else None),
                'psdFile': self._fromProject(ctf.getPsdFile() or ''),
                'micFile': (self._fromProject(mic.getFileName())
                            if mic is not None else ''),
            })

        return rows

    def _fromProject(self, path):
        """ A file path as the set stored it. Paths inside a project are
        written relative to the project, and a viewer does not know in which
        directory it will be asked to run (the web runs it in the backend's),
        so make them absolute against the project the viewer was given. """
        if not path:
            return ''

        return path if os.path.isabs(path) else \
            os.path.join(self._project.getPath(), path)

    def _consensusResolution(self, ctf):
        getter = getattr(ctf, 'getConsensusResolution', None)
        return getter() if callable(getter) else None

    def _rowById(self, micrographId):
        for row in self._ctfRows():
            if row['id'] == micrographId:
                return row

        return None

    @staticmethod
    def _avrotPath(psdFile):
        # The avrot file is written next to the PSD, with the same name:
        # micrograph_000001_ctf.mrc and micrograph_000001_ctf_avrot.txt
        base, _ = os.path.splitext(psdFile)
        return base + '_avrot.txt'

    # ------------------------------ the views -------------------------------
    def _visualizeCtfs(self, e=None):
        ctfSet = self._ctfSet()

        if ctfSet is None:
            self.infoMessage('The protocol has no %s yet.' % OUTPUT_CTF,
                             title='Info message').show()

            return []

        return [ObjectView(self._project, ctfSet.getObjId(),
                           ctfSet.getFileName(),
                           viewParams={showj.MODE: showj.MODE_MD,
                                       showj.ORDER: CTF_COLUMNS,
                                       showj.VISIBLE: CTF_COLUMNS})]

    def _visualizePlot(self, e=None):
        rows = [row for row in self._ctfRows() if not row['failed']]

        if not rows:
            self.infoMessage('The run has no successful CTF yet.',
                             title='Info message').show()

            return []

        index = self.plotType.get()
        key = PLOT_KEYS[index] if 0 <= index < len(PLOT_KEYS) else PLOT_UV

        if key == PLOT_UV:
            self._plotDefocusUV(rows)
        else:
            self._plotHistogram(rows, key[len('hist:'):])

        return []

    def _plotDefocusUV(self, rows):
        import matplotlib.pyplot as plt

        us = [row['defocusU'] / 1.0e4 for row in rows
              if row['defocusU'] and row['defocusU'] > 0]
        vs = [row['defocusV'] / 1.0e4 for row in rows
              if row['defocusV'] and row['defocusV'] > 0]

        if not us or not vs:
            self.infoMessage('The run has no defocus to scatter.',
                             title='Info message').show()
            return

        figure, axis = plt.subplots(figsize=(7.0, 5.5))
        axis.scatter(us, vs, s=28, edgecolors='#374151',
                     linewidths=0.5, color='#3b82f6')
        axis.set_xlabel('Defocus U (um)')
        axis.set_ylabel('Defocus V (um)')
        axis.set_title('Defocus U - V (%d CTFs)' % len(us))
        figure.tight_layout()
        plt.show()

    def _plotHistogram(self, rows, parameter):
        import matplotlib.pyplot as plt

        label, _, unit = next((item for item in HISTOGRAMS
                               if item[1] == parameter),
                              (parameter, parameter, ''))
        values = [value for value in (self._metric(row, parameter)
                                      for row in rows)
                  if value is not None]

        if not values:
            self.infoMessage('No CTF carries %s.' % parameter,
                             title='Info message').show()
            return

        bins = min(30, max(8, math.ceil(math.sqrt(len(values)))))
        title = ('%s (N=%d)' % (label + (' (%s)' % unit if unit else ''),
                                len(values)))
        figure, axis = plt.subplots(figsize=(7.0, 5.0))
        axis.hist(values, bins=bins, color='#3b82f6', edgecolor='white')
        axis.set_xlabel(label + (' (%s)' % unit if unit else ''))
        axis.set_ylabel('Count')
        axis.set_title(title)
        figure.tight_layout()
        plt.show()

    @staticmethod
    def _metric(row, parameter):
        """ One parameter of a CTF for a histogram: None when it is not
        there, and when a zero says "not measured" rather than a value. """
        if parameter == 'astigmatism':
            value = abs(row['defocusU'] - row['defocusV'])
        elif parameter == 'ratio':
            value = row['defocusRatio']

            if value is None and row['defocusV'] and row['defocusV'] > 0:
                value = row['defocusU'] / row['defocusV']
        else:
            value = row[parameter]

        if value is None:
            return None

        value = float(value)

        if not math.isfinite(value):
            return None

        if parameter == 'bfactor':
            return value if value >= 0 else None

        # A zero is the "not measured" of every other number of the run
        return value if value > 0 else None

    def _visualizeMicrograph(self, e=None):
        row = self._rowById(self.micrographId.get())

        if row is None:
            self.infoMessage(
                'No CTF with id %s in the output.' % self.micrographId.get(),
                title='Info message').show()

            return []

        views = []

        if row['micFile'] and os.path.exists(row['micFile']):
            views.append(ImageView(row['micFile']))

        if row['psdFile'] and os.path.exists(row['psdFile']):
            views.append(ImageView(row['psdFile']))

        if not views:
            self.infoMessage(
                'Neither the micrograph nor the PSD of %s is available.'
                % row['name'], title='Info message').show()

        return views

    def _visualizeRadial(self, e=None):
        row = self._rowById(self.micrographId.get())

        if row is None:
            self.infoMessage(
                'No CTF with id %s in the output.' % self.micrographId.get(),
                title='Info message').show()

            return []

        if row['failed'] or not row['psdFile']:
            self.infoMessage(
                'The PSD of %s is not available: the radial fit needs the '
                'run to have written it (writePsd).' % row['name'],
                title='Info message').show()

            return []

        avrot = readAvrot(self._avrotPath(row['psdFile']))

        if avrot is None:
            self.infoMessage('The 1D curve of %s could not be read (%s).'
                             % (row['name'], self._avrotPath(row['psdFile'])),
                             title='Info message').show()

            return []

        frequencies = np.asarray(avrot[0], dtype=np.float64)
        power = np.asarray(avrot[1], dtype=np.float64)

        if row['voltage'] is None:
            self.infoMessage(
                'The micrograph of %s carries no acquisition, and without a '
                'voltage the CTF cannot be predicted.' % row['name'],
                title='Info message').show()

            return []

        curve = radialCtfCurve(
            frequencies, row['defocusU'], row['defocusV'],
            row['defocusAngle'] or 0.0, row['phaseShift'] or 0.0,
            row['voltage'], (row['cs'] if row['cs'] is not None else 2.7) * 1.0e7,
            row['amplitudeContrast'] if row['amplitudeContrast'] is not None
            else 0.1,
            row['bfactor'] or 0.0)
        scale = scaleCtf2ToPower(power, curve * curve)

        self._plotRadial(row, frequencies, power, scale * curve * curve)

        return []

    def _plotRadial(self, row, frequencies, power, ctf2):
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(9.0, 5.5))
        axis.plot(frequencies, power, color='#ef4444', linewidth=1.5,
                  label='PSD (background subtracted)')
        axis.plot(frequencies, ctf2, color='#3b82f6', linewidth=1.5,
                  label='CTF$^2$ (model)')

        # The resolution limits of the estimation, marked on the axis
        limits = (('fit', row['resolution']),
                  ('envelope', row['envelopeResolution']),
                  ('astigmatism', row['astigmatismResolution']),
                  ('consensus', row['consensusResolution']))

        top = max(float(max(power)), float(max(ctf2))) if power.size else 1.0

        for label, resolution in limits:
            if resolution and resolution > 0:
                frequency = 1.0 / resolution

                # A limit finer than Nyquist has no place on this axis:
                # drawing it would stretch the figure into empty space
                if frequency <= frequencies[-1]:
                    axis.axvline(frequency, color='grey', linestyle='--',
                                 linewidth=1.0)
                    axis.text(frequency, top * 0.9, label,
                              rotation=90, fontsize=8, color='dimgray',
                              va='top', ha='right')

        axis.set_xlabel('Spatial frequency (1/A)')
        axis.set_ylabel('Power')
        # The data ends at Nyquist; a resolution limit finer than that (the
        # envelope often is) must not drag the axis into the empty half.
        axis.set_xlim(0.0, float(frequencies[-1]))
        # The avrot is a background subtracted residual: it oscillates around
        # zero where the CTF has no signal left, and both sides of that must
        # be seen - clamping the floor at zero would turn the noise into a
        # forest of one-sided spikes.
        axis.set_ylim(bottom=min(0.0, float(power.min())))
        axis.legend(fontsize=9, loc='upper right')
        axis.set_title('Radial fit - %s' % row['name'])
        figure.tight_layout()
        plt.show()
