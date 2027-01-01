# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * Unit of Bioinformatics (IIBO)
# * Centro de Biología Estructural "Eladio Viñuela Duque" (CIBER, CSIC)
# *
# * This file is part of Scipion:
# *      Copyright (C) 2026, 2027 Centre for Biological Computationing (CBC)
# *
# * Scipion is free software: you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation, either version 3 of the License, or
# * (at your option) any later version.
# *
# * Scipion is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with Scipion.  If not, see <https://www.gnu.org/licenses/>.
# *
# ******************************************************************************
""" CTF consensus: keep the micrographs whose CTF is trustworthy.

The idea is xmipp's ctf consensus: a CTF estimation measures every
micrograph it is given, good or bad, and the decision of which of those
measurements deserve to reach the reconstruction is a separate one. This
protocol reads a SetOfCTF - from hermes, from ctffind, from Gctf, from
xmipp - and splits it, with its micrographs, into an accepted and a
discarded pair of sets.

The criteria that decide, and their defaults, follow what a first pass
over any dataset should actually use:

* the defocus must lie in the range the acquisition was meant to have;
* the resolution of the fit must be good enough - and hermes reports three
  definitions of it, the resolution at which the Thon-ring fit collapses
  (avrot), the resolution at which the B-factor envelope has dropped to a
  tenth, and the resolution at which the astigmatism has averaged the rings
  away. All three are filtered by default, at 5 A;
* the astigmatism must be small *relative to the defocus*: a difference of
  1000 A at 5000 A defocus is a very different statement about the
  microscope than the same 1000 A at 20000 A. The criterion is therefore
  the ratio of the first CTF zeros along the two astigmatism axes, which
  is exactly that relative statement (the first zero sits at
  sqrt(1/defocus), so the ratio is close to sqrt(defocusU/defocusV));
  xmipp's ctfCritfirstZeroRatio, and its 0.9-1.1 acceptance, is the same
  idea.

The two criteria that only exist when the estimation produced them - the
CTF margin and the iceness - are off by default and read "if present":
from the hermes model fields, or from the _xmipp_ attributes when the
input was estimated by xmipp.

A second, independent estimation of the same micrographs can be asked for
(xmipp's consensus mode): every CTF is then compared with the second one,
and the micrographs whose two estimations diverge by 90 degrees of phase
before the minimum consensus resolution are discarded. Optionally the
defocus of the kept CTFs is the mean of the two estimations rather than
the primary's.

Like the rest of the plugin the protocol is streaming, and it works in
blocks: the CTFs that arrive are judged in batches, one step per batch,
and published as they are judged. The verdict of every CTF is a small json
next to the run, so a Continue judges only what is left.
"""
import json
import os

import numpy as np

from pyworkflow import BETA
from pyworkflow.object import Pointer, Set
from pyworkflow.protocol import ProtStreamingBase
from pyworkflow.protocol.constants import STEPS_PARALLEL, LEVEL_ADVANCED, \
    MODE_RESUME
import pyworkflow.protocol.params as params
from pyworkflow.utils import makePath
from pwem.objects import CTFModel, SetOfCTF, SetOfMicrographs
from pwem.protocols import ProtMicrographs

from ..lib.constants import DEFAULT_CTF_BATCH_SIZE
from ..lib.streaming_base import HermesStreamingBase

OUTPUT_CTF = 'outputCTF'
OUTPUT_MICS = 'outputMicrographs'
OUTPUT_CTF_DISCARDED = 'outputCTFDiscarded'
OUTPUT_MICS_DISCARDED = 'outputMicrographsDiscarded'

#: Where the per-CTF verdicts live, under the extra directory of the run.
CONSENSUS_DIR = 'consensus'
VERDICT_FILE_PATTERN = 'verdict_%06d.json'


def _critValue(ctfModel, *names):
    """ The first of the given attributes that the model carries, as a float.

    The hermes fields and the xmipp attributes are both consulted by the
    callers: a SetOfCTF can come from either estimation (or from ctffind,
    which has neither, and then the criterion is simply not applicable).
    """
    for name in names:
        value = getattr(ctfModel, name, None)

        if value is not None:
            try:
                return float(value.get() if hasattr(value, 'get') else value)
            except (TypeError, ValueError):
                return None
    return None


def _ctfOfModel(ctfModel, voltage=None, cs=None, ampContrast=None,
                pixelSize=None):
    """ The plugin's Ctf of a model, or None when there is no acquisition
    (voltage, sampling rate) or no pair of defoci to build it from. """
    if not (voltage and pixelSize):
        return None

    defocusU = ctfModel.getDefocusU()
    defocusV = ctfModel.getDefocusV()

    if not defocusU or not defocusV or defocusU <= 0.0 or defocusV <= 0.0:
        return None

    from ..lib.ctfcore import Ctf

    # Scipion keeps the EMX convention (U the larger, angle in
    # [0, 180)); the Ctf works in the ctffind one (azimuth in
    # [-90, 90)), which is the same direction 180 degrees around.
    angle = ctfModel.getDefocusAngle() or 0.0
    azimuth = angle if angle < 90.0 else angle - 180.0
    phaseShift = ctfModel.getPhaseShift() if ctfModel.hasPhaseShift() \
        else 0.0
    return Ctf(voltage, cs or 2.7, ampContrast or 0.1, defocusU, defocusV,
               azimuth, 100.0, 1.0, -1.0, pixelSize,
               float(phaseShift) * 3.141592653589793 / 180.0)


def firstZeroRatio(ctfModel, voltage=None, cs=None, ampContrast=None,
                   pixelSize=None):
    """ The ratio of the first CTF zeros along the two astigmatism axes.

    The first zero of a defocus D sits (before the Cs correction) at
    ``sqrt(1/(lambda*D))``, so the ratio of the two first zeros says how
    different the two defoci are *relative to their size* - which is what
    an astigmatism criterion must be: 1000 A of astigmatism at 5000 A of
    defocus moves the first zero by 10 %, the same 1000 A at 20000 A
    barely moves it.

    With the aberration terms the zero is not exactly that square root and
    the ratio is computed with the plugin's own Ctf; without a voltage or a
    sampling rate to build it, the square root itself is the answer (the
    Cs correction shifts the zero, but almost equally for both axes, so it
    barely moves the ratio). Returns None when there is no pair of defoci
    to compare.
    """
    defocusU = ctfModel.getDefocusU()
    defocusV = ctfModel.getDefocusV()

    if not defocusU or not defocusV or defocusU <= 0.0 or defocusV <= 0.0:
        return None

    ctf = _ctfOfModel(ctfModel, voltage, cs, ampContrast, pixelSize)

    if ctf is not None:
        zeroU = float(ctf.return_squared_spatial_frequency_of_a_zero(
            1, ctf.astigmatism_azimuth))
        zeroV = float(ctf.return_squared_spatial_frequency_of_a_zero(
            1, ctf.astigmatism_azimuth + 1.5707963267948966))

        if zeroU > 0.0 and zeroV > 0.0:
            # The larger defocus (U) has the *smaller* first zero, so the
            # ratio of V over U is >= 1: one number to threshold.
            return (zeroV / zeroU) ** 0.5

    return (defocusU / defocusV) ** 0.5


def consensusResolution(ctfModel, consensusCtf, voltage=None, cs=None,
                        ampContrast=None, pixelSize=None):
    """ The resolution at which the two estimations of the same micrograph
    diverge by 90 degrees of phase (xmipp's consensus resolution).

    None when the acquisition is not there to build the two CTFs from.
    """
    ctf1 = _ctfOfModel(ctfModel, voltage, cs, ampContrast, pixelSize)
    ctf2 = _ctfOfModel(consensusCtf, voltage, cs, ampContrast, pixelSize)

    if ctf1 is None or ctf2 is None:
        return None

    from ..lib.ctfcore import consensus_resolution_angstroms

    return consensus_resolution_angstroms(ctf1, ctf2)


def average_angle(angle1, angle2):
    """ The circular mean of two angles in degrees, xmipp's
    ``averageAngles``: the mean of the phasors of the *doubled* angles, in
    degrees, divided by two - the astigmatism angle (and the phase shift,
    which is what this is used for besides) being a quantity mod 180 or
    360, so the mean must wrap, not subtract. """
    phasors = 0.5 * (np.exp(1j * np.radians(angle1 * 2))
                     + np.exp(1j * np.radians(angle2 * 2)))
    return float(np.degrees(np.angle(phasors))) / 2.0


def average_defoci(ctf1, ctf2):
    """ The defocus pair and astigmatism angle averaged between the two
    estimations of a micrograph (xmipp's averageDefocus): the defoci are
    ordinary means, the angle the circular one. """
    defocusU = 0.5 * (ctf1.getDefocusU() + ctf2.getDefocusU())
    defocusV = 0.5 * (ctf1.getDefocusV() + ctf2.getDefocusV())
    angle = average_angle(ctf1.getDefocusAngle(), ctf2.getDefocusAngle())
    return defocusU, defocusV, angle


def astigmatismResolutionLimit(ctfModel, voltage=None):
    """ The resolution at which the astigmatism has averaged the rings away.

    The azimuthal average of the CTF is ``-sin(a) * J0(b)`` with
    ``b = pi*lambda*deltaD*s^2``: the astigmatism multiplies the whole ring
    pattern by ``J0``, and the first frequency at which that factor falls
    to a tenth is ``sqrt(pi*lambda*deltaD/2.22)`` - a pure function of the
    defocus difference, which is why it says something the first zero
    ratio (a relative statement) does not.

    The hermes model carries the number; for an estimation that does not
    (ctffind, Gctf) it is computed here from the defocus pair, since all
    it needs is the difference and a wavelength. Returns None when neither
    is possible.
    """
    value = _critValue(ctfModel, '_astigmatismResolution')

    if value is not None and value > 0.0:
        return value

    defocusU = ctfModel.getDefocusU()
    defocusV = ctfModel.getDefocusV()

    if voltage and defocusU and defocusV:
        from ..lib.ctfcore import (astigmatism_resolution_angstroms,
                                   wavelength_angstroms)

        return astigmatism_resolution_angstroms(
            abs(defocusU - defocusV), wavelength_angstroms(voltage))

    # A stored 0 with no pair to recompute from: a circular defocus, or a
    # model that was never estimated - the judge lets both through.
    return value


def judge_ctf(ctfModel, defocusRange=None, resolution=None,
              envelopeResolution=None, astigmatismResolution=None,
              maxFirstZeroRatio=None, margin=None, iceness=None,
              consensusCtf=None, minConsensusResolution=None,
              voltage=None, cs=None, ampContrast=None, pixelSize=None):
    """ Why this CTF does not deserve to pass, as a list of (criterion,
    message) - empty when it does.

    A threshold of None means the criterion is off. A criterion whose
    number the model does not carry (a ctffind CTF has no iciness, a set
    without a B-factor has no envelope resolution) passes: absence is not
    evidence of guilt, as it is in the xmipp consensus. The one
    exception is the consensus with a second estimation: there, the second
    estimation was asked for, so a micrograph it does not cover is a
    micrograph with no consensus.
    """
    reasons = []
    defocusU = ctfModel.getDefocusU()
    defocusV = ctfModel.getDefocusV()

    if defocusU is None or defocusV is None:
        reasons.append(('defocus', 'the CTF carries no defocus'))
        return reasons

    if defocusRange is not None:
        low, high = defocusRange

        if not (low <= defocusV and defocusU <= high):
            reasons.append(('defocus', 'defocus %.0f/%.0f A outside [%.0f, '
                                       '%.0f]' % (defocusU, defocusV,
                                                   low, high)))

    if resolution is not None:
        value = ctfModel.getResolution()

        if value is not None and value > 0.0 and value > resolution:
            reasons.append(('resolution', 'resolution %.2f A worse than '
                                          '%.2f A' % (value, resolution)))

    if envelopeResolution is not None:
        value = _critValue(ctfModel, '_envelopeResolution')

        # 0 means "no decay to speak of", which is the good case; a small
        # number is a good resolution, so the one that is discarded is the
        # envelope that collapses *before* the threshold.
        if value is not None and value > 0.0 and value > envelopeResolution:
            reasons.append(('envelopeResolution',
                            'the B-factor envelope is down to a tenth at '
                            '%.2f A, worse than the %.2f A allowed'
                            % (value, envelopeResolution)))

    if astigmatismResolution is not None:
        value = astigmatismResolutionLimit(ctfModel, voltage)

        # 0 means a circular defocus: the astigmatism limits nothing.
        if value is not None and value > 0.0 and value > astigmatismResolution:
            reasons.append(('astigmatismResolution',
                            'the astigmatism alone averages the rings away '
                            'at %.2f A, worse than the %.2f A allowed'
                            % (value, astigmatismResolution)))

    if maxFirstZeroRatio is not None:
        ratio = firstZeroRatio(ctfModel, voltage, cs, ampContrast, pixelSize)

        if ratio is not None and ratio > maxFirstZeroRatio:
            reasons.append(('firstZeroRatio',
                            'the first zero moves %.1f%% between the '
                            'astigmatism axes, more than the %.1f%% '
                            'allowed' % (100.0 * (ratio - 1.0),
                                         100.0 * (maxFirstZeroRatio - 1.0))))

    if margin is not None:
        value = _critValue(ctfModel, '_ctfMargin', '_xmipp_ctfCritCtfMargin')

        # A margin of 0 or less is the estimation's "not measured".
        if value is not None and value > 0.0 and value < margin:
            reasons.append(('margin', 'CTF margin %.2f below %.2f'
                            % (value, margin)))

    if iceness is not None:
        value = _critValue(ctfModel, '_iciness', '_xmipp_ctfCritIceness')

        if value is not None and value > 0.0 and value > iceness:
            reasons.append(('iceness', 'iciness %.3f above %.3f'
                            % (value, iceness)))

    if minConsensusResolution is not None:
        # A small consensus resolution means the two estimations agree
        # down to fine resolution; the micrograph is kept while that
        # agreement reaches the minimum asked.
        if consensusCtf is None:
            reasons.append(('consensus', 'the secondary estimation does '
                                          'not cover this micrograph'))
        else:
            value = consensusResolution(ctfModel, consensusCtf, voltage,
                                        cs, ampContrast, pixelSize)

            if value is None:
                reasons.append(('consensus', 'the consensus resolution '
                                              'could not be computed'))
            elif value > minConsensusResolution:
                reasons.append(('consensus',
                                'the two estimations differ by 90 degrees '
                                'already at %.2f A, the minimum consensus '
                                'resolution is %.2f A'
                                % (value, minConsensusResolution)))

    return reasons


class HermesProtCtfConsensus(HermesStreamingBase, ProtStreamingBase,
                             ProtMicrographs):
    """ Split a SetOfCTF (and its micrographs) into accepted and discarded,
    as the CTFs arrive. """
    _label = 'hermes - ctf consensus'
    _devStatus = BETA
    _possibleOutputs = {OUTPUT_CTF: SetOfCTF,
                        OUTPUT_MICS: SetOfMicrographs,
                        OUTPUT_CTF_DISCARDED: SetOfCTF,
                        OUTPUT_MICS_DISCARDED: SetOfMicrographs}
    stepsExecutionMode = STEPS_PARALLEL

    def __init__(self, **kwargs):
        ProtStreamingBase.__init__(self, **kwargs)
        # Runtime state; everything that must survive a Continue is in the
        # verdict json files and in the output sets, and is rebuilt from
        # there by _initialize.
        self.insertedIds = set()
        self.decidedIds = set()
        self.publishedIds = set()
        self.failedIds = set()
        self.verdicts = {}
        self._discoveryDone = False
        self._lastInputId = 0
        self.streamClosed = False
        self.finished = False
        self.inputSize = 0
        self.decidedCount = 0
        self.discardedCount = 0
        self._lastOutstanding = None
        # The consensus with a second estimation: whether one was asked
        # for (decided once by _initialize, so the streaming loop cannot
        # change its mind mid-run), the matches by micrograph name, whether
        # the second set is closed, its watermark, and the CTFs that are
        # waiting for their match to arrive.
        self._consensusOn = False
        self._secondaryByMic = {}
        self._secondaryClosed = True
        self._lastSecondaryId = 0
        self.waitingMatch = set()

    # ------------------------------ FORM ------------------------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputCTF', params.PointerParam, important=True,
                      pointerClass='SetOfCTF',
                      label='Input CTF',
                      help='The CTF estimations to judge. They may come '
                           'from any protocol - hermes, ctffind, Gctf, '
                           'xmipp - and they may still be arriving: this '
                           'protocol is streaming.')
        form.addParam('batchSize', params.IntParam,
                      default=DEFAULT_CTF_BATCH_SIZE,
                      validators=[params.Positive],
                      expertLevel=LEVEL_ADVANCED,
                      label='CTFs per batch',
                      help='CTFs judged in one step. Judging is cheap, so '
                           'this only sets how often the verdicts are '
                           'published.')

        form.addSection(label='Criteria')
        form.addParam('useDefocus', params.BooleanParam, default=True,
                      label='Discard defocus out of range?',
                      help='Micrographs whose estimated defocus falls '
                           'outside the range below are discarded: they '
                           'are either a wrong fit or an acquisition '
                           'outside what the analysis planned.')
        line = form.addLine('Defocus range (A)', condition='useDefocus',
                            help='Minimum and maximum defocus accepted, '
                                 'in Angstroms.')
        line.addParam('minDefocus', params.FloatParam, default=4000.0,
                      label='Min')
        line.addParam('maxDefocus', params.FloatParam, default=40000.0,
                      label='Max')

        form.addParam('useResolution', params.BooleanParam, default=True,
                      label='Discard bad resolution?',
                      help='The resolution at which the Thon-ring fit '
                           'collapses (the avrot resolution of ctffind, '
                           'the _resolution of the model). A CTF whose '
                           'rings stop being explained early is a CTF the '
                           'estimation did not really measure.')
        form.addParam('resolution', params.FloatParam, default=5.0,
                      condition='useResolution',
                      label='Resolution (A)',
                      help='Worst resolution accepted, in Angstroms; a '
                           'CTF measured worse than this is discarded. A '
                           'model without a resolution passes.')

        form.addParam('useEnvelopeResolution', params.BooleanParam,
                      default=True,
                      label='Discard bad envelope resolution?',
                      help='The second definition of the resolution: the '
                           'resolution at which the B-factor envelope of '
                           'the CTF has dropped to a tenth of its height '
                           '(the _envelopeResolution of the hermes '
                           'model). It says something the avrot number '
                           'does not: that the *micrograph* has damped '
                           'the information away, whatever the fit '
                           'managed to find.')
        form.addParam('envelopeResolution', params.FloatParam, default=5.0,
                      condition='useEnvelopeResolution',
                      label='Envelope resolution (A)',
                      help='The envelope must still hold a tenth of its '
                           'height at least up to this resolution (in '
                           'Angstroms). Models without a B-factor (no '
                           'decay, resolution 0) and estimations that do '
                           'not compute it at all pass.')

        form.addParam('useAstigmatismResolution', params.BooleanParam,
                      default=True,
                      label='Discard bad astigmatism resolution?',
                      help='The third definition of the resolution: the '
                           'resolution at which the astigmatism itself has '
                           'averaged the Thon rings down to a tenth (the '
                           '_astigmatismResolution of the hermes model, '
                           'sqrt(pi*lambda*deltaD/2.22)). Unlike the first '
                           'zero ratio, which asks how big the astigmatism '
                           'is *relative to the defocus*, this asks what it '
                           'costs in resolution, and the answer depends '
                           'only on the defocus difference: 1000 A of '
                           'astigmatism limits every micrograph to about '
                           '5.3 A at 300 kV, at 5000 A of defocus or at '
                           '20000 A. The two criteria are complementary: '
                           'at high defocus the ratio is lenient and this '
                           'is not, at low defocus the other way round.')
        form.addParam('astigmatismResolution', params.FloatParam,
                      default=5.0, condition='useAstigmatismResolution',
                      label='Astigmatism resolution (A)',
                      help='Worst resolution accepted. A circular defocus '
                           '(no limit, 0) and a model that carries neither '
                           'the number nor a defocus pair to compute it '
                           'from pass.')

        form.addParam('useFirstZeroRatio', params.BooleanParam, default=True,
                      label='Discard relative astigmatism?',
                      help='Instead of an absolute astigmatism in '
                           'Angstroms - which means one thing at 5000 A '
                           'of defocus and another at 20000 A - the '
                           'criterion here is the ratio of the first CTF '
                           'zero along the two astigmatism axes, the same '
                           'relative statement xmipp\'s '
                           'ctfCritfirstZeroRatio makes.')
        form.addParam('maxFirstZeroRatio', params.FloatParam, default=1.1,
                      condition='useFirstZeroRatio',
                      validators=[params.Positive],
                      label='Maximum first zero ratio',
                      help='How much the first zero may move between the '
                           'two axes: 1.1 accepts a 10 % move (about the '
                           'xmipp 0.9-1.1 band). A CTF without a defocus '
                           'pair is discarded by the defocus criterion '
                           'before this one is reached.')

        form.addParam('useMargin', params.BooleanParam, default=False,
                      label='Discard bad CTF margin?',
                      help='The margin between the Thon rings and the '
                           'noise floor at the high resolution (xmipp\'s '
                           'ctfCritCtfMargin). Only applies when the '
                           'estimation computed it - hermes and xmipp do, '
                           'ctffind and Gctf do not.')
        form.addParam('ctfMargin', params.FloatParam, default=1.5,
                      condition='useMargin',
                      label='Minimum CTF margin',
                      help='The margin a CTF must reach to be kept.')

        form.addParam('useIceness', params.BooleanParam, default=False,
                      label='Discard icy micrographs?',
                      help='The 4.0-3.6 over 4.4-4.0 A energy ratio of '
                           'the power spectrum (xmipp\'s iceness): above '
                           '1 the crystal of the ice refuses to decay '
                           'with the resolution. Only applies when the '
                           'estimation computed it.')
        form.addParam('critIceness', params.FloatParam, default=1.03,
                      condition='useIceness',
                      label='Maximum iceness',
                      help='The ratio a micrograph is kept below (xmipp '
                           'rejects its own at 1.03).')

        form.addSection(label='Consensus with a second estimation')
        form.addParam('calculateConsensus', params.BooleanParam,
                      default=False,
                      label='Compare with a second CTF estimation?',
                      help='Compare every CTF with a second, independent '
                           'estimation of the same micrograph (another '
                           'pass of this protocol, Gctf, ctffind, xmipp...). '
                           'The two are consistent while their phases stay '
                           'closer than 90 degrees, and the micrographs '
                           'whose two CTFs diverge before the minimum '
                           'consensus resolution are discarded: two '
                           'independent estimates that disagree early are '
                           'a CTF that was not really measured. The '
                           'secondary set may still be arriving: a CTF is '
                           'judged when its match has arrived, or when the '
                           'secondary set is closed (and the micrograph '
                           'discarded for the missing consensus).')
        form.addParam('inputCTF2', params.PointerParam,
                      pointerClass='SetOfCTF',
                      condition='calculateConsensus',
                      label='Secondary CTF',
                      help='The second CTF estimation, of the same '
                           'micrographs as the input. Matched by micrograph '
                           'file name.')
        form.addParam('minConsensusResolution', params.FloatParam,
                      default=5.0, condition='calculateConsensus',
                      label='Minimum consensus resolution (A)',
                      help='The two estimations must agree down to at '
                           'least this resolution (the resolution at which '
                           'their phases differ by 90 degrees). A CTF '
                           'whose consensus resolution is worse than this '
                           'is discarded.')
        form.addParam('averageDefocus', params.BooleanParam, default=False,
                      condition='calculateConsensus',
                      label='Average the defocus of the two?',
                      help='If *Yes*, the defocus of the kept CTFs is the '
                           'mean of the two estimations - the defoci '
                           'averaged, the astigmatism angle with the '
                           'circular mean, and the phase shift when both '
                           'carry one. If *No*, the defocus of the primary '
                           'estimation is kept and the secondary one is '
                           'only a validation reference.')

        self._defineStreamingParams(form)

        # The streaming generator and the executor each hold a thread of
        # their own for the whole run.
        form.addParallelSection(threads=3, mpi=0)

    def _validate(self):
        errors = []

        if self.numberOfThreads.get() < 3:
            errors.append('Please assign at least 3 Scipion threads (in '
                          'the Parallelization section): one is held by '
                          'the streaming generator and another by the '
                          'executor, the rest judge CTFs.')
        if self.useDefocus.get() and \
                self.minDefocus.get() >= self.maxDefocus.get():
            errors.append('The defocus range is empty.')
        if self.useResolution.get() and self.resolution.get() <= 0.0:
            errors.append('The resolution threshold must be positive.')
        if self.useEnvelopeResolution.get() and \
                self.envelopeResolution.get() <= 0.0:
            errors.append('The envelope resolution threshold must be '
                          'positive.')
        if self.useAstigmatismResolution.get() and \
                self.astigmatismResolution.get() <= 0.0:
            errors.append('The astigmatism resolution threshold must be '
                          'positive.')
        if self.useFirstZeroRatio.get() and self.maxFirstZeroRatio.get() < 1:
            errors.append('The first zero ratio is >= 1 by construction; '
                          'a maximum below 1 would discard everything.')
        if self.calculateConsensus.get():
            if self.inputCTF2.get() is None:
                errors.append('The consensus with a second estimation '
                              'needs the secondary CTF set.')
            elif self.minConsensusResolution.get() <= 0.0:
                errors.append('The minimum consensus resolution must be '
                              'positive.')

        return errors

    # ------------------------------ STEPS -----------------------------------
    def stepsGeneratorStep(self):
        """ The streaming loop: discover CTFs, judge them in batches, and
        leave only when every CTF that arrived has a published verdict. """
        self._initialize()

        while True:
            if self._streamingMustStop():
                break

            self._refreshSecondary()
            ready, self.waitingMatch = self._splitForConsensus(
                self._discoverNewIds())

            if ready:
                self._insertBatchSteps(ready)

            if self.finished:
                break

            # The waiting ones are inside insertedIds (discovery counts
            # everything that arrived), so they are subtracted from the
            # first term to keep the three of them honest.
            outstanding = (len(self.insertedIds) - len(self.decidedIds)
                           - len(self.failedIds) - len(self.waitingMatch),
                           len(self.decidedIds) - len(self.publishedIds),
                           len(self.waitingMatch))

            if outstanding != self._lastOutstanding:
                self._lastOutstanding = outstanding
                self.info('Waiting: %d CTF(s) being judged, %d waiting to '
                          'be published, %d waiting for their match in '
                          'the secondary set.' % outstanding)

            if self._streamingTerminal():
                self._streamingSleepOnClosed()
            else:
                self._streamingSleepOnWait()

        self._insertFunctionStep(self.closeOutputStep, prerequisites=[],
                                 needsGPU=False)
        self.updateSteps()

    def consensusStep(self, ctfIds):
        """ Judge one batch: the verdict of each CTF becomes a json. """
        pending = [ctfId for ctfId in ctfIds
                   if not os.path.exists(self._getVerdictPath(ctfId))]

        if not pending:
            self.info('Skipping batch of %d CTF(s), already judged.'
                      % len(ctfIds))
            return

        with self._lock:
            ctfSet = self._openInputSet()

            for ctfId in pending:
                # A clone, because a set hands back one and the same object
                # over and over, filled with the next row each time.
                ctfModel = ctfSet.getItem('id', ctfId)
                ctfModel = ctfModel.clone() if ctfModel is not None else None

                if ctfModel is None:
                    self._writeVerdict(ctfId, {
                        'id': int(ctfId), 'error': 'the CTF is no longer '
                        'in the input set'})
                    continue

                mic = ctfModel.getMicrograph()
                micName = os.path.basename(mic.getFileName()) \
                    if mic is not None and mic.getFileName() else ''
                inConsensus = (self.calculateConsensus.get()
                               and self.inputCTF2.get() is not None)
                consensusCtf = self._secondaryByMic.get(micName) \
                    if inConsensus else None
                reasons = judge_ctf(
                    ctfModel,
                    defocusRange=(self.minDefocus.get(),
                                  self.maxDefocus.get())
                    if self.useDefocus.get() else None,
                    resolution=self.resolution.get()
                    if self.useResolution.get() else None,
                    envelopeResolution=self.envelopeResolution.get()
                    if self.useEnvelopeResolution.get() else None,
                    astigmatismResolution=self.astigmatismResolution.get()
                    if self.useAstigmatismResolution.get() else None,
                    maxFirstZeroRatio=self.maxFirstZeroRatio.get()
                    if self.useFirstZeroRatio.get() else None,
                    margin=self.ctfMargin.get() if self.useMargin.get()
                    else None,
                    iceness=self.critIceness.get() if self.useIceness.get()
                    else None,
                    consensusCtf=consensusCtf,
                    minConsensusResolution=self.minConsensusResolution.get()
                    if inConsensus else None,
                    voltage=self.voltage, cs=self.sphericalAberration,
                    ampContrast=self.ampContrast,
                    pixelSize=self.samplingRate)

                # The resolution at which the two estimations diverge, for
                # the output to carry: the verdict is the only place both
                # models are in hand.  9999 is the not-computable sentinel
                # (the xmipp one), the only infinity the json may hold.
                # The same goes for the averaged defocus - it is computed
                # here and applied when the verdict is published, so a
                # Continue averages from the json and never needs the
                # secondary set again.
                consensusRes = None
                averaged = None
                averagedPhaseShift = None

                if inConsensus and consensusCtf is not None:
                    consensusRes = consensusResolution(
                        ctfModel, consensusCtf, self.voltage,
                        self.sphericalAberration, self.ampContrast,
                        self.samplingRate)

                    if consensusRes is not None:
                        consensusRes = float(consensusRes)

                        if consensusRes == float('inf'):
                            consensusRes = 9999.0

                    if self.averageDefocus.get():
                        averaged = list(average_defoci(ctfModel,
                                                       consensusCtf))

                        if ctfModel.hasPhaseShift() and \
                                consensusCtf.hasPhaseShift():
                            averagedPhaseShift = average_angle(
                                ctfModel.getPhaseShift(),
                                consensusCtf.getPhaseShift())

                self._writeVerdict(ctfId, {
                    'id': int(ctfId),
                    'name': micName,
                    'accepted': not reasons,
                    'reasons': [[criterion, message]
                                for criterion, message in reasons],
                    'consensusResolution': consensusRes,
                    'averageDefocus': averaged,
                    'averagePhaseShift': averagedPhaseShift,
                })

    def closeOutputStep(self):
        """ Last step: close the four outputs. """
        with self._lock:
            self._collectResults()

            for outputName in self._possibleOutputs:
                outputSet = getattr(self, outputName, None)

                if outputSet is not None:
                    outputSet.setStreamState(Set.STREAM_CLOSED)
                    outputSet.write()
                    self._store(outputSet)

        if self.insertedIds and not self.decidedCount:
            raise Exception('Not a single CTF could be judged, see the '
                            'errors above. Continue judges them again.')

        self.info('Judged %d CTF(s): %d accepted, %d discarded.'
                  % (self.decidedCount,
                     self.decidedCount - self.discardedCount,
                     self.discardedCount))

    # ---------------------------- STREAMING ---------------------------------
    def _stepsCheck(self):
        """ The only place the outputs are written, under the lock: the
        batches may finish out of order and the generator is reading the
        same input. """
        super()._stepsCheck()

        with self._lock:
            self._collectResults()
            self._updateFinishedState()

    def _initialize(self):
        """ What the criteria need from the input, and what a previous run
        already decided on Continue. """
        makePath(self._getConsensusPath())

        ctfSet = self.inputCTF.get()
        micSet = ctfSet.getMicrographs()
        acquisition = micSet.getAcquisition() if micSet is not None else None
        self.samplingRate = micSet.getSamplingRate() if micSet is not None \
            else None
        self.voltage = acquisition.getVoltage() if acquisition is not None \
            else None
        self.sphericalAberration = \
            acquisition.getSphericalAberration() \
            if acquisition is not None else None
        self.ampContrast = acquisition.getAmplitudeContrast() \
            if acquisition is not None else None

        # Whether a second estimation was asked for is decided once, here,
        # in the generator thread: the steps and the summary consult the
        # pointer themselves, but the streaming loop must not change its
        # mind about waiting for a second set in the middle of a run.
        self._consensusOn = bool(self.calculateConsensus.get()
                                 and self.inputCTF2.get() is not None)
        # Until the first refresh says otherwise, an open secondary set is
        # an open one: nothing may be judged as unmatched yet.
        self._secondaryClosed = not self._consensusOn

        runMode = getattr(self, '_originalRunMode', None) or self.getRunMode()

        if runMode == MODE_RESUME:
            self._restoreState()

    def _openInputSet(self):
        return self._loadLogicalSet(self.inputCTF)

    def _discoverNewIds(self):
        """ CTF ids of the input set that no step has been created for -
        the watermark query of the estimation protocol, over the CTF set. """
        with self._lock:
            if self._discoveryDone:
                return []

            ctfSet = self._openInputSet()
            producerClosed = ctfSet.isStreamClosed()

            newIds, self._lastInputId = self._discoverIdsAfter(
                ctfSet, self._lastInputId)
            newIds, terminalConsistent = self._reconcileClosedStreamIds(
                ctfSet, newIds, self.insertedIds, producerClosed)
            newIds = [ctfId for ctfId in newIds
                      if ctfId not in self.insertedIds]
            self.inputSize = ctfSet.getSize()
            self.insertedIds.update(newIds)

            if producerClosed and terminalConsistent:
                self._discoveryDone = True

            self.streamClosed = producerClosed and terminalConsistent

            return newIds

    def _refreshSecondary(self):
        """ Read the secondary set up to its watermark: the new matches by
        micrograph name, and whether it has closed. A no-op, with the
        secondary considered closed, when no second estimation was asked
        for. """
        with self._lock:
            if not self._consensusOn:
                self._secondaryClosed = True

                return

            secondarySet = self._loadLogicalSet(self.inputCTF2)
            newIds, self._lastSecondaryId = self._discoverIdsAfter(
                secondarySet, self._lastSecondaryId)

            # Clones: a set hands back one and the same object over and
            # over, and these have to outlive the loop.
            for ctfModel in self._loadLogicalSetItemsByIds(secondarySet,
                                                           newIds):
                mic = ctfModel.getMicrograph()

                if mic is None or not mic.getFileName():
                    continue

                self._secondaryByMic[os.path.basename(mic.getFileName())] = \
                    ctfModel

            self._secondaryClosed = secondarySet.isStreamClosed()

    def _splitForConsensus(self, newIds):
        """ Which of the newly discovered CTFs can be judged now, and which
        wait for a match in the secondary set that may still be arriving.

        A CTF is ready when its micrograph has been estimated by the
        secondary protocol too - or when the secondary set is closed, for
        then nobody is coming to match the rest, and they are judged as
        they are (the consensus criterion discards the ones left without a
        second estimation, as xmipp does). """
        if not self._consensusOn:
            return list(newIds), set()

        candidates = sorted(self.waitingMatch | set(newIds))

        if not candidates:
            return [], set()

        if self._secondaryClosed:
            return candidates, set()

        ready, waiting = [], set()

        with self._lock:
            ctfSet = self._openInputSet()

            for ctfId in candidates:
                try:
                    ctfModel = ctfSet.getItem('id', ctfId)
                except (KeyError, UnboundLocalError):
                    ctfModel = None

                mic = ctfModel.getMicrograph() if ctfModel is not None \
                    else None
                micName = os.path.basename(mic.getFileName()) \
                    if mic is not None and mic.getFileName() else ''

                # A CTF without a micrograph to match by is judged now:
                # there is nothing to wait for, and the judge has plenty
                # else to say about it.
                if not micName or micName in self._secondaryByMic:
                    ready.append(ctfId)
                else:
                    waiting.add(ctfId)

        return ready, waiting

    def _streamingTerminal(self):
        """ Nothing new can arrive any more: the input is closed and
        accounted for, and so is the secondary set when one was asked for.
        Until then the loop waits on the streaming interval, however quiet
        the input has become. """
        return bool(self.streamClosed
                    and (not self._consensusOn or self._secondaryClosed))

    def _insertBatchSteps(self, newIds):
        """ One judged batch per step, chained: judging is cheap and in
        this process, and one step per block is what makes the progress of
        the run readable in the step list. """
        batchSize = max(1, self.batchSize.get())
        previous = getattr(self, '_lastBatchStepId', None)

        for start in range(0, len(newIds), batchSize):
            batch = sorted(newIds[start:start + batchSize])
            previous = self._insertFunctionStep(
                self.consensusStep, batch,
                prerequisites=[previous] if previous else [],
                needsGPU=False)

        self._lastBatchStepId = previous
        self.info('Inserted %d batch step(s) for %d new CTF(s).'
                  % (int(-(-len(newIds) // batchSize)), len(newIds)))

    def _collectResults(self):
        """ Publish every judged CTF that is not published yet, into the
        accepted or the discarded pair. """
        # Everything inserted that has no verdict published yet - decided
        # or not: after a Continue the decided ones are exactly the
        # verdicts that were written but never made it to an output, and
        # they are published from the very same json.
        ready = [ctfId for ctfId in sorted(self.insertedIds)
                 if ctfId not in self.failedIds
                 and ctfId not in self.publishedIds]

        if not ready:
            return

        ctfSet = self._openInputSet()
        accepted = []
        discarded = []

        for ctfId in ready:
            path = self._getVerdictPath(ctfId)

            if not os.path.exists(path):
                continue

            verdict = self._readVerdict(ctfId)

            if verdict is None or verdict.get('error'):
                self.failedIds.add(ctfId)
                self.error('The CTF %d could not be judged: %s'
                           % (ctfId, (verdict or {}).get('error',
                                                         'unreadable verdict')))
                continue

            ctfModel = ctfSet.getItem('id', ctfId)

            if ctfModel is None:
                self.failedIds.add(ctfId)
                self.error('CTF %d is no longer in the input set; it '
                           'cannot be published.' % ctfId)
                continue

            ctfModel = ctfModel.clone()
            mic = ctfModel.getMicrograph()
            mic = mic.clone() if mic is not None else None

            if mic is None:
                self.failedIds.add(ctfId)
                self.error('CTF %d does not point at a micrograph; the '
                           'micrograph sets cannot be written.' % ctfId)
                continue

            # What the judgement computed while both estimations were in
            # hand: the resolution of their agreement, and - when that was
            # asked for - the defocus averaged between the two, which
            # replaces the primary's in the output (xmipp's
            # averageDefocus).
            consensusRes = verdict.get('consensusResolution')

            if consensusRes is not None and \
                    hasattr(ctfModel, 'setConsensusResolution'):
                ctfModel.setConsensusResolution(consensusRes)

            averaged = verdict.get('averageDefocus')

            if averaged:
                ctfModel.setStandardDefocus(*averaged)

                if verdict.get('averagePhaseShift') is not None:
                    ctfModel.setPhaseShift(verdict['averagePhaseShift'])

            self.decidedIds.add(ctfId)
            self.verdicts[ctfId] = verdict

            if verdict['accepted']:
                accepted.append((ctfModel, mic))
            else:
                # The discarded items say why they were discarded, and
                # they are disabled: xmipp's convention, and the CTF
                # viewer shows them greyed.
                ctfModel.setEnabled(False)
                mic.setEnabled(False)
                ctfModel.setObjComment('hermes consensus: %s'
                                       % '; '.join(message
                                                  for _, message
                                                  in verdict['reasons']))
                discarded.append((ctfModel, mic))

        if accepted:
            self._publish(OUTPUT_CTF, OUTPUT_MICS, accepted)

        if discarded:
            self._publish(OUTPUT_CTF_DISCARDED, OUTPUT_MICS_DISCARDED,
                          discarded)

        published = len(accepted) + len(discarded)

        if published:
            self.publishedIds.update(ctfId for ctfId in ready
                                     if ctfId in self.decidedIds)

        self.decidedCount = len(self.decidedIds)
        self.discardedCount = sum(1 for ctfId in self.decidedIds
                                  if not self.verdicts[ctfId]['accepted'])

    def _publish(self, ctfName, micName, pairs):
        """ Append the CTFs and their micrographs to their output sets. """
        self._appendOutputStream(ctfName, [ctf for ctf, _ in pairs],
                                 self.inputCTF)
        self._appendOutputStream(micName, [mic for _, mic in pairs],
                                 self.inputCTF.get().getMicrographs())

    def _updateFinishedState(self):
        # The CTFs still waiting for their match in the secondary set are
        # in insertedIds without a verdict, so the count comparison alone
        # already keeps the run open while they wait; the terminal check
        # adds that the secondary set must have closed too.
        handled = len(self.decidedIds) + len(self.failedIds)
        wasFinished = self.finished
        self.finished = bool(self._streamingTerminal()
                             and handled >= len(self.insertedIds)
                             and len(self.publishedIds)
                             >= len(self.decidedIds))

        if self.finished and not wasFinished:
            self.info('All %d input CTF(s) judged: %d accepted, %d '
                      'discarded, %d could not be judged.'
                      % (len(self.insertedIds),
                         self.decidedCount - self.discardedCount,
                         self.discardedCount, len(self.failedIds)))

    def _restoreState(self):
        """ Take back the verdicts of a previous run: the json files say
        what was decided, the output sets who was published. """
        for fileName in os.listdir(self._getConsensusPath()) \
                if os.path.isdir(self._getConsensusPath()) else []:
            if not fileName.startswith('verdict_') \
                    or not fileName.endswith('.json'):
                continue

            ctfId = int(fileName[len('verdict_'):-len('.json')])
            verdict = self._readVerdict(ctfId)

            if verdict is None or verdict.get('error'):
                self.warning('CTF %d had an unreadable verdict in the '
                             'previous run; it will be judged again.'
                             % ctfId)

                try:
                    os.remove(self._getVerdictPath(ctfId))
                except OSError:
                    self.failedIds.add(ctfId)
                continue

            self.verdicts[ctfId] = verdict
            self.decidedIds.add(ctfId)

        # The CTF outputs only: they carry the CTF ids of the input, while
        # the micrograph outputs carry the micrograph ids, another id
        # space.
        for outputName in (OUTPUT_CTF, OUTPUT_CTF_DISCARDED):
            self.publishedIds |= self._getPersistedOutputIds(
                outputName, SetOfCTF,
                self._getPath(self._outputFileName(outputName)))

        self.decidedIds |= self.publishedIds & self.insertedIds
        self.insertedIds = self.decidedIds | self.failedIds
        self.decidedCount = len(self.decidedIds)
        self.discardedCount = sum(1 for ctfId in self.decidedIds
                                  if not self.verdicts[ctfId]['accepted'])

        if self.insertedIds:
            self.info('Resuming: %d CTF(s) already judged, %d published.'
                      % (len(self.decidedIds), len(self.publishedIds)))

    def _hasActiveStreamingWork(self):
        deciding = self.insertedIds - self.decidedIds - self.failedIds
        waiting = self.decidedIds - self.publishedIds

        return bool(deciding or waiting)

    # ------------------------------ OUTPUTS ---------------------------------
    @staticmethod
    def _outputFileName(outputName):
        """ The sqlite of each of the four outputs. """
        discarded = outputName in (OUTPUT_CTF_DISCARDED,
                                   OUTPUT_MICS_DISCARDED)

        if outputName in (OUTPUT_CTF, OUTPUT_CTF_DISCARDED):
            return 'ctfs%s.sqlite' % ('_discarded' if discarded else '')
        return 'micrographs%s.sqlite' % ('_discarded' if discarded else '')

    def _createOutputSet(self, outputName):
        """ One of the four outputs, described by the input.

        The CTF sets keep the item class of the input (a hermes set of
        HermesCTFModel must come out as one, or the B-factor and the rest
        of the fields would be read back as bare CTFModels), and they point
        at the micrograph set of this protocol, not at the input's: the
        accepted CTFs belong to the accepted micrographs.
        """
        inputCtfSet = self.inputCTF.get()
        inputMicSet = inputCtfSet.getMicrographs()
        fn = self._getPath(self._outputFileName(outputName))

        if outputName in (OUTPUT_CTF, OUTPUT_CTF_DISCARDED):
            firstItem = inputCtfSet.getFirstItem()
            itemType = type(firstItem) if firstItem is not None else CTFModel
            outputSet = SetOfCTF(filename=fn, itemType=itemType)
            outputSet.copyInfo(inputCtfSet)
            # The pointer to the micrographs of *this* protocol, by
            # attribute name, so it resolves after a reload (xmipp's
            # convention for exactly this).
            micsAttr = OUTPUT_MICS_DISCARDED \
                if outputName == OUTPUT_CTF_DISCARDED else OUTPUT_MICS
            outputSet.setMicrographs(Pointer(self, extended=micsAttr))
        else:
            outputSet = SetOfMicrographs(filename=fn)

            if inputMicSet is not None:
                outputSet.copyInfo(inputMicSet)

        outputSet.setStreamState(Set.STREAM_OPEN)
        outputSet.write()

        return outputSet

    # ------------------------------ VERDICTS --------------------------------
    def _getConsensusPath(self):
        return self._getExtraPath(CONSENSUS_DIR)

    def _getVerdictPath(self, ctfId):
        return os.path.join(self._getConsensusPath(),
                            VERDICT_FILE_PATTERN % int(ctfId))

    def _writeVerdict(self, ctfId, verdict):
        """ Write-then-rename, as everywhere: a half-written verdict is
        worse than none. """
        destination = self._getVerdictPath(ctfId)
        temporary = destination + '.tmp'

        with open(temporary, 'w') as out:
            json.dump(verdict, out)
        os.replace(temporary, destination)

    def _readVerdict(self, ctfId):
        path = self._getVerdictPath(ctfId)

        if not os.path.exists(path):
            return None

        try:
            with open(path) as handle:
                return json.load(handle)
        except ValueError as error:
            self.error('Could not read %s: %s' % (path, error))
            return None

    # ------------------------------- INFO -----------------------------------
    def _summary(self):
        # Everything is counted from what survives a reload of the
        # protocol - the output sets and the verdict jsons of the run -
        # because the summary is rendered by whoever asks for it: the
        # desktop after reopening the project, the web inside a child
        # process that loads the protocol afresh. The runtime attributes of
        # the run are not stored anywhere (only the form parameters are),
        # so a summary that read them would say "nothing judged" over a
        # finished run - xmipp reads its outputs for exactly this reason.
        acceptedSet = getattr(self, OUTPUT_CTF, None)
        discardedSet = getattr(self, OUTPUT_CTF_DISCARDED, None)
        accepted = acceptedSet.getSize() if acceptedSet is not None else 0
        discarded = (discardedSet.getSize()
                     if discardedSet is not None else 0)
        judged = accepted + discarded

        verdicts = self.verdicts or self._scanVerdicts()
        failed = (len(self.failedIds) if self.verdicts
                  else sum(1 for verdict in verdicts.values()
                           if verdict.get('error')))

        if not judged and not failed:
            return ['No CTF has been judged yet.']

        byCriterion = {}

        for verdict in verdicts.values():
            for criterion, _ in verdict.get('reasons', []):
                byCriterion[criterion] = byCriterion.get(criterion, 0) + 1

        inputSet = self._inputSet(self.inputCTF)
        message = ['%d/%d CTF(s) judged (%d accepted, %d discarded).'
                   % (judged,
                      inputSet.getSize() if inputSet is not None
                      else self.inputSize,
                      accepted, discarded),
                   '*Criteria*:']

        enabled = [('defocus', 'Defocus %.0f-%.0f A'
                    % (self.minDefocus.get(), self.maxDefocus.get()),
                    self.useDefocus.get()),
                   ('resolution', 'Resolution %.2f A'
                    % self.resolution.get(), self.useResolution.get()),
                   ('envelopeResolution', 'Envelope resolution %.2f A'
                    % self.envelopeResolution.get(),
                    self.useEnvelopeResolution.get()),
                   ('astigmatismResolution', 'Astigmatism resolution %.2f A'
                    % self.astigmatismResolution.get(),
                    self.useAstigmatismResolution.get()),
                   ('firstZeroRatio', 'First zero ratio %.3f'
                    % self.maxFirstZeroRatio.get(),
                    self.useFirstZeroRatio.get()),
                   ('margin', 'CTF margin %.2f' % self.ctfMargin.get(),
                    self.useMargin.get()),
                   ('iceness', 'Iceness %.3f' % self.critIceness.get(),
                    self.useIceness.get())]

        for criterion, label, on in enabled:
            if not on:
                continue

            count = byCriterion.get(criterion, 0)
            message.append(' - _%s_:%s %d discarded'
                           % (label, '' if count else ' (none)', count))

        # The consensus with a second estimation gets its own section, as
        # in xmipp: the threshold with its discarded count, and where the
        # two estimations came from.  The parameters are asked here rather
        # than through the runtime flag, because the summary is also shown
        # over a reloaded protocol, which never ran _initialize.
        if self.calculateConsensus.get() and \
                self._inputSet(self.inputCTF2) is not None:
            count = byCriterion.get('consensus', 0)
            message.extend(
                ['*CTF consensus*:',
                 ' - _Consensus resolution_. Threshold: %.2f A%s'
                 % (self.minConsensusResolution.get(),
                    '' if not count else '  (%d discarded)' % count),
                 '   > _Primary CTF_: %s'
                 % self._describeInputSet(self.inputCTF),
                 '   > _Secondary CTF_: %s'
                 % self._describeInputSet(self.inputCTF2),
                 ' - _Defocus_: %s'
                 % ('the mean of the two estimations'
                    if self.averageDefocus.get()
                    else 'the primary estimation')])

        if failed:
            message.append('%d CTF(s) could not be judged.' % failed)

        return message

    def _inputSet(self, pointer):
        """ The set behind a pointer, or None when it cannot be resolved -
        a summary must not crash over a protocol whose inputs the viewer
        could not restore. """
        try:
            return pointer.get()
        except Exception:
            return None

    def _scanVerdicts(self):
        """ The verdicts as they live on disk, for a summary rendered over
        a reloaded protocol - the run's own dict died with its process. """
        verdicts = {}
        path = self._getConsensusPath()

        if os.path.isdir(path):
            for fileName in os.listdir(path):
                if not fileName.startswith('verdict_') \
                        or not fileName.endswith('.json'):
                    continue

                try:
                    ctfId = int(fileName[len('verdict_'):-len('.json')])
                except ValueError:
                    continue

                verdict = self._readVerdict(ctfId)

                if verdict is not None:
                    verdicts[ctfId] = verdict

        return verdicts

    def _describeInputSet(self, pointer):
        """ Where a CTF set came from, as xmipp's summary says it: the run
        that produced it, or the set's own file when it was imported and
        not run (an imported set's owner in the mapper is the project,
        which has no run name to give). """
        ctfSet = self._inputSet(pointer)

        if ctfSet is None:
            return 'unknown'

        try:
            protocol = self.getMapper().getParent(ctfSet)
            runName = protocol.getRunName()
            classLabel = protocol.getClassLabel()
        except Exception:
            runName = None

        if not runName:
            fileName = ctfSet.getFileName() or ''

            return os.path.basename(fileName) or 'imported CTFs'

        return (runName if runName == classLabel
                else '%s (%s)' % (runName, classLabel))
