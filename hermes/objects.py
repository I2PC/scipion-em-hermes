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
""" Objects of the hermes plugin.

The outputs of the plugin are the sets and models of pwem wherever pwem has
them; what lives here are the small extensions of those models with what
hermes measures and pwem has no field for.
"""
from pyworkflow.object import Float, Integer
from pwem.objects import CTFModel, Coordinate


class HermesCTFModel(CTFModel):
    """ A CTF model plus the seven numbers of the hermes estimation.

    pwem's CTFModel has no place for them (xmipp, which computes most of
    them, keeps them in its own star files and never brings them to
    Scipion), and they belong in the SetOfCTF - in small letters:

    ``bfactor``
        the effective decay of the CTF, ``exp(-B s^2 / 4)`` with ``s`` in
        1/Angstrom and ``B`` in A^2. Its default is 0: no decay, the plain
        ctffind model.
    ``envelopeResolution``
        the resolution at which that envelope has dropped to a tenth of its
        height - xmipp's resolution criterion. 0 when there is no decay.
    ``astigmatismResolution``
        the resolution at which the astigmatism alone has faded the Thon
        rings of the radially averaged CTF to a tenth of their height:
        averaging the CTF over azimuth folds its cos(2 phi) into a Bessel
        factor, J0(pi lambda deltaD s^2), and this is where that factor
        first falls to a tenth of its maximum. 0 for a circular defocus:
        no astigmatism, no limit.
    ``corr13``
        the correlation of the fitted spectrum with the squared CTF between
        the first and the third CTF zero (xmipp's ``ctfCritCorr13``).
    ``iciness``
        the energy ratio of the 4.0-3.6 A ring over the 4.4-4.0 A one of the
        power (xmipp's ``evaluateIceness``): below 1 when the power decays as
        a crystal-free micrograph's should, above 1 when something at 4 A
        refuses to.
    ``ctfMargin``
        how much the first Thon ring stands above the noise, in z-scores of
        the enhanced power spectrum (xmipp's ``ctfCritCtfMargin``): the mean,
        over direction, of the enhanced PSD at the first Thon ring minus the
        one at the first CTF zero, divided by the standard deviation of the
        zero ring.  Below 1 the first oscillation is not distinguishable
        from the scatter of the noise; xmipp's consensus keeps CTFs above
        1.5.
    ``consensusResolution``
        the resolution at which this CTF and a second independent
        estimation of the same micrograph diverge by 90 degrees in phase
        (xmipp's consensus resolution, ``errorMaxFreqCTFs2D``): small when
        the two agree down to high resolution, large when they disagree
        early.  0 when no second estimation was compared against.

    They are fields rather than free labels for a storage reason: the sqlite
    mapper builds the columns of the set from the first object it is shown,
    and a label carried only by some objects is silently dropped for the
    others - the schema of the whole set would depend on whether the first
    micrograph happened to be measurable. A field with a default is always
    there, and its default is also an answer.
    """
    # The installed pwem and the source tree do not agree on whether
    # CTFModel declares _properties at all, so the parent's is taken when it
    # exists and nothing is lost when it does not.
    _properties = dict(getattr(CTFModel, '_properties', {}))
    _properties.update({
        '_bfactor': {'type': 'Float', 'units': 'A^2', 'default': '0',
                     'help': 'Effective B-factor of the CTF envelope, the '
                             'decay being exp(-B s^2/4) with s in 1/A'},
        '_envelopeResolution': {'type': 'Float', 'units': 'A', 'default': '0',
                                'help': 'Resolution at which the envelope of '
                                        'the B-factor dropped to a tenth '
                                        '(0: no decay)'},
        '_astigmatismResolution': {
            'type': 'Float', 'units': 'A', 'default': '0',
            'help': 'Resolution at which the astigmatism has faded the Thon '
                    'rings of the averaged CTF to a tenth of their height '
                    '(0: circular defocus, no limit)'},
        '_corr13': {'type': 'Float', 'default': '0',
                    'help': 'Correlation of the fitted spectrum with the '
                            'squared CTF between the first and the third '
                            'CTF zero'},
        '_iciness': {'type': 'Float', 'default': '0',
                     'help': 'Energy ratio of the 4.0-3.6 A ring over the '
                             '4.4-4.0 A one of the power (below 1 when the '
                             'power decays, above 1 when there is ice)'},
        '_ctfMargin': {'type': 'Float', 'default': '0',
                       'help': 'How much the first Thon ring stands above '
                               'the angular scatter of the noise at the '
                               'first CTF zero, in z-scores of the enhanced '
                               'PSD (xmipp\'s ctfCritCtfMargin; 0: not '
                               'measured)'},
        '_consensusResolution': {'type': 'Float', 'units': 'A',
                                 'default': '0',
                                 'help': 'Resolution at which this CTF and a '
                                         'second estimation of the same '
                                         'micrograph diverge by 90 degrees '
                                         'in phase (0: no second estimation '
                                         'compared)'},
    })

    def __init__(self, **kwargs):
        CTFModel.__init__(self, **kwargs)
        self._bfactor = Float(kwargs.get('bfactor', 0.0))
        self._envelopeResolution = Float(kwargs.get('envelopeResolution', 0.0))
        self._astigmatismResolution = Float(
            kwargs.get('astigmatismResolution', 0.0))
        self._corr13 = Float(kwargs.get('corr13', 0.0))
        self._iciness = Float(kwargs.get('iciness', 0.0))
        self._ctfMargin = Float(kwargs.get('ctfMargin', 0.0))
        self._consensusResolution = Float(
            kwargs.get('consensusResolution', 0.0))

    # -- bfactor ---------------------------------------------------------------
    def getBfactor(self):
        return self._bfactor.get()

    def setBfactor(self, value):
        self._bfactor.set(value)

    bfactor = property(getBfactor, setBfactor)

    # -- envelope resolution -----------------------------------------------------
    def getEnvelopeResolution(self):
        return self._envelopeResolution.get()

    def setEnvelopeResolution(self, value):
        self._envelopeResolution.set(value)

    envelopeResolution = property(getEnvelopeResolution,
                                  setEnvelopeResolution)

    # -- astigmatism resolution ----------------------------------------------------
    def getAstigmatismResolution(self):
        return self._astigmatismResolution.get()

    def setAstigmatismResolution(self, value):
        self._astigmatismResolution.set(value)

    astigmatismResolution = property(getAstigmatismResolution,
                                     setAstigmatismResolution)

    # -- corr13 -------------------------------------------------------------------
    def getCorr13(self):
        return self._corr13.get()

    def setCorr13(self, value):
        self._corr13.set(value)

    corr13 = property(getCorr13, setCorr13)

    # -- iciness -------------------------------------------------------------------
    def getIciness(self):
        return self._iciness.get()

    def setIciness(self, value):
        self._iciness.set(value)

    iciness = property(getIciness, setIciness)

    # -- ctf margin -----------------------------------------------------------------
    def getCtfMargin(self):
        return self._ctfMargin.get()

    def setCtfMargin(self, value):
        self._ctfMargin.set(value)

    ctfMargin = property(getCtfMargin, setCtfMargin)

    # -- consensus resolution ---------------------------------------------------------
    def getConsensusResolution(self):
        return self._consensusResolution.get()

    def setConsensusResolution(self, value):
        self._consensusResolution.set(value)

    consensusResolution = property(getConsensusResolution,
                                   setConsensusResolution)


class HermesCoordinate(Coordinate):
    """ A picked coordinate plus the numbers the picker measured and pwem's
    Coordinate has no field for.

    A plain Coordinate carries only the (x, y) and its micrograph. The picking
    protocol produces three coordinate sets from one run (the final one, the
    recall-first candidates and the population subset) that a later consensus
    protocol is expected to combine; to do that it needs, per coordinate, how
    confident the picker was, what diameter it measured and which population the
    candidate belongs to. Those are fields, not labels, for the same storage
    reason as in HermesCTFModel: the sqlite mapper builds the columns of the set
    from the first object it is shown, and a label carried only by some objects
    is silently dropped for the others.

    The extraction box is not a per-coordinate field: SetOfCoordinates carries a
    single _boxSize for the whole set, which is what the extract protocol reads.
    """
    _properties = dict(getattr(Coordinate, '_properties', {}))
    _properties.update({
        '_score': {'type': 'Float', 'default': '0',
                   'help': 'Picking score in [0, 1]: the null-calibrated '
                           'detection significance, down-weighted by the '
                           'contamination and population penalties. A ranking, '
                           'not a calibrated probability.'},
        '_diameter': {'type': 'Float', 'units': 'px', 'default': '0',
                      'help': 'Estimated particle diameter, in the pixels of '
                              'the micrograph the coordinate points at.'},
        '_population': {'type': 'Integer', 'default': '-1',
                        'help': 'Id of the population this candidate was '
                                'assigned to (-1: no assignment).'},
        '_modelScore': {'type': 'Float', 'default': '0',
                        'help': 'Particle evidence of the population the '
                                'candidate belongs to (recurrence x size '
                                'concentration x compactness x isotropy).'},
    })

    def __init__(self, **kwargs):
        Coordinate.__init__(self, **kwargs)
        self._score = Float(kwargs.get('score', 0.0))
        self._diameter = Float(kwargs.get('diameter', 0.0))
        self._population = Integer(kwargs.get('population', -1))
        self._modelScore = Float(kwargs.get('modelScore', 0.0))

    def getScore(self):
        return self._score.get()

    def setScore(self, value):
        self._score.set(value)

    score = property(getScore, setScore)

    def getDiameter(self):
        return self._diameter.get()

    def setDiameter(self, value):
        self._diameter.set(value)

    diameter = property(getDiameter, setDiameter)

    def getPopulation(self):
        return self._population.get()

    def setPopulation(self, value):
        self._population.set(value)

    population = property(getPopulation, setPopulation)

    def getModelScore(self):
        return self._modelScore.get()

    def setModelScore(self, value):
        self._modelScore.set(value)

    modelScore = property(getModelScore, setModelScore)
