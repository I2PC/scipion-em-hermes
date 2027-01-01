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
from pyworkflow.object import Float
from pwem.objects import CTFModel


class HermesCTFModel(CTFModel):
    """ A CTF model plus the four numbers of the hermes estimation.

    pwem's CTFModel has no place for them (xmipp, which computes all four,
    keeps them in its own star files and never brings them to Scipion), and
    they belong in the SetOfCTF - in small letters:

    ``bfactor``
        the effective decay of the CTF, ``exp(-B s^2 / 4)`` with ``s`` in
        1/Angstrom and ``B`` in A^2. Its default is 0: no decay, the plain
        ctffind model.
    ``envelopeResolution``
        the resolution at which that envelope has dropped to a tenth of its
        height - xmipp's resolution criterion. 0 when there is no decay.
    ``corr13``
        the correlation of the fitted spectrum with the squared CTF between
        the first and the third CTF zero (xmipp's ``ctfCritCorr13``).
    ``iciness``
        the energy ratio of the 4.0-3.6 A ring over the 4.4-4.0 A one of the
        power (xmipp's ``evaluateIceness``): below 1 when the power decays as
        a crystal-free micrograph's should, above 1 when something at 4 A
        refuses to.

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
        '_corr13': {'type': 'Float', 'default': '0',
                    'help': 'Correlation of the fitted spectrum with the '
                            'squared CTF between the first and the third '
                            'CTF zero'},
        '_iciness': {'type': 'Float', 'default': '0',
                     'help': 'Energy ratio of the 4.0-3.6 A ring over the '
                             '4.4-4.0 A one of the power (below 1 when the '
                             'power decays, above 1 when there is ice)'},
    })

    def __init__(self, **kwargs):
        CTFModel.__init__(self, **kwargs)
        self._bfactor = Float(kwargs.get('bfactor', 0.0))
        self._envelopeResolution = Float(kwargs.get('envelopeResolution', 0.0))
        self._corr13 = Float(kwargs.get('corr13', 0.0))
        self._iciness = Float(kwargs.get('iciness', 0.0))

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
