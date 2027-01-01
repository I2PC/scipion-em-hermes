""" Wizards of the hermes protocol forms.

A wizard is discovered by pyworkflow on its own: the domain imports this
module and collects its ``Wizard`` subclasses, and each one declares the
(protocol, params) pair it decorates in ``_targets``.  Nothing has to be
registered in the protocol itself, and the same holds for ScipionWeb, whose
backend runs the desktop wizard headlessly and shows its dialog on the web
(it recognises the dialog by its class name, so reusing ``CtfDialog`` is what
makes the hermes wizard look like the one of the ctffind protocol).
"""

from pwem.wizards import CtfWizard, CtfDialog, dialog
from pwem.constants import UNIT_ANGSTROM

from .protocols import HermesProtCtfEstimation


class HermesCtfRangeWizard(CtfWizard):
    """ The resolution-range picker of the CTF estimation form.

    It is the wizard of the ctffind protocol, over the micrographs of this
    one: it shows the power spectrum of a chosen micrograph with the two
    frequencies of the fitting window marked on it, and writes the chosen
    resolutions (in Angstroms) back into ``lowRes`` and ``highRes``.
    """
    _targets = [(HermesProtCtfEstimation, ['lowRes', 'highRes'])]

    def _getParameters(self, protocol):
        label, value = self._getInputProtocol(self._targets, protocol)
        protParams = dict()
        protParams['input'] = protocol.inputMicrographs
        protParams['label'] = label
        protParams['value'] = value
        micrographs = protocol.inputMicrographs.get()
        protParams['sampling'] = (micrographs.getSamplingRate()
                                  if micrographs is not None else None)
        return protParams

    def _getProvider(self, protocol):
        _objs = self._getParameters(protocol)['input']
        return CtfWizard._getListProvider(self, _objs)

    def show(self, form, *args):
        protocol = form.protocol
        params = self._getParameters(protocol)

        if params['sampling'] is None:
            dialog.showWarning("Empty input",
                               "Select input micrographs first",
                               form.root)
            return

        _value = params['value']
        _label = params['label']
        _sampling = params['sampling']

        provider = self._getProvider(protocol)

        if provider is not None:
            # The dialog works in frequencies (1/px); the form speaks
            # Angstroms, hence the round trip on both sides.
            args = {'unit': UNIT_ANGSTROM,
                    'lf': _sampling / _value[0],
                    'hf': _sampling / _value[1],
                    'showInAngstroms': True}
            d = CtfDialog(form.root, provider, **args)

            if d.resultYes():
                form.setVar(_label[0], _sampling / d.getLowFreq())
                form.setVar(_label[1], _sampling / d.getHighFreq())
        else:
            dialog.showWarning("Empty input",
                               "Select input micrographs first",
                               form.root)
