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
""" hermes: lightweight quality control protocols for Scipion.

 The plugin is pure Python and ships its own programs: there is nothing to
 compile and nothing to download. What other plugins call a binary is a python
 script under hermes/bin, launched with the Scipion interpreter through
 runJob(). Keeping the pixel work in a separate process is a deliberate
 constraint - a protocol step of hermes never touches an image, it only wires
 metadata, batches and output sets together.
"""
import logging
import os
import sys

import pwem
import pyworkflow.utils as pwutils
from pyworkflow import SPA

from .constants import *  # noqa: F401,F403

__version__ = '0.1.0'
_logo = 'icon.png'
_references = ['hermes2026']

#: programs shipped in hermes/bin, used by validateInstallation
SCRIPTS = ['hermes_dose_analysis.py']

logger = logging.getLogger('hermes')


class Plugin(pwem.Plugin):
    _url = 'https://github.com/scipion-em/scipion-em-hermes'
    _processingField = [SPA]
    # No binaries to install, so no home directory and no paths to validate.
    _pathVars = []

    # ------------------------- programs ------------------------------------
    @classmethod
    def getPluginDir(cls):
        return os.path.dirname(os.path.abspath(__file__))

    @classmethod
    def getBinDir(cls):
        """ The "binaries" of a pure python plugin. """
        return os.path.join(cls.getPluginDir(), 'bin')

    @classmethod
    def getScript(cls, scriptName):
        """ Absolute path of one of the scripts of hermes/bin. """
        script = os.path.join(cls.getBinDir(), scriptName)

        if not os.path.exists(script):
            raise Exception('hermes script %s not found, please reinstall the '
                            'plugin.' % script)

        return script

    @classmethod
    def getPython(cls):
        """ Programs are python files, run them with the interpreter that is
        running Scipion: it is the one that has the plugin dependencies.
        """
        return sys.executable

    @classmethod
    def getProgram(cls, scriptName):
        """ (interpreter, script) pair as expected by runJob. """
        return cls.getPython(), cls.getScript(scriptName)

    @classmethod
    def getEnviron(cls):
        """ Nothing special is needed to launch a python script. """
        return pwutils.Environ(os.environ)

    # ------------------------- installation --------------------------------
    @classmethod
    def defineBinaries(cls, env):
        """ Pure python: there are no binaries to define. """
        pass

    @classmethod
    def validateInstallation(cls):
        """ Check the scripts are in place.

        vitrio is the default IO back-end but not a hard requirement, so its
        absence is reported in the log and not as a configuration error: the
        protocols can fall back to the pwem ImageHandler.
        """
        missing = ['%s is missing, reinstall the hermes plugin.' % s
                   for s in SCRIPTS
                   if not os.path.exists(os.path.join(cls.getBinDir(), s))]

        if not missing:
            try:
                import vitrio  # noqa: F401
            except ImportError:
                logger.warning('vitrio is not installed: hermes will use the '
                               'slower "imagehandler" reader. Install it with '
                               '"scipion3 pip install vitrio".')

        return missing
