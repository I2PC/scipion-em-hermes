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
 script under hermes/bin, launched through runJob(). Keeping the pixel work in
 a separate process is a deliberate constraint - a protocol step of hermes never
 touches an image, it only wires metadata, batches and output sets together.

 The scripts of hermes/bin do not run with the interpreter of Scipion but with
 the one of an environment of their own (hermes/envsetup.py), because jax and
 the numpy Scipion is pinned to do not both fit in the same site-packages. That
 environment has the numerical libraries and nothing else, so importing this
 package must not require the framework: the Plugin class below is built on a
 base that is only there when pwem is, and the scripts reach the numerical core
 (gaincore, readers, imageio, dosestats) through it.
"""
import logging
import os
import sys

try:
    import pwem
    import pyworkflow.utils as pwutils
    from pyworkflow import SPA
except ImportError as ex:  # inside the hermes environment, and only there
    pwem = None
    pwutils = None
    SPA = None
    _frameworkError = str(ex)
else:
    _frameworkError = ''

from .lib.constants import *  # noqa: F401,F403

__version__ = '0.1.0'
_logo = 'icon.png'
_references = ['hermes2026']

#: programs shipped in hermes/bin, used by validateInstallation
SCRIPTS = ['hermes_dose_analysis.py', 'hermes_movie_gain.py',
           'hermes_extract_particles.py', 'hermes_create_mask.py',
           'hermes_particle_picking.py']

logger = logging.getLogger('hermes')


def hasFramework():
    """ Whether the Scipion framework is importable from this interpreter. """
    return pwem is not None


def programEnv():
    """ The module that knows about the environment of the programs.

    Imported when it is asked for rather than at the top of this file: the way
    of creating that environment is "python -m hermes.envsetup", and a package
    that has imported the module before python comes to run it as __main__ is
    answered with a warning on every run of the command.
    """
    from . import envsetup

    return envsetup


#: without the framework there is nothing to inherit from, but the class still
#: has to exist: the scripts of hermes/bin import this package to get to the
#: numerical core and never touch Plugin.
_PluginBase = pwem.Plugin if pwem is not None else object


class Plugin(_PluginBase):
    _url = 'https://github.com/scipion-em/scipion-em-hermes'
    _processingField = [SPA] if SPA is not None else []
    # No binaries to install, so no home directory and no path that has to be
    # there: the environment of the programs is optional, and validateInstal-
    # lation() is where its absence is reported, not as a missing file.
    _pathVars = []

    @classmethod
    def _defineVariables(cls):
        cls._defineVar(HERMES_VENV, programEnv().defaultVenvDir(),
                       'python environment with the numerical dependencies of '
                       'the programs of hermes, created with '
                       '"python -m hermes.envsetup"')
        cls._defineVar(HERMES_PYTHON, programEnv().defaultPython(),
                       'interpreter used to launch the programs of hermes/bin; '
                       'when it does not exist the programs run with the '
                       'interpreter of Scipion and without jax')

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
    def _configured(cls, varName):
        """ Value of a plugin variable.

        The framework reads the environment when it registers the plugin, but
        only then: outside a registered domain the variables are empty and the
        environment is all there is to go by. Both are asked, in that order, so
        the variable means the same thing whether or not Scipion loaded us.
        """
        try:
            value = cls.getVar(varName) or ''
        except AttributeError:  # the class built without the framework
            value = ''

        return value or os.environ.get(varName, '')

    @classmethod
    def getVenvDir(cls):
        """ Environment with the numerical dependencies of the programs. """
        return (cls._configured(HERMES_VENV) or programEnv().resolveVenvDir())

    @classmethod
    def getPython(cls):
        """ Interpreter that runs the programs of hermes/bin.

        jax needs a numpy that Scipion cannot ship, so the numerical libraries
        live in the environment of hermes/envsetup.py and the programs are
        launched with its interpreter. When that environment was never created
        the programs still run, with the interpreter of Scipion and on cpu with
        numpy: a machine with no GPU, or on which nobody installed anything for
        this plugin, is a machine hermes supports.
        """
        configured = cls._configured(HERMES_PYTHON)
        python = configured or programEnv().venvPython(cls.getVenvDir())

        if os.path.exists(python):
            return python

        if configured:
            logger.warning('hermes: the interpreter %s is not there, the '
                           'programs will run with the one of Scipion and '
                           'without jax. Create the environment with '
                           '"python -m hermes.envsetup".' % configured)

        return sys.executable

    @classmethod
    def getProgram(cls, scriptName):
        """ (interpreter, script) pair as expected by runJob. """
        return cls.getPython(), cls.getScript(scriptName)

    @classmethod
    def getEnviron(cls):
        """ Nothing special is needed to launch a python script: the link to
        the source of the plugin is inside the environment, not in the
        environment of the process. """
        return pwutils.Environ(os.environ)

    # ------------------------- installation --------------------------------
    @classmethod
    def defineBinaries(cls, env):
        """ Pure python: there are no binaries to define. """
        pass

    #: what the interpreter of the programs answered, asked once per process
    _environmentInfo = None

    @classmethod
    def environmentInfo(cls, timeout=30):
        """ Ask the interpreter of the programs what it can do.

        A subprocess, so the answer comes from the environment that will really
        run and not from the one holding this code. It is asked once and kept:
        the check costs a python start-up, and validateInstallation() is called
        more than once per session. An interpreter that does not answer in
        `timeout` seconds is reported as unknown rather than as broken, because
        a cold jax can take its time.
        """
        if cls._environmentInfo is None:
            cls._environmentInfo = programEnv().probe(cls.getPython(),
                                                  timeout=timeout)
        return cls._environmentInfo

    @classmethod
    def validateInstallation(cls):
        """ Check the scripts are in place and say what they will run on.

        The environment of the programs is optional - without it they run on
        cpu, with numpy - so not having one is a warning and not a failure.
        What does fail the installation is being told to use an interpreter
        that is not there: that is a wrong HERMES_PYTHON, not a plain machine.
        """
        missing = ['%s is missing, reinstall the hermes plugin.' % s
                   for s in SCRIPTS
                   if not os.path.exists(os.path.join(cls.getBinDir(), s))]

        info = cls.environmentInfo()
        logger.info('hermes programs: %s', programEnv().describe(info))

        if info is None and cls._configured(HERMES_PYTHON):
            missing.append('the interpreter %s configured for hermes does not '
                           'answer; create the environment with "python -m '
                           'hermes.envsetup" or point %s at a working one.'
                           % (cls.getPython(), HERMES_PYTHON))
        elif info and str(info.get('hermes') or '').startswith('ERROR'):
            missing.append('hermes cannot be imported by %s (%s), reinstall the '
                           'environment with "python -m hermes.envsetup".'
                           % (cls.getPython(), info['hermes']))
        elif info and not info.get('jax'):
            logger.warning('jax is not available to the programs of hermes: the '
                           'gain estimation will run on cpu with numpy. For a '
                           'GPU run "python -m hermes.envsetup".')
        elif info and not info.get('scipy'):
            missing.append('scipy is not installed in %s, so the mask program '
                           'of hermes cannot run; add it to the environment '
                           'with "python -m hermes.envsetup".' % cls.getPython())
        elif info and not info.get('vitrio'):
            logger.warning('vitrio is not available to the programs of hermes: '
                           'hermes will use the slower "imagehandler" reader, '
                           'which needs the Scipion framework in %s.',
                           cls.getPython())

        return missing
