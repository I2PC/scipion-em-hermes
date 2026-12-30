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
""" Of the environment the programs of hermes run in.

 Creating one is not exercised: it goes to the network and takes minutes. What
 is exercised is the part that has to hold on a machine where nothing was
 installed - the interpreter the programs end up being launched with - and the
 arrangement that makes a separate environment possible at all, which is that
 the modules the programs import never ask for the framework.
"""
import ast
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from hermes import Plugin, envsetup
from hermes.lib.constants import HERMES_PYTHON, HERMES_VENV

HERMES_DIR = os.path.dirname(os.path.abspath(envsetup.__file__))
FRAMEWORK = ('pwem', 'pyworkflow')


def parse(module):
    with open(os.path.join(HERMES_DIR, module)) as fh:
        return ast.parse(fh.read(), filename=module)


def importedNames(node):
    """ Module names an import node brings in, as they are written. """
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom) and node.module:
        return [node.module]

    return []


def topLevelImports(tree):
    """ What a module asks for while being imported, and nothing else. """
    names = []
    for node in tree.body:
        names += importedNames(node)

    return [name.split('.')[0] for name in names]


class AnExecutable:
    """ A file that looks enough like an interpreter to be accepted by a path
    check, without being one: what is under test is the choice, not python. """

    def __init__(self, directory, name=os.path.join('bin', 'python')):
        self.path = os.path.join(directory, name)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w') as fh:
            fh.write('#!/bin/sh\n')
        os.chmod(self.path, 0o755)


class VenvLayout(unittest.TestCase):
    def test_the_layout_of_the_interpreter_follows_the_platform(self):
        # asked before the environment exists, so it cannot be looked up
        python = envsetup.venvPython('/somewhere/venv')
        self.assertTrue(python.startswith('/somewhere/venv'))
        self.assertTrue(python.endswith('python') or python.endswith('python.exe'),
                        python)
        if os.name != 'nt':
            self.assertEqual(os.path.join('/somewhere/venv', 'bin', 'python'), python)

    def test_without_a_scipion_home_it_goes_to_the_home_directory(self):
        # the software folder of the framework is relative when there is no
        # home, and a relative default lands inside whatever folder the command
        # happened to be run from
        with mock.patch('pyworkflow.config.Config.SCIPION_HOME_DEFINED', False):
            venvDir = envsetup.defaultVenvDir()

        self.assertTrue(venvDir.startswith(os.path.expanduser('~')), venvDir)
        self.assertTrue(os.path.isabs(venvDir))

    def test_with_a_scipion_home_it_goes_next_to_the_other_software(self):
        with mock.patch('pyworkflow.config.Config.SCIPION_HOME_DEFINED', True), \
             mock.patch('pyworkflow.config.Config.SCIPION_SOFTWARE', '/scipion/software'):
            self.assertEqual(os.path.join('/scipion/software', 'em', 'hermes', 'venv'),
                             envsetup.defaultVenvDir())

    def test_the_variable_wins_over_the_default(self):
        with mock.patch.dict(os.environ, {HERMES_VENV: '/given/elsewhere'}):
            self.assertEqual('/given/elsewhere', envsetup.resolveVenvDir())
        self.assertEqual('/explicit', envsetup.resolveVenvDir('/explicit'))

    def test_jax_is_only_what_was_asked_for(self):
        self.assertEqual('jax[cuda12]', envsetup.jaxSpec('gpu'))
        self.assertEqual('jax', envsetup.jaxSpec('cpu'))
        self.assertIsNone(envsetup.jaxSpec('none'))
        # auto resolves against the machine, but never against the imagination
        self.assertIn(envsetup.jaxSpec('auto'), [None, 'jax', 'jax[cuda12]'])

    def test_the_dependencies_are_read_without_their_comments(self):
        specs = envsetup.requirements()

        self.assertIn('numpy', specs)
        for spec in specs:
            self.assertNotIn('#', spec)
            self.assertTrue(spec.strip())
        # jax is not a dependency of the plugin, it belongs to the environment
        self.assertFalse([s for s in specs if s.startswith('jax')], specs)


class InterpreterChoice(unittest.TestCase):
    """ Which python the programs of hermes/bin are launched with. """

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.executable = AnExecutable(self.dir).path
        # the variables are only filled by Scipion when it registers the plugin;
        # empty, as in a test, the environment is what the plugin has to go by
        self.patches = [mock.patch.object(Plugin, '_vars', {}),
                        mock.patch.dict(os.environ, {}, clear=True)]
        for patcher in self.patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def choose(self, **environment):
        with mock.patch.dict(os.environ, environment):
            return Plugin.getPython()

    def test_the_configured_interpreter_is_used(self):
        self.assertEqual(self.executable,
                         self.choose(**{HERMES_PYTHON: self.executable}))

    def test_the_environment_is_found_without_being_configured(self):
        # creating the environment is enough, nobody has to tell Scipion
        with mock.patch.object(envsetup, 'venvPython',
                               return_value=self.executable):
            self.assertEqual(self.executable, self.choose())

    def test_the_configured_interpreter_wins_over_the_environment(self):
        elsewhere = AnExecutable(self.dir, 'other').path
        with mock.patch.object(envsetup, 'venvPython', return_value=self.executable):
            self.assertEqual(elsewhere, self.choose(**{HERMES_PYTHON: elsewhere}))

    def test_without_anything_it_runs_with_the_interpreter_of_scipion(self):
        with mock.patch.object(envsetup, 'venvPython',
                               return_value=os.path.join(self.dir, 'absent')):
            self.assertEqual(sys.executable, self.choose())

    def test_an_interpreter_that_is_not_there_falls_back_and_says_so(self):
        absent = os.path.join(self.dir, 'promised')

        with self.assertLogs('hermes', level='WARNING') as logs:
            chosen = self.choose(**{HERMES_PYTHON: absent})

        self.assertEqual(sys.executable, chosen)
        self.assertIn('hermes.envsetup', '\n'.join(logs.output))

    def test_the_venv_variable_reaches_the_interpreter(self):
        # the variable names the environment, the interpreter is inside it
        with mock.patch.dict(os.environ, {HERMES_VENV: self.dir}):
            self.assertEqual(self.dir, Plugin.getVenvDir())
            self.assertEqual(self.executable, Plugin.getPython())

    def test_the_venv_variable_is_honoured_even_without_a_framework(self):
        # the class built without pwem has no getVar to read the configuration
        # with, and the environment is all it is left with
        with mock.patch.object(Plugin, 'getVar', side_effect=AttributeError):
            with mock.patch.dict(os.environ, {HERMES_PYTHON: self.executable}):
                self.assertEqual(self.executable, Plugin.getPython())


class Reporting(unittest.TestCase):
    def test_an_interpreter_that_does_not_answer_is_not_a_crash(self):
        self.assertIsNone(envsetup.probe(''))
        self.assertIsNone(envsetup.probe(os.path.join(tempfile.gettempdir(),
                                                      'no.such.python')))

    def test_no_environment_is_said_in_words_a_user_can_act_on(self):
        self.assertIn('Scipion', envsetup.describe(None))

    def test_the_devices_are_shown_when_there_are(self):
        line = envsetup.describe({'python': '3.11.4', 'numpy': '1.26.4',
                                  'mrcfile': '0.4', 'vitrio': '0.3.2',
                                  'jax': '0.7.1', 'hermes': '0.1.0',
                                  'devices': ['cuda:0']})
        for expected in ('jax 0.7.1', 'cuda:0', 'vitrio 0.3.2'):
            self.assertIn(expected, line)

    def test_no_jax_is_said_as_cpu_and_not_as_an_error(self):
        line = envsetup.describe({'python': '3.11.4', 'numpy': '1.26.4',
                                  'mrcfile': None, 'vitrio': None, 'jax': None,
                                  'hermes': '0.1.0', 'devices': []})

        self.assertIn('cpu', line)
        self.assertNotIn('ERROR', line)

    def test_a_broken_hermes_is_shown_and_not_swallowed(self):
        line = envsetup.describe({'python': '3.11.4', 'numpy': '1.26.4',
                                  'mrcfile': None, 'vitrio': None, 'jax': None,
                                  'hermes': 'ERROR: No module named hermes',
                                  'devices': []})

        self.assertIn('ERROR', line)


class TheCoreNeedsNoFramework(unittest.TestCase):
    """ What makes a separate environment possible.

    The programs import these modules and run where Scipion is not installed, so
    an import of the framework at the top of one of them breaks the plugin in a
    way that only shows at run time, in a subprocess, in a protocol step. A lazy
    import inside a function is on purpose - that is how the image handler stays
    usable where the framework does exist - a top level one is not.
    """
    MODULES = ['lib/constants.py', 'lib/gaincore.py', 'lib/dosestats.py',
               'lib/readers.py', 'lib/imageio.py', 'lib/extractcore.py',
               'lib/extractio.py']

    def test_the_modules_of_the_programs_never_import_the_framework(self):
        for module in self.MODULES:
            with self.subTest(module=module):
                for name in topLevelImports(parse(module)):
                    self.assertNotIn(name, FRAMEWORK,
                                     '%s imports %s while being imported'
                                     % (module, name))

    def test_the_package_asks_for_the_framework_but_guarded(self):
        tree = parse('__init__.py')
        self.assertNotIn('pwem', topLevelImports(tree),
                         'importing hermes must not need the framework')

        guarded = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for child in ast.walk(node):
                    guarded.update(importedNames(child))

        self.assertIn('pwem', guarded,
                      'the framework import of the package must be inside a '
                      'try, that is what lets the programs import it')

    def test_the_programs_can_be_read_without_being_imported(self):
        # the binaries are scripts launched by runJob, not modules of the
        # package: they have to stay parseable on their own
        binDir = os.path.join(HERMES_DIR, 'bin')
        for script in sorted(os.listdir(binDir)):
            with self.subTest(script=script):
                if script.endswith('.py'):
                    parse(os.path.join('bin', script))


if __name__ == '__main__':
    unittest.main()
