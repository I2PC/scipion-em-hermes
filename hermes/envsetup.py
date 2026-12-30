#!/usr/bin/env python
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
""" Create the python environment in which the binaries of hermes run.

hermes is pure python, but the libraries its binaries need are not the ones
Scipion is pinned to. jax is the clearest case: the builds that talk to a CUDA
12 driver want a numpy that Scipion does not ship, and installing one next to
Scipion is exactly how a plugin turns a working installation into a broken one
(a matplotlib compiled against the other numpy stops importing, and it takes
the whole web app with it). So the numerical dependencies live in an
environment of their own, and the scripts under hermes/bin are launched with
*its* interpreter:

    python -m hermes.envsetup              # jax for the GPUs it can find
    python -m hermes.envsetup --cpu        # jax, but the cpu build
    python -m hermes.envsetup --no-jax     # only the numpy dependencies
    python -m hermes.envsetup --report      # ask, do not install
    python -m hermes.envsetup --dir DIR     # somewhere else

The environment has to be able to ``import hermes`` - the binaries share the
numerical core with the protocols - but it must not see the Scipion
installation, or the dependencies of the two would start resolving against
each other again. It is therefore linked to the *source* of the plugin with a
single ``.pth`` file, which points at the folder that holds the hermes package.
Two consequences worth knowing: the protocols and the binaries always execute
the same code, whatever version of the plugin Scipion loaded; and on a checkout
- where that folder only contains hermes - the isolation is complete.

This module only uses the standard library, so it can be run with any python
from 3.10 on, Scipion installed or not.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

#: name of the link that makes the plugin importable from the environment
PTH_NAME = 'hermes-source.pth'

#: what to add to the dependencies for each jax flavour
JAX_GPU = 'jax[cuda12]'
JAX_CPU = 'jax'
JAX_FLAVOURS = ['auto', 'gpu', 'cpu', 'none']

#: asked to the interpreter of the environment; keep it importable standalone,
#: it is run with a bare "-c" and must never need the Scipion framework
PROBE = r"""
import json, sys

def probe(devices):
    info = {'executable': sys.executable,
            'python': '%d.%d.%d' % sys.version_info[:3]}
    for name in ('numpy', 'mrcfile', 'vitrio', 'scipy', 'jax'):
        try:
            module = __import__(name)
            info[name] = getattr(module, '__version__', 'unknown')
        except ImportError:
            info[name] = None
    try:
        import hermes
        info['hermes'] = getattr(hermes, '__version__', 'unknown')
        # the framework is optional for the binaries: report whether it is here
        info['framework'] = hermes.hasFramework()
    except Exception as ex:
        info['hermes'] = 'ERROR: %s' % ex
    # listing the devices starts a CUDA context, which is slow the first time:
    # only asked for when somebody explicitly wants to know
    info['devices'] = []
    if devices and info.get('jax'):
        try:
            import jax
            # jax renamed device_id to id along the way, so the attributes are
            # taken as they come; the name of the device is what a person needs
            # to tell two cards apart
            info['devices'] = ['%s:%s %s' % (d.platform, getattr(d, 'id', '?'),
                                             getattr(d, 'device_kind', ''))
                               for d in jax.local_devices()]
        except Exception as ex:
            # the type, because an exception with an empty message once hid a
            # renamed attribute behind "ERROR: " and the report looked fine
            info['devices'] = ['ERROR: %s: %s' % (type(ex).__name__, ex)]
    return info

print(json.dumps(probe('--devices' in sys.argv)))
"""


# ---------------------------------------------------------------------------
# locations
# ---------------------------------------------------------------------------
def pluginSourceDir():
    """ Folder that contains the hermes package; what a .pth has to point to. """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def defaultVenvDir():
    """ Where the environment is created when nobody says otherwise.

    Under the software folder of Scipion, next to the binaries of the other
    plugins, so that one "rm -rf" removes it; without a Scipion configured the
    alternative is the home directory, since there is no better guess.
    """
    base = ''
    try:
        from pyworkflow.config import Config
        # without a Scipion home the software folder of the framework is a
        # relative path, which would drop the environment inside whatever
        # folder the command happened to run from
        if getattr(Config, 'SCIPION_HOME_DEFINED', False):
            base = getattr(Config, 'SCIPION_SOFTWARE', '') or ''
    except ImportError:
        base = ''
    if not base:
        base = os.path.join(os.path.expanduser('~'), '.hermes')
    return os.path.join(base, 'em', 'hermes', 'venv')


def venvPython(venvDir):
    """ Interpreter of an environment, whether it exists or not.

    The layout is decided by the platform and not by what is already on disk:
    this is called to create environments that do not exist yet, and asking the
    filesystem what is not there answers "the other platform".
    """
    if os.name == 'nt':
        return os.path.join(venvDir, 'Scripts', 'python.exe')

    return os.path.join(venvDir, 'bin', 'python')


def defaultPython():
    """ Interpreter to use when the user has not configured one. """
    python = venvPython(defaultVenvDir())
    return python if os.path.exists(python) else ''


def resolveVenvDir(explicit=None):
    return os.path.abspath(explicit or os.environ.get('HERMES_VENV') or
                           defaultVenvDir())


def requirements():
    """ The dependencies of the plugin, as declared next to its source. """
    path = os.path.join(pluginSourceDir(), 'requirements.txt')
    try:
        with open(path) as fh:
            return [line.split('#')[0].strip()
                    for line in fh if line.split('#')[0].strip()]
    except IOError:
        return ['numpy', 'matplotlib', 'vitrio', 'mrcfile', 'scipy']


def jaxSpec(flavour):
    """ What to pip install for jax, resolving 'auto' against this machine. """
    if flavour in ('none', 'gpu', 'cpu'):
        return {'gpu': JAX_GPU, 'cpu': JAX_CPU}.get(flavour)
    return JAX_GPU if shutil.which('nvidia-smi') else JAX_CPU


# ---------------------------------------------------------------------------
# inspection
# ---------------------------------------------------------------------------
def probe(python, devices=False, timeout=120):
    """ Ask an interpreter what it has. Returns None when it does not answer.

    devices=False keeps the call cheap - listing the jax devices opens a CUDA
    context, which takes seconds the first time - so the checks that run inside
    Scipion do not ask for it.
    """
    if not python or not os.path.exists(python):
        return None
    try:
        out = subprocess.run([python, '-c', PROBE] + (['--devices'] if devices else []),
                             capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    for line in reversed(out.stdout.splitlines()):
        if line.startswith('{'):
            try:
                return json.loads(line)
            except ValueError:
                break
    return None


def describe(info):
    """ One readable line about an interpreter, for logs and for --report. """
    if info is None:
        return 'no environment (the binaries will run with the Scipion python)'
    parts = ['python %s' % info['python'],
             'numpy %s' % (info.get('numpy') or 'MISSING')]
    parts.append('scipy %s' % (info.get('scipy') or 'MISSING, no mask can be made'))
    for name in ('mrcfile', 'vitrio'):
        if info.get(name):
            parts.append('%s %s' % (name, info[name]))
    parts.append('jax %s' % (info.get('jax') or 'not installed, cpu/numpy only'))
    if info.get('devices'):
        parts.append('devices [%s]' % ', '.join(info['devices']))
    if str(info.get('hermes') or '').startswith('ERROR'):
        parts.append(info['hermes'])
    return ' | '.join(parts)


# ---------------------------------------------------------------------------
# creation
# ---------------------------------------------------------------------------
def _run(commands, dryRun):
    """ Run a list of argv, or only show it. Returns False when one failed. """
    for command in commands:
        print('   ', ' '.join(command))
        if dryRun:
            continue
        try:
            failed = subprocess.run(command).returncode
        except OSError as ex:  # an interpreter that is not where it was promised
            print('hermes: %s' % ex, file=sys.stderr)
            failed = True
        if failed:
            print('hermes: the command above failed, the environment is left '
                  'as it is.', file=sys.stderr)
            return False
    return True


def writeSourceLink(venvDir, dryRun):
    """ Make the plugin importable from the environment, without importing
    the Scipion installation it happens to be installed in.

    A .pth is appended to the end of sys.path, after the packages of the
    environment itself, so the numpy of the environment is the one that wins:
    that ordering is the whole reason this is a .pth and not PYTHONPATH, which
    is searched first and would let the dependencies of Scipion shadow ours.
    """
    try:
        out = subprocess.run([venvPython(venvDir), '-c',
                              'import site; print(site.getsitepackages()[0])'],
                             capture_output=True, text=True)
    except OSError as ex:
        print('hermes: %s' % ex, file=sys.stderr)
        return None
    site = out.stdout.strip()
    if out.returncode or not site or not os.path.isdir(site):
        return None
    path = os.path.join(site, PTH_NAME)
    print('    link %s -> %s' % (path, pluginSourceDir()))
    if not dryRun:
        with open(path, 'w') as fh:
            fh.write(pluginSourceDir() + '\n')
    return path


def create(venvDir, flavour='auto', basePython=None, dryRun=False):
    """ Create or complete the environment; True when it is usable. """
    basePython = basePython or sys.executable
    python = venvPython(venvDir)
    commands = []

    if not os.path.exists(python):
        print('hermes: creating the environment in %s' % venvDir)
        commands.append([basePython, '-m', 'venv', venvDir])
    else:
        print('hermes: refreshing the environment in %s' % venvDir)

    specs = requirements()
    jax = jaxSpec(flavour)
    if jax:
        specs = specs + [jax]
        print('hermes: jax will be installed as "%s"' % jax)
    if specs:
        commands.append([python, '-m', 'pip', 'install', *specs])

    if not _run(commands, dryRun):
        return False

    if writeSourceLink(venvDir, dryRun) is None and not dryRun:
        print('hermes: the environment was created but hermes cannot be '
              'imported from it.', file=sys.stderr)
        return False

    info = None if dryRun else probe(python)
    print('hermes: %s' % describe(info))
    if info and not info.get('jax') and flavour != 'none':
        print('hermes: jax did not make it in, the gain estimation will run on '
              'cpu with numpy.', file=sys.stderr)
    return True


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description='create the python environment used by the binaries of '
                    'hermes (the protocols themselves run inside Scipion and '
                    'need nothing of this)')
    parser.add_argument('--dir', dest='venvDir',
                        help='where the environment lives, default %s'
                             % defaultVenvDir())
    parser.add_argument('--python', dest='basePython',
                        help='interpreter to clone the environment from, '
                             'default the one running this script')
    flavour = parser.add_mutually_exclusive_group()
    flavour.add_argument('--gpu', dest='flavour', action='store_const',
                         const='gpu', help='install the CUDA build of jax')
    flavour.add_argument('--cpu', dest='flavour', action='store_const',
                         const='cpu', help='install the cpu build of jax')
    flavour.add_argument('--no-jax', dest='flavour', action='store_const',
                         const='none', help='numpy only, no jax at all')
    parser.set_defaults(flavour='auto')
    parser.add_argument('--report', action='store_true',
                        help='only say what is installed and what would be used')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the commands instead of running them')
    args = parser.parse_args(argv)

    venvDir = resolveVenvDir(args.venvDir)

    if args.report:
        info = probe(venvPython(venvDir), devices=True)
        print('environment : %s' % venvDir)
        print('source      : %s' % pluginSourceDir())
        print('interpreter : %s' % venvPython(venvDir))
        print('state       : %s' % describe(info))
        return 0 if info else 1

    return 0 if create(venvDir, args.flavour, args.basePython,
                       args.dry_run) else 1


if __name__ == '__main__':
    sys.exit(main())
