# ******************************************************************************
# *
# * Authors:     Carlos Oscar Sorzano (coss@cnb.csic.es)
# *
# * Unidad de  Bioinformatica de Bigelow - Grupo de Vision por Computador
# * Departamento de Analisis Biologico - Centro Nacional de Biotecnologia
# *
# * This software is a Scipion plugin for the calculation of electron
# * microscopy image processing.
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# ******************************************************************************
""" Contract that every protocol of the plugin must honour.

A protocol must declare its possible outputs (`_possibleOutputs`): the label
that tells Scipion - and ScipionWeb - what the protocol may produce BEFORE it
has run, which is what allows connecting protocols in the workflow editor.
These tests are the guard that a new protocol does not join the plugin
without it.
"""
import unittest

from pyworkflow.protocol import Protocol

from hermes import protocols as hermesProtocols


def hermesProtocolClasses():
    """ Every protocol class the plugin exports from hermes.protocols. """
    found = []
    for name in sorted(dir(hermesProtocols)):
        cls = getattr(hermesProtocols, name)
        if (isinstance(cls, type) and issubclass(cls, Protocol)
                and cls.__module__.startswith('hermes.protocols')):
            found.append(cls)
    return found


def declaredPossibleOutputs(cls):
    """ The `_possibleOutputs` the protocol declares on itself, or None when
    it only inherits it from the framework (which is no declaration).
    """
    for klass in cls.__mro__:
        if not klass.__module__.startswith('hermes.protocols'):
            break
        if '_possibleOutputs' in klass.__dict__:
            return klass.__dict__['_possibleOutputs']
    return None


class TestPossibleOutputs(unittest.TestCase):
    def testEveryProtocolDeclaresItsPossibleOutputs(self):
        classes = hermesProtocolClasses()
        self.assertGreaterEqual(len(classes), 10,
                                'the plugin protocols are not exported')

        for cls in classes:
            with self.subTest(protocol=cls.__name__):
                declared = declaredPossibleOutputs(cls)
                if isinstance(declared, property):
                    # A dynamic output - its name and class belong to the
                    # input, as in trigger data. It must be readable through
                    # the instance, which is how pyworkflow reads it.
                    continue
                self.assertIsInstance(
                    declared, dict,
                    '%s must define _possibleOutputs, the outputs it may '
                    'produce and their classes, so that Scipion can connect '
                    'it before it runs' % cls.__name__)
                self.assertTrue(declared,
                                '%s declares no output at all' % cls.__name__)
                for outputName, outputClass in declared.items():
                    self.assertIsInstance(outputName, str)
                    self.assertTrue(outputName.isidentifier(),
                                    'output %r is not a name' % outputName)
                    self.assertIsInstance(
                        outputClass, type,
                        '%s.%s must carry a class' % (cls.__name__,
                                                      outputName))


class TestMenu(unittest.TestCase):
    """ Every protocol must be placed in the menu of at least one view of
    hermes/protocols.conf. ScipionWeb builds its protocol tree (the drawer
    that Ctrl+F opens) from that file: a protocol missing from it is only
    reachable through the `All` view, and is invisible to a search inside
    the working views - which reads as "the protocol does not exist".
    """

    def _menuProtocolNames(self):
        import json
        import os
        from configparser import ConfigParser

        import hermes
        confPath = os.path.join(os.path.dirname(hermes.__file__),
                                'protocols.conf')
        self.assertTrue(os.path.exists(confPath),
                        'the plugin menu file %s is missing' % confPath)

        cp = ConfigParser()
        cp.optionxform = str  # keep case, as pyworkflow does
        cp.read(confPath)
        self.assertTrue(cp.has_section('PROTOCOLS'),
                        '%s has no PROTOCOLS section' % confPath)

        names = set()

        def walk(items):
            for item in items:
                if item.get('tag') == 'protocol':
                    names.add(item['value'])
                walk(item.get('children', []))

        for view in cp.options('PROTOCOLS'):
            walk(json.loads(cp.get('PROTOCOLS', view)))
        return names

    def testEveryProtocolIsInTheMenu(self):
        inMenu = self._menuProtocolNames()
        for cls in hermesProtocolClasses():
            with self.subTest(protocol=cls.__name__):
                self.assertIn(
                    cls.__name__, inMenu,
                    '%s is not placed in hermes/protocols.conf, so it only '
                    'shows under `All` in ScipionWeb and Ctrl+F does not '
                    'find it in the working views' % cls.__name__)

    def testTheMenuKnowsOnlyRealProtocols(self):
        exported = {cls.__name__ for cls in hermesProtocolClasses()}
        for name in sorted(self._menuProtocolNames()):
            with self.subTest(protocol=name):
                self.assertIn(
                    name, exported,
                    'hermes/protocols.conf offers %s, which the plugin no '
                    'longer exports' % name)


if __name__ == '__main__':
    unittest.main()
