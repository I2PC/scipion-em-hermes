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


if __name__ == '__main__':
    unittest.main()
