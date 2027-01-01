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
""" Load reduction tested in two halves.

The rule - which positions of every twenty entries are dropped - is pure
arithmetic, and its tests are unit tests: no project, no executor, no
pixels. The protocol around it is the Scipion part - an output of the
input's own class, described by the input (the gain of movies included),
the survivors keeping their ids and what they carry, streaming over an
input that is already closed - and its tests launch it inside a project
on hand-built sets: a SetOfMovies, to check the properties that only
movies carry, and a SetOfMicrographs, to check that the protocol really
is for any set.

Run with (the environment of a Scipion installation is needed, see
hermes/tests/test_protocols.py for why each variable is there):

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
      python -m unittest hermes.tests.test_load_reduction
"""
import os
import shutil
import tempfile
import unittest

try:
    import pyworkflow as pw
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import Acquisition, Micrograph, Movie, MovieAlignment, \
        SetOfMicrographs, SetOfMovies
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the load reduction tests need a Scipion '
                            'installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and
    # without one it cannot even be created. The Scipion command line
    # configures the domain from the installation; a plugin run straight
    # through pytest has none, so here is the one this deployment uses
    # anyway.
    pw.Config.setDomain('pwem')

from ..protocols.protocol_load_reduction import (PERIOD, REDUCTIONS,
                                                 HermesProtLoadReduction,
                                                 survives,
                                                 _isEmptyProperty)


class TestSurvives(unittest.TestCase):
    """ Which positions of the arrival survive each reduction. """

    @staticmethod
    def dropped(positions, k):
        return [p for p in positions if not survives(p, k)]

    def test_nothing_dropped_keeps_everything(self):
        self.assertEqual(self.dropped(range(1, 101), 0), [])

    def test_five_percent_drops_every_twentieth(self):
        self.assertEqual(self.dropped(range(1, 101), 1),
                         [20, 40, 60, 80, 100])

    def test_ten_percent_drops_every_tenth(self):
        self.assertEqual(self.dropped(range(1, 41), 2), [10, 20, 30, 40])

    def test_fifteen_percent_spreads_its_three(self):
        # Bresenham over a period of 20: the drops fall at 7, 14 and 20 -
        # not clumped at the start of the group, so the flow that leaves
        # is as regular as the flow that entered.
        first = self.dropped(range(1, 21), 3)
        self.assertEqual(first, [7, 14, 20])
        # And they keep their distance: no two entries dropped together.
        every = self.dropped(range(1, 201), 3)
        self.assertTrue(all(b - a > 1 for a, b in zip(every, every[1:])))

    def test_every_window_of_twenty_loses_exactly_k(self):
        # The promise of the reduction, for every value on offer and
        # wherever the window of twenty starts in the stream.
        for k in range(1, PERIOD):
            for start in range(1, 61):
                window = range(start, start + PERIOD)
                self.assertEqual(
                    len(self.dropped(window, k)), k,
                    'window at %d dropping %s of every %d'
                    % (start, REDUCTIONS[k], PERIOD))

    def test_ninety_five_percent_keeps_one_of_twenty(self):
        kept = [p for p in range(1, 41) if survives(p, 19)]
        self.assertEqual(kept, [1, 21])


class TestEmptyProperty(unittest.TestCase):
    """ What counts as a set-level property carrying nothing yet. """

    def test_nothing_in_any_shape(self):
        self.assertTrue(_isEmptyProperty(None))
        self.assertTrue(_isEmptyProperty(''))
        self.assertTrue(_isEmptyProperty(0.0))
        # A frames range with no last frame, in either of the shapes
        # pwem reads it in: (first, last) and (first, last, increment).
        self.assertTrue(_isEmptyProperty((0, 0)))
        self.assertTrue(_isEmptyProperty((0, 0, 1)))

    def test_something(self):
        self.assertFalse(_isEmptyProperty('gain8000.raw'))
        self.assertFalse(_isEmptyProperty(1.35))
        self.assertFalse(_isEmptyProperty((1, 41)))
        self.assertFalse(_isEmptyProperty((1, 41, 1)))
        # An object that does not unpack as a frames range carries
        # whatever it carries: not empty.
        self.assertFalse(_isEmptyProperty(object()))


class TestNativeSetClass(unittest.TestCase):
    """ The class the output is built from, when the input's own type is
    not a class pwem defines: pyworkflow subclasses the classes of
    protocol outputs, and ScipionWeb wraps the sets of a run in a runtime
    class that cannot be instantiated for a new file (its load asks the
    web's mapper factory, which only the loaded set has - the failure
    that made Protocol 32 die). The output comes from the pwem class
    underneath, as in the rest of the plugin. """

    class PostgresqlRuntimeSetMixin:
        """ The name the web's runtime mixin has. """

    class WrappedSetOfMovies(PostgresqlRuntimeSetMixin, SetOfMovies):
        """ Stands in for the class the web builds, built the same way
        (postgresql_runtime_set_factory._getRuntimeSetClass): the mixin
        over the native class, the native class's name and module
        spoofed onto it, the native class carried as
        _postgresqlNativeSetClass. The spoofing is what defeated the
        first fix - nothing about this class says it is not pwem's own,
        not even its module. """
        __module__ = 'pwem.objects.data'
        _postgresqlNativeSetClass = SetOfMovies

    class DynamicSetOfMovies(SetOfMovies):
        """ Stands in for pyworkflow's subclasses of protocol outputs:
        no web involved, the pwem class is found in the bases. """

    @staticmethod
    def _aSet(theClass):
        return theClass(filename=os.path.join(
            tempfile.mkdtemp(prefix='lr_native_'), 'movies.sqlite'))

    def test_plain_class_is_its_own(self):
        theSet = self._aSet(SetOfMovies)
        self.assertIs(HermesProtLoadReduction._nativeSetClass(theSet),
                      SetOfMovies)
        theSet.close()

    def test_wrapper_gives_the_native_class_it_carries(self):
        theSet = self._aSet(self.WrappedSetOfMovies)
        self.assertIs(HermesProtLoadReduction._nativeSetClass(theSet),
                      SetOfMovies)
        theSet.close()

    def test_pyworkflow_subclass_gives_the_pwem_class_in_its_bases(self):
        theSet = self._aSet(self.DynamicSetOfMovies)
        self.assertIs(HermesProtLoadReduction._nativeSetClass(theSet),
                      SetOfMovies)
        theSet.close()


class TestLoadReductionOnMovies(BaseTest):
    """ The protocol around the rule, on a set of movies: the output is
    a SetOfMovies described by the input - sampling rate, acquisition,
    and the gain and dark reference and frames range that only movies
    carry - and the survivors keep their ids, their alignment and their
    acquisition. """

    N_MOVIES = 40
    #: The positions dropped by a 15 % reduction (k = 3) within 1..40.
    DROPPED_AT_15 = [7, 14, 20, 27, 34, 40]

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_reduction_')

        movieSet = SetOfMovies(
            filename=os.path.join(cls.movieDir, 'movies.sqlite'))
        movieSet.setSamplingRate(1.35)
        movieSet.setAcquisition(Acquisition(magnification=60000,
                                            voltage=300.0,
                                            sphericalAberration=2.7,
                                            amplitudeContrast=0.1))

        for number in range(1, cls.N_MOVIES + 1):
            # No movie file: the protocol copies entries, it never reads
            # one. The alignment is the property that must survive the
            # copy, and the frames range travels on the items as the
            # motion correction leaves it.
            movie = Movie()
            movie.setFileName('movie_%03d.mrcs' % number)
            movie.setAlignment(MovieAlignment(
                first=1, last=5,
                xshifts=[0.1 * number * i for i in range(5)],
                yshifts=[0.0] * 5))
            movie.setFramesRange((1, 41))
            movieSet.append(movie)

        movieSet.setGain('gain8000.raw')
        movieSet.setDark('dark8000.raw')
        movieSet.setFramesRange((1, 41))
        movieSet.write()
        movieSet.close()

        cls.movieSet = SetOfMovies(
            filename=os.path.join(cls.movieDir, 'movies.sqlite'))
        cls.movieSet.loadAllProperties()
        # A pointer is stored as the object id of its target inside the
        # database of the protocol, so a hand-built set - even with its
        # items in a sqlite of its own - has to be stored in the project
        # to be pointable.
        cls.proj.mapper.store(cls.movieSet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def newReduction(self, **kwargs):
        kwargs.setdefault('batchSize', 10)
        # Three threads: the streaming generator is itself a step that
        # holds an execution node for the whole run, so two nodes (three
        # Scipion threads) are the minimum that can run the batches.
        kwargs.setdefault('numberOfThreads', 3)
        kwargs.setdefault('streamingSleepOnWait', 1)

        return self.newProtocol(HermesProtLoadReduction,
                                inputSet=self.movieSet, **kwargs)

    def test_fifteen_percent_copies_the_survivors(self):
        prot = self.newReduction(reduction=3)
        self.launchProtocol(prot)

        kept = sorted(movie.getObjId() for movie in prot.outputSet)
        self.assertEqual(kept, [number
                                for number in range(1, self.N_MOVIES + 1)
                                if number not in self.DROPPED_AT_15])
        self.assertEqual(prot.outputSet.getSize(),
                         self.N_MOVIES - len(self.DROPPED_AT_15))

        # An output of the input's own kind of set.
        self.assertIsInstance(prot.outputSet, SetOfMovies)

        # And described by the input: what copyInfo carries for movies,
        # the properties the downstream protocols cannot do without.
        self.assertAlmostEqual(prot.outputSet.getSamplingRate(), 1.35)
        self.assertEqual(prot.outputSet.getGain(), 'gain8000.raw')
        self.assertEqual(prot.outputSet.getDark(), 'dark8000.raw')
        self.assertEqual(tuple(prot.outputSet.getFramesRange()), (1, 41))
        self.assertAlmostEqual(
            prot.outputSet.getAcquisition().getVoltage(), 300.0)

        # The survivors carry what the input movies carried: the
        # alignment, and the acquisition their set declared but they did
        # not hold themselves.
        for movie in prot.outputSet:
            number = movie.getObjId()
            shiftX, shiftY = movie.getAlignment().getShifts()
            self.assertAlmostEqual(shiftX[3], 0.3 * number, places=9)
            self.assertEqual(list(shiftY), [0.0] * 5)
            self.assertAlmostEqual(
                movie.getAcquisition().getVoltage(), 300.0)

        # The summary must still speak over a protocol loaded afresh:
        # the web renders it in a child process whose runtime state is
        # all zeros.
        prot.copiedIds = set()
        prot.droppedIds = set()
        prot.inputSize = 0
        summary = '\n'.join(prot._summary())
        self.assertIn('15 %', summary)
        self.assertIn('%d entries arrived, %d copied'
                      % (self.N_MOVIES, len(kept)), summary)
        self.assertIn('%d entries were dropped'
                      % len(self.DROPPED_AT_15), summary)

    def test_zero_percent_is_the_identity(self):
        prot = self.newReduction(reduction=0)
        self.launchProtocol(prot)

        self.assertEqual(sorted(movie.getObjId() for movie in prot.outputSet),
                         list(range(1, self.N_MOVIES + 1)))
        self.assertEqual(prot.outputSet.getGain(), 'gain8000.raw')

    def test_ninety_five_percent_keeps_the_few(self):
        prot = self.newReduction(reduction=19)
        self.launchProtocol(prot)

        self.assertEqual(sorted(movie.getObjId() for movie in prot.outputSet),
                         [1, 21])


class TestLoadReductionOnMicrographs(BaseTest):
    """ Any kind of set: the same protocol over a SetOfMicrographs, an
    output of that class and described by that input. """

    N_MICS = 25

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.micDir = tempfile.mkdtemp(prefix='hermes_reduction_mics_')

        micSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        micSet.setSamplingRate(1.0)
        micSet.setAcquisition(Acquisition(magnification=50000,
                                          voltage=300.0,
                                          sphericalAberration=2.7,
                                          amplitudeContrast=0.1))

        for number in range(1, cls.N_MICS + 1):
            mic = Micrograph()
            mic.setFileName('micrograph_%03d.mrc' % number)
            micSet.append(mic)

        micSet.write()
        micSet.close()

        cls.micSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        cls.micSet.loadAllProperties()
        cls.proj.mapper.store(cls.micSet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    def test_five_percent_of_micrographs(self):
        prot = self.newProtocol(HermesProtLoadReduction,
                                inputSet=self.micSet, reduction=1,
                                batchSize=10, numberOfThreads=3,
                                streamingSleepOnWait=1)
        self.launchProtocol(prot)

        # 5 % of 25: the twentieth micrograph is the one that goes.
        kept = sorted(mic.getObjId() for mic in prot.outputSet)
        self.assertEqual(kept, [n for n in range(1, self.N_MICS + 1)
                                if n != 20])
        self.assertIsInstance(prot.outputSet, SetOfMicrographs)
        self.assertAlmostEqual(prot.outputSet.getSamplingRate(), 1.0)

        # The items arrive with the acquisition of their set filled in:
        # an item read on its own does not carry it, and a downstream
        # protocol would see no voltage for it.
        for mic in prot.outputSet:
            self.assertAlmostEqual(
                mic.getAcquisition().getVoltage(), 300.0)


if __name__ == '__main__':
    unittest.main()
