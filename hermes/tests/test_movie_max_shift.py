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
""" Movie maxshift tested in two halves.

The judge itself - the two measured numbers of a trajectory and the four
ways of combining them - is pure arithmetic over shift lists, and its
tests are unit tests: no project, no executor, no pixels. The protocol
around the judge is the Scipion part - the outputs, the micrographs that
travel with the decision, the streaming over an input that is already
closed, the verdicts that survive a Continue - and its tests launch it
inside a project, once on a hand-built set and once on the real output
of the hermes motion correction, which is where the micrographs come
from in a real run.

Run with (the environment of a Scipion installation is needed, see
hermes/tests/test_protocols.py for why each variable is there):

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
      python -m unittest hermes.tests.test_movie_max_shift
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    import pyworkflow as pw
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import Movie, MovieAlignment, SetOfMicrographs, \
        SetOfMovies
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the maxshift tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and
    # without one it cannot even be created. The Scipion command line
    # configures the domain from the installation; a plugin run straight
    # through pytest has none, so here is the one this deployment uses
    # anyway.
    pw.Config.setDomain('pwem')

from ..protocols.protocol_movie_max_shift import (REJ_AND, REJ_FRAME,
                                                  REJ_MOVIE, REJ_OR,
                                                  HermesProtMovieMaxShift,
                                                  judge_movie,
                                                  motion_numbers)


class TestMotionNumbers(unittest.TestCase):
    """ The two numbers of a trajectory, in pixels and in Angstroms. """

    def test_a_steady_drift(self):
        # 0.5 px per frame, pixel size 1.0: each step is 0.5 A, and the
        # path of 50 frames is 49 of them.
        x = [0.5 * i for i in range(50)]
        maxFrame, total = motion_numbers(x, [0.0] * 50, 1.0)
        self.assertAlmostEqual(maxFrame, 0.5)
        self.assertAlmostEqual(total, 24.5)

    def test_the_sampling_rate_converts_to_angstroms(self):
        x = [2.0 * i for i in range(10)]
        maxFrame, total = motion_numbers(x, [0.0] * 10, 1.2)
        self.assertAlmostEqual(maxFrame, 2.4)
        self.assertAlmostEqual(total, 21.6)

    def test_a_jump_and_a_wander_are_different_numbers(self):
        # The same total travel, one way a smooth wander, the other a
        # single jump: the total says the same, the frame number does
        # not, and that is the whole point of having the two.
        wander = [1.0 * i for i in range(21)]
        jump = [0.0] * 20 + [20.0]
        _, totalWander = motion_numbers(wander, [0.0] * 21, 1.0)
        maxJump, totalJump = motion_numbers(jump, [0.0] * 21, 1.0)
        self.assertAlmostEqual(totalWander, totalJump, places=6)
        self.assertGreater(maxJump, 10 * max(1.0, 1e-9))

    def test_fewer_than_two_frames_is_not_measured(self):
        # A single frame has no step: the judge lets the movie pass, and
        # there is no number to say anything with. (The np.max of the
        # empty diff of the C this ports would crash on exactly this.)
        self.assertEqual(motion_numbers([3.0], [1.0], 1.0), (None, None))
        self.assertEqual(motion_numbers([], [], 1.0), (None, None))

    def test_mismatched_lengths_take_the_shorter(self):
        # Only the first two pairs take part: one step of (1, 1).
        maxFrame, total = motion_numbers([0.0, 1.0, 2.0], [0.0, 1.0], 1.0)
        self.assertAlmostEqual(maxFrame, np.sqrt(2.0))
        self.assertAlmostEqual(total, np.sqrt(2.0))


class TestJudgeMovie(unittest.TestCase):
    """ The four rejection types of the C, on synthetic trajectories. """

    @staticmethod
    def straight(stepPx, nFrames, sampling=1.0):
        """ A movie drifting `stepPx` px every frame. """
        return [stepPx * i for i in range(nFrames)], [0.0] * nFrames

    def test_no_shifts_passes_without_measuring(self):
        for shifts in ((None, None), ([], []), ([0.0], [0.0])):
            reasons, maxFrame, total = judge_movie(shifts[0], shifts[1],
                                                   1.0, REJ_OR, 10.0, 45.0)
            self.assertEqual(reasons, [], shifts)
            self.assertIsNone(maxFrame, shifts)
            self.assertIsNone(total, shifts)

    def test_zero_shifts_pass(self):
        reasons, _, _ = judge_movie([0.0] * 10, [0.0] * 10, 1.0, REJ_OR,
                                    10.0, 45.0)
        self.assertEqual(reasons, [])

    def test_by_frame_rejects_the_jump(self):
        x, y = self.straight(0.5, 10)
        x[5] += 20.0  # one sudden step of 0.5 + 20 = 20.5 A
        reasons, maxFrame, _ = judge_movie(x, y, 1.0, REJ_FRAME, 10.0, 45.0)
        self.assertEqual([c for c, _ in reasons], ['frame'])
        self.assertAlmostEqual(maxFrame, 20.5)

    def test_by_movie_rejects_the_wander(self):
        # 2 A every frame: no single step over 10 A, but 39 steps of 2 A
        # are 78 A of travel.
        x, y = self.straight(2.0, 40)
        reasons, _, total = judge_movie(x, y, 1.0, REJ_MOVIE, 10.0, 45.0)
        self.assertEqual([c for c, _ in reasons], ['movie'])
        self.assertAlmostEqual(total, 78.0)

    def test_or_rejects_either(self):
        x, y = self.straight(0.5, 10)
        x[5] += 20.0
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_OR, 10.0, 45.0)
        self.assertEqual([c for c, _ in reasons], ['frame'])

        x, y = self.straight(2.0, 40)
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_OR, 10.0, 45.0)
        self.assertEqual([c for c, _ in reasons], ['movie'])

        reasons, _, _ = judge_movie(*self.straight(1.0, 10), 1.0, REJ_OR,
                                    10.0, 45.0)
        self.assertEqual(reasons, [])

    def test_and_requires_both(self):
        # A jump with little travel: the frame criterion is violated,
        # the movie one is not, and AND keeps it.
        x, y = self.straight(0.5, 10)
        x[5] += 20.0
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_AND, 10.0, 45.0)
        self.assertEqual(reasons, [])
        # A wander with no single jump: the same, for the other reason.
        reasons, _, _ = judge_movie(*self.straight(2.0, 40), 1.0, REJ_AND,
                                    10.0, 45.0)
        self.assertEqual(reasons, [])
        # And what violates both is rejected by both criteria at once.
        x, y = self.straight(2.0, 40)
        x[10] += 30.0
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_AND, 10.0, 45.0)
        self.assertEqual(sorted(c for c, _ in reasons), ['frame', 'movie'])

    def test_the_individual_types_ignore_their_other_criterion(self):
        # by frame: the total travel does not matter at all.
        x, y = self.straight(2.0, 40)  # 78 A of travel
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_FRAME, 10.0, 45.0)
        self.assertEqual(reasons, [])
        # by whole movie: the single steps do not matter at all.
        x, y = self.straight(0.5, 10)
        x[5] += 20.0
        reasons, _, _ = judge_movie(x, y, 1.0, REJ_MOVIE, 10.0, 45.0)
        self.assertEqual(reasons, [])


class TestMovieMaxShiftProtocol(BaseTest):
    """ The protocol around the judge, inside a project: a hand-built set
    of aligned movies, streaming over an input that is already closed,
    the verdicts that survive a Continue, and a summary that speaks over
    a reloaded protocol. """

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_maxshift_')

        movieSet = SetOfMovies(
            filename=os.path.join(cls.movieDir, 'movies.sqlite'))
        movieSet.setSamplingRate(1.0)

        def addMovie(number, alignment):
            # No dimensions: the protocol reads the stored alignment,
            # never the movie file, and a Movie's dimensions come from
            # the file, which there is none of. Every movie carries an
            # alignment object: the sqlite mapper takes the list of
            # stored attributes from the first appended item, so a set
            # that stores alignments cannot also hold a movie whose
            # alignment is None.
            movie = Movie()
            movie.setFileName('movie_%03d.mrcs' % number)
            movie.setAlignment(alignment)
            movieSet.append(movie)

        # 1: a steady 0.5 A step, 24.5 A of travel - passes everything.
        addMovie(1, MovieAlignment(first=1, last=50,
                                   xshifts=[0.5 * i for i in range(50)],
                                   yshifts=[0.0] * 50))
        # 2: a single 12.2 A jump, only 27.4 A of travel - the frame
        # criterion alone (a spike, so the step is 0.2 + 12, and the
        # return step 11.8).
        x = [0.2 * i for i in range(20)]
        x[10] += 12.0
        addMovie(2, MovieAlignment(first=1, last=20, xshifts=x,
                                   yshifts=[0.0] * 20))
        # 3: 2 A every frame, 98 A of travel, no single big step - the
        # movie criterion.
        addMovie(3, MovieAlignment(first=1, last=50,
                                   xshifts=[2.0 * i for i in range(50)],
                                   yshifts=[0.0] * 50))
        # 4: aligned but nothing measured - an empty shift list is what
        # xmipp itself guards on ('if shiftListX and shiftListY'), and
        # nothing to measure passes.
        addMovie(4, MovieAlignment(first=1, last=0, xshifts=[],
                                   yshifts=[]))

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

    def newMaxShift(self, **kwargs):
        kwargs.setdefault('batchSize', 3)
        # Three threads: the streaming generator is itself a step that
        # holds an execution node for the whole run, so two nodes (three
        # Scipion threads) are the minimum that can run the batches.
        kwargs.setdefault('numberOfThreads', 3)
        kwargs.setdefault('streamingSleepOnWait', 1)

        return self.newProtocol(HermesProtMovieMaxShift,
                                inputMovies=self.movieSet, **kwargs)

    def test_the_default_or_splits_the_set(self):
        prot = self.newMaxShift()
        self.launchProtocol(prot)

        # 1 (steady) and 4 (unmeasured) pass; 2 the frame criterion, 3
        # the movie one.
        self.assertEqual(prot.outputMovies.getSize(), 2)
        self.assertEqual(prot.outputMoviesDiscarded.getSize(), 2)

        byId = {movie.getObjId(): movie.clone()
                for movie in prot.outputMovies}
        self.assertEqual(sorted(byId), [1, 4])

        # The discarded ones say why, and they are disabled:
        comments = {}
        enabled = {}

        for movie in prot.outputMoviesDiscarded:
            comments[movie.getObjId()] = movie.getObjComment()
            enabled[movie.getObjId()] = movie.isEnabled()

        self.assertEqual(sorted(comments), [2, 3])
        # 0.2 A of steady drift plus the 12 A jump: 12.2 A is the step.
        self.assertIn('largest step between two frames is 12.2 A',
                      comments[2])
        self.assertIn('total travel is 98.0 A', comments[3])
        for value in enabled.values():
            self.assertFalse(value)
        for movie in prot.outputMovies:
            self.assertTrue(movie.isEnabled())

        # No micrographs in a hand-built set: the warning says so, and
        # the micrograph outputs are simply not there (a set that never
        # received an item is not created).
        self.assertFalse(hasattr(prot, 'outputMicrographs'))

        # And the summary must still speak over a protocol loaded afresh:
        # the web renders it in a child process whose runtime state is
        # all zeros.
        prot.verdicts = {}
        prot.decidedCount = 0
        prot.discardedCount = 0
        prot.inputSize = 0
        prot.failedIds = set()
        summary = '\n'.join(prot._summary())
        self.assertIn('4 movie(s) judged (2 accepted, 2 discarded)', summary)
        self.assertIn('Largest step between frames:', summary)
        self.assertNotIn('No movie has been judged', summary)

    def test_and_keeps_the_single_offenders(self):
        # 2 violates only the frame criterion, 3 only the movie one:
        # AND keeps both, and rejects nobody.
        prot = self.newMaxShift(rejType=REJ_AND)
        self.launchProtocol(prot)

        self.assertEqual(prot.outputMovies.getSize(), 4)
        self.assertFalse(hasattr(prot, 'outputMoviesDiscarded'))

    def test_by_frame_ignores_the_travel(self):
        prot = self.newMaxShift(rejType=REJ_FRAME, maxMovieShift=0.001)
        self.launchProtocol(prot)

        # Only the jump is out, though the travel of 3 is 98 A.
        self.assertEqual(prot.outputMoviesDiscarded.getSize(), 1)
        discarded = [movie.getObjId()
                     for movie in prot.outputMoviesDiscarded]
        self.assertEqual(discarded, [2])


class TestMaxShiftAfterMotionCorrection(BaseTest):
    """ The micrographs travel with the decision: the input is the real
    output of the hermes motion correction, and its micrographs - one
    per movie, by the movie's id - are split with the movies. """

    N_FRAMES = 8
    DIM = 256
    PIXEL_SIZE = 1.2
    #: (movie number, (dx per frame, dy per frame))
    TRAJECTORIES = {1: (0.5, -0.3), 2: (-0.8, 0.2), 3: (0.0, 0.4)}

    @classmethod
    def writeShiftedMovie(cls, path, shifts, seed=7):
        """ A speckle movie whose frames are displaced by `shifts` (px),
        the same writer the motion correction tests use. """
        import mrcfile

        rng = np.random.default_rng(seed)
        ref = rng.random((cls.DIM, cls.DIM)).astype(np.float32)
        ref = np.asarray(ref > 0.5, dtype=np.float32) * rng.random(
            (cls.DIM, cls.DIM)).astype(np.float32) * 100.0 + 10.0
        freqY = np.fft.fftfreq(cls.DIM)[:, None]
        freqX = np.fft.rfftfreq(cls.DIM)[None, :]
        refFft = np.fft.rfft2(ref)
        frames = []

        for dx, dy in shifts:
            ramp = np.exp(-2j * np.pi * (freqX * dx + freqY * dy))
            frames.append(np.fft.irfft2(refFft * ramp, s=(cls.DIM, cls.DIM)))

        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.stack(frames).astype(np.float32))
            mrc.voxel_size = cls.PIXEL_SIZE

        return path

    @classmethod
    def setUpClass(cls):
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_maxshift_mc_')

        for number, (vx, vy) in cls.TRAJECTORIES.items():
            cls.writeShiftedMovie(
                os.path.join(cls.movieDir, 'movie_%03d.mrcs' % number),
                [(vx * i, vy * i) for i in range(cls.N_FRAMES)],
                seed=number)

        setupTestProject(cls)

        from pwem.protocols import ProtImportMovies
        cls.protImport = cls.newProtocol(
            ProtImportMovies, filesPath=cls.movieDir,
            filesPattern='movie_*.mrcs', doseInitial=0.0,
            dosePerFrame=1.0, samplingRate=cls.PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

        # A small motion correction: it is the parent of the test, the
        # one whose outputMicrographs must follow the decisions.
        from ..protocols import HermesProtMotionCorrection
        cls.protMc = cls.newProtocol(
            HermesProtMotionCorrection, inputMovies=cls.protImport.outputMovies,
            batchSize=2, binFactor=2.0, patchX=0, patchY=0,
            numberOfThreads=3)
        cls.launchProtocol(cls.protMc)

        if cls.protMc.isFailed():
            raise RuntimeError('motion correction failed: %s'
                               % cls.protMc.getStatusMessage())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def test_the_micrographs_follow_the_decision(self):
        # Thresholds loose enough that every one of the three small
        # synthetic movies passes: the point here is the propagation,
        # and a discarded half of the run would make the split harder
        # to read.
        prot = self.newProtocol(
            HermesProtMovieMaxShift, inputMovies=self.protMc.outputMovies,
            maxFrameShift=1000.0, maxMovieShift=1000.0, batchSize=2,
            numberOfThreads=3, streamingSleepOnWait=1)
        self.launchProtocol(prot)

        self.assertEqual(prot.outputMovies.getSize(), len(self.TRAJECTORIES))
        self.assertFalse(hasattr(prot, 'outputMoviesDiscarded'))

        # The micrographs of the alignment, one per accepted movie, by
        # the movie's id:
        mics = prot.outputMicrographs
        self.assertEqual(mics.getSize(), len(self.TRAJECTORIES))
        micIds = {mic.getObjId() for mic in mics}
        movieIds = {movie.getObjId() for movie in prot.outputMovies}
        self.assertEqual(micIds, movieIds)
        for mic in mics:
            self.assertTrue(mic.isEnabled())

        # The sampling rate of the micrograph set is the binned one of
        # the alignment, not the one of the movies:
        self.assertAlmostEqual(mics.getSamplingRate(),
                               self.protMc.outputMicrographs.getSamplingRate(),
                               places=6)


if __name__ == '__main__':
    unittest.main()
