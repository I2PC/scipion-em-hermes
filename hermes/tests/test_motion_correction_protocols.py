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
""" Protocol test of the motion correction, run inside Scipion.

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
    python -m unittest hermes.tests.test_motion_correction_protocols

The movies are synthetic speckle shifted by a known trajectory, so the
alignment the protocol publishes can be checked against the truth: the shifts
it stores are the displacement of each frame from the first, and that is what
was applied to the frames. The micrographs must exist, on the binned grid,
with the binned sampling rate.
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    import pyworkflow as pw
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.protocols import ProtImportMovies
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    pw.Config.setDomain('pwem')

from ..protocols import HermesProtMotionCorrection
from ..protocols.protocol_motion_correction import gainShapeAfter
from ..lib.constants import ATTR_MC_DRIFT, ATTR_MC_UNMODELLED

N_FRAMES = 10
DIM = 512
PIXEL_SIZE = 1.2
BIN_FACTOR = 2.0
#: (movie number, (dx per frame, dy per frame)): every frame of a movie is the
#: reference speckle displaced by the trajectory of that movie.
TRAJECTORIES = {1: (0.7, -0.4), 2: (-1.1, 0.3), 3: (0.0, 0.9)}


def writeShiftedMovie(path, shifts, samplingRate=1.0, seed=7):
    """ A speckle movie whose frames are displaced by `shifts` (px).

    The displacement is done in Fourier space, so the truth the test compares
    against is exact and not an interpolation artefact of the writer.
    """
    import mrcfile
    import numpy as np

    rng = np.random.default_rng(seed)
    ref = rng.random((DIM, DIM)).astype(np.float32)
    ref = np.asarray(ref > 0.5, dtype=np.float32) * rng.random(
        (DIM, DIM)).astype(np.float32) * 100.0 + 10.0

    freqY = np.fft.fftfreq(DIM)[:, None]
    freqX = np.fft.rfftfreq(DIM)[None, :]
    refFft = np.fft.rfft2(ref)

    frames = []

    for dx, dy in shifts:
        ramp = np.exp(-2j * np.pi * (freqX * dx + freqY * dy))
        frames.append(np.fft.irfft2(refFft * ramp, s=(DIM, DIM)))

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.stack(frames).astype(np.float32))
        mrc.voxel_size = samplingRate

    return path


class TestMotionCorrection(BaseTest):

    @classmethod
    def setUpClass(cls):
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_mc_movies_')
        cls.truth = {}

        for number, (vx, vy) in TRAJECTORIES.items():
            shifts = [(vx * i, vy * i) for i in range(N_FRAMES)]
            cls.truth[number] = shifts
            writeShiftedMovie(
                os.path.join(cls.movieDir, 'movie_%03d.mrcs' % number),
                shifts, samplingRate=PIXEL_SIZE, seed=number)

        setupTestProject(cls)

        cls.protImport = cls.newProtocol(
            ProtImportMovies,
            filesPath=cls.movieDir,
            filesPattern='movie_*.mrcs',
            doseInitial=0.0,
            dosePerFrame=1.0,
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def runCorrection(self, **kwargs):
        params = {'inputMovies': self.protImport.outputMovies,
                  'batchSize': 2,
                  'binFactor': BIN_FACTOR,
                  'patchX': 0, 'patchY': 0,
                  'numberOfThreads': 3}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtMotionCorrection, **params)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('motion correction failed: %s' % prot.getStatusMessage())

        return prot

    def test_recovers_the_trajectories(self):
        prot = self.runCorrection()

        self.assertEqual(prot.outputMovies.getSize(), len(TRAJECTORIES))
        self.assertEqual(prot.outputMicrographs.getSize(), len(TRAJECTORIES))

        for movie in prot.outputMovies:
            truth = self.truth[movie.getObjId()]
            alignment = movie.getAlignment()
            self.assertIsNotNone(alignment, 'movie %d carries no alignment'
                                 % movie.getObjId())
            first, last = alignment.getRange()
            self.assertEqual((first, last), (1, N_FRAMES))

            xshifts, yshifts = alignment.getShifts()
            self.assertEqual(len(xshifts), N_FRAMES)

            # The shifts the protocol publishes are the physical displacement of
            # each frame from the first, the same sign on both axes (see the
            # protocol docstring). The frames were written with a phase ramp of
            # -(dx,dy), which moves their content by +(dx,dy), and that is what
            # the alignment measures and reports - so the recovered shifts track
            # the truth directly on x and on y alike.
            dx = np.array(xshifts) - (np.array(truth)[:, 0] - truth[0][0])
            dy = np.array(yshifts) - (np.array(truth)[:, 1] - truth[0][1])
            self.assertLess(np.sqrt(np.mean(dx ** 2 + dy ** 2)), 0.5,
                            'movie %d: rms shift error %.3f px'
                            % (movie.getObjId(),
                               np.sqrt(np.mean(dx ** 2 + dy ** 2))))

    def test_micrographs_are_on_the_binned_grid(self):
        prot = self.runCorrection()

        for mic in prot.outputMicrographs:
            self.assertTrue(os.path.exists(mic.getFileName()),
                            'missing %s' % mic.getFileName())
            self.assertAlmostEqual(mic.getSamplingRate(),
                                   PIXEL_SIZE * BIN_FACTOR)

            import mrcfile
            with mrcfile.open(mic.getFileName()) as mrc:
                ny, nx = mrc.data.shape[-2:]

            self.assertEqual((ny, nx), (int(DIM / BIN_FACTOR),
                                        int(DIM / BIN_FACTOR)))
            self.assertTrue(mic.plotGlobal.getFileName()
                            and os.path.exists(mic.plotGlobal.getFileName()))

            # The drift and the unmodelled motion reach the micrograph as
            # attributes (columns of the set), not as a label or a comment.
            self.assertTrue(hasattr(mic, ATTR_MC_DRIFT)
                            and hasattr(mic, ATTR_MC_UNMODELLED))
            self.assertGreaterEqual(getattr(mic, ATTR_MC_DRIFT).get(), 0.0)
            self.assertGreaterEqual(getattr(mic, ATTR_MC_UNMODELLED).get(),
                                    0.0)

    def test_super_resolution_halves_the_pixel(self):
        """ Post-acquisition super resolution: the frames are pixel-doubled, so
        the micrograph is twice as large on each axis and its pixel is halved,
        and the alignment still recovers the same trajectory.
        """
        prot = self.runCorrection(superResolution=True)

        # The set declares the halved pixel, not the binned input.
        self.assertAlmostEqual(prot.outputMicrographs.getSamplingRate(),
                               PIXEL_SIZE * BIN_FACTOR / 2.0)

        for mic in prot.outputMicrographs:
            self.assertAlmostEqual(mic.getSamplingRate(),
                                   PIXEL_SIZE * BIN_FACTOR / 2.0)

            import mrcfile
            with mrcfile.open(mic.getFileName()) as mrc:
                ny, nx = mrc.data.shape[-2:]

            # the working grid is DIM x 2, binned by BIN_FACTOR
            self.assertEqual((ny, nx), (int(DIM * 2 / BIN_FACTOR),
                                        int(DIM * 2 / BIN_FACTOR)))

        # The doubling must not break the alignment: the recovered shifts are in
        # px of the finer grid, so the truth (in native px) is half of them.
        for movie in prot.outputMovies:
            truth = self.truth[movie.getObjId()]
            xshifts, yshifts = movie.getAlignment().getShifts()
            dx = np.array(xshifts) / 2.0 - (np.array(truth)[:, 0] - truth[0][0])
            dy = np.array(yshifts) / 2.0 - (np.array(truth)[:, 1] - truth[0][1])
            self.assertLess(np.sqrt(np.mean(dx ** 2 + dy ** 2)), 0.5,
                            'movie %d: rms shift error %.3f native px'
                            % (movie.getObjId(),
                               np.sqrt(np.mean(dx ** 2 + dy ** 2))))

    def test_the_patch_stage_also_produces(self):
        prot = self.runCorrection(patchX=2, patchY=2)
        self.assertEqual(prot.outputMicrographs.getSize(), len(TRAJECTORIES))

        # The local correction travels with the movie: the patch shifts, the
        # centres they were measured at, and the geometry to read them back,
        # as columns of the alignment.
        alignment = next(iter(prot.outputMovies)).getAlignment()
        self.assertTrue(hasattr(alignment, '_patchShifts')
                        and hasattr(alignment, '_patchGrid')
                        and hasattr(alignment, '_patchCenters'))
        nPatches = 2 * 2
        self.assertEqual(len(alignment._patchShifts), N_FRAMES * nPatches * 2)
        # A new CsvList reads back as strings (the flat hydrator has no pType
        # for it), so the consumer casts - exactly what a downstream protocol
        # applying this warp must do.
        grid = [int(v) for v in alignment._patchGrid]
        self.assertEqual(grid[0], 2)   # patchX
        self.assertEqual(grid[1], 2)   # patchY
        self.assertEqual(grid[6], N_FRAMES)
        self.assertEqual(grid[7], nPatches)
        # the shifts are numeric, not just parseable
        self.assertTrue(all(isinstance(float(v), float)
                            for v in alignment._patchShifts))
        # one centre per patch, one pair each, inside the plane it refers to
        centers = [int(v) for v in alignment._patchCenters]
        self.assertEqual(len(centers), nPatches * 2)
        planeNx, planeNy = grid[4], grid[5]
        self.assertTrue(all(0 <= centers[2 * p] < planeNx
                            and 0 <= centers[2 * p + 1] < planeNy
                            for p in range(nPatches)))

    def test_outputs_close_when_the_input_is_over(self):
        prot = self.runCorrection()
        self.assertFalse(prot.outputMovies.isStreamOpen(),
                         'the outputs must close with the input')
        self.assertFalse(prot.outputMicrographs.isStreamOpen())


class TestGainShapeAfter(unittest.TestCase):
    """ The shape a gain takes after the orientation the program gives it:
    rot90 first (odd rotations swap the sides), then the mirror (which
    never does). """

    def test_only_odd_rotations_swap_the_sides(self):
        self.assertEqual(gainShapeAfter((200, 300), 0), (200, 300))
        self.assertEqual(gainShapeAfter((200, 300), 1), (300, 200))
        self.assertEqual(gainShapeAfter((200, 300), 2), (200, 300))
        self.assertEqual(gainShapeAfter((200, 300), 3), (300, 200))

    def test_the_mirror_never_moves_the_shape(self):
        for rotations in range(4):
            for flip in (1, 2):
                self.assertEqual(
                    gainShapeAfter((200, 300), rotations, flip),
                    gainShapeAfter((200, 300), rotations))


class TestGainShapeValidation(BaseTest):
    """ The validation catches the gain that cannot be multiplied with the
    frames before the run starts: Protocol 34 lost every movie of its run
    to a reference that was the transpose of the frames, and the two file
    headers know that without reading a pixel. The movies here are
    deliberately not square - a square frame cannot tell a transposition
    apart, which is half of why this went unnoticed. """

    #: rows, cols of the movie frames
    FRAME = (200, 300)

    @classmethod
    def setUpClass(cls):
        import mrcfile
        from pwem.objects import Movie, SetOfMovies

        setupTestProject(cls)
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_mc_gain_')

        movieSet = SetOfMovies(
            filename=os.path.join(cls.movieDir, 'movies.sqlite'))
        movieSet.setSamplingRate(1.0)

        for number in range(1, 3):
            path = os.path.join(cls.movieDir, 'movie_%03d.mrcs' % number)
            with mrcfile.new(path, overwrite=True) as mrc:
                mrc.set_data(np.ones((3,) + cls.FRAME, dtype=np.float32))
            movie = Movie()
            movie.setFileName(path)
            movieSet.append(movie)

        movieSet.write()
        movieSet.close()

        cls.movieSet = SetOfMovies(
            filename=os.path.join(cls.movieDir, 'movies.sqlite'))
        cls.movieSet.loadAllProperties()
        cls.proj.mapper.store(cls.movieSet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def writeGain(self, shape):
        import mrcfile
        path = os.path.join(self.movieDir, 'gain_%d_%d.mrc' % shape)
        with mrcfile.new(path, overwrite=True) as mrc:
            mrc.set_data(np.ones(shape, dtype=np.float32))
        return path

    def gainErrorsOf(self, gainPath, **kwargs):
        kwargs.setdefault('gainRot', 0)
        kwargs.setdefault('gainFlip', 0)
        self.movieSet.setGain(gainPath)
        self.movieSet.write()
        prot = self.newProtocol(HermesProtMotionCorrection,
                                inputMovies=self.movieSet,
                                numberOfThreads=3, **kwargs)
        return [error for error in prot._validate()
                if 'gain' in error.lower()]

    def test_matching_gain_passes(self):
        self.assertEqual(self.gainErrorsOf(self.writeGain(self.FRAME)), [])

    def test_transposed_gain_is_caught(self):
        errors = self.gainErrorsOf(self.writeGain(self.FRAME[::-1]))
        self.assertEqual(len(errors), 1)
        self.assertIn('do not match', errors[0])
        # and the message names the remedy: the rotation that swaps sides
        self.assertIn('90', errors[0])

    def test_transposed_gain_with_the_right_rotation_passes(self):
        self.assertEqual(
            self.gainErrorsOf(self.writeGain(self.FRAME[::-1]), gainRot=1),
            [])

    def test_gain_of_another_detector_is_caught_whatever_the_rotation(self):
        for gainRot in range(4):
            errors = self.gainErrorsOf(self.writeGain((100, 100)),
                                       gainRot=gainRot)
            self.assertEqual(len(errors), 1, 'rot %d' % gainRot)


if __name__ == '__main__':
    unittest.main()
