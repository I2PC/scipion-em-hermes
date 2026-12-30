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
""" End to end test of the gain program.

 Synthetic movies, the program launched as a subprocess exactly as the protocol
 does it, and the files it leaves behind inspected.

 Needs vitrio (the default reader) and mrcfile to write the test movies; it is
 skipped when they are missing.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import hermes
from hermes.lib.constants import GAIN_FILE_PATTERN, GAIN_STATS_PATTERN

NEEDS_READERS = (importlib.util.find_spec('vitrio') is not None
                 and importlib.util.find_spec('mrcfile') is not None)

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(hermes.__file__)), 'bin',
                      'hermes_movie_gain.py')


def writeImage(path, array):
    import mrcfile

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(array, dtype=np.float32))

    return path


def readImage(path):
    import mrcfile

    with mrcfile.open(path, mode='r') as mrc:
        return np.array(mrc.data)


def writeMovie(path, frames, samplingRate=1.0):
    """ A movie of nFrames x rows x columns, the shape the reader expects. """
    import mrcfile

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.asarray(frames, dtype=np.int16))
        mrc.voxel_size = samplingRate

    return path


@unittest.skipUnless(NEEDS_READERS, 'needs the vitrio and mrcfile packages')
class TestGainProgram(unittest.TestCase):

    def setUp(self):
        self.tmpDir = tempfile.mkdtemp(prefix='hermes_gain_')
        self.outputDir = os.path.join(self.tmpDir, 'gains')

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def runProgram(self, args):
        return subprocess.run([sys.executable, SCRIPT] + list(args),
                              capture_output=True, text=True)

    def writeManifest(self, entries):
        manifestFn = os.path.join(self.tmpDir, 'manifest.json')

        with open(manifestFn, 'w') as f:
            json.dump(entries, f)

        return manifestFn

    def entries(self, moviePaths, nFrames, gainImage=None):
        return [{'id': i, 'filename': path, 'nFrames': nFrames,
                 'gainImage': gainImage}
                for i, path in enumerate(moviePaths, start=1)]

    # ------------------------------------------------------------------ estimate
    def test_estimate_writes_image_and_stats(self):
        rng = np.random.default_rng(1)
        y, x = 32, 32
        gain = 1.0 + 0.25 * np.sin(np.linspace(0, 6 * np.pi, x))
        # The columns carry the pattern, and the frames are iid noise around it:
        # the assumption the method is built on.
        frames = np.stack([rng.normal(100.0, 10.0, size=(y, x)) * gain
                           for _ in range(20)]).astype(np.int16)
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'), frames)
        manifest = self.writeManifest(self.entries([movie], 20))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--frame-step', '1', '--sigma', '0', '--device', 'cpu'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.load(open(os.path.join(self.outputDir,
                                             GAIN_STATS_PATTERN % 1)))
        self.assertIsNone(result['error'], result)
        self.assertEqual(result['framesUsed'],
                         list(range(1, 21)))
        self.assertEqual(result['backend'], 'cpu')
        self.assertEqual(result['sigmas'], [0.0])

        gainImage = readImage(os.path.join(self.outputDir,
                                           GAIN_FILE_PATTERN % 1))
        self.assertEqual(gainImage.shape, (y, x))
        # The correction is 1 / gain, normalized to mean 1: it has to be
        # strongly correlated with the pattern that was in the movies.
        # The pattern is repeated in every row, so the expectation is 2-D.
        expected = 1.0 / np.broadcast_to(gain, (y, x))
        expected = (expected - expected.mean()) / expected.std()
        got = gainImage.ravel()
        got = (got - got.mean()) / got.std()
        self.assertGreater(np.corrcoef(got, expected.ravel())[0, 1], 0.95,
                           'the gain pattern was not recovered by the program')
        self.assertAlmostEqual(float(gainImage.mean()), 1.0, places=4)

    def test_frame_step_limits_the_frames_read(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(2).normal(size=(16, 16, 16)))
        manifest = self.writeManifest(self.entries([movie], 16))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--frame-step', '5', '--sigma', '0', '--device', 'cpu'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = json.load(open(os.path.join(self.outputDir,
                                             GAIN_STATS_PATTERN % 1)))
        # The binary reads every 5th frame counting from the first.
        self.assertEqual(result['framesUsed'], [1, 6, 11, 16])

    def test_a_constant_movie_gives_a_flat_gain(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.full((10, 8, 8), 50.0))
        manifest = self.writeManifest(self.entries([movie], 10))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--frame-step', '2', '--sigma', '0', '--device', 'cpu'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        gainImage = readImage(os.path.join(self.outputDir,
                                           GAIN_FILE_PATTERN % 1))
        self.assertAlmostEqual(float(gainImage.std()), 0.0, places=5)

    def test_an_external_gain_is_divided_out_of_the_movie(self):
        """ The residual: estimating with a gain in place is the same run as
        estimating the movie already corrected with it. """
        rng = np.random.default_rng(3)
        y, x = 24, 24
        gain = 1.0 + 0.2 * np.sin(np.linspace(0, 4 * np.pi, x))[np.newaxis, :]
        frames = (rng.normal(100.0, 10.0, size=(20, y, x)) * gain).astype(np.int16)
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'), frames)
        withGain = os.path.join(self.tmpDir, 'gains_with')
        manifest = self.writeManifest(
            self.entries([movie], 20,
                         gainImage=writeImage(os.path.join(self.tmpDir,
                                                           'ext.mrc'),
                                              gain)))
        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', withGain,
             '--sigma', '0', '--device', 'cpu'])
        self.assertEqual(completed.returncode, 0, completed.stderr)

        corrected = (frames.astype(np.float64) / gain).astype(np.int16)
        movieB = writeMovie(os.path.join(self.tmpDir, 'movie_2.mrcs'), corrected)
        withoutGain = os.path.join(self.tmpDir, 'gains_without')
        manifestB = self.writeManifest(self.entries([movieB], 20))
        completed = self.runProgram(
            ['estimate', '--manifest', manifestB, '--output-dir', withoutGain,
             '--sigma', '0', '--device', 'cpu'])
        self.assertEqual(completed.returncode, 0, completed.stderr)

        a = readImage(os.path.join(withGain, GAIN_FILE_PATTERN % 1))
        b = readImage(os.path.join(withoutGain, GAIN_FILE_PATTERN % 1))

        self.assertTrue(np.allclose(a, b, rtol=1e-2, atol=1e-2))

    def test_a_missing_movie_fails_only_that_movie(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(4).normal(size=(8, 8, 8)))
        manifest = self.writeManifest(self.entries([movie,
                                                    os.path.join(self.tmpDir,
                                                                 'gone.mrcs')],
                                                   8))
        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--sigma', '0', '--device', 'cpu'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIsNone(json.load(open(os.path.join(self.outputDir,
                                                      GAIN_STATS_PATTERN % 1)))['error'])
        self.assertIsNotNone(json.load(open(os.path.join(self.outputDir,
                                                         GAIN_STATS_PATTERN % 2)))['error'])

    def test_an_estimated_movie_is_not_estimated_again(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(5).normal(size=(8, 8, 8)))
        manifest = self.writeManifest(self.entries([movie], 8))

        self.assertEqual(self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir',
             self.outputDir, '--sigma', '0', '--device', 'cpu']).returncode, 0)
        second = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir',
             self.outputDir, '--sigma', '0', '--device', 'cpu'])

        self.assertIn('nothing to do', second.stdout)

    def test_a_half_written_result_is_reestimated(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(6).normal(size=(8, 8, 8)))
        # A json without its image: a death in the middle of a write.
        os.makedirs(self.outputDir)
        with open(os.path.join(self.outputDir, GAIN_STATS_PATTERN % 1), 'w') as f:
            json.dump({'id': 1, 'error': None}, f)
        manifest = self.writeManifest(self.entries([movie], 8))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--sigma', '0', '--device', 'cpu'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.outputDir,
                                                    GAIN_FILE_PATTERN % 1)))

    # ------------------------------------------------------------------ match
    def _match(self, external, estimated):
        extFn = writeImage(os.path.join(self.tmpDir, 'external.mrc'), external)
        estFn = writeImage(os.path.join(self.tmpDir, 'estimated.mrc'), estimated)
        outFn = os.path.join(self.tmpDir, 'oriented.mrc')
        statsFn = os.path.join(self.tmpDir, 'oriented.json')

        completed = self.runProgram(
            ['match', '--estimated', estFn, '--external', extFn,
             '--output', outFn, '--stats', statsFn])

        self.assertEqual(completed.returncode, 0, completed.stderr)

        return readImage(outFn), json.load(open(statsFn))

    def test_match_finds_rotation_mirror_and_shift(self):
        rng = np.random.default_rng(7)
        estimated = rng.normal(size=(48, 48))
        # The external gain is the estimated one, shifted, mirrored and rotated.
        external = np.rot90(np.roll(np.fliplr(estimated), (3, -5), axis=(0, 1)), 1)
        oriented, decision = self._match(external, estimated)

        self.assertEqual(decision['rotations'], 1)
        self.assertTrue(decision['mirror'])
        self.assertFalse(decision['inverted'])
        self.assertGreater(abs(decision['correlation']), 0.9)
        self.assertTrue(np.allclose(oriented, estimated, atol=1e-3))

    def test_match_recovers_an_inverted_gain(self):
        rng = np.random.default_rng(8)
        estimated = rng.normal(size=(32, 32)) + 6.0
        oriented, decision = self._match(-3.0 * estimated, estimated)

        self.assertTrue(decision['inverted'])
        self.assertLess(decision['correlation'], 0)
        self.assertGreater(np.corrcoef(oriented.ravel(),
                                       estimated.ravel())[0, 1], 0.9)

    def test_normalize_divides_by_the_mean(self):
        gainFn = writeImage(os.path.join(self.tmpDir, 'gain.mrc'),
                            np.full((16, 16), 4.0))
        outFn = os.path.join(self.tmpDir, 'normalized.mrc')
        statsFn = os.path.join(self.tmpDir, 'normalized.json')

        completed = self.runProgram(
            ['normalize', '--input', gainFn, '--output', outFn,
             '--stats', statsFn])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertAlmostEqual(float(readImage(outFn).mean()), 1.0, places=5)
        stats = json.load(open(statsFn))
        self.assertAlmostEqual(stats['meanBefore'], 4.0)
        self.assertAlmostEqual(stats['meanAfter'], 1.0)

    # ------------------------------------------------------------------ gpus
    def test_a_placeholder_left_unexpanded_is_tolerated(self):
        """ The scheduler with no GPU free leaves "%(GPU)s" in the command: the
        program must run and not die on its own argument. """
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(9).normal(size=(8, 8, 8)))
        manifest = self.writeManifest(self.entries([movie], 8))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir', self.outputDir,
             '--sigma', '0', '--device', 'cpu', '--gpus', '0', '%(GPU)s'])

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn('ignoring the GPU argument', completed.stderr)

    def test_unknown_device_choice_is_a_clear_error(self):
        movie = writeMovie(os.path.join(self.tmpDir, 'movie_1.mrcs'),
                           np.random.default_rng(10).normal(size=(8, 8, 8)))
        manifest = self.writeManifest(self.entries([movie], 8))

        completed = self.runProgram(
            ['estimate', '--manifest', manifest, '--output-dir',
             self.outputDir, '--device', 'tiptop'])

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn('invalid choice', completed.stderr)


if __name__ == '__main__':
    unittest.main()
