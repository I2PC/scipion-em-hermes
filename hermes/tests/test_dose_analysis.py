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
""" End to end test of the dose analysis program.

 Synthetic movies, the program launched as a subprocess exactly as the protocol
 does it, and the json files it leaves behind inspected.

 Needs vitrio (the default reader) and mrcfile to write the test movies; it is
 skipped when they are missing. The image handler back-end is not covered here
 because it needs a full Scipion installation.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import hermes
from hermes.lib.constants import DOSE_FILE_PATTERN

NEEDS_READERS = (importlib.util.find_spec('vitrio') is not None
                 and importlib.util.find_spec('mrcfile') is not None)

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(hermes.__file__)), 'bin',
                      'hermes_dose_analysis.py')


def writeMovie(path, nFrames, value, samplingRate=1.0):
    """ A movie of constant frames, so its dose is known in advance. """
    import mrcfile
    import numpy as np

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.full((nFrames, 16, 16), value, dtype=np.int16))
        mrc.voxel_size = samplingRate

    return path


@unittest.skipUnless(NEEDS_READERS, 'needs the vitrio and mrcfile packages')
class TestDoseAnalysisProgram(unittest.TestCase):

    def setUp(self):
        self.tmpDir = tempfile.mkdtemp(prefix='hermes_test_')
        self.outputDir = os.path.join(self.tmpDir, 'dose')
        # Frames of constant value: the dose is the value divided by the pixel
        # area, the same for every frame of the movie.
        self.movies = [writeMovie(os.path.join(self.tmpDir, 'movie_%d.mrcs' % i),
                                  nFrames=20, value=value)
                       for i, value in enumerate([100, 100, 400], start=1)]

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def runProgram(self, entries, extraArgs=()):
        manifestFn = os.path.join(self.tmpDir, 'manifest.json')

        with open(manifestFn, 'w') as f:
            json.dump(entries, f)

        completed = subprocess.run(
            [sys.executable, SCRIPT, '--manifest', manifestFn,
             '--output-dir', self.outputDir, '--reader', 'vitrio']
            + list(extraArgs),
            capture_output=True, text=True)

        return completed

    def results(self, ids):
        return [json.load(open(os.path.join(
            self.outputDir, DOSE_FILE_PATTERN % i))) for i in ids]

    def entries(self, ids=None):
        ids = ids or range(1, len(self.movies) + 1)

        return [{'id': i,
                 'filename': self.movies[i - 1],
                 'samplingRate': 1.0,
                 'nFrames': 20} for i in ids]

    def test_one_call_measures_the_whole_batch(self):
        completed = self.runProgram(self.entries())
        self.assertEqual(completed.returncode, 0, completed.stderr)

        first, _, outlier = self.results([1, 2, 3])
        self.assertIsNone(first['error'])
        self.assertAlmostEqual(first['mean'], 100.0)
        self.assertAlmostEqual(outlier['mean'], 400.0)
        # The three sampled frames of a constant movie agree exactly.
        self.assertAlmostEqual(first['std'], 0.0)
        self.assertEqual(first['frames'], [1, 11, 20])
        self.assertEqual(first['reader'], 'vitrio')
        self.assertIn('measured 3 movie(s)', completed.stdout)

    def test_sampling_rate_enters_the_dose(self):
        entries = self.entries([1])
        entries[0]['samplingRate'] = 2.0  # pixels of 2 x 2 A2
        self.assertEqual(self.runProgram(entries).returncode, 0)
        self.assertAlmostEqual(self.results([1])[0]['mean'], 25.0)

    def test_missing_movie_is_reported_and_does_not_stop_the_batch(self):
        entries = self.entries()
        entries[1]['filename'] = os.path.join(self.tmpDir, 'gone.mrcs')
        self.assertEqual(self.runProgram(entries).returncode, 0)

        results = self.results([1, 2, 3])
        self.assertIsNone(results[0]['error'])
        self.assertIsNotNone(results[1]['error'])
        self.assertIsNone(results[2]['error'])

    def test_a_movie_already_measured_is_not_measured_again(self):
        entries = self.entries()
        self.assertEqual(self.runProgram(entries).returncode, 0)
        second = self.runProgram(entries)
        self.assertEqual(second.returncode, 0)
        self.assertIn('nothing to do', second.stdout)
        # ... unless it is asked for explicitly
        self.assertIn('measured 3 movie(s)',
                      self.runProgram(entries, ['--overwrite']).stdout)

    def test_only_the_frames_of_the_batch_are_opened(self):
        # A batch of one movie is a valid batch: the frame count comes from the
        # file when the manifest does not carry it.
        entries = [{'id': 7, 'filename': self.movies[0], 'samplingRate': 1.0}]
        self.assertEqual(self.runProgram(entries).returncode, 0)
        result = self.results([7])[0]
        self.assertEqual(result['nFrames'], 20)
        self.assertEqual(result['frames'], [1, 11, 20])


if __name__ == '__main__':
    unittest.main()
