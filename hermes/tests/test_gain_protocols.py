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
""" The gain protocol run inside Scipion, end to end.

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=/home/coss/scipion-src/pyworkflow:/home/coss/scipion-src/pwem:. \
      python -m unittest hermes.tests.test_gain_protocols

 The helper tests cover the parts of the protocol and the program tests cover
 the binary; this one covers the streaming loop that ties them together: the
 watermark discovery, the publishing of the three outputs as the results
 arrive, and the closing of everything when the input is over. The movies are
 small and the estimation runs on the cpu, so it is a smoke test of the
 machinery and not of the arithmetic - that is what the program tests are.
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

from ..lib.constants import ATTR_GAIN_MEAN
from ..protocols import HermesProtMovieGain
from .test_movie_gain import writeMovie

N_MOVIES = 3
N_FRAMES = 20
PIXEL_SIZE = 1.0


class TestMovieGainInScipion(BaseTest):
    """ A whole run of the protocol over three synthetic movies, each one
    carrying the same column pattern multiplied into iid noise: the gain the
    estimation is looking for.
    """

    @classmethod
    def setUpClass(cls):
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_gain_movies_')
        rng = np.random.default_rng(7)
        columns = np.linspace(0, 6 * np.pi, 32)
        gain = 1.0 + 0.25 * np.sin(columns)

        for number in range(1, N_MOVIES + 1):
            frames = np.stack([rng.normal(100.0, 10.0, size=(32, 32)) * gain
                               for _ in range(N_FRAMES)]).astype(np.int16)
            writeMovie(os.path.join(cls.movieDir, 'movie_%03d.mrcs' % number),
                       frames, samplingRate=PIXEL_SIZE)

        setupTestProject(cls)
        cls.protImport = cls.newProtocol(
            ProtImportMovies,
            filesPath=cls.movieDir,
            filesPattern='movie_*.mrcs',
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def test_estimates_publishes_and_closes(self):
        prot = self.newProtocol(
            HermesProtMovieGain,
            inputMovies=self.protImport.outputMovies,
            estimateGain=True,
            estimateOrientation=False,
            estimateResidualGain=True,
            useGpu=False,
            movieStep=1,
            batchSize=2,
            frameStep=5,
            iterations=1,
            numberOfThreads=3)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('gain estimation failed: %s' % prot.getStatusMessage())

        self.assertEqual(prot.outputMovies.getSize(), N_MOVIES,
                         'every movie of the input must be published')
        self.assertEqual(prot.estimatedGains.getSize(), N_MOVIES,
                         'movieStep 1 estimates every movie')
        self.assertEqual(prot.residualGains.getSize(), N_MOVIES,
                         'the residual is measured over the same movies')

        for outputName in ('outputMovies', 'estimatedGains', 'residualGains'):
            self.assertFalse(getattr(prot, outputName).isStreamOpen(),
                             '%s must close with the input' % outputName)

        # The gain of the run travels with the movies: that is the whole
        # point of the protocol for everything downstream.
        self.assertIsNotNone(prot.outputMovies.getGain(),
                             'the output set must carry the gain of the run')
        self.assertTrue(os.path.exists(prot.outputMovies.getGain()))

        mean = prot.estimatedGains.getFirstItem().getAttributeValue(
            ATTR_GAIN_MEAN)
        self.assertIsNotNone(mean, 'the gain statistics must reach the item')


if __name__ == '__main__':
    unittest.main()
