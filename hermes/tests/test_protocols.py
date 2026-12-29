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
""" Protocol test of the dose analysis, run inside Scipion.

     scipion3 tests hermes.tests.test_protocols

 The movies are synthetic and constant, so the dose of each one is known before
 running: the two bright ones must end in the discarded set against the three
 dim ones. The keyword arguments of the import protocol follow the current
 Scipion version; if the import step fails, compare them with the parameters of
 the import protocol in the GUI.
"""
import os
import shutil
import tempfile
import unittest

try:
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.protocols import ProtImportMovies
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

from ..constants import ATTR_MEAN_DOSE
from ..protocols import HermesProtMovieDoseAnalysis
from .test_dose_analysis import writeMovie

N_FRAMES = 20
PIXEL_SIZE = 1.3
#: (movie number, pixel value) of the synthetic dataset
MOVIES = [(1, 100), (2, 100), (3, 100), (4, 400), (5, 400)]


class TestMovieDoseAnalysis(BaseTest):

    @classmethod
    def setUpClass(cls):
        cls.movieDir = tempfile.mkdtemp(prefix='hermes_movies_')

        for number, value in MOVIES:
            writeMovie(os.path.join(cls.movieDir, 'movie_%03d.mrcs' % number),
                       nFrames=N_FRAMES, value=value,
                       samplingRate=PIXEL_SIZE)

        setupTestProject(cls)

        cls.protImport = cls.newProtocol(
            ProtImportMovies,
            filesPath=cls.movieDir,
            importPattern='movie_*.mrcs',
            importAndProcess='AndStacks',
            numberOfFrames=N_FRAMES,
            doseInitial=0.0,
            dosePerFrame=1.0,
            alignedMode='Optics',
            magnificationRefFrom='Dose',
            binning=1,
            samplingRate=PIXEL_SIZE)
        cls.launchProtocol(cls.protImport)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.movieDir, ignore_errors=True)

    def runAnalysis(self, **kwargs):
        params = {'inputMovies': self.protImport.outputMovies,
                  'batchSize': 2,
                  'nSamples': 3,
                  'numberOfThreads': 3}
        params.update(kwargs)
        prot = self.newProtocol(HermesProtMovieDoseAnalysis, **params)
        self.launchProtocol(prot)

        if prot.isFailed():
            self.fail('dose analysis failed: %s' % prot.getStatusMessage())

        return prot

    def test_separates_the_outliers(self):
        prot = self.runAnalysis()
        self.assertEqual(prot.outputMovies.getSize(), 3)
        self.assertEqual(prot.outputMoviesDiscarded.getSize(), 2)

        meanDose = prot.outputMovies.getFirstItem().getAttributeValue(
            ATTR_MEAN_DOSE)
        # 100 counts spread over a pixel of PIXEL_SIZE x PIXEL_SIZE
        self.assertAlmostEqual(meanDose, 100.0 / PIXEL_SIZE ** 2, places=3)

    def test_a_wide_threshold_keeps_everything(self):
        prot = self.runAnalysis(percentageThreshold=100.0)
        self.assertEqual(prot.outputMovies.getSize(), len(MOVIES))
        self.assertEqual(prot.outputMoviesDiscarded.getSize(), 0)

    def test_outputs_close_when_the_input_is_over(self):
        prot = self.runAnalysis()
        done = (prot.outputMovies.getSize()
                + prot.outputMoviesDiscarded.getSize())
        self.assertEqual(done, len(MOVIES))
        self.assertFalse(prot.outputMovies.isStreamOpen(),
                         'the outputs must close with the input')


if __name__ == '__main__':
    unittest.main()
