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
""" The CTF estimation viewer: the math of the radial fit (plain, no Scipion
 needed), and the viewer itself over a run of its own (one CTF per
 micrograph, a PSD and an avrot file on disk).
"""
import math
import os
import shutil
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')  # the figures are inspected, not shown

import numpy as np
import matplotlib.pyplot as plt
from unittest.mock import patch

try:
    import pyworkflow as pw
    from pyworkflow.tests import BaseTest, setupTestProject
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the viewer tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and
    # without one it cannot even be created, as in the other protocol tests.
    pw.Config.setDomain('pwem')

from pwem.objects import Acquisition, Micrograph, SetOfCTF
from pwem.viewers import showj
from pyworkflow.viewer import MessageView

from ..objects import HermesCTFModel
from ..protocols.protocol_ctf_estimation import HermesProtCtfEstimation
from ..viewers.protocol_view_ctf import (CTF_COLUMNS, PLOT_KEYS, PLOT_UV,
                                         amplitudeContrastPhase,
                                         electronWavelengthAngstroms,
                                         readAvrot, radialCtfCurve,
                                         scaleCtf2ToPower,
                                         HermesProtCtfEstimationViewer)

N_MICS = 5


def writeMrc(path, size=64):
    """ A small MRC that exists: the image views only ask for a file. """
    import mrcfile

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.ones((size, size), dtype=np.float32))
        mrc.voxel_size = 1.4


def writeAvrot(path, size=64, pixelSize=1.4):
    """ An avrot file like the estimation writes: two lines of numbers under
    a comment, a decaying power that still rings a little. """
    frequencies = np.arange(1, size, dtype=np.float64) / size / pixelSize
    power = 5.0 * np.exp(-25.0 * frequencies) \
        * (1.0 + 0.4 * np.sin(20.0 * frequencies))

    with open(path, 'w') as handle:
        handle.write('# hermes ctf estimation, 2 lines per micrograph: '
                     '#1 - spatial frequency (1/Angstroms), '
                     '#2 - 1D rotational average of the spectrum\n')
        handle.write(' '.join('%.8f' % value for value in frequencies) + '\n')
        handle.write(' '.join('%.8f' % value for value in power) + '\n')


# ------------------------------- The math -----------------------------------
class TestRadialMath(unittest.TestCase):
    def testWavelengthIsCtffinds(self):
        # 300 kV, ctffind's constants (12.26, 0.9784): 0.019681 A
        self.assertAlmostEqual(0.019681, electronWavelengthAngstroms(300.0),
                               places=6)
        # The lower the voltage, the longer the wave
        self.assertGreater(electronWavelengthAngstroms(200.0),
                           electronWavelengthAngstroms(300.0))

    def testAmplitudeContrastPhase(self):
        # 1 is the all-phase case: a quarter of a turn
        self.assertAlmostEqual(math.pi / 2.0,
                               amplitudeContrastPhase(1.0), places=7)
        # atan(a/sqrt(1-a^2)) is asin(a): 0.1 adds 0.100167 rad of phase
        self.assertAlmostEqual(0.100167, amplitudeContrastPhase(0.1),
                               places=5)

    def testFirstZeroOfTheModel(self):
        # No Cs, no astigmatism, no phase shift, all amplitude contrast:
        # chi(s) = pi * lambda * s^2 * df + pi/2. The curve starts at -1
        # (chi = pi/2 at s = 0), and the first zero is where chi reaches pi:
        # s0 = sqrt(1 / (2 * lambda * df))
        lam = electronWavelengthAngstroms(300.0)
        defocus = 1.0e4
        s0 = math.sqrt(1.0 / (2.0 * lam * defocus))
        frequencies = [s0 * 0.5, s0, s0 * 1.5]
        curve = radialCtfCurve(frequencies, defocus, defocus, 0.0, 0.0,
                               300.0, 0.0, 1.0, 0.0)

        self.assertLess(abs(curve[1]), 1.0e-9)
        # Either side of the zero the lobes reach the full height of the
        # model: chi is 5pi/8 and 13pi/8 there, and |sin| is 0.924
        self.assertGreater(abs(curve[0]), 0.9)
        self.assertGreater(abs(curve[2]), 0.9)

    def testBfactorDecaysTheModel(self):
        bfactor = 50.0
        frequencies = [0.1]
        withDecay = radialCtfCurve(frequencies, 1.0e4, 1.0e4, 0.0, 0.0,
                                   300.0, 0.0, 1.0, bfactor)
        without = radialCtfCurve(frequencies, 1.0e4, 1.0e4, 0.0, 0.0,
                                 300.0, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(math.exp(-bfactor * 0.01 / 4.0),
                               withDecay[0] / without[0], places=7)

    def testAstigmatismAveragesOverTheAngles(self):
        # With astigmatism the curve is the average over the directions: at
        # a frequency where the defocus spread sweeps several radians the
        # average must differ from the circular curve of the same mean
        frequencies = [0.2]
        astigmatic = radialCtfCurve(frequencies, 1.2e4, 8.0e3, 0.0, 0.0,
                                    300.0, 0.0, 1.0, 0.0)
        circular = radialCtfCurve(frequencies, 1.0e4, 1.0e4, 0.0, 0.0,
                                  300.0, 0.0, 1.0, 0.0)

        self.assertGreater(abs(astigmatic[0] - circular[0]), 1.0e-3)
        # ... and the average cannot exceed the height of the model
        self.assertLessEqual(abs(astigmatic[0]), 1.0 + 1.0e-9)

    def testScaleCtf2ToPower(self):
        frequencies = np.arange(0.0, 0.501, 0.002)
        ctf2 = np.sin(np.pi * frequencies * 20.0) ** 2
        power = 3.7 * ctf2 + 0.01

        self.assertAlmostEqual(3.7, scaleCtf2ToPower(power, ctf2), delta=0.05)

    def testScaleIsZeroWithoutSignal(self):
        self.assertEqual(0.0, scaleCtf2ToPower([1.0, 2.0], [0.0, 0.0]))

    def testReadAvrot(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = os.path.join(tmp, 'micrograph_000001_ctf_avrot.txt')
            writeAvrot(good, size=32)
            frequencies, power = readAvrot(good)
            self.assertEqual(31, len(frequencies))
            self.assertEqual(len(frequencies), len(power))
            self.assertTrue(all(f > 0 for f in frequencies))

            self.assertIsNone(readAvrot(os.path.join(tmp, 'no.txt')))

            oneLine = os.path.join(tmp, 'one.txt')
            with open(oneLine, 'w') as handle:
                handle.write('1.0 2.0 3.0\n')
            self.assertIsNone(readAvrot(oneLine))

            ragged = os.path.join(tmp, 'ragged.txt')
            with open(ragged, 'w') as handle:
                handle.write('1.0 2.0 3.0\n4.0 5.0\n')
            self.assertIsNone(readAvrot(ragged))

            broken = os.path.join(tmp, 'broken.txt')
            with open(broken, 'w') as handle:
                handle.write('1.0 2.0\nnot numbers\n')
            self.assertIsNone(readAvrot(broken))


# ------------------------------ The viewer ----------------------------------
class TestCtfViewer(BaseTest):
    """ The viewer over a run of its own: one CTF per micrograph, each with
    its numbers, a micrograph file, a PSD and an avrot file on disk. """

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def setUp(self):
        plt.close('all')
        self.tmpDir = tempfile.mkdtemp(prefix='hermesViewerCtf.',
                                       dir=self.proj.getTmpPath())

    def tearDown(self):
        plt.close('all')
        shutil.rmtree(self.tmpDir, ignore_errors=True)

    def _makeRun(self, withOutput=True, withPsd=True):
        """ A SetOfCTF with one CTF per micrograph and a protocol that owns
        it. Returns (protocol, ctfSet, firstId). """
        ctfs = SetOfCTF(filename=os.path.join(self.tmpDir, 'ctfs.sqlite'))

        for number in range(1, N_MICS + 1):
            mic = Micrograph()
            mic.setFileName(os.path.join(self.tmpDir, 'mic_%04d.tif' % number))
            mic.setMicName('mic_%04d' % number)
            acquisition = Acquisition(voltage=300.0, sphericalAberration=2.7,
                                      amplitudeContrast=0.1,
                                      magnification=100000)
            mic.setAcquisition(acquisition)
            mic.setSamplingRate(1.4)
            writeMrc(mic.getFileName())

            ctf = HermesCTFModel()
            ctf.setStandardDefocus(1.2e4 - 100.0 * number,
                                   8.0e3 - 100.0 * number, 10.0 * number)
            ctf.setResolution(20.0 + number)
            ctf.setFitQuality(0.2 + 0.01 * number)
            ctf.setBfactor(30.0)
            ctf.setEnvelopeResolution(15.0)
            ctf.setAstigmatismResolution(12.0)
            ctf.setCorr13(0.6)
            ctf.setIciness(1.05)
            ctf.setCtfMargin(0.3)
            ctf.setMicrograph(mic)

            if withPsd:
                psdFile = os.path.join(self.tmpDir,
                                       'micrograph_%06d_ctf.mrc' % number)
                writeMrc(psdFile)
                writeAvrot(os.path.join(self.tmpDir,
                                        'micrograph_%06d_ctf_avrot.txt'
                                        % number))
                ctf.setPsdFile(psdFile)

            ctfs.append(ctf)

        ctfs.write()

        # A protocol of the kind the viewer watches, owning the set
        prot = self.newProtocol(HermesProtCtfEstimation)

        if withOutput:
            prot.outputCTF = ctfs

        return prot, ctfs, ctfs.getFirstItem().getObjId()

    def _viewer(self, prot):
        viewer = HermesProtCtfEstimationViewer(project=self.proj,
                                               protocol=prot)
        # The form is built when the protocol is set, as the web worker does
        viewer.setProtocol(prot)
        return viewer

    @staticmethod
    def _shownMessages(show):
        """ The MessageViews a patched MessageView.show received. """
        return [call[0][0] for call in show.call_args_list]

    # -- the table -------------------------------------------------------------
    def testCtfsAreShownAsTheRunTable(self):
        prot, ctfs, _ = self._makeRun()
        viewer = self._viewer(prot)

        views = viewer._visualizeCtfs()

        self.assertEqual(1, len(views))
        view = views[0]
        self.assertEqual(ctfs.getObjId(), view.inputid)
        self.assertEqual(ctfs.getFileName(), view.getPath())
        self.assertEqual(showj.MODE_MD, view.getViewParams()[showj.MODE])
        self.assertEqual(CTF_COLUMNS, view.getViewParams()[showj.ORDER])

    def testWithoutOutputItSaysSo(self):
        prot, _, _ = self._makeRun(withOutput=False)
        viewer = self._viewer(prot)

        with patch.object(MessageView, 'show', autospec=True) as show:
            views = viewer._visualizeCtfs()

        self.assertEqual([], views)
        self.assertEqual(1, show.call_count)
        self.assertIn('outputCTF',
                      self._shownMessages(show)[0].getMessage())

    # -- the plots -------------------------------------------------------------
    def testDefocusScatter(self):
        prot, _, _ = self._makeRun()
        viewer = self._viewer(prot)
        figures = []
        viewer.plotType.set(PLOT_KEYS.index(PLOT_UV))

        with patch('matplotlib.pyplot.show') as pltShow:
            pltShow.side_effect = lambda *args, **kwargs: \
                figures.append(plt.gcf())
            viewer._visualizePlot('visualizePlot')

        self.assertEqual(1, len(figures))
        axis = figures[0].get_axes()[0]
        collection = axis.collections[0]
        self.assertEqual(N_MICS, collection.get_offsets().shape[0])
        self.assertIn('Defocus U - V', axis.get_title())

    def testHistogramOfTheResolutions(self):
        prot, _, _ = self._makeRun()
        viewer = self._viewer(prot)
        figures = []
        viewer.plotType.set(PLOT_KEYS.index('hist:resolution'))

        with patch('matplotlib.pyplot.show') as pltShow:
            pltShow.side_effect = lambda *args, **kwargs: \
                figures.append(plt.gcf())
            viewer._visualizePlot('visualizePlot')

        self.assertEqual(1, len(figures))
        axis = figures[0].get_axes()[0]
        bars = axis.patches
        self.assertGreater(len(bars), 0)
        # Every CTF of the run goes into one bar
        self.assertEqual(N_MICS, sum(bar.get_height() for bar in bars))
        self.assertIn('resolution', axis.get_title().lower())

    def testHistogramWithoutValuesSaysSo(self):
        prot, _, _ = self._makeRun()
        viewer = self._viewer(prot)
        viewer.plotType.set(PLOT_KEYS.index('hist:consensusResolution'))

        # The run of this test compares no second estimation: the consensus
        # resolution is 0, which says "not measured", and the histogram has
        # nothing to draw
        with patch.object(MessageView, 'show', autospec=True) as show:
            with patch('matplotlib.pyplot.show'):
                viewer._visualizePlot('visualizePlot')

        self.assertEqual(1, show.call_count)

    # -- one micrograph ----------------------------------------------------------
    def testMicrographAndPsd(self):
        prot, _, micId = self._makeRun()
        viewer = self._viewer(prot)
        viewer.micrographId.set(micId)

        views = viewer._visualizeMicrograph('visualizeMicrograph')

        self.assertEqual(2, len(views))
        paths = [view.getImagePath() for view in views]
        self.assertTrue(paths[0].endswith('mic_%04d.tif' % micId), paths[0])
        self.assertTrue(paths[1].endswith('micrograph_%06d_ctf.mrc' % micId),
                        paths[1])

    def testRadialFitOfOneMicrograph(self):
        prot, _, micId = self._makeRun()
        viewer = self._viewer(prot)
        figures = []
        viewer.micrographId.set(micId)

        with patch('matplotlib.pyplot.show') as pltShow:
            pltShow.side_effect = lambda *args, **kwargs: \
                figures.append(plt.gcf())
            viewer._visualizeRadial('visualizeRadial')

        self.assertEqual(1, len(figures))
        axis = figures[0].get_axes()[0]
        lines = axis.get_lines()
        # The PSD and the CTF the model predicts, and one line for each
        # resolution limit the run reported (fit, envelope, astigmatism; no
        # consensus in this run)
        self.assertEqual(5, len(lines))
        self.assertIn('mic_%04d' % micId, axis.get_title())

        # The model reached the power's units: on the bins where the CTF
        # oscillates, the scaled curve explains part of the power - a least
        # squares fit is never further from the PSD than a flat zero
        power = np.asarray(lines[0].get_ydata(), dtype=np.float64)
        ctf2 = np.asarray(lines[1].get_ydata(), dtype=np.float64)
        self.assertGreater(float(ctf2.max()), 0.0)
        support = ctf2 > 1.0e-3 * ctf2.max()
        self.assertLess(
            float(((power[support] - ctf2[support]) ** 2).sum()),
            float((power[support] ** 2).sum()))

    def testRadialFitWithoutPsdSaysSo(self):
        prot, _, micId = self._makeRun(withPsd=False)
        viewer = self._viewer(prot)
        viewer.micrographId.set(micId)

        with patch.object(MessageView, 'show', autospec=True) as show:
            with patch('matplotlib.pyplot.show'):
                viewer._visualizeRadial('visualizeRadial')

        self.assertEqual(1, show.call_count)
        self.assertIn('PSD', self._shownMessages(show)[0].getMessage())

    def testUnknownMicrographSaysSo(self):
        prot, _, _ = self._makeRun()
        viewer = self._viewer(prot)
        viewer.micrographId.set(9999)

        with patch.object(MessageView, 'show', autospec=True) as show:
            views = viewer._visualizeMicrograph('visualizeMicrograph')

        self.assertEqual([], views)
        self.assertEqual(1, show.call_count)
        self.assertIn('9999', self._shownMessages(show)[0].getMessage())


class TestViewerDiscovery(BaseTest):
    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)

    def testTheViewerIsDiscoveredWithThePlugin(self):
        viewers = pw.Config.getDomain().getViewers()
        self.assertIn('HermesProtCtfEstimationViewer', viewers)


if __name__ == '__main__':
    unittest.main()
