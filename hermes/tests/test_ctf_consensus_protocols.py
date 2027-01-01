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
""" CTF consensus tested in two halves.

The judge itself - the criteria, their thresholds, and what an absent
number means - is pure arithmetic over CTF models, and its tests are unit
tests: no project, no executor, no pixels. The margin, the third measure
of the resolution, is tested against synthetic spectra for the same
reason. The protocol around the judge is the Scipion part - the four
outputs, the streaming over a closed input, the verdicts that survive a
Continue - and its tests launch it inside a project.

Run with (the environment of a Scipion installation is needed, see
hermes/tests/test_protocols.py for why each variable is there):

    PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
    SCIPION_HOME=/home/coss/scipionweb/scipion_home \
    PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
      python -m unittest hermes.tests.test_ctf_consensus_protocols
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

try:
    import pyworkflow as pw
    from pyworkflow.object import Float
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import (Acquisition, CTFModel, Micrograph, SetOfCTF,
                              SetOfMicrographs)
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the consensus tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and without
    # one it cannot even be created. The Scipion command line configures the
    # domain from the installation; a plugin run straight through pytest has
    # none, so here is the one this deployment uses anyway.
    pw.Config.setDomain('pwem')

from ..lib.ctfcore import (Ctf, astigmatism_resolution_angstroms,
                           consensus_resolution_angstroms, ctf_margin,
                           wavelength_angstroms)
from ..objects import HermesCTFModel
from ..protocols.protocol_ctf_consensus import (HermesProtCtfConsensus,
                                                _ctfOfModel,
                                                astigmatismResolutionLimit,
                                                average_angle,
                                                average_defoci,
                                                consensusResolution,
                                                firstZeroRatio, judge_ctf)


def _model(defocusU=None, defocusV=None, angle=0.0, resolution=None,
           iceness=None, envelopeResolution=None, bfactor=0.0,
           **kwargs):
    """ A hermes CTF model with only the fields the criteria read. """
    ctfModel = HermesCTFModel(**kwargs)

    if defocusU is not None and defocusV is not None:
        ctfModel.setStandardDefocus(defocusU, defocusV, angle)

    if resolution is not None:
        ctfModel.setResolution(resolution)

    if iceness is not None:
        ctfModel.setIciness(iceness)

    if envelopeResolution is not None:
        ctfModel.setEnvelopeResolution(envelopeResolution)

    if bfactor:
        ctfModel.setBfactor(bfactor)

    return ctfModel


def _bare(defocusU, defocusV, angle=0.0, resolution=None):
    """ A pwem CTFModel, the shape a ctffind or Gctf set carries: no hermes
    field, and no xmipp attribute unless the test adds one. """
    ctfModel = CTFModel()
    ctfModel.setStandardDefocus(defocusU, defocusV, angle)

    if resolution is not None:
        ctfModel.setResolution(resolution)

    return ctfModel


class TestJudgeCtf(unittest.TestCase):
    """ The criteria of the consensus, judged on bare models: what passes,
    what does not, and what an absent number means (nothing). """

    @staticmethod
    def criteria(**overrides):
        values = dict(defocusRange=(4000.0, 40000.0), resolution=17.0,
                      envelopeResolution=4.5, maxFirstZeroRatio=1.1)
        values.update(overrides)
        return values

    def test_a_clean_ctf_passes(self):
        self.assertEqual(
            judge_ctf(_model(8000.0, 7600.0, resolution=3.0, iceness=0.8),
                      **self.criteria()), [])

    def test_a_defocus_out_of_range_is_discarded(self):
        for defoci in ((1500.0, 1450.0), (60000.0, 59000.0)):
            reasons = judge_ctf(_model(*defoci, resolution=3.0),
                                **self.criteria())
            self.assertIn('defocus', [c for c, _ in reasons], defoci)

    def test_the_resolution_filter_uses_the_two_definitions(self):
        # The avrot resolution, bad:
        reasons = judge_ctf(_model(8000.0, 7600.0, resolution=21.0),
                            **self.criteria())
        self.assertIn('resolution', [c for c, _ in reasons])
        # The envelope resolution, bad: it collapses at 6 A, and only 4.5
        # A of collapse are tolerated. (A *small* envelope resolution is
        # the good case: the envelope holds further out.)
        reasons = judge_ctf(_model(8000.0, 7600.0, resolution=3.0,
                                   envelopeResolution=6.0),
                            **self.criteria())
        self.assertIn('envelopeResolution', [c for c, _ in reasons])
        self.assertEqual(judge_ctf(_model(8000.0, 7600.0, resolution=3.0,
                                          envelopeResolution=2.0),
                                   **self.criteria()), [])
        # A model without a decay has no envelope resolution to complain
        # about: 0 is the good case, not a missing one.
        self.assertEqual(judge_ctf(_model(8000.0, 7600.0, resolution=3.0),
                                   **self.criteria()), [])

    def test_the_astigmatism_is_measured_relative_to_the_defocus(self):
        # About 1500 A of astigmatism, at two defoci:
        low = firstZeroRatio(_model(6500.0, 5000.0))
        high = firstZeroRatio(_model(21500.0, 20000.0))
        self.assertGreater(low, high,
                           'the same astigmatism must mean more at '
                           '5000 A than at 20000 A')
        # And the one that the threshold of 1.1 actually catches is the
        # first one:
        self.assertGreater(low, 1.1)
        self.assertLess(high, 1.1)

        reasons = judge_ctf(_model(6500.0, 5000.0), **self.criteria())
        self.assertIn('firstZeroRatio', [c for c, _ in reasons])

    def test_margin_and_iceness_are_if_present(self):
        base = self.criteria(margin=1.5, iceness=1.03)
        # Neither criterion applies to a model without the numbers:
        self.assertEqual(judge_ctf(_model(8000.0, 7600.0, resolution=3.0),
                                   **base), [])
        # The iceness, from the hermes field:
        ctfModel = _model(8000.0, 7600.0, resolution=3.0, iceness=1.2)
        reasons = judge_ctf(ctfModel, **base)
        self.assertEqual([c for c, _ in reasons], ['iceness'])
        ctfModel.setIciness(0.9)
        # The margin, from the hermes field:
        ctfModel.setCtfMargin(0.9)
        reasons = judge_ctf(ctfModel, **base)
        self.assertEqual([c for c, _ in reasons], ['margin'])
        # And both at once:
        ctfModel.setIciness(1.2)
        reasons = judge_ctf(ctfModel, **base)
        self.assertEqual(sorted(c for c, _ in reasons),
                         ['iceness', 'margin'])
        # A margin of 0 is the estimation's "not measured", not a bad one:
        ctfModel.setCtfMargin(0.0)
        ctfModel.setIciness(0.9)
        self.assertEqual(judge_ctf(ctfModel, **base), [])

    def test_an_xmipp_set_is_judged_on_its_own_attributes(self):
        """ The input can be a plain pwem CTFModel with _xmipp_ attributes,
        the way xmipp's own consensus reads it. """
        ctfModel = _bare(8000.0, 7600.0, 10.0, resolution=3.0)
        ctfModel._xmipp_ctfCritCtfMargin = Float(0.5)
        ctfModel._xmipp_ctfCritIceness = Float(0.9)
        self.assertEqual(judge_ctf(ctfModel, **self.criteria(margin=1.5,
                                                             iceness=1.03)),
                         [('margin', 'CTF margin 0.50 below 1.50')])

    def test_the_consensus_is_the_one_criterion_that_misses_its_number(self):
        # Asked for and not there: the second estimation was a request, so
        # a micrograph it does not cover has no consensus, and xmipp's
        # original discards exactly that way (a missing one scores 9999).
        reasons = judge_ctf(_model(10000.0, 9500.0, resolution=3.0),
                            minConsensusResolution=15.0)
        self.assertEqual([c for c, _ in reasons], ['consensus'])
        self.assertIn('does not cover', reasons[0][1])
        # Not asked for, and its absence is nobody's fault:
        self.assertEqual(judge_ctf(_model(10000.0, 9500.0, resolution=3.0)),
                         [])

    def test_two_estimations_that_agree_pass_the_consensus(self):
        # 300 A apart in defocus: the two phases stay within 90 degrees
        # down to about 4.7 A, inside the 5 A the default asks for.
        model = _model(10000.0, 9500.0, angle=20.0, resolution=3.0)
        other = _model(10300.0, 9700.0, angle=25.0, resolution=3.0)
        self.assertEqual(
            judge_ctf(model, consensusCtf=other, minConsensusResolution=5.0,
                      voltage=300.0, pixelSize=1.0), [])

    def test_two_estimations_that_diverge_are_discarded(self):
        model = _model(10000.0, 9500.0, resolution=3.0)
        other = _model(30000.0, 29500.0, resolution=3.0)
        reasons = judge_ctf(model, consensusCtf=other,
                            minConsensusResolution=15.0, voltage=300.0,
                            pixelSize=1.0)
        self.assertEqual([c for c, _ in reasons], ['consensus'])
        self.assertIn('90 degrees', reasons[0][1])
        # The same pair, but the acquisition is not there to build the two
        # CTFs from: not computable is not a pass either.
        reasons = judge_ctf(model, consensusCtf=other,
                            minConsensusResolution=15.0)
        self.assertEqual([c for c, _ in reasons], ['consensus'])
        self.assertIn('could not be computed', reasons[0][1])


class TestFirstZeroRatio(unittest.TestCase):
    """ The relative astigmatism, the square root and the exact thing. """

    def test_without_an_acquisition_it_is_the_square_root(self):
        self.assertAlmostEqual(
            firstZeroRatio(_model(6400.0, 5600.0)),
            (6400.0 / 5600.0) ** 0.5, places=9)

    def test_with_an_acquisition_it_is_the_zeros_themselves(self):
        model = _model(8000.0, 7600.0, angle=25.0)
        ratio = firstZeroRatio(model, voltage=300.0, cs=2.7, ampContrast=0.1,
                               pixelSize=1.0)
        # Close to the square root - the Cs correction barely moves the
        # ratio - and never on the other side of 1:
        self.assertAlmostEqual(ratio, (8000.0 / 7600.0) ** 0.5, delta=0.005)
        self.assertGreaterEqual(ratio, 1.0)
        self.assertIsNone(firstZeroRatio(_model(8000.0, None)))


class TestAstigmatismResolution(unittest.TestCase):
    """ The third measure of the resolution: where the Bessel factor of the
    astigmatism has averaged the rings away. """

    def test_circular_defocus_limits_nothing(self):
        self.assertEqual(astigmatism_resolution_angstroms(0.0, 0.0197), 0.0)
        self.assertEqual(astigmatism_resolution_angstroms(1000.0, 0.0), 0.0)

    def test_the_tenth_of_the_j0_envelope(self):
        # By construction the limit is the frequency at which the J0 of
        # the azimuthal average has fallen to a tenth:
        from ..lib.ctfcore import _j0
        lam, delta = wavelength_angstroms(300.0), 1000.0
        res = astigmatism_resolution_angstroms(delta, lam)
        self.assertAlmostEqual(_j0(np.pi * lam * delta / res ** 2), 0.1,
                               places=6)
        # and it grows as the square root of the defocus difference:
        self.assertAlmostEqual(
            astigmatism_resolution_angstroms(4.0 * delta, lam), 2.0 * res,
            places=9)

    def test_the_consensus_reads_the_field_or_the_pair(self):
        # The hermes field wins when it says something:
        model = _model(8000.0, 7600.0)
        model.setAstigmatismResolution(1.23)
        self.assertAlmostEqual(astigmatismResolutionLimit(model), 1.23)
        # A bare pwem model: computed from the defocus pair, since all it
        # needs is the difference and a wavelength:
        bare = _bare(8000.0, 7600.0)
        self.assertAlmostEqual(
            astigmatismResolutionLimit(bare, voltage=300.0),
            astigmatism_resolution_angstroms(400.0,
                                             wavelength_angstroms(300.0)),
            places=9)
        # A field of 0 means "the estimation left it unmeasured" (or a
        # circular defocus), and falls through to the pair:
        unmeasured = _model(8000.0, 7600.0)
        self.assertAlmostEqual(
            astigmatismResolutionLimit(unmeasured, voltage=300.0),
            astigmatism_resolution_angstroms(400.0,
                                             wavelength_angstroms(300.0)),
            places=9)
        # And with neither a field nor a wavelength there is nothing to
        # say:
        self.assertIsNone(astigmatismResolutionLimit(bare))

    def test_the_filter_is_absolute_where_the_ratio_is_relative(self):
        # The same 1000 A of astigmatism costs the same resolution at both
        # defoci - the complement of the first zero ratio, which does care:
        low = astigmatismResolutionLimit(_bare(6000.0, 5000.0), voltage=300.0)
        high = astigmatismResolutionLimit(_bare(21000.0, 20000.0),
                                          voltage=300.0)
        self.assertAlmostEqual(low, high, places=9)
        # And the judge applies it as an absolute: circular passes, a wide
        # astigmatism is the only reason to discard.
        self.assertEqual(judge_ctf(_bare(8000.0, 8000.0, resolution=3.0),
                                   astigmatismResolution=3.0,
                                   voltage=300.0), [])
        reasons = judge_ctf(_bare(8000.0, 7000.0, resolution=3.0),
                            astigmatismResolution=3.0, voltage=300.0)
        self.assertEqual([c for c, _ in reasons], ['astigmatismResolution'])


class TestCtfMargin(unittest.TestCase):
    """ xmipp's margin on synthetic spectra: a ringed spectrum scores, a
    flat one does not, and a degenerate one is not measured at all. """

    BOX = 256

    @staticmethod
    def _ctf(defocus=8000.0):
        return Ctf(300.0, 2.7, 0.1, defocus, defocus, 0.0,
                   50.0, 5.0, 100.0, 1.0)

    @classmethod
    def _spectrum(cls, ctf, ring_power=0.0, seed=7):
        """ A power spectrum with a textured noise floor (log-normal, like
        the high-frequency noise of a real one - a *flat* floor would give
        the zero ring an angular scatter of zero and the criterion would
        legitimately degenerate, which is xmipp's 1e-6 guard), optionally
        ringed by the power of this very CTF. """
        rng = np.random.default_rng(seed)
        size = cls.BOX
        rows, cols = np.mgrid[0:size, 0:size]
        centre = size // 2
        i = (cols - centre).astype(np.float64) / size
        j = (rows - centre).astype(np.float64) / size
        psd = rng.lognormal(1.0, 0.35, size=(size, size))

        if ring_power:
            alpha = np.arctan2(j, i)
            pure = ctf.evaluate(i * i + j * j, alpha)
            psd = psd * (1.0 + ring_power * pure * pure)

        return psd

    def test_a_ringed_spectrum_has_a_margin(self):
        ctf = self._ctf()
        margin = ctf_margin(self._spectrum(ctf, ring_power=8.0), ctf, self.BOX)
        self.assertGreater(margin, 1.5,
                           'a first ring eight times the floor must be a '
                           'clearly measurable margin')

    def test_a_flat_spectrum_has_none(self):
        ctf = self._ctf()
        margin = ctf_margin(self._spectrum(ctf), ctf, self.BOX)
        self.assertLess(margin, 1.0,
                        'a spectrum without rings must not score a margin')

    def test_a_zero_inside_the_ice_blob_is_not_measured(self):
        # A defocus whose first zero falls below 0.006 cycles/pixel: the
        # first ring is inside the ice blob, and the margin would measure
        # the blob, not a Thon ring.
        ctf = self._ctf(defocus=2.0e6)
        self.assertEqual(ctf_margin(self._spectrum(ctf, ring_power=8.0),
                                    ctf, self.BOX), 0.0)


class TestConsensusResolution(unittest.TestCase):
    """ xmipp's errorMaxFreqCTFs2D: the resolution at which two estimations
    of one micrograph are already 90 degrees apart in phase. Small is good
    - two identical CTFs agree all the way to Nyquist. """

    @staticmethod
    def _ctf(defocus, phaseShift=0.0):
        return Ctf(300.0, 2.7, 0.1, defocus, defocus, 0.0, 100.0, 1.0, -1.0,
                   1.0, additional_phase_shift=phaseShift)

    def test_two_identical_ctfs_agree_to_nyquist(self):
        ctf = self._ctf(10000.0)
        # A pixel size of 1 A: Nyquist is at 2 A, the best the consensus
        # can say.
        self.assertAlmostEqual(consensus_resolution_angstroms(ctf, ctf), 2.0)

    def test_a_wash_of_a_difference_is_still_nyquist(self):
        # One Angstrom of defocus moves the phase by pi*lambda*s^2 < 0.04
        # radians at Nyquist: invisible, and the consensus says so.
        self.assertAlmostEqual(
            consensus_resolution_angstroms(self._ctf(10000.0),
                                           self._ctf(10001.0)), 2.0)

    def test_the_resolution_grows_with_the_difference(self):
        base = self._ctf(10000.0)
        near = consensus_resolution_angstroms(base, self._ctf(10500.0))
        far = consensus_resolution_angstroms(base, self._ctf(30000.0))
        self.assertGreater(near, 2.0)
        self.assertLess(near, 15.0)
        self.assertGreater(far, near)
        self.assertGreater(far, 15.0)

    def test_a_phase_shift_apart_diverges_everywhere(self):
        # More than 90 degrees of additional phase shift: the two never
        # agree, not even at the centre, and there is no consensus at all.
        self.assertEqual(
            consensus_resolution_angstroms(self._ctf(10000.0),
                                           self._ctf(10000.0,
                                                     np.pi / 2 + 0.2)),
            float('inf'))

    def test_on_models_the_emx_angle_is_the_ctffind_azimuth(self):
        # Scipion stores 120 degrees, the Ctf works in -60: the same axis,
        # and the conversion is what makes two models of one micrograph
        # look identical instead of orthogonal.
        ctf = _ctfOfModel(_model(10000.0, 8000.0, angle=120.0), 300.0, 2.7,
                          0.1, 1.0)
        self.assertAlmostEqual(ctf.astigmatism_azimuth, np.radians(-60.0),
                               places=5)
        # And through the model-level call, identical models agree to
        # Nyquist:
        model = _model(10000.0, 8000.0, angle=120.0)
        self.assertAlmostEqual(
            consensusResolution(model, model.clone(), voltage=300.0,
                                pixelSize=1.0), 2.0)
        # Without an acquisition there is nothing to say:
        self.assertIsNone(consensusResolution(model, model.clone()))


class TestAveraging(unittest.TestCase):
    """ xmipp's averageDefocus: the defoci are means, the astigmatism
    angle is circular (a quantity mod 180, so 170 and 10 average to 0, not
    to 90). """

    def test_the_angle_mean_wraps_at_180(self):
        self.assertAlmostEqual(average_angle(0.0, 10.0), 5.0)
        self.assertAlmostEqual(average_angle(45.0, 45.0), 45.0)
        self.assertAlmostEqual(average_angle(80.0, 100.0), 90.0)
        self.assertAlmostEqual(average_angle(170.0, 10.0), 0.0)

    def test_the_defoci_are_means_and_the_angle_circular(self):
        u, v, angle = average_defoci(_model(10000.0, 8000.0, angle=30.0),
                                     _model(12000.0, 10000.0, angle=50.0))
        self.assertAlmostEqual(u, 11000.0)
        self.assertAlmostEqual(v, 9000.0)
        self.assertAlmostEqual(angle, 40.0)
        u, v, angle = average_defoci(_model(10000.0, 8000.0, angle=170.0),
                                     _model(10000.0, 8000.0, angle=10.0))
        self.assertAlmostEqual(angle, 0.0)


class TestCtfConsensusProtocol(BaseTest):
    """ The protocol around the judge, inside a project: four outputs,
    streaming over an input that is already closed. """

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.micDir = tempfile.mkdtemp(prefix='hermes_ctf_consensus_')

        # The micrographs: names and an acquisition; no file is read,
        # ever, by a consensus.
        acquisition = Acquisition()
        acquisition.setVoltage(300.0)
        acquisition.setSphericalAberration(2.7)
        acquisition.setAmplitudeContrast(0.1)

        micsSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        micsSet.setAcquisition(acquisition)
        micsSet.setSamplingRate(1.0)

        for i in range(1, 5):
            mic = Micrograph()
            mic.setFileName('mic_%03d.mrc' % i)
            micsSet.append(mic)

        micsSet.write()
        micsSet.close()

        cls.micsSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        cls.micsSet.loadAllProperties()
        # A pointer is stored as the object id of its target inside the
        # database of the protocol, so a hand-built set - even with its
        # items in a sqlite of its own - has to be stored in the project
        # to be pointable. The output sets of a protocol get this for
        # free when the protocol is stored; here it is done by hand.
        cls.proj.mapper.store(cls.micsSet)

        # The CTFs: one clean, one clean with a high iceness, one bad in
        # every hermes number, and one the acquisition never meant to
        # have.
        ctfSet = SetOfCTF(filename=os.path.join(cls.micDir, 'ctfs.sqlite'),
                          itemType=HermesCTFModel)
        ctfSet.setMicrographs(cls.micsSet)
        ctfSet.copyInfo(cls.micsSet)

        ctf1 = _model(8000.0, 7600.0, angle=25.0, resolution=3.0,
                      iceness=0.8, bfactor=38.0, envelopeResolution=2.0)
        ctf1.setMicrograph(cls.micsSet.getItem('id', 1))
        ctfSet.append(ctf1)

        ctf2 = _model(12000.0, 11500.0, angle=-40.0, resolution=3.0,
                      iceness=1.2)
        ctf2.setMicrograph(cls.micsSet.getItem('id', 2))
        ctfSet.append(ctf2)

        ctf3 = _model(6400.0, 5600.0, angle=70.0, resolution=21.0,
                      iceness=1.2, envelopeResolution=6.0, bfactor=200.0)
        ctf3.setMicrograph(cls.micsSet.getItem('id', 3))
        ctfSet.append(ctf3)

        ctf4 = _model(1500.0, 1450.0, angle=10.0, resolution=3.0)
        ctf4.setMicrograph(cls.micsSet.getItem('id', 4))
        ctfSet.append(ctf4)

        ctfSet.write()
        ctfSet.close()

        cls.ctfSet = SetOfCTF(filename=os.path.join(cls.micDir,
                                                    'ctfs.sqlite'),
                              itemType=HermesCTFModel)
        cls.ctfSet.loadAllProperties()
        # The pointer to the micrographs is not among the properties the
        # flat sqlite persists, so the reopened set has to be re-pointed
        # before it is stored in the project (a protocol does this every
        # time on its own output, which is why the hand-built input is
        # the only place where it goes missing).
        cls.ctfSet.setMicrographs(cls.micsSet)
        cls.proj.mapper.store(cls.ctfSet)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    def newConsensus(self, **kwargs):
        """ A consensus over the four CTFs, with everything that is not
        being tested left at the default a user would pick. """
        kwargs.setdefault('batchSize', 3)
        kwargs.setdefault('numberOfThreads', 3)
        kwargs.setdefault('streamingSleepOnWait', 1)

        return self.newProtocol(HermesProtCtfConsensus,
                                inputCTF=self.ctfSet, **kwargs)

    # --------------------------------- the run ------------------------------
    def test_the_verdicts_land_in_the_four_outputs(self):
        prot = self.newConsensus()
        self.launchProtocol(prot)

        # The defaults: defocus range, the three resolutions (all at 5 A)
        # and the first zero ratio on; margin, iceness and the consensus
        # with a second estimation off.
        # 1 (clean) and 2 (a high iceness, but the criterion is off)
        # pass - their astigmatism costs 3.3 and 3.7 A, inside the 5 A
        # allowed; 3 fails the two resolutions (its astigmatism, 4.7 A,
        # still passes); 4 the defocus.
        accepted = prot.outputCTF
        mics = prot.outputMicrographs
        discarded = prot.outputCTFDiscarded
        micsDiscarded = prot.outputMicrographsDiscarded

        self.assertEqual(accepted.getSize(), 2)
        self.assertEqual(mics.getSize(), 2)
        self.assertEqual(discarded.getSize(), 2)
        self.assertEqual(micsDiscarded.getSize(), 2)

        def byDefocusU(ctfSet):
            return sorted(ctf.getDefocusU() for ctf in ctfSet)

        self.assertEqual(byDefocusU(accepted), [8000.0, 12000.0])
        self.assertEqual(byDefocusU(discarded), [1500.0, 6400.0])

        # The hermes model is what came in, with its fields:
        self.assertIsInstance(accepted.getFirstItem(), HermesCTFModel)
        self.assertAlmostEqual(accepted.getFirstItem().getBfactor(), 38.0)

        # The discarded ones say why, and they are disabled:
        comments = {ctf.getDefocusU(): ctf.getObjComment()
                    for ctf in discarded}
        # The comments carry the messages, not the criterion keys:
        self.assertIn('resolution 21.00 A worse', comments[6400.0])
        self.assertIn('B-factor envelope', comments[6400.0])
        self.assertIn('defocus 1500/1450 A outside', comments[1500.0])
        for ctf in discarded:
            self.assertFalse(ctf.isEnabled())
        for ctf in accepted:
            self.assertTrue(ctf.isEnabled())

        # The CTF sets point at the micrograph sets of this protocol -
        # compared by file, because the objects the test holds can come
        # from either the database of the run or that of the project,
        # and the two give their rows different ids.
        self.assertEqual(os.path.basename(accepted.getMicrographs()
                                           .getFileName()),
                         os.path.basename(mics.getFileName()))
        self.assertEqual(os.path.basename(discarded.getMicrographs()
                                          .getFileName()),
                         os.path.basename(micsDiscarded.getFileName()))

        # The accepted CTFs still point at their micrographs:
        for ctf in accepted:
            self.assertIsNotNone(ctf.getMicrograph())

    def test_the_iceness_filter_is_off_until_asked(self):
        prot = self.newConsensus(useIceness=True, critIceness=1.0)
        self.launchProtocol(prot)

        # CTF 2 is clean in everything the default run checks - and its
        # iceness is 1.2, above the 1.0 asked now.
        self.assertEqual(prot.outputCTF.getSize(), 1)
        self.assertEqual(prot.outputCTFDiscarded.getSize(), 3)

        # The comment, taken during the iteration: a set hands back one
        # and the same object on every step, so a list of the objects
        # themselves would be a list of the last row.
        icinessReasons = [ctf.getObjComment() for ctf
                          in prot.outputCTFDiscarded
                          if ctf.getDefocusU() == 12000.0]
        self.assertEqual(len(icinessReasons), 1)
        self.assertIn('iciness', icinessReasons[0])

    def test_the_margin_filter_reads_if_present(self):
        prot = self.newConsensus(useMargin=True, ctfMargin=1.5)
        self.launchProtocol(prot)

        # None of the four CTFs carries a margin (the field of the hermes
        # model says 0: not measured), so the criterion is applied to
        # nothing and the run is exactly the default run:
        self.assertEqual(prot.outputCTF.getSize(), 2)
        self.assertEqual(prot.outputCTFDiscarded.getSize(), 2)

        # Now one of them gets one, and the same criteria discard it:
        fn = os.path.join(self.micDir, 'ctfs_with_margin.sqlite')
        ctfSet = SetOfCTF(filename=fn, itemType=HermesCTFModel)
        ctfSet.setMicrographs(self.micsSet)
        ctfSet.copyInfo(self.micsSet)

        for ctfModel in self.ctfSet:
            clone = ctfModel.clone()

            if clone.getDefocusU() == 8000.0:
                clone.setCtfMargin(0.9)

            ctfSet.append(clone)

        ctfSet.write()
        ctfSet.close()
        ctfSet = SetOfCTF(filename=fn, itemType=HermesCTFModel)
        ctfSet.loadAllProperties()
        ctfSet.setMicrographs(self.micsSet)
        self.proj.mapper.store(ctfSet)

        prot = self.newProtocol(HermesProtCtfConsensus, inputCTF=ctfSet,
                                useMargin=True, ctfMargin=1.5,
                                batchSize=3, numberOfThreads=3,
                                streamingSleepOnWait=1)
        self.launchProtocol(prot)

        # The one with a margin of 0.9 is the new discard, everything
        # else is as the default run:
        self.assertEqual(prot.outputCTF.getSize(), 1)
        self.assertEqual(prot.outputCTFDiscarded.getSize(), 3)
        marginDiscards = [ctf.getObjComment() for ctf
                          in prot.outputCTFDiscarded
                          if ctf.getDefocusU() == 8000.0]
        self.assertEqual(len(marginDiscards), 1)
        self.assertIn('margin', marginDiscards[0])

    def test_the_astigmatism_resolution_filter_is_absolute(self):
        # A threshold between what the astigmatism of CTF 1 (400 A) and
        # that of CTF 2 (500 A) costs: the first survives, the second is
        # discarded for this reason alone - its relative astigmatism is
        # the mildest of the four. The models carry no astigmatism
        # resolution (0: not measured), so the criterion computes it from
        # the defocus pair and the acquisition.
        lam = wavelength_angstroms(300.0)
        threshold = 0.5 * (astigmatism_resolution_angstroms(400.0, lam) +
                           astigmatism_resolution_angstroms(500.0, lam))

        prot = self.newConsensus(useAstigmatismResolution=True,
                                 astigmatismResolution=threshold)
        self.launchProtocol(prot)

        self.assertEqual(prot.outputCTF.getSize(), 1)
        self.assertAlmostEqual(prot.outputCTF.getFirstItem().getDefocusU(),
                               8000.0)
        ctf2 = [ctf.getObjComment() for ctf in prot.outputCTFDiscarded
                if ctf.getDefocusU() == 12000.0]
        self.assertEqual(len(ctf2), 1)
        self.assertIn('astigmatism', ctf2[0])


class TestCtfConsensusWithASecondSet(BaseTest):
    """ The consensus of two estimations: matches found by micrograph file
    name, the resolution of their agreement recorded on the model, the
    micrograph the second set does not cover discarded for it, and the
    defocus of the kept CTFs optionally averaged between the two. """

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.micDir = tempfile.mkdtemp(prefix='hermes_ctf_consensus2_')

        acquisition = Acquisition()
        acquisition.setVoltage(300.0)
        acquisition.setSphericalAberration(2.7)
        acquisition.setAmplitudeContrast(0.1)

        micsSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        micsSet.setAcquisition(acquisition)
        micsSet.setSamplingRate(1.0)

        for name in ('mic_a.mrc', 'mic_b.mrc', 'mic_c.mrc'):
            mic = Micrograph()
            mic.setFileName(name)
            micsSet.append(mic)

        micsSet.write()
        micsSet.close()

        cls.micsSet = SetOfMicrographs(
            filename=os.path.join(cls.micDir, 'micrographs.sqlite'))
        cls.micsSet.loadAllProperties()
        cls.proj.mapper.store(cls.micsSet)

        def buildSet(fileName, modelsByMic):
            """ One hand-built CTF set, with the pointer recipe of the
            input above: stored in the project to be pointable, and
            re-pointed at the micrographs after the reopen. """
            ctfSet = SetOfCTF(filename=os.path.join(cls.micDir, fileName),
                              itemType=HermesCTFModel)
            ctfSet.setMicrographs(cls.micsSet)
            ctfSet.copyInfo(cls.micsSet)

            # Clones taken during the iteration: a set hands back one and
            # the same row object over and over.
            micsByName = {mic.getFileName(): mic.clone()
                          for mic in cls.micsSet}

            for micName, defoci in modelsByMic.items():
                ctfModel = _model(*defoci, resolution=3.0)
                ctfModel.setMicrograph(micsByName[micName])
                ctfSet.append(ctfModel)

            ctfSet.write()
            ctfSet.close()

            ctfSet = SetOfCTF(filename=os.path.join(cls.micDir, fileName),
                              itemType=HermesCTFModel)
            ctfSet.loadAllProperties()
            ctfSet.setMicrographs(cls.micsSet)
            cls.proj.mapper.store(ctfSet)

            return ctfSet

        # The primary estimation measures the three micrographs alike,
        # with a mild astigmatism (500 A, 3.7 A of cost: inside the 5 A
        # the default filter allows).
        cls.ctfSet = buildSet('ctfs.sqlite', {
            'mic_a.mrc': (10000.0, 9500.0, 20.0),
            'mic_b.mrc': (10000.0, 9500.0, 20.0),
            'mic_c.mrc': (10000.0, 9500.0, 20.0),
        })

        # The secondary one agrees on a, diverges wildly on b (30000 A of
        # defocus against 10000: the two phases are 90 degrees apart
        # around 400 A), and never measured c at all.
        cls.secondarySet = buildSet('ctfs_secondary.sqlite', {
            'mic_a.mrc': (10300.0, 9700.0, 25.0),
            'mic_b.mrc': (30000.0, 29500.0, 20.0),
        })

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    def newConsensus(self, **kwargs):
        kwargs.setdefault('batchSize', 2)
        kwargs.setdefault('numberOfThreads', 3)
        kwargs.setdefault('streamingSleepOnWait', 1)

        return self.newProtocol(HermesProtCtfConsensus,
                                inputCTF=self.ctfSet,
                                calculateConsensus=True,
                                inputCTF2=self.secondarySet, **kwargs)

    def test_the_two_estimations_split_the_set(self):
        prot = self.newConsensus()
        self.launchProtocol(prot)

        self.assertEqual(prot.outputCTF.getSize(), 1)
        self.assertEqual(prot.outputCTFDiscarded.getSize(), 2)

        # a is kept, and it carries the resolution at which the two
        # estimations diverge - about 4.7 A, inside the 5 A minimum the
        # default asks for.
        accepted = prot.outputCTF.getFirstItem()
        self.assertAlmostEqual(accepted.getDefocusU(), 10000.0)
        consensus = accepted.getConsensusResolution()
        self.assertGreater(consensus, 0.0)
        self.assertLess(consensus, 5.0)

        # Values read during the iteration, never the rows themselves.
        comments = {os.path.basename(ctf.getMicrograph().getFileName()):
                    ctf.getObjComment() for ctf in prot.outputCTFDiscarded}
        consensusByMic = {
            os.path.basename(ctf.getMicrograph().getFileName()):
                ctf.getConsensusResolution()
            for ctf in prot.outputCTFDiscarded}

        self.assertIn('90 degrees', comments['mic_b.mrc'])
        self.assertIn('does not cover', comments['mic_c.mrc'])
        # b was compared and failed the comparison; c was never compared,
        # and its field says so with the 0 of "no second estimation".
        self.assertGreater(consensusByMic['mic_b.mrc'], 5.0)
        self.assertEqual(consensusByMic['mic_c.mrc'], 0.0)

        # And the summary must still speak over a protocol loaded afresh:
        # the web renders it in a child process whose runtime state is all
        # zeros (it said "No CTF has been judged yet" over a finished run
        # once, which is exactly what this guards).
        prot.verdicts = {}
        prot.decidedCount = 0
        prot.discardedCount = 0
        prot.inputSize = 0
        prot.failedIds = set()
        summary = '\n'.join(prot._summary())
        # Judged counts what reached an output: the accepted and the
        # discarded, 1 + 2 of the 3 that arrived.
        self.assertIn('3/3 CTF(s) judged (1 accepted, 2 discarded)', summary)
        self.assertIn('*CTF consensus*:', summary)
        self.assertIn('  (2 discarded)', summary)
        self.assertNotIn('No CTF has been judged', summary)

    def test_the_defocus_can_be_the_mean_of_the_two(self):
        prot = self.newConsensus(averageDefocus=True)
        self.launchProtocol(prot)

        accepted = prot.outputCTF.getFirstItem()
        # The defoci averaged (10000+10300)/2, (9500+9700)/2 - and the
        # judgement still ran on the primary's own defocus, as in xmipp:
        # the averaging is of the output, not of the criterion.
        self.assertAlmostEqual(accepted.getDefocusU(), 10150.0)
        self.assertAlmostEqual(accepted.getDefocusV(), 9600.0)
        self.assertAlmostEqual(accepted.getDefocusAngle(), 22.5)
        self.assertGreater(accepted.getConsensusResolution(), 0.0)

    def test_without_the_second_set_the_criterion_stays_off(self):
        # The same primary set, no consensus asked for: all three pass the
        # default criteria - the criterion of the consensus is not applied
        # to nobody's absence.
        prot = self.newProtocol(HermesProtCtfConsensus, inputCTF=self.ctfSet,
                                batchSize=2, numberOfThreads=3,
                                streamingSleepOnWait=1)
        self.launchProtocol(prot)

        self.assertEqual(prot.outputCTF.getSize(), 3)
        # Nothing was discarded, and an output that never received an item
        # is not there at all: the sets are created the first time they
        # fill.
        self.assertFalse(hasattr(prot, 'outputCTFDiscarded'))

        for ctfModel in prot.outputCTF:
            self.assertEqual(ctfModel.getConsensusResolution(), 0.0)


if __name__ == '__main__':
    unittest.main()
