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
""" CTF estimation tested inside Scipion: the protocol is launched by the
 executor, the pixels are read by the hermes program in another process, and
 what comes out is a set of CTFs of the project.

 The micrographs are synthetic - white noise filtered by a CTF of a known
 astigmatism - so the defocus they must yield is known before running. That is
 not a test of the estimator, which is compared against ctffind 4.1.14 on real
 micrographs and has its own tests; this is a test of the protocol around it:
 that the batches are launched, that the json files of the program become CTFs
 with the convention of Scipion rather than the one of ctffind, that a
 micrograph which cannot be measured does not sink the run, and that the CTFs
 of the first micrographs are in the output before the last one has arrived.

 Run with (the environment of a Scipion installation is needed, see
 hermes/tests/test_protocols.py for why each variable is there):

     PATH=/home/coss/miniconda3/envs/scipion4Web/bin:$PATH \
     SCIPION_HOME=/home/coss/scipionweb/scipion_home \
     PYTHONPATH=<pyworkflow>:<pwem>:<this plugin> \
       python -m unittest hermes.tests.test_ctf_estimation_protocols
"""
import json
import os
from os.path import exists, getsize
import shutil
import tempfile
import time
import unittest

import numpy as np

try:
    import mrcfile
except ImportError:  # pragma: no cover - mrcfile is a dependency
    mrcfile = None

try:
    import pyworkflow as pw
    from pyworkflow.object import Set
    from pyworkflow.tests import BaseTest, setupTestProject
    from pwem.objects import Acquisition, Micrograph, SetOfCTF, SetOfMicrographs
    from pwem.protocols import ProtImportMicrographs
except ImportError:  # pragma: no cover - outside a Scipion installation
    raise unittest.SkipTest('the protocol tests need a Scipion installation')

if pw.Config.getDomain() is None:
    # A project asks its domain which objects and protocols exist, and without
    # one it cannot even be created. The Scipion command line configures the
    # domain from the installation; a plugin run straight through pytest has
    # none, so here is the one this deployment uses anyway.
    pw.Config.setDomain('pwem')

from ..lib.constants import (CTF_DIR, CTF_FILE_PATTERN, CTF_PSD_FILE_PATTERN,
                             CTF_WRONG_DEFOCUS)
from ..protocols import HermesProtCtfEstimation

SHAPE = (320, 320)  # rows, cols of the synthetic micrographs
PIXEL_SIZE = 1.35
VOLTAGE = 300.0
SPHERICAL_ABERRATION = 2.7
AMPLITUDE_CONTRAST = 0.1
BOX = 256
N_MICS = 3
#: (larger defocus, smaller defocus, azimuth in degrees) of the micrographs of
#: the run, in Angstroms: what the amplitude spectrum of each one is made to
#: carry. The astigmatism of the third one is wide enough for the azimuth to be
#: a measurement and not a guess.
DEFOCI = [(8000.0, 7600.0, 25.0), (12000.0, 11500.0, -40.0),
          (6400.0, 5600.0, 70.0)]
#: Angstroms. The estimator reproduces ctffind to a few Angstroms on real data;
#: here the residual is the noise of the simulation itself, and this is the
#: number that keeps the test honest without making it flaky. The worst of the
#: three micrographs sits at about 200.
TOLERANCE = 250.0
#: seconds the streaming test takes to release one micrograph. The window
#: that proves streaming is everything before the last micrograph arrives,
#: which is two of these intervals: it has to comfortably outlast the first
#: estimation (a few seconds in the program, plus the executor startup and the
#: ticks of the streaming loop and of the result collection) or the test
#: cannot tell streaming from a plain run.
ARRIVE_INTERVAL = 8.0


def writeMicrograph(path, defoci, seed=11):
    """ One synthetic micrograph: white noise filtered by a CTF, plus the ice
    background that makes the low frequencies look like a real one.

    Multiplying white noise by the CTF is what a micrograph is in the first
    place - the amplitude spectrum of it is |CTF| times a flat - so the Thon
    rings the estimator has to find are there for the reason they are in a real
    one, not as a drawing.
    """
    from ..lib.ctfcore import wavelength_angstroms

    defocusU, defocusV, azimuth = defoci
    frequencyRow = np.fft.fftfreq(SHAPE[0])[:, np.newaxis]
    frequencyCol = np.fft.fftfreq(SHAPE[1])[None, :]
    squaredFrequency = (frequencyRow ** 2 + frequencyCol ** 2).astype(np.float32)
    pixelAzimuth = np.arctan2(frequencyRow, frequencyCol).astype(np.float32)

    # The wavelength and the aberration must be the ones the estimator uses,
    # or the synthetic Thon rings are the wrong size and nothing is estimated.
    wavelength = float(wavelength_angstroms(VOLTAGE)) / PIXEL_SIZE
    aberration = SPHERICAL_ABERRATION * 1.0e7 / PIXEL_SIZE
    # Defocus in Angstroms along each pixel's azimuth, then in pixel units the
    # way the estimator carries it.
    defocus = 0.5 * (defocusU + defocusV
                     + np.cos(2.0 * (pixelAzimuth - np.deg2rad(azimuth)))
                     * (defocusU - defocusV)) / PIXEL_SIZE
    defocus = defocus.astype(np.float32)
    chi = np.pi * wavelength * squaredFrequency * (
        defocus - 0.5 * wavelength * wavelength * squaredFrequency
        * aberration)
    ctf = -np.sin(chi).astype(np.float32)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, SHAPE).astype(np.float32)
    filtered = np.real(np.fft.ifft2(np.fft.fft2(noise) * ctf)).astype(np.float32)
    rows, cols = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    image = (50.0 * filtered + 100.0
             + 300.0 * np.sin(2 * np.pi * rows / 180.0)
             + 0.4 * cols).astype(np.float32)

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(image)
        mrc.voxel_size = PIXEL_SIZE


class TestCtfEstimation(BaseTest):
    """ The protocol around the estimator, inside a project. """

    @classmethod
    def setUpClass(cls):
        if mrcfile is None:
            raise unittest.SkipTest('needs mrcfile')

        cls.micDir = tempfile.mkdtemp(prefix='hermes_ctf_')

        for number, defoci in enumerate(DEFOCI, start=1):
            writeMicrograph(os.path.join(cls.micDir, 'mic_%03d.mrc' % number),
                            defoci, seed=7 + number)

        setupTestProject(cls)

        cls.protImport = cls.newProtocol(
            ProtImportMicrographs,
            importFrom=ProtImportMicrographs.IMPORT_FROM_FILES,
            filesPath=cls.micDir,
            filesPattern='mic_*.mrc',
            samplingRate=PIXEL_SIZE,
            voltage=VOLTAGE,
            sphericalAberration=SPHERICAL_ABERRATION,
            amplitudeContrast=AMPLITUDE_CONTRAST)
        cls.launchProtocol(cls.protImport)
        cls.setCounter = 0

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.micDir, ignore_errors=True)

    def newCtf(self, **kwargs):
        """ A protocol over the imported micrographs, with everything that is
        not being tested left at the value a user would pick. """
        kwargs.setdefault('batchSize', N_MICS)
        kwargs.setdefault('windowSize', BOX)
        kwargs.setdefault('lowRes', 30.0)
        kwargs.setdefault('highRes', 8.0)
        kwargs.setdefault('minDefocus', 4000.0)
        kwargs.setdefault('maxDefocus', 20000.0)
        kwargs.setdefault('stepDefocus', 500.0)
        kwargs.setdefault('fixAstig', True)
        kwargs.setdefault('astigmatism', 200.0)
        kwargs.setdefault('streamingSleepOnWait', 1)
        # One thread is held by the executor and another by the streaming
        # generator; the third one estimates.
        kwargs.setdefault('numberOfThreads', 3)

        inputMicrographs = kwargs.pop('inputMicrographs',
                                      self.protImport.outputMicrographs)

        return self.newProtocol(HermesProtCtfEstimation,
                                inputMicrographs=inputMicrographs, **kwargs)

    def reports(self, prot):
        """ {micrograph id: json} of one run, from the run's own directory. """
        path = prot._getExtraPath(CTF_DIR)
        reports = {}

        if not exists(path):
            return reports

        for fileName in sorted(os.listdir(path)):
            # The manifests of the batches share the directory - and a name
            # like manifest_1_2_3.json would otherwise be read as the report
            # of micrograph 123, since int() accepts underscores.
            if not (fileName.startswith('micrograph_')
                    and fileName.endswith('.json')):
                continue

            with open(os.path.join(path, fileName)) as handle:
                reports[int(fileName[len('micrograph_'):-len('.json')])] = \
                    json.load(handle)

        return reports

    # --------------------------------- the run ------------------------------
    def test_every_micrograph_is_estimated(self):
        from ..objects import HermesCTFModel
        prot = self.newCtf()
        self.launchProtocol(prot)

        ctfSet = prot.outputCTF
        self.assertEqual(ctfSet.getSize(), N_MICS)
        self.assertFalse(ctfSet.isStreamOpen(), 'the set was left open')

        mics = {mic.getObjId(): mic
                for mic in self.protImport.outputMicrographs}
        self.assertEqual(len(mics), N_MICS)

        byMicId = {}

        for ctfModel in ctfSet:
            mic = ctfModel.getMicrograph()
            self.assertIsNotNone(mic, 'the CTF does not point at its '
                                      'micrograph')
            byMicId[mic.getObjId()] = ctfModel.clone()

        self.assertEqual(sorted(byMicId), sorted(mics),
                         'the CTFs do not belong to the micrographs of the '
                         'input set')

        # The set points at the micrographs it was estimated from: a downstream
        # protocol reads the sampling and the voltage through that pointer.
        micsSet = ctfSet.getMicrographs()
        self.assertIsNotNone(micsSet, 'the CTF set does not point at its '
                                      'micrographs')
        self.assertAlmostEqual(micsSet.getSamplingRate(), PIXEL_SIZE, places=6)
        self.assertAlmostEqual(micsSet.getAcquisition().getVoltage(), VOLTAGE,
                               places=6)

        for micId, ctfModel in sorted(byMicId.items()):
            defocusU, defocusV, azimuth = DEFOCI[micId - 1]
            angle = ctfModel.getDefocusAngle()
            # The estimator reports its azimuth in [-90, 90] (the direction of
            # the larger defocus) and Scipion keeps the EMX convention, [0, 180)
            # with the larger defocus first: a negative azimuth is the same
            # direction, 180 degrees the other way around.
            expected = azimuth if azimuth >= 0 else azimuth + 180.0
            self.assertLessEqual(abs(angle - expected), 15.0,
                                 'the astigmatism angle of micrograph %d is '
                                 '%.1f and was expected near %.1f'
                                 % (micId, angle, expected))
            self.assertGreaterEqual(ctfModel.getDefocusU(),
                                    ctfModel.getDefocusV(),
                                    'the larger defocus is not the first one')
            self.assertAlmostEqual(ctfModel.getDefocusU(), defocusU,
                                   delta=TOLERANCE)
            self.assertAlmostEqual(ctfModel.getDefocusV(), defocusV,
                                   delta=TOLERANCE)
            self.assertGreater(ctfModel.getFitQuality(), 0.0)
            self.assertGreater(ctfModel.getResolution(), 0.0)
            # The diagnostic spectrum exists and the model points at it, which
            # is what the CTF viewer of Scipion opens.
            self.assertTrue(exists(prot._getExtraPath(CTF_DIR,
                                                      CTF_PSD_FILE_PATTERN
                                                      % micId)),
                            'no diagnostic spectrum for micrograph %d' % micId)
            self.assertEqual(ctfModel.getPsdFile(),
                             os.path.join(prot._getExtraPath(CTF_DIR),
                                          CTF_PSD_FILE_PATTERN % micId))
            # And the json of the program is there, which is the other half of
            # the contract: a Continue reads these.
            self.assertIn(micId, self.reports(prot))
            # The four quality numbers, fields of the hermes model in small
            # letters. They survive the round through the sqlite of the set,
            # which is what this reads.
            self.assertIsInstance(ctfModel, HermesCTFModel,
                                  'the set does not carry the hermes model')
            self.assertGreaterEqual(ctfModel.getBfactor(), 0.0)
            corr13 = ctfModel.getCorr13()
            self.assertGreaterEqual(corr13, -1.0)
            self.assertLessEqual(corr13, 1.0)
            self.assertGreater(ctfModel.getIciness(), 0.0,
                               'the pixel size of the test micrographs holds '
                               'the 3.6 A ring, so iciness was measurable')

            if ctfModel.getBfactor() > 0.0:
                self.assertGreater(
                    ctfModel.getEnvelopeResolution(), 0.0,
                    'a decaying model must say where it stops')

        # The summary over a protocol loaded afresh (what the web renders
        # in a child process): the runtime counters are zeros there, and
        # the payloads next to the run are the memory it must read instead.
        prot.results = {}
        prot.estimatedCount = 0
        prot.failedCount = 0
        summary = '\n'.join(prot._summary())
        self.assertIn('%d micrograph(s) estimated' % N_MICS, summary)
        self.assertNotIn('No micrograph has been estimated', summary)

    # --------------------------------- the guess ----------------------------
    def test_a_previous_estimation_restricts_the_search(self):
        """ The xmipp trick: a second pass starts from the defoci another
        estimation measured and searches only their neighbourhood. Here the
        first pass plays the other algorithm; what matters is that the search
        of the second one ran over the window (the json says so) and that it
        still found the truth the full range found. """
        prot = self.newCtf()
        self.launchProtocol(prot)

        again = self.newCtf(previousCtf=prot.outputCTF,
                            defocusNeighborhood=1000.0)
        self.launchProtocol(again)

        reports = self.reports(again)
        self.assertEqual(len(reports), N_MICS)

        for micId, report in sorted(reports.items()):
            truthU, truthV, _ = DEFOCI[micId - 1]
            self.assertIsNotNone(
                report.get('defocusSearchRange'),
                'micrograph %d was searched over the full range although the '
                'previous set knows its defocus' % micId)
            low, high = report['defocusSearchRange']
            self.assertGreaterEqual(low, 4000.0 - 1e-6)
            self.assertLessEqual(high, 20000.0 + 1e-6)
            self.assertLessEqual(low, truthV,
                                 'the window does not cover the truth')
            self.assertGreaterEqual(high, truthU,
                                    'the window does not cover the truth')
            self.assertAlmostEqual(report['defocus1'], truthU, delta=TOLERANCE)
            self.assertAlmostEqual(report['defocus2'], truthV, delta=TOLERANCE)

    def test_one_batch_is_one_step(self):
        """ Batching really batches: N micrographs and a batch of N are one step
        of the program between the generator and the closing of the output. """
        # loadSteps, not getSteps: the steps live in the run's steps.sqlite,
        # and the in-memory list of this process never saw them.
        wholeBatch = self.launchProtocol(self.newCtf(batchSize=N_MICS))
        self.assertEqual(len(wholeBatch.loadSteps()), 3)

        oneByOne = self.launchProtocol(self.newCtf(batchSize=1))
        self.assertEqual(len(oneByOne.loadSteps()), 2 + N_MICS)

    def test_a_micrograph_that_cannot_be_measured_does_not_sink_the_run(self):
        """ A constant micrograph has no CTF to find.

        The run must finish, the micrograph that could not be measured must be
        in the output with the markers that say so, and the others must be
        estimated all the same.
        """
        constant = os.path.join(self.micDir, 'mic_002.mrc')
        with mrcfile.new(constant, overwrite=True) as mrc:
            mrc.set_data(np.full(SHAPE, 1234.0, dtype=np.float32))
            mrc.voxel_size = PIXEL_SIZE

        try:
            prot = self.launchProtocol(self.newCtf())
            self.assertFalse(prot.isFailed(), prot.getStatusMessage())

            byMicId = {ctf.getMicrograph().getObjId(): ctf.clone()
                       for ctf in prot.outputCTF}
            self.assertEqual(sorted(byMicId), [1, 2, 3])

            failed = byMicId[2]
            self.assertEqual(failed.getDefocusU(), CTF_WRONG_DEFOCUS)
            self.assertEqual(failed.getFitQuality(), CTF_WRONG_DEFOCUS)
            self.assertIn('hermes', failed.getObjComment().lower())

            self.assertGreater(byMicId[1].getFitQuality(), 0.0)
            self.assertGreater(byMicId[3].getFitQuality(), 0.0)
        finally:
            # The other tests run against the same imported files.
            writeMicrograph(constant, DEFOCI[1], seed=8)

    # ------------------------------- streaming ------------------------------
    def test_streams_while_the_micrographs_arrive(self):
        """ The CTFs of the first micrographs are in the output before the last
        one has arrived, which is the whole point of streaming.

        The input set is open and empty when the protocol is launched, and the
        micrographs appear one at a time on a schedule, as a motion correction
        hands them over. The first CTF must be published before the last
        micrograph arrives - not after the protocol has finished.
        """
        mics = [mic.clone() for mic in self.protImport.outputMicrographs]
        inputSet = self.makeStreamingMicrographs()
        prot = self.newCtf(inputMicrographs=inputSet, batchSize=1)
        # Straight to the project: launchProtocol only returns once the
        # protocol has finished, and finishing is exactly what must not have
        # happened yet for this test to mean anything.
        self.proj.launchProtocol(prot, wait=False)

        published = []

        try:
            for index, mic in enumerate(mics):
                inputSet.append(mic)
                inputSet.write()

                for _ in range(int(ARRIVE_INTERVAL * 2)):
                    time.sleep(0.5)

                    # Only what happened before the last micrograph arrived
                    # proves streaming. After it the run may legitimately be
                    # over: a machine fast enough to have published everything
                    # while the micrographs were still arriving streamed
                    # better than required, not worse.
                    if index < len(mics) - 1:
                        published.append(self.publishedSize(prot))

            inputSet.setStreamState(Set.STREAM_CLOSED)
            inputSet.write()
            self.waitProtocol(prot)

            self.assertTrue(prot.isFinished(),
                            'the protocol did not finish: %s'
                            % prot.getStatusMessage())
            self.assertEqual(prot.outputCTF.getSize(), N_MICS)
            self.assertGreater(max(published), 0,
                               'no CTF was published while the input was '
                               'still open, so the estimation did not stream')
        finally:
            inputSet.close()

    def makeStreamingMicrographs(self):
        """ An open, empty micrograph set in the project, to be filled as the
        test goes.

        Registered as an output of the import protocol, which is what gives it
        a place in the project database and lets the CTF protocol point at it.
        """
        self.setCounter += 1
        fn = self.protImport._getPath('streaming_mics_%02d.sqlite'
                                      % self.setCounter)

        if exists(fn):
            os.remove(fn)

        mics = SetOfMicrographs(filename=fn)
        mics.setSamplingRate(PIXEL_SIZE)
        mics.setAcquisition(Acquisition(
            voltage=VOLTAGE, sphericalAberration=SPHERICAL_ABERRATION,
            amplitudeContrast=AMPLITUDE_CONTRAST))
        mics.setStreamState(Set.STREAM_OPEN)
        mics.write()

        setattr(self.protImport, 'outputStreamingMics%02d' % self.setCounter,
                mics)
        self.proj.mapper.store(self.protImport)
        self.proj.mapper.commit()

        return mics

    def publishedSize(self, prot):
        """ How many CTFs the run has published so far, read from the output
        set's file. """
        fn = prot._getPath('ctfs.sqlite')

        if not (exists(fn) and getsize(fn) > 0):
            return 0

        try:
            ctfs = SetOfCTF(filename=fn)
        except Exception:
            return 0

        try:
            return ctfs.getSize()
        finally:
            ctfs.close()

    def waitProtocol(self, prot, timeout=300):
        deadline = time.time() + timeout

        while time.time() < deadline:
            # From the run's own database: the project caches what it has read
            # and the run is another process, so a plain getProtocol would keep
            # handing back the protocol as it was when it started.
            self.proj._updateProtocol(prot)

            if prot.isFinished() or prot.isFailed():
                return prot

            time.sleep(1)

        self.fail('the protocol was still running after %d s' % timeout)


class TestResultPaths(unittest.TestCase):
    """ The names of the result files, where both halves of the protocol need
    them: the program writes them, the protocol reads them, and a name that
    disagrees in either would show up as a protocol that finds nothing and says
    it estimated nothing. """

    def test_the_patterns_are_the_ones_of_the_program(self):
        from ..bin import hermes_ctf_estimation as program

        items = [{'id': 3, 'name': 'mic_003.mrc', 'path': '/nowhere'}]
        written = program.result_path('/out', items[0])
        self.assertEqual(written, os.path.join('/out', CTF_FILE_PATTERN % 3))
        self.assertEqual(os.path.basename(written), 'micrograph_000003.json')
        self.assertNotIn('mic_003', written,
                         'the name of the micrograph leaked into the name of '
                         'its result, which two micrographs sharing one would '
                         'then answer for each other')

    def test_the_diagnostic_spectrum_is_named_after_ctffind(self):
        self.assertEqual(CTF_PSD_FILE_PATTERN % 3, 'micrograph_000003_ctf.mrc')


class TestCtfRangeWizard(unittest.TestCase):
    """ The resolution-range wizard of the form (hermes.wizards). No Scipion
    and no display: what is checkable here is that the wizard declares itself
    for the two resolution params of this protocol, and that a protocol
    without input yet answers the questions the wizard asks of it instead of
    raising - on an empty input the wizard must show its warning, not a
    traceback. """

    def test_the_wizard_targets_the_resolution_params(self):
        from ..wizards import HermesCtfRangeWizard
        self.assertEqual(HermesCtfRangeWizard._targets,
                         [(HermesProtCtfEstimation, ['lowRes', 'highRes'])])

    def test_an_empty_form_answers_without_raising(self):
        from ..wizards import HermesCtfRangeWizard
        params = HermesCtfRangeWizard()._getParameters(HermesProtCtfEstimation())
        self.assertEqual(params['label'], ['lowRes', 'highRes'])
        self.assertEqual(params['value'], [30.0, 5.0],
                         'the wizard should start from the resolutions the '
                         'form itself would have shown')
        self.assertIsNone(params['sampling'],
                          'with no micrographs there is no sampling rate to '
                          'quote, and the wizard reads this None as the order '
                          'to warn instead of opening the dialog')


class TestBfactorAndQualityNumbers(unittest.TestCase):
    """ The four numbers the estimation adds besides the defoci (ctfcore):
    the effective B-factor read off the power spectrum, the resolution of its
    envelope, the iciness and the correlation between the first and the third
    CTF zero. Pure numpy - synthetic spectra with known answers. """

    @staticmethod
    def squaredFrequency(size=512, pixel_size=1.0):
        """ s^2 in 1/Angstrom^2 on the spectrum grid: bin k holds k/size
        cycles/pixel, and a frequency in cycles/pixel is the frequency in
        1/Angstrom times the pixel size. """
        rows, cols = np.mgrid[0:size, 0:size]
        centre = size // 2
        return ((rows - centre) ** 2 + (cols - centre) ** 2).astype(np.float64) \
            / (float(size) * float(pixel_size)) ** 2

    def test_a_known_bfactor_is_read_off_the_power(self):
        from ..lib.ctfcore import estimate_bfactor_from_power
        # A decay exp(-B s^2 / 4) of the amplitude makes the power decay as
        # exp(-B s^2 / 2): build exactly that, and ask for B back.
        power = np.exp(-150.0 * self.squaredFrequency() / 2.0)
        self.assertAlmostEqual(
            estimate_bfactor_from_power(power, 1.0, 30.0, 5.0), 150.0,
            delta=4.0)

    def test_a_flat_power_spectrum_has_no_bfactor(self):
        from ..lib.ctfcore import estimate_bfactor_from_power
        self.assertEqual(
            estimate_bfactor_from_power(np.ones((512, 512)), 1.0, 30.0, 5.0),
            0.0)

    def test_a_ridiculous_decay_is_clamped_where_the_prediction_survives(self):
        from ..lib.ctfcore import estimate_bfactor_from_power, maximum_bfactor
        cap = maximum_bfactor(1.0, 5.0)
        # A decay a hundred times steeper than any honest one: the answer is
        # the cap, and the cap is by construction the decay whose envelope is
        # still a tenth of its height at the maximum resolution - the
        # predicted PSD cannot collapse to zero.
        power = np.exp(-20000.0 * self.squaredFrequency() / 2.0)
        self.assertAlmostEqual(
            estimate_bfactor_from_power(power, 1.0, 30.0, 5.0), cap, places=9)
        self.assertAlmostEqual(float(np.exp(-cap * (1.0 / 5.0) ** 2 / 4.0)),
                               0.1, places=9)

    def test_the_envelope_is_written_in_angstroms_not_in_pixels(self):
        from ..lib.ctfcore import Ctf
        ctf = Ctf(300.0, 2.7, 0.1, 10000.0, 10000.0, 0.0, 30.0, 5.0, -1.0,
                  2.0, 0.0, 100.0)
        # 0.09 cycles/pixel at 2 A/pixel is 0.045 1/A: exp(-100*0.045^2/4).
        self.assertAlmostEqual(
            float(ctf.envelope(np.array([0.09 ** 2]))[0]),
            float(np.exp(-100.0 * 0.045 ** 2 / 4.0)), places=12)
        plain = Ctf(300.0, 2.7, 0.1, 10000.0, 10000.0, 0.0, 30.0, 5.0, -1.0,
                    2.0)
        np.testing.assert_array_equal(
            plain.envelope(np.array([0.0, 0.09 ** 2, 0.25])),
            np.ones(3), 'the default model must not decay at all')

    def test_the_bfactor_never_touches_the_fit_figures_of_merit(self):
        from ..lib.ctfcore import Ctf, Spectrum2DComparison
        rng = np.random.default_rng(3)
        masked = rng.random((256, 256)).astype(np.float32)
        ctf = Ctf(300.0, 2.7, 0.1, 12000.0, 12000.0, 0.0, 30.0, 5.0, -1.0, 1.0)
        damped = ctf.copy()
        damped.bfactor = np.float32(300.0)
        comparison = Spectrum2DComparison(masked, ctf)
        self.assertAlmostEqual(comparison.score(ctf),
                               comparison.score(damped), places=12,
                               msg='the fit measures |sin(chi)|; an envelope '
                                   'must not move its score')

    def test_iciness_says_below_one_when_the_power_decays(self):
        from ..lib.ctfcore import iciness_of_power
        squared = self.squaredFrequency(512, 1.35)
        power = np.exp(-800.0 * squared)
        self.assertLess(iciness_of_power(power, 1.35), 1.0)
        # Light up the 3.6-4.0 A ring the way an ice crystal would: the upper
        # band gains energy and the ratio passes 1.
        power += 10.0 * np.exp(-((np.sqrt(squared) - 1.0 / 3.8) ** 2) / 0.0002)
        self.assertGreater(iciness_of_power(power, 1.35), 1.0)
        # And a pixel too coarse to even hold the 3.6 A ring answers 0.
        self.assertEqual(iciness_of_power(power, 2.0), 0.0)

    def test_corr13_is_one_for_a_spectrum_that_is_the_squared_ctf(self):
        from ..lib.ctfcore import Ctf, correlation_first_to_third_zero
        ctf = Ctf(300.0, 2.7, 0.1, 12000.0, 11000.0, 20.0, 30.0, 5.0, -1.0,
                  1.0, 0.0, 80.0)
        size = 256
        rows, cols = np.mgrid[0:size, 0:size]
        centre = size // 2
        i = (cols - centre).astype(np.float64) / size
        j = (rows - centre).astype(np.float64) / size
        s2 = i * i + j * j
        spectrum = ctf.evaluate(s2, np.arctan2(j, i)) ** 2
        self.assertAlmostEqual(
            correlation_first_to_third_zero(spectrum, ctf, size), 1.0,
            places=6)


class TestPreviousDefocusRange(unittest.TestCase):
    """ The neighbourhood restriction of the program (hermes_ctf_estimation.
    defocus_search_range): a previous guess narrows the search, the global
    range still bounds it, and a useless guess changes nothing. """

    @staticmethod
    def args(**overrides):
        from types import SimpleNamespace
        values = dict(min_defocus=5000.0, max_defocus=50000.0,
                      defocus_window=1000.0)
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_without_a_guess_the_global_range_stands(self):
        from ..bin.hermes_ctf_estimation import defocus_search_range
        self.assertEqual(
            defocus_search_range({}, self.args()), (5000.0, 50000.0, False))
        half = {'previousDefocus1': 9000.0}  # a pair, not one number
        self.assertEqual(
            defocus_search_range(half, self.args()), (5000.0, 50000.0, False))
        self.assertEqual(
            defocus_search_range({'previousDefocus1': 9000.0,
                                  'previousDefocus2': 8600.0},
                                 self.args(defocus_window=0.0)),
            (5000.0, 50000.0, False),
            'window 0 means the protocol asked for no restriction at all')

    def test_the_guess_narrows_and_the_global_range_bounds(self):
        from ..bin.hermes_ctf_estimation import defocus_search_range
        self.assertEqual(
            defocus_search_range({'previousDefocus1': 8978.0,
                                  'previousDefocus2': 8656.0}, self.args()),
            (7656.0, 9978.0, True))
        # The lower edge of the neighbourhood falls off the global range: the
        # range wins there, the guess still narrows the other side.
        self.assertEqual(
            defocus_search_range({'previousDefocus1': 5200.0,
                                  'previousDefocus2': 5100.0}, self.args()),
            (5000.0, 6200.0, True))
        # A guess completely outside the global range leaves no neighbourhood
        # standing: the global range is the answer, unrestricted.
        self.assertEqual(
            defocus_search_range({'previousDefocus1': 60000.0,
                                  'previousDefocus2': 59500.0}, self.args()),
            (5000.0, 50000.0, False))


if __name__ == '__main__':
    unittest.main()
