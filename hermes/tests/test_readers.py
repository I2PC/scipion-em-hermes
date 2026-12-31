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
""" Unit tests of the frame readers.

 No Scipion project and no movie on disk: the frame count is a property of a
 descriptor and the handling of a failed chunk is arithmetic about the results
 dictionary, and both were wrong once.
"""
import importlib.util
import os
import unittest

import numpy as np

from ..lib.readers import FrameMeans, FrameRequest, VitrioFrameReader

NEEDS_VITRIO = importlib.util.find_spec('vitrio') is not None


class Descriptor:
    """ Enough of a vitrio descriptor to decide a frame count from. """

    def __init__(self, extents, coreRank):
        self.extents = tuple(extents)
        self.core_rank = coreRank


class TestFrameCount(unittest.TestCase):
    """ What a descriptor is asked to answer as its number of frames. """

    def count(self, extents, coreRank):
        return VitrioFrameReader._frameCount(Descriptor(extents, coreRank))

    def test_an_mrc_stack_is_a_stack_although_it_reports_the_core_rank_of_a_volume(self):
        # An MRC file cannot tell a stack of 20 images from one volume of 20
        # planes, and vitrio answers 3 for the core rank of a movie stack. A
        # frame count built on `len(extents) > core_rank` answers 1 for every
        # movie there is and silently reduces the dose analysis to frame one.
        self.assertEqual(self.count((20, 16, 16), 3), 20)

    def test_a_single_image_has_one_frame(self):
        self.assertEqual(self.count((16, 16), 2), 1)

    def test_the_fractions_of_an_eer_are_its_frames(self):
        self.assertEqual(self.count((40, 512, 512), 2), 40)


class TestChunkFailure(unittest.TestCase):
    """ A chunk that fails must not rewrite the movie it was reading. """

    def reader(self):
        # Built without __init__: the test is about _readShapeGroup, and going
        # through the constructor would need a real loader and its thread pool.
        reader = object.__new__(VitrioFrameReader)
        reader.memoryBudget = 64 * 1024 * 1024
        reader.maxInFlight = 1
        reader._loaders = {False: (None, None)}
        reader._vio = self

        return reader

    # --- the stand-in for vitrio, of the shape _readShapeGroup uses ----------
    ImageLocation = staticmethod(lambda path, index: (path, index))

    def read_batch_async(self, loader, destination, locations):
        return _Failing()

    def readMeans(self, requests):
        raise NotImplementedError

    # --- the test ------------------------------------------------------------
    def test_the_frames_the_movie_was_planned_with_survive_a_failed_chunk(self):
        # Frame 99 does not exist and was filtered out before reading; the
        # failure must be reported against the movie as planned, not against a
        # frame that was never asked for.
        request = FrameRequest(key=1, path='movie.mrcs', frames=(1, 2, 99))
        results = {1: FrameMeans(frames=(1, 2), means=[None, None])}

        self.reader()._readShapeGroup((16, 16), [(request, (1, 2))], results,
                                      eer=False)

        self.assertTrue(results[1].failed)
        self.assertEqual(results[1].frames, (1, 2))
        self.assertEqual(results[1].means, [None, None])


class TestChunkFallback(unittest.TestCase):
    """ After a failed chunk, the movies of the chunk are read one by one:
    one unreadable movie takes only itself down. """

    def reader(self, vio):
        reader = object.__new__(VitrioFrameReader)
        # 2 * 16 * 16 * 4: the two frames of the test fit in one chunk.
        reader.memoryBudget = 2048
        reader.maxInFlight = 1
        reader._loaders = {False: (None, None)}
        reader._vio = vio

        return reader

    def test_the_movies_of_a_failed_chunk_are_retried_one_by_one(self):
        good = FrameRequest(key=1, path='good.mrcs', frames=(1,))
        bad = FrameRequest(key=2, path='bad.mrcs', frames=(1,))
        results = {1: FrameMeans(frames=(1,), means=[None]),
                   2: FrameMeans(frames=(1,), means=[None])}
        vio = _FlakyVio(badPath='bad.mrcs')

        self.reader(vio)._readShapeGroup((16, 16),
                                         [(good, (1,)), (bad, (1,))],
                                         results, eer=False)

        # The good movie was measured despite the failure of the chunk.
        self.assertFalse(results[1].failed)
        self.assertEqual(results[1].means, [7.0])

        # The bad movie failed, reported against the frame it was planned
        # with.
        self.assertTrue(results[2].failed)
        self.assertEqual(results[2].frames, (1,))

        # One failed chunk, then one read per movie of it.
        self.assertEqual([len(locations) for _, locations in vio.calls],
                         [2, 1, 1])


class _Failing:
    def get(self):
        raise RuntimeError('the frame could not be read')


class _Ok:
    def get(self):
        return None


class _FlakyVio:
    """ The mixed chunk fails; the retries succeed except for badPath. """

    ImageLocation = staticmethod(lambda path, index: (path, index))

    def __init__(self, badPath):
        self.badPath = badPath
        self.calls = []

    def read_batch_async(self, loader, destination, locations):
        self.calls.append((loader, [location[0] for location in locations]))

        if len(locations) > 1 or locations[0][0] == self.badPath:
            return _Failing()

        destination.fill(7.0)

        return _Ok()


@unittest.skipUnless(NEEDS_VITRIO, 'needs the vitrio package')
class TestSharedExecutor(unittest.TestCase):
    """ The loaders of the two shapes share one thread pool: the batch is
    read group by group, so two pools would only double the threads while
    one of them sits idle. """

    def test_the_eer_loader_reuses_the_pool_of_the_plain_loader(self):
        import vitrio as vio

        reader = VitrioFrameReader(cache=4, workers=2)

        try:
            reader._getLoader(eer=False)
            self.assertIsInstance(reader._executor, vio.ThreadPoolExecutor)

            counting = _CountingVio(reader._vio)
            reader._vio = counting
            reader._getLoader(eer=True)

            # No new pool was asked for the EER loader: it reused the one
            # the plain loader was built with.
            self.assertEqual(counting.executors, [])
        finally:
            del reader


class _CountingVio:
    """ Delegates to the real vitrio, counting ThreadPoolExecutor builds. """

    def __init__(self, vio):
        self._vio = vio
        self.executors = []

    def __getattr__(self, name):
        value = getattr(self._vio, name)

        if name == 'ThreadPoolExecutor':
            def make(size):
                executor = value(size)
                self.executors.append(executor)

                return executor

            return make

        return value


@unittest.skipUnless(NEEDS_VITRIO, 'needs the vitrio package')
class TestInspectingIsCached(unittest.TestCase):
    """ Reading the header of a movie must not reopen it from scratch. """

    def test_the_plain_reader_inspects_through_a_provider_of_the_size_of_the_batch(self):
        from vitrio import ImageReaderProvider

        reader = VitrioFrameReader(cache=7)

        try:
            # query_descriptor() assembles an uncached provider of its own when
            # it is given none, which reopens every file for every inspection
            # and is the whole cost this reader exists to avoid.
            loader, readers = reader._getLoader(eer=False)
            self.assertIsInstance(readers, ImageReaderProvider)
        finally:
            del reader


class TestEerUpsampling(unittest.TestCase):
    """ Rendering the events finer than the detector (MotionCor3 -EerSampling).

    The movies are the two synthetic EER files of vitrio's test assets (made
    with its make_eer_assets.py, checked in here): rle7 places its events 4
    quanta per detector pixel deep, rle6 only 2 - enough to exercise both the
    rendering and the clamp.
    """

    @classmethod
    def setUpClass(cls):
        if not NEEDS_VITRIO:
            raise unittest.SkipTest('the EER reader needs vitrio')
        cls.dir = os.path.join(os.path.dirname(__file__), 'data')

    def _frames(self, reader, path, numbers):
        out = {}
        for chunk, buf in reader.iterFrames(path, numbers):
            for k, frame in enumerate(chunk):
                out[frame] = buf[k].copy()
        return out

    def test_the_frames_land_on_the_grid_asked_for(self):
        path = os.path.join(self.dir, 'movie_rle7.eer')  # detector 6x8
        reader = VitrioFrameReader(eerFrames=4, eerUpsampling=2)
        self.assertEqual(reader.imageShape(path), (12, 16))
        self.assertEqual(reader.eerFactorOf(path), 2)
        self.assertEqual(reader.numberOfFrames(path), 4)
        self.assertEqual(reader.hwFramesOf(path), 4)
        # the 1x path is untouched: same frames, detector grid, same counts
        plain = VitrioFrameReader(eerFrames=4)
        self.assertEqual(plain.imageShape(path), (6, 8))
        self.assertEqual(plain.eerFactorOf(path), 1)

    def test_binning_the_fine_frames_reproduces_the_coarse(self):
        # a rendered pixel is a whole number of quanta, so summing the blocks
        # of a fine frame must give the coarse frame back exactly - the
        # upsampled path is the same counting, only with a finer net
        path = os.path.join(self.dir, 'movie_rle7.eer')
        fine = self._frames(VitrioFrameReader(eerFrames=4, eerUpsampling=2),
                            path, [1, 2, 3, 4])
        coarse = self._frames(VitrioFrameReader(eerFrames=4), path,
                              [1, 2, 3, 4])
        for frame in coarse:
            np.testing.assert_array_equal(
                fine[frame].reshape(6, 2, 8, 2).sum(axis=(1, 3)),
                coarse[frame])

    def test_a_coarse_file_gets_the_finest_factor_it_supports(self):
        # rle6 places events 2 quanta per pixel: 4x is not in there, 2x is
        path = os.path.join(self.dir, 'movie_rle6.eer')  # detector 8x16
        reader = VitrioFrameReader(eerFrames=3, eerUpsampling=4)
        self.assertEqual(reader.eerFactorOf(path), 2)
        self.assertEqual(reader.imageShape(path), (16, 32))

    def test_the_factor_reaches_the_shards(self):
        reader = VitrioFrameReader(eerFrames=4, eerUpsampling=2)
        self.assertEqual(reader.newShardWorker(4).eerUpsampling, 2)


if __name__ == '__main__':
    unittest.main()
