"""Invariants that protect Stage 02 sequence timing and boundaries."""
import unittest

import numpy as np

from assignments.bt3.stage02.pipeline import deltas, endpoint, features, frames, mel_bank


CFG={"sample_rate":16000,"frame_samples":400,"hop_samples":160,"n_fft":512,"n_mels":40,
     "n_mfcc":13,"fmin":0,"fmax":8000,"log_floor":1e-10,
     "endpoint":{"edge_fraction":.1,"noise_multiplier":4,"noise_cap_fraction":.5,"peak_quantile":.9,
                 "min_contrast_p90_p10":2.5,
                 "relative_floor":.04,"smooth_frames":3,"max_gap_frames":3,"min_speech_frames":8,"padding_samples":320}}


class PipelineTests(unittest.TestCase):
    def test_frame_count_uses_400_not_fft_512(self):
        self.assertEqual(frames(np.zeros(400),400,160).shape,(1,400))
        self.assertEqual(frames(np.zeros(560),400,160).shape,(2,400))
        with self.assertRaises(ValueError): frames(np.zeros(399),400,160)

    def test_sequence_dimensions_and_time(self):
        signal=np.sin(2*np.pi*440*np.arange(880)/16000)
        f=features(signal,1600,CFG,mel_bank(CFG))
        self.assertEqual(f["D13"].shape,(4,13))
        self.assertEqual(f["D26"].shape,(4,26))
        self.assertEqual(f["D39"].shape,(4,39))
        np.testing.assert_array_equal(f["D39"][:,:13],f["D13"])
        np.testing.assert_array_equal(f["D39"][:,13:26],f["D26"][:,13:])
        self.assertAlmostEqual(f["times"][0],.1125)
        self.assertTrue(np.isfinite(f["D39"]).all())

    def test_delta_is_local_and_short_sequences_defined(self):
        a=np.zeros((4,13));b=np.ones((4,13))*10
        da,_=deltas(a); db,_=deltas(b)
        self.assertTrue(np.all(da==0)); self.assertTrue(np.all(db==0))
        d2,_=deltas(np.array([[1.]*13]))
        self.assertEqual(d2.shape,(1,13))

    def test_silence_rejected(self):
        with self.assertRaisesRegex(ValueError,"no sustained"):
            endpoint(np.zeros(16000),CFG)
        with self.assertRaisesRegex(ValueError,"insufficient energy contrast"):
            endpoint(np.ones(16000)*.01,CFG)
        with self.assertRaisesRegex(ValueError,"insufficient energy contrast"):
            endpoint(np.random.default_rng(42).normal(0,.01,16000),CFG)


if __name__=="__main__": unittest.main()
