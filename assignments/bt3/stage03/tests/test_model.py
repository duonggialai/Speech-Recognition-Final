"""Fold isolation and explicit HMM sequence-boundary checks."""
import unittest
import numpy as np

from assignments.bt3.stage03.run import folds
from assignments.bt3.stage03.model import fit_class


class Stage03Tests(unittest.TestCase):
    def test_four_speaker_folds(self):
        rows=[{"sample_id":f"train/{s:02d}/{v}","speaker_id":f"{s:02d}","label":v,"official_split":"train"} for s in range(28) for v in "aeiou"]
        out=folds(rows,42)
        self.assertEqual([sum(r["validation_fold"]==i for r in out) for i in range(4)],[35]*4)
        self.assertTrue(all(len({r["validation_fold"] for r in out if r["speaker_id"]==f"{s:02d}"})==1 for s in range(28)))
        self.assertEqual(out,folds(rows,42))

    def test_left_right_and_lengths(self):
        rng=np.random.default_rng(42)
        seq=[np.r_[rng.normal(-2,.3,(9,2)),rng.normal(2,.3,(9,2))] for _ in range(4)]
        cfg={"initial_variance_floor":.05,"n_iter":12,"tol":.01,"initial_self_loop":.7,"covariance_prior":0.,"covariance_weight":.01}
        model,diag=fit_class(seq,{"states":2,"mixtures":1},cfg,42)
        self.assertEqual(model.startprob_.tolist(),[1.,0.])
        self.assertEqual(model.transmat_[1,0],0)
        self.assertAlmostEqual(diag["train_score_after_update"],diag["joined_score"],places=4)
        self.assertEqual(len(diag["history"]),diag["iterations"])


if __name__=="__main__":unittest.main()
