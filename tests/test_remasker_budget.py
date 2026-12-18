from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.experiments.exp07_remasker_comparison import train_case
from src.remasker_budget_sensitivity import MEASUREMENTS, check_trajectory, weights_hash


class BudgetDiagnosticTests(unittest.TestCase):
    def synthetic_case(self):
        raw = np.random.default_rng(42).normal(size=(18,4))
        available = np.ones((12,4),dtype=np.uint8)
        available[::2,0] = 0
        return SimpleNamespace(values=raw), {
            "indices":{"train":np.arange(12),"validation":np.arange(12,18)},
            "masks":{"validation":np.tile([0,1,1,1],(6,1))},
            "available":available, "scaler":StandardScaler().fit(raw[:12]),
        }

    def spec(self):
        return {"architecture":{"width":8,"heads":2,"encoder_depth":1,"decoder_depth":1,"mlp_ratio":2},
                "lr":.001,"batch":4,"mask_ratio":.5,"epochs":7,"min_epochs":4,"patience":2}

    def test_diagnostic_resume_matches_uninterrupted_weights(self):
        torch.set_num_threads(1)
        data, case = self.synthetic_case()
        spec = self.spec() | {"epochs":4}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            continuous, _ = train_case(data,case,42,spec,root/"full.pt",None,on_epoch=lambda state: None)
            def interrupt(state):
                if state["history"][-1]["epoch"]==2:
                    raise InterruptedError("simulated interrupt immediately after atomic save")
            with self.assertRaises(InterruptedError):
                train_case(data,case,42,spec,root/"resume.pt",None,on_epoch=interrupt)
            result, _ = train_case(data,case,42,spec,root/"resume.pt",None,on_epoch=lambda state: None)
            self.assertEqual(weights_hash(result["model"]),weights_hash(continuous["model"]))
            self.assertEqual(weights_hash(result["best"]["weights"]),weights_hash(continuous["best"]["weights"]))
            self.assertEqual(check_trajectory(result["history"],continuous["history"])[-1]["absolute_difference"],0)
            self.assertTrue(all(h["learning_rate"]==.001 and h["validation_seconds"]>=0 for h in result["history"]))

    def test_patience_respects_minimum_and_uses_earliest_tie(self):
        torch.set_num_threads(1)
        data, case = self.synthetic_case()
        with tempfile.TemporaryDirectory() as folder:
            with patch("src.experiments.exp07_remasker_comparison.reconstruction_errors",
                       return_value={"rmse":1.,"mae":.5}):
                result, _ = train_case(data,case,42,self.spec(),Path(folder)/"run.pt",None,on_epoch=lambda state: None)
        self.assertEqual(len(result["history"]),4)
        self.assertEqual(result["best"]["epoch"],1)

    def test_trajectory_check_rejects_real_mismatch(self):
        old = {"epoch":1,**dict.fromkeys(MEASUREMENTS,1.)}
        changed = {**old,"validation_rmse":1.01}
        with self.assertRaises(AssertionError):
            check_trajectory([changed],[old])

