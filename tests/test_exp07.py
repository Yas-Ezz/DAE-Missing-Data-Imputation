from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.experiments.exp07_model import MaskedTable, fit_range, objective, remask
from src.experiments.exp07_remasker_comparison import inputs, predict_standardized, train_case
from src.evaluation import preserve_observed, reconstruction_errors
from src.training import save_checkpoint


class ReMaskerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.arch = {"width": 8, "heads": 2, "encoder_depth": 1, "decoder_depth": 1, "mlp_ratio": 2}

    def test_shapes_and_order(self):
        for features in (23,128):
            model = MaskedTable(features, **self.arch).eval()
            values = torch.arange(3*features).reshape(3,features).float()/features
            visible = values.sin() > 0
            visible[0] = False
            with torch.inference_mode():
                output = model(values, visible)
                result = torch.cat([model(v[None], m[None]) for v,m in zip(values,visible)])
                self.assertEqual(output.shape, values.shape)
                torch.testing.assert_close(output, result)
                torch.testing.assert_close(output, model(values.masked_fill(~visible, float("nan")), visible))
                torch.testing.assert_close(output[[2,0,1]], model(values[[2,0,1]], visible[[2,0,1]]))

    def test_remasking_and_loss_exclude_unavailable(self):
        eligible = torch.tensor([[True,True,True,False]])
        visible = remask(eligible,.5,torch.Generator().manual_seed(42))
        self.assertEqual(int(visible.sum()),2)
        self.assertTrue((~visible | eligible).all())
        output = torch.tensor([[1.,2.,3.,4.]], requires_grad=True)
        target = torch.tensor([[0.,0.,0.,float("nan")]])
        loss = objective(output,target,eligible,visible)
        gradient, = torch.autograd.grad(loss,output)
        target[0,3] = 100000
        replay = objective(output,target,eligible,visible)
        torch.testing.assert_close(loss,replay)
        torch.testing.assert_close(gradient,torch.autograd.grad(replay,output)[0])
        self.assertEqual(float(gradient[0,3]),0.)

    def test_scaling_inference_and_metric(self):
        raw = np.arange(24,dtype=float).reshape(8,3)
        available = np.ones_like(raw,dtype=bool)
        available[0,0] = False
        low, scale = fit_range(raw,available)
        changed = raw.copy()
        changed[0,0] = -999999.
        np.testing.assert_equal((low,scale),fit_range(changed,available))
        scaler = StandardScaler().fit(raw[1:])
        model = MaskedTable(3, **self.arch)
        transform = lambda x: predict_standardized(model,x,available,scaler,low,scale,4)
        prediction = transform(raw)
        np.testing.assert_array_equal(prediction,transform(changed))
        truth = scaler.transform(raw)
        result = preserve_observed(truth,prediction,available)
        np.testing.assert_array_equal(result[available],truth[available])
        self.assertAlmostEqual(reconstruction_errors(truth,result,available)["rmse"], abs(result[0,0]-truth[0,0]))

    def test_epoch_checkpoint_reuse(self):
        values = np.random.default_rng(1).random((12,4))
        data = SimpleNamespace(values=values)
        available = np.ones((8,4), dtype=np.uint8)
        available[::2,0] = 0
        case = {"indices": {"train": np.arange(8), "validation": np.arange(8,12)}, "available": available,
                "masks": {"validation": np.tile([0,1,1,1],(4,1))}, "scaler": StandardScaler().fit(values[:8])}
        spec = dict(architecture=self.arch, epochs=2, batch=4, lr=.001, patience=2, mask_ratio=.5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"checkpoint.pt"
            state, _ = train_case(data,case,42,spec,path,None)
            restored, model = train_case(data,case,42,spec,path,None)
            self.assertEqual(state["history"],restored["history"])
            model.load_state_dict(restored["best"]["weights"])
            for name,tensor in model.state_dict().items():
                torch.testing.assert_close(tensor,state["best"]["weights"][name])
            interrupted = Path(directory)/"interrupted.pt"

            def stop_after_save(file, payload):
                save_checkpoint(file, payload)
                raise InterruptedError("Simulated stop at an epoch boundary")

            with patch("src.experiments.exp07_remasker_comparison.save_checkpoint", stop_after_save):
                with self.assertRaises(InterruptedError):
                    train_case(data,case,42,spec,interrupted,None)
            resumed, _ = train_case(data,case,42,spec,interrupted,None)
            self.assertEqual(state["best"]["epoch"], resumed["best"]["epoch"])
            for name, weights in state["model"].items():
                torch.testing.assert_close(weights, resumed["model"][name], rtol=0, atol=0)

    @unittest.skipUnless(Path("results/exp06_mar_evaluation/masks/credit_card_42_20.npz").exists(),
                         "Verified local exp06 artifacts required")
    def test_exact_reference_masks(self):
        _, cases, _, masks, _ = inputs(Path("results/exp06_mar_evaluation"))
        self.assertEqual(len(cases),12)
        self.assertEqual(len(masks),24)
        for (name,seed,_,_), (mask,metadata) in masks.items():
            self.assertTrue(mask[:,metadata["conditioning_index"]].all())
            self.assertEqual(metadata["split_sha256"],cases[name,"B",seed]["split_sha256"])

