"""Replay each saved reconstruction and verify reference and selection integrity."""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.evaluation import reconstruction_errors
from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json
from src.experiments.exp04_analysis import collect
from src.experiments.exp06_mar_evaluation import require, residual_stats, score
from src.experiments.exp06_verify import verify_csv
from src.experiments.exp07_analysis import tables
from src.experiments.exp07_model import MaskedTable, fit_range
from src.experiments.exp07_remasker_comparison import condition_metadata, inputs, predict_standardized


def verify(root, pilot=False):
    torch.set_num_threads(1)
    config = load_json(root / "config.json")
    datasets, cases, models, masks, hashes = inputs(Path(config["reference"]))
    require(hashes == load_json(root / "references.json"), "Prior fingerprint changed")
    selection_path = root / "selection.json"
    frozen = load_json(selection_path)
    spec = dict(config["training"])
    if pilot:
        spec["epochs"] = 1
    require(frozen["spec"] == spec, "Frozen configuration changed")
    manifest = load_json(root / "run_manifest.json")
    require(file_hash(selection_path) == manifest["selection_sha256"], "Selection changed")
    chosen = {}
    for r in frozen["runs"]:
        key = r["dataset"], r["protocol"], r["seed"]
        require(key in cases and key not in chosen, "Invalid selection grid")
        chosen[key] = r
        path = Path(r["path"])
        require(file_hash(path) == r["model_sha256"], "Selected checkpoint changed")
        state = torch.load(path, weights_only=True, map_location="cpu")
        best = min(state["history"], key=lambda v: (v["validation_rmse"], v["epoch"]))
        case = cases[key]
        n = config["pilot_rows"] if pilot else None
        low, scale = fit_range(datasets[key[0]].values[case["indices"]["train"][:n]], case["available"][:n])
        validation = case["masks"]["validation"]
        val_mask = (validation[20] if isinstance(validation, dict) else validation)[:n]
        require(state["finished"] and r["epochs"] == len(state["history"])
                and r["best_epoch"] == best["epoch"] == state["best"]["epoch"]
                and r["validation_rmse"] == best["validation_rmse"]
                and r["validation_mask_sha256"] == state["validation_mask_sha256"] == fingerprint(val_mask)
                and r["training_mask_sha256"] == state["training_mask_sha256"] == fingerprint(case["available"][:n]),
                "Invalid validation selection or training mask")
        np.testing.assert_array_equal(state["low"], low)
        np.testing.assert_array_equal(state["scale"], scale)
        model = MaskedTable(len(low), **spec["architecture"])
        require(sum(t.numel() for t in model.parameters()) == r["parameters"], "Parameter count changed")
        model.load_state_dict(state["best"]["weights"])
        raw_validation = datasets[key[0]].values[case["indices"]["validation"][:n]]
        scaler = case["scaler"]
        validation_prediction = predict_standardized(model, raw_validation, val_mask, scaler, low, scale, spec["batch"])
        validation_score = reconstruction_errors(scaler.transform(raw_validation), validation_prediction, val_mask)
        np.testing.assert_allclose([validation_score["rmse"], validation_score["mae"]],
                                   [r["validation_rmse"], r["validation_mae"]], rtol=1e-7)
    seen = set()
    cells = 0
    for r in collect(root, "evaluations"):
        name, p, seed, rate, mechanism = key = tuple(r[k] for k in
            ("dataset", "protocol", "seed", "requested_pct", "mechanism"))
        require(key not in seen and key[:3] in chosen, "Duplicate or unselected evaluation")
        seen.add(key)
        source = chosen[key[:3]]
        mask, meta = masks[name, seed, rate, mechanism]
        if pilot:
            mask = mask[:128]
        path = root / "predictions" / ("_".join(map(str, key)) + ".npz")
        require(r["artifact_sha256"] == file_hash(path) and r["mask_sha256"] == fingerprint(mask)
                and r["split_sha256"] == meta["split_sha256"] == cases[key[:3]]["split_sha256"]
                and r["selection_sha256"] == manifest["selection_sha256"]
                and r["dae_sha256"] == models[name,p,seed,"optimized_dae"]["sha256"]
                and all(r[k] == v for k,v in source.items())
                and all(r[k] == v for k,v in condition_metadata(meta, mask).items()), "Evaluation fingerprint changed")
        case, data = cases[key[:3]], datasets[name]
        raw = data.values[case["indices"]["test"][:len(mask)]]
        truth = case["scaler"].transform(raw)
        indices = np.nonzero(mask == 0)
        with np.load(path, allow_pickle=False) as a:
            for field, expected in zip(("row","feature","truth_std","truth_raw"), (*indices,truth[indices],raw[indices])):
                np.testing.assert_array_equal(a[field], expected)
            estimated = truth.copy()
            estimated[indices] = a["prediction_std"]
            metrics, features, raw_pred, decoded = score(data,case,raw,truth,mask,estimated)
            np.testing.assert_array_equal(a["prediction_raw"],raw_pred[indices])
            if decoded is not None:
                np.testing.assert_array_equal(a["prediction_decoded"],decoded[indices])
            delta = a["prediction_std"]-truth[indices]
            np.testing.assert_allclose([r["rmse"],r["mae"]],[np.sqrt(np.mean(delta**2)),np.mean(abs(delta))],rtol=1e-12)
            require(r["residuals"] == residual_stats(truth[indices], a["prediction_std"], [5,10,25,100]),
                    "Residual diagnostic changed")
        require(all(r[k] == v for k,v in metrics.items()) and r["per_feature"] == features, "Metric changed")
        cells += len(indices[0])
    expected = {(name,p,seed,rate,mechanism) for name,p,seed in chosen
                for d,s,rate,mechanism in masks if (d,s)==(name,seed)}
    require(seen == expected and len(seen) == manifest["expected"] == manifest["evaluations"]
            and len(chosen) == (4 if pilot else 12), "Incomplete evaluation grid")
    if not pilot:
        for name, records in tables(root).items():
            verify_csv(root / f"{name}.csv", records)
    return {"verified_predictions": len(seen), "masked_cells_replayed": cells,
            "verified_checkpoints": len(chosen), "reference_evaluations": 240,
            "source_masks_verified": len(masks),
            "verified_reference_hashes": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    report = verify(args.root, args.pilot)
    save_json(args.root / "integrity.json", report)
    print({k:v for k,v in report.items() if k!="verified_reference_hashes"})

