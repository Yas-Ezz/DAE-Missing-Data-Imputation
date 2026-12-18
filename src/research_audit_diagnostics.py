"""Validation-only diagnostics for the saved bounded masked autoencoder."""
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.evaluation import reconstruction_errors
from src.experiments.exp01_classical_baselines import file_hash, load_json, write_csv
from src.experiments.exp07_model import MaskedTable, fit_range
from src.experiments.exp07_remasker_comparison import inputs, predict_standardized
from src.training import seed_training


def diagnose():
    root = Path("results/exp07_remasker_comparison")
    output = Path("results/research_summary")
    config = load_json(root / "config.json")
    selection = load_json(root / "selection.json")
    datasets, cases, _, _, _ = inputs(Path(config["reference"]))
    torch.set_num_threads(1)
    scores, features, histories = [], [], []
    for selected in selection["runs"]:
        keys = ("dataset", "protocol", "seed")
        identity = {k: selected[k] for k in keys}
        dataset, protocol, seed = (identity[k] for k in keys)
        case = cases[dataset, protocol, seed]
        data = datasets[dataset]
        raw = data.values[case["indices"]["validation"]]
        available = case["available"].astype(bool)
        train = np.where(available, data.values[case["indices"]["train"]], np.nan)
        scaler = case["scaler"]
        truth = scaler.transform(raw)
        mask = case["masks"]["validation"]
        if isinstance(mask, dict):
            mask = mask[20]
        missing = mask == 0
        path = Path(selected["path"])
        if file_hash(path) != selected["model_sha256"]:
            raise ValueError(f"Changed selected checkpoint: {path}")
        state = torch.load(path, weights_only=True, map_location="cpu")
        low, scale = fit_range(train, available)
        np.testing.assert_array_equal(low, state["low"])
        np.testing.assert_array_equal(scale, state["scale"])
        # Match the model initializer and seed exactly. No optimizer or weight update.
        seed_training(seed)
        model = MaskedTable(raw.shape[1], **selection["spec"]["architecture"])
        predict = lambda: predict_standardized(model, raw, mask, scaler, low, scale, selection["spec"]["batch"])
        predictions = {name: scaler.transform(np.broadcast_to(value, raw.shape).copy())
                       for name, value in (("training_mean", np.nanmean(train, axis=0)),
                                           ("training_median", np.nanmedian(train, axis=0)))}
        predictions["untrained_attention"] = predict()
        model.load_state_dict(state["best"]["weights"])
        predictions["selected_attention"] = predict()
        high = low + scale
        clipped_truth = scaler.transform(np.clip(raw, low, high))
        outside = (raw < low) | (raw > high)
        # Oracle floor only. It is never used as a predictor.
        floor_sq = (clipped_truth - truth) ** 2
        for name, value in predictions.items():
            delta = value - truth
            active = delta[missing]
            absolute = np.abs(active)
            squared = active ** 2
            stats = reconstruction_errors(truth, value, mask)
            if name == "selected_attention":
                np.testing.assert_allclose(stats["rmse"], selected["validation_rmse"], rtol=1e-7)
            scores.append({**identity, "predictor": name, **stats, "masked_cells": int(missing.sum()),
                "masked_outside_range": int((outside & missing).sum()),
                "observed_outside_range": int((outside & ~missing).sum()),
                "outside_range_oracle_rmse_floor": float(np.sqrt(floor_sq[missing].mean())),
                "outside_range_sse_share": float((delta[outside & missing]**2).sum()/squared.sum()),
                "absolute_residual_median": float(np.median(absolute)),
                "absolute_residual_q99": float(np.quantile(absolute,.99)),
                "top_1pct_sse_share": float(np.sort(squared)[-int(np.ceil(.01*len(squared))):].sum()/squared.sum()),
                "masked_truth_abs_gt_10": int((np.abs(truth[missing]) > 10).sum())})
            for j, feature in enumerate(data.names):
                sub = missing[:,j]
                error = delta[sub,j]
                features.append({**identity,"predictor":name,"feature":feature,"training_min":low[j],"training_max":high[j],
                    "training_span_in_eval_sd":scale[j]/scaler.scale_[j],"validation_min":raw[:,j].min(),
                    "validation_max":raw[:,j].max(),"masked_cells":int(sub.sum()),
                    "masked_outside":int((outside[:,j] & sub).sum()),"sse":float((error**2).sum()),
                    "oracle_floor_sse":float(floor_sq[sub,j].sum()),
                    "rmse":float(np.sqrt((error**2).mean())) if len(error) else None,
                    "mae":float(np.abs(error).mean()) if len(error) else None})
        for event in state["history"]:
            histories.append({**identity, **event, "selected": event["epoch"] == selected["best_epoch"]})
    for file, rows in (("remasker_validation_diagnostics", scores), ("remasker_validation_features", features),
                       ("remasker_validation_curves", histories)):
        write_csv(output / f"{file}.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        diagnose()

