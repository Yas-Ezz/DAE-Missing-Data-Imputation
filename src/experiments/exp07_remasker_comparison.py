"""Run a bounded inductive masked-autoencoder benchmark on frozen exp06 inputs."""
import argparse
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from src.evaluation import preserve_observed, reconstruction_errors
from src.experiments.exp01_classical_baselines import checkpoint, file_hash, fingerprint, load_json, save_json, save_npz, write_csv
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config
from src.experiments.exp06_mar_evaluation import freeze, require, residual_stats, score, source_inputs, transform_for
from src.experiments.exp07_model import MaskedTable, fit_range, objective, remask
from src.training import clone_weights, save_checkpoint, seed_training, update_best
from src.utils import load_config

DEFAULT = "configs/exp07_remasker_comparison.yaml"


def inputs(reference):
    config = load_json(reference / "config.json")
    manifest = load_json(reference / "run_manifest.json")
    integrity = load_json(reference / "integrity.json")
    require(manifest["status"] == "completed" and integrity["verified_predictions"] == 240,
            "Exp06 must be independently verified")
    hashes = {}
    for field in ("config", "mask_manifest", "models", "references"):
        path = reference / f"{field}.json"
        hashes[str(path)] = file_hash(path)
        require(hashes[str(path)] == manifest[f"{field}_sha256"], f"Exp06 {field} changed")
    for field in ("integrity.json", "run_manifest.json", "metrics_per_seed.csv"):
        path = reference / field
        hashes[str(path)] = file_hash(path)
    datasets, cases, models, historical = source_inputs(config)
    require(historical == load_json(reference / "references.json"), "Prior references changed")
    masks = {}
    for r in load_json(reference / "mask_manifest.json"):
        name, seed, rate, mechanism = (r[k] for k in ("dataset", "seed", "requested_pct", "mechanism"))
        path = reference / "masks" / f"{name}_{seed}_{rate}.npz"
        with np.load(path, allow_pickle=False) as archive:
            mask = archive[mechanism]
        require(r["mask_sha256"] == fingerprint(mask) and mask[:, r["conditioning_index"]].all(),
                "Protected exp06 mask changed")
        masks[name, seed, rate, mechanism] = mask, r
    require(len(masks) == 24, "Incomplete exp06 mask grid")
    return datasets, cases, models, masks, {**historical, **hashes}


def batch_predict(model, normalized, mask, batch):
    model.eval()
    with torch.inference_mode():
        values = torch.as_tensor(np.where(mask, normalized, 0), dtype=torch.float32)
        visible = torch.as_tensor(mask, dtype=torch.bool)
        return torch.cat([model(x, m) for x, m in zip(values.split(batch), visible.split(batch))]).numpy().astype(float)


def predict_standardized(model, raw, mask, scaler, low, scale, batch):
    # Select observed values before normalization to prevent hidden cells entering the adapter.
    normalized = (np.where(mask, raw, low) - low) / scale
    raw_prediction = batch_predict(model, normalized, mask, batch) * scale + low
    return scaler.transform(raw_prediction)


def train_case(data, case, seed, spec, path, pilot_rows, *, on_epoch=None):
    rows = case["indices"]["train"][:pilot_rows]
    available = case["available"][:len(rows)]
    raw = data.values[rows]
    low, scale = fit_range(raw, available)
    val = data.values[case["indices"]["validation"][:pilot_rows]]
    validation = case["masks"]["validation"]
    mask = (validation[20] if isinstance(validation, dict) else validation)[:len(val)]
    truth = case["scaler"].transform(val)
    identity = fingerprint_config({"spec": spec, "train": fingerprint(rows), "available": fingerprint(available),
                                   "validation": fingerprint(val), "mask": fingerprint(mask),
                                   "low": low.tolist(), "scale": scale.tolist(), "seed": seed})
    seed_training(seed)
    model = MaskedTable(raw.shape[1], **spec["architecture"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], betas=(.9, .95), weight_decay=.01)
    state = {"identity": identity, "best": None, "history": [], "finished": False, "low": low.tolist(),
             "scale": scale.tolist(), "training_mask_sha256": fingerprint(available),
             "validation_mask_sha256": fingerprint(mask)}
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state["identity"] == identity, "Checkpoint input identity changed")
        if state["finished"]:
            return state, model
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    values = torch.as_tensor((np.where(available, raw, np.nan) - low) / scale, dtype=torch.float32)
    eligible = torch.as_tensor(available, dtype=torch.bool)
    for epoch in range(len(state["history"]) + 1, spec["epochs"]+1):
        rng = torch.Generator().manual_seed(seed * 100003 + epoch)
        start = perf_counter()
        model.train()
        steps, retained, total_loss = 0, 0, 0.
        for i in torch.randperm(len(raw), generator=rng).split(spec["batch"]):
            observed = eligible[i]
            visible = remask(observed, spec["mask_ratio"], rng)
            target = values[i]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(target.masked_fill(~visible, 0), visible)
            loss = objective(prediction, target, observed, visible)
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            if steps == 0:
                require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),
                        "Nonfinite or missing gradient")
            optimizer.step()
            retained += int(visible.sum())
            steps += 1
            total_loss += loss.item()
        elapsed = perf_counter() - start
        validation_start = perf_counter()
        prediction = predict_standardized(model, val, mask, case["scaler"], low, scale, spec["batch"])
        if on_epoch is not None:
            prediction = preserve_observed(truth, prediction, mask)
            np.testing.assert_array_equal(prediction[mask == 1], truth[mask == 1])
        scores = reconstruction_errors(truth, prediction, mask)
        validation_seconds = perf_counter() - validation_start
        best, stop = update_best(model, state["best"], epoch, scores["rmse"], spec["patience"])
        stop = stop and epoch >= spec.get("min_epochs", 1)
        state["history"].append({"epoch": epoch, "train_seconds": elapsed, "train_loss": total_loss/steps,
                                 "effective_missing_pct": 100*(1-retained/eligible.numel()),
                                 "remasked_available_pct": 100*(1-retained/int(eligible.sum())),
                                 "validation_rmse": scores["rmse"], "validation_mae": scores["mae"],
                                 "peak_bytes": psutil.Process().memory_info().peak_wset})
        if on_epoch is not None:
            state["history"][-1].update(validation_seconds=validation_seconds,
                                        learning_rate=optimizer.param_groups[0]["lr"])
        state.update(best=best, finished=stop or epoch == spec["epochs"],
                     optimizer=optimizer.state_dict(), model=clone_weights(model))
        save_checkpoint(path, state)
        if on_epoch is not None:
            on_epoch(state)
        print(path.stem, state["history"][-1], flush=True)
        if state["finished"]:
            break
    return state, model


def benchmark(data, case, mask, transform, dae, path):
    raw = data.values[case["indices"]["test"][:len(mask)]]
    truth = case["scaler"].transform(raw)
    # Both timed calls take prepared raw observations and their binary mask.
    values = np.where(mask, raw, 0)
    durations = {}
    for label, predict in (("remasker", transform), ("dae", dae)):
        predict(values[:128], mask[:128])
        durations[label] = []
        for _ in range(2):
            start = perf_counter()
            output = predict(values, mask)
            durations[label].append(perf_counter() - start)
        if label == "remasker":
            reconstruction = preserve_observed(truth, output, mask)
    metrics, features, raw_pred, decoded = score(data, case, raw, truth, mask, reconstruction)
    ij = np.nonzero(mask == 0)
    arrays = dict(row=ij[0].astype(np.int32), feature=ij[1].astype(np.int16),
                  prediction_std=reconstruction[ij], truth_std=truth[ij], prediction_raw=raw_pred[ij], truth_raw=raw[ij])
    if decoded is not None:
        arrays["prediction_decoded"] = decoded[ij]
    save_npz(path, **arrays)
    return {**metrics, "per_feature": features, "remasker_seconds": median(durations["remasker"]),
            "dae_seconds": median(durations["dae"]), "timing_samples": durations,
            "residuals": residual_stats(truth[ij], reconstruction[ij], [5,10,25,100])}


def condition_metadata(meta, mask):
    counts = (mask == 0).sum(axis=0)
    count = int(counts.sum())
    return {**meta, "rows": len(mask), "mask_sha256": fingerprint(mask),
            "missing_cells": count, "overall_pct": 100 * count / mask.size,
            "eligible_pct": 100 * count / (len(mask) * (mask.shape[1] - 1)),
            "feature_missing_counts": counts.tolist()}


def run(config, root, pilot):
    reference = Path(config["reference"])
    datasets, cases, originals, masks, hashes = inputs(reference)
    torch.set_num_threads(1)
    spec = dict(config["training"])
    if pilot:
        spec["epochs"] = 1
    pilot_rows = config["pilot_rows"] if pilot else None
    keys = [key for key in cases if not pilot or key[2] == 42]
    freeze(root / "config.json", config)
    freeze(root / "references.json", hashes)
    chosen = []
    for name, p, seed in keys:
        case = cases[name, p, seed]
        key = f"{name}_{p}_{seed}"
        path = root / "checkpoints" / f"{key}.pt"
        state, model = train_case(datasets[name], case, seed, spec, path, pilot_rows)
        best = state["history"][state["best"]["epoch"]-1]
        write_csv(root / "histories" / f"{key}.csv", state["history"])
        chosen.append({"dataset": name, "protocol": p, "seed": seed, "path": str(path),
                       "model_sha256": file_hash(path), "parameters": sum(t.numel() for t in model.parameters()),
                       "epochs": len(state["history"]), "best_epoch": best["epoch"],
                       "validation_rmse": best["validation_rmse"], "validation_mae": best["validation_mae"],
                       "train_seconds": sum(r["train_seconds"] for r in state["history"]),
                       "validation_mask_sha256": state["validation_mask_sha256"],
                       "training_mask_sha256": state["training_mask_sha256"]})
        save_json(root / "training_progress.json", {"completed": len(chosen), "expected": len(keys)})
    selection = root / "selection.json"
    freeze(selection, {"runs": chosen, "spec": spec, "selection": "minimum validation RMSE, earliest epoch on ties"})
    write_csv(root / "validation.csv", chosen)
    total = 0
    for trained in chosen:
        name, p, seed = (trained[k] for k in ("dataset", "protocol", "seed"))
        data, case = datasets[name], cases[name, p, seed]
        state = torch.load(trained["path"], map_location="cpu", weights_only=True)
        model = MaskedTable(len(data.names), **spec["architecture"])
        model.load_state_dict(state["best"]["weights"])
        dae_record = originals[name, p, seed, "optimized_dae"]
        dae = transform_for(name, "optimized_dae", dae_record)
        scaler = case["scaler"]
        low, scale = np.array(state["low"]), np.array(state["scale"])
        for (dataset, mask_seed, rate, mechanism), (mask, meta) in masks.items():
            if (dataset, mask_seed) != (name, seed):
                continue
            if pilot:
                mask = mask[:128]
            key = f"{name}_{p}_{seed}_{rate}_{mechanism}"
            path = root / "predictions" / f"{key}.npz"
            def compute():
                stats = benchmark(data, case, mask,
                                  lambda raw, m: predict_standardized(model, raw, m, scaler, low, scale, spec["batch"]),
                                  lambda raw, m: dae(scaler.transform(raw), m), path)
                return {**condition_metadata(meta, mask), **trained, **stats, "model": "remasker",
                        "selection_sha256": file_hash(selection), "dae_sha256": dae_record["sha256"]}
            row = checkpoint(root / "evaluations" / f"{key}.json", compute, path)
            require(row["selection_sha256"] == file_hash(selection) and row["mask_sha256"] == fingerprint(mask),
                    "Completed evaluation identity changed")
            total += 1
            save_json(root / "run_manifest.json", {"mode": "pilot" if pilot else "full", "evaluations": total,
                      "expected": 4*len(keys), "selected": len(chosen), "selection_sha256": file_hash(selection)})
            print(key, row["rmse"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--mode", required=True, choices=("pilot", "full", "resume"))
    args = parser.parse_args()
    config = load_config(args.config)
    root = Path(config["output"])
    pilot = args.mode == "pilot"
    if pilot:
        root /= "pilot"
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == "full" and (root / "training_progress.json").exists():
        parser.error("Existing full run. Use --mode resume")
    lock = root / "active.lock"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        with threadpool_limits(1):
            run(config, root, pilot)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()

