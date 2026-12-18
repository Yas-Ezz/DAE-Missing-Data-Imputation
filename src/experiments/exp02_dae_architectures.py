"""Train, freeze and evaluate the four planned DAE architectures."""
import argparse
import csv
from importlib.util import find_spec
import platform
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from src.evaluation import aggregate_seeds, missingness_percentage, preserve_observed, reconstruction_errors
from src.experiments.exp01_classical_baselines import checkpoint, file_hash, load_json, save_json, save_npz, write_csv
from src.experiments.exp01_scoring import score_predictions
from src.experiments.exp02_inputs import load_reference
from src.utils import load_config

DEFAULT_CONFIG = "configs/exp02_dae_architectures.yaml"
INSTALL = '.venv/Scripts/python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu"'
PROTOCOLS = ("A", "B")


def require_torch():
    if find_spec("torch") is None:
        raise RuntimeError(f"PyTorch is missing. In the isolated environment run: {INSTALL}")
    import torch
    return torch


def resources(root):
    memory = psutil.virtual_memory()
    process = psutil.Process().memory_info()
    return {"python": platform.python_version(), "logical_cpus": psutil.cpu_count(),
            "physical_cpus": psutil.cpu_count(False), "ram_bytes": memory.total,
            "available_ram_bytes": memory.available, "disk_free_bytes": shutil.disk_usage(root).free,
            "process_rss_bytes": process.rss,
            "process_peak_working_set_bytes": getattr(process, "peak_wset", None)}


def rank_validation(rows):
    ranked = {}
    for protocol in PROTOCOLS:
        candidates = []
        for architecture in sorted({row["architecture"] for row in rows}):
            scores = {row["seed"]: row["best_validation_rmse"] for row in rows
                      if (row["protocol"], row["architecture"]) == (protocol, architecture)}
            if scores:
                candidates.append({"architecture": architecture, **aggregate_seeds(scores)})
        ranked[protocol] = sorted(candidates, key=lambda r: (r["mean"], r["architecture"]))
    return ranked


def score_test(dataset, case, predict_values, prediction_path):
    raw = dataset.values[case["indices"]["test"]]
    truth = case["scaler"].transform(raw)
    mask = case["masks"]["test"]
    prediction, seconds = predict_values(truth, mask)
    prediction = preserve_observed(truth, prediction, mask)
    raw_prediction = preserve_observed(raw, case["scaler"].inverse_transform(prediction), mask)
    scores, features, decoded = score_predictions(truth, prediction, raw, mask, raw_prediction,
                                                  dataset.names, dataset.feature_types, case["books"])
    np.testing.assert_array_equal(prediction[mask == 1], truth[mask == 1])
    np.testing.assert_array_equal(decoded[mask == 1], raw[mask == 1])
    rows, cols = np.nonzero(mask == 0)
    item = (rows, cols)
    save_npz(prediction_path, row=rows.astype(np.int32), feature=cols.astype(np.int16),
             truth_std=truth[item], prediction_std=prediction[item], truth_raw=raw[item],
             prediction_raw=raw_prediction[item], prediction_decoded=decoded[item])
    return {**scores, "per_feature": features, "test_inference_seconds": seconds,
            "actual_test_missing_pct": missingness_percentage(mask)}


def export_results(root, rows, exp01_root):
    write_csv(root / "metrics_per_seed.csv", [{k: v for k, v in row.items() if k != "per_feature"} for row in rows])
    write_csv(root / "per_feature_metrics.csv", [
        {"protocol": row["protocol"], "seed": row["seed"], "architecture": row["architecture"], **feature}
        for row in rows for feature in row["per_feature"]])
    aggregate, runtime = [], []
    fields = ("rmse", "mae", "continuous_rmse", "continuous_mae",
              "categorical_accuracy_all", "categorical_accuracy_documented", "ordinal_accuracy_all",
              "ordinal_accuracy_documented", "ordinal_rank_mae", "best_validation_rmse", "best_epoch",
              "epochs", "actual_test_missing_pct")
    times = ("train_seconds", "validation_seconds", "test_inference_seconds")
    for protocol, architecture in sorted({(r["protocol"], r["architecture"]) for r in rows}):
        selected = [r for r in rows if (r["protocol"], r["architecture"]) == (protocol, architecture)]
        for metric in (*fields, *times):
            scores = {r["seed"]: r[metric] for r in selected if r[metric] is not None}
            if scores:
                target = runtime if metric in times else aggregate
                target.append({"protocol": protocol, "architecture": architecture, "metric": metric,
                               **aggregate_seeds(scores), "parameters": selected[0]["parameters"]})
    write_csv(root / "metrics_summary.csv", aggregate)
    write_csv(root / "runtime_summary.csv", runtime)
    with (exp01_root / "metrics_per_seed.csv").open(newline="", encoding="utf-8") as handle:
        classical = list(csv.DictReader(handle))
    paired = []
    for row in rows:
        for baseline in classical:
            if (baseline["protocol"], int(baseline["seed"])) != (row["protocol"], row["seed"]):
                continue
            for name in ("split_sha256", "mask_sha256", "training_mask_sha256"):
                if row[name] != baseline[name]:
                    raise ValueError(f"Classical pairing mismatch: {name}")
            paired.append({"protocol": row["protocol"], "seed": row["seed"], "architecture": row["architecture"],
                           "baseline": baseline["model"], "rmse_delta": row["rmse"] - float(baseline["rmse"]),
                           "mae_delta": row["mae"] - float(baseline["mae"])})
    write_csv(root / "paired_classical.csv", paired)
    grouped = {}
    for row in paired:
        key = (row["protocol"], row["architecture"], row["baseline"])
        grouped.setdefault(key, []).append(row)
    write_csv(root / "paired_classical_summary.csv", [
        {"protocol": p, "architecture": a, "baseline": b, "metric": metric,
         **aggregate_seeds({row["seed"]: row[metric] for row in values})}
        for (p, a, b), values in sorted(grouped.items()) for metric in ("rmse_delta", "mae_delta")])


def run(config, root, pilot, resume):
    torch = require_torch()
    from src.models import ARCHITECTURES, DenoisingAutoencoder, count_parameters
    from src.training import clone_weights, predict, restore_model, seed_training, train_fit

    torch.set_num_threads(config["cpu_threads"])
    torch.set_num_interop_threads(1)
    dataset, cases, reference = load_reference(config)
    settings = dict(config["training"])
    if settings["dropout"] != 0:
        raise ValueError("Exp02 specifies no dropout")
    seeds = config["seeds"]
    if pilot:
        settings.update({k: config["pilot"][k] for k in ("max_epochs", "patience")})
        seeds = seeds[:1]
    inputs_file = Path(__file__).with_name("exp02_inputs.py")
    src_dir = Path(__file__).parents[1]
    source = [Path(__file__), inputs_file, Path(__file__).with_name("exp01_scoring.py"),
              *(src_dir / name for name in ("models.py", "training.py", "preprocessing.py", "evaluation.py",
                                            "data_loader.py"))]
    identity = {
        "mode": "pilot" if pilot else "full", "config": config, "training": settings,
        "reference": reference, "torch": str(torch.__version__), "numpy": np.__version__,
        "device": "cpu", "cuda_available": torch.cuda.is_available(), "optimizer": "Adam",
        "activation": {"hidden": "ReLU", "output": "linear"},
        "architecture": {a: list(ARCHITECTURES[a]) for a in config["architectures"]},
        "sources": {path.name: file_hash(path) for path in source},
    }
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    if config_path.exists():
        if not resume or identity != load_json(config_path):
            raise ValueError("Use --resume with identical inputs or specify a new output directory")
    else:
        save_json(config_path, identity)
    manifest = {"mode": identity["mode"], "status": "training",
                "configuration_sha256": file_hash(config_path), "resources": resources(root),
                "completed_training": 0, "completed_tests": 0,
                "expected_training": len(seeds) * len(config["architectures"]) * len(PROTOCOLS)}
    manifest_path = root / "run_manifest.json"
    save_json(manifest_path, manifest)
    frozen = []
    for protocol in PROTOCOLS:
        for seed in seeds:
            case = cases[protocol, seed]
            validation = case["scaler"].transform(dataset.values[case["indices"]["validation"]])
            validation_mask = case["masks"]["validation"]
            train_rows = config["pilot"]["train_rows"] if pilot else len(case["train"])
            val_rows = config["pilot"]["validation_rows"] if pilot else len(validation)
            for architecture in config["architectures"]:
                key = f"{protocol}_{seed}_{architecture}"
                path = root / "checkpoints" / f"{key}.pt"
                print(f"Training or resuming {key}", flush=True)
                state = train_fit(architecture, seed, case["train"][:train_rows],
                                  case["available"][:train_rows], validation[:val_rows],
                                  validation_mask[:val_rows], settings, path, manifest["configuration_sha256"])
                model, loaded = restore_model(path, architecture)
                history = state["history"]
                best = state["best"]
                if loaded["best"]["epoch"] != min(history, key=lambda row: row["validation_rmse"])["epoch"]:
                    raise ValueError("Best checkpoint does not match validation history")
                if pilot:
                    seed_training(seed)
                    initial = clone_weights(DenoisingAutoencoder(architecture))
                    if all(torch.equal(value, initial[name]) for name, value in model.state_dict().items()):
                        raise ValueError("Pilot found no parameter update")
                    validation_inputs, validation_observed = validation[:val_rows], validation_mask[:val_rows]
                    predictions = predict(model, validation_inputs, validation_observed, settings["batch_size"])
                    scores = reconstruction_errors(validation_inputs, predictions, validation_observed)
                    np.testing.assert_allclose(scores["rmse"], best["rmse"], rtol=1e-10)
                    completed = preserve_observed(validation_inputs, predictions, validation_observed)
                    np.testing.assert_array_equal(completed[validation_observed == 1],
                                                  validation_inputs[validation_observed == 1])
                write_csv(root / "histories" / f"{key}.csv", history)
                details = {"protocol": protocol, "seed": seed, "architecture": architecture,
                           "parameters": count_parameters(model), "best_epoch": best["epoch"],
                           "best_validation_rmse": best["rmse"], "epochs": len(history),
                           "stop_reason": state["stop_reason"], "checkpoint_sha256": file_hash(path),
                           "training_mask_sha256": case["training_mask_sha256"],
                           "validation_mask_sha256": case["meta"]["mask_hashes"]["validation"],
                           "train_rows": train_rows, "validation_rows": val_rows,
                           "train_seconds": sum(epoch["train_seconds"] for epoch in history),
                           "validation_seconds": sum(epoch["validation_seconds"] for epoch in history),
                           "original_train_missing_pct": 100 * history[0]["original_missing_rate"],
                           "dynamic_train_missing_pct": 100 * float(np.mean([e["dynamic_rate"] for e in history])),
                           "combined_train_missing_pct": 100 * float(np.mean([e["combined_missing_rate"] for e in history])),
                           "eligible_targets_per_epoch": history[0]["eligible_targets"]}
                frozen.append(details)
                write_csv(root / "validation_results.csv", frozen)
                manifest["completed_training"] = len(frozen)
                save_json(manifest_path, manifest)
    selection = {"mode": identity["mode"], "rank_metric": "mean best validation masked RMSE",
                 "ranking": rank_validation(frozen), "runs": frozen}
    selection_path = root / "validation_selection.json"
    if selection_path.is_file() and load_json(selection_path) != selection:
        raise ValueError("Existing frozen validation selection differs")
    if not selection_path.is_file():
        save_json(selection_path, selection)
    manifest["validation_selection_sha256"] = file_hash(selection_path)
    manifest["status"] = "pilot_completed" if pilot else "testing"
    if pilot:
        manifest["resources_after_pilot"] = resources(root)
    save_json(manifest_path, manifest)
    if pilot:
        return
    records = []
    for entry in frozen:
        protocol, seed, architecture = (entry[name] for name in ("protocol", "seed", "architecture"))
        case = cases[protocol, seed]
        key = f"{protocol}_{seed}_{architecture}"
        prediction_path = root / "predictions" / f"{key}.npz"

        def compute():
            model_path = root / "checkpoints" / f"{key}.pt"
            if file_hash(model_path) != entry["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint checksum mismatch: {key}")
            model, _ = restore_model(model_path, architecture)

            def infer(truth, mask):
                started = perf_counter()
                result = predict(model, truth, mask, settings["batch_size"])
                return result, perf_counter() - started

            return {**entry,
                    "split_sha256": case["meta"]["split_hashes"]["test"],
                    "mask_sha256": case["meta"]["mask_hashes"]["test"],
                    **score_test(dataset, case, infer, prediction_path)}

        observed = checkpoint(root / "test_runs" / f"{key}.json", compute, prediction_path)
        if observed["checkpoint_sha256"] != entry["checkpoint_sha256"]:
            raise ValueError(f"Existing test record uses another checkpoint: {key}")
        records.append(observed)
        export_results(root, records, Path(config["exp01_dir"]))
        manifest["completed_tests"] = len(records)
        save_json(manifest_path, manifest)
    manifest["status"] = "completed"
    save_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--pilot", action="store_true")
    commands.add_argument("--full", action="store_true")
    commands.add_argument("--verify-inputs", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.output or Path(config["output_dir"]) / ("pilot" if args.pilot else "")
    try:
        with threadpool_limits(config["cpu_threads"]):
            if args.verify_inputs:
                _, _, report = load_reference(config)
                save_json(root / "input_verification.json", report)
                print(f"Verified {len(report['cases'])} seed/protocol inputs")
            else:
                run(config, root, args.pilot, args.resume)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"exp02: {exc}\n")


if __name__ == "__main__":
    main()

