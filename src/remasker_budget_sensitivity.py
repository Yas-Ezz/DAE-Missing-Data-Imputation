"""Run four independent seed-42 training-budget diagnostics using validation only."""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json, write_csv
from src.experiments.exp03_hyperparameter_tuning import fingerprint_config
from src.experiments.exp03_inputs import load_inputs
from src.experiments.exp05_inputs import generate_cases
from src.experiments.exp06_mar_evaluation import freeze, require
from src.experiments.exp07_model import MaskedTable, fit_range
from src.experiments.exp07_remasker_comparison import train_case
from src.training import save_checkpoint, seed_training

ROOT = Path("results/research_summary/remasker_budget_sensitivity")
HISTORY = Path("results/exp07_remasker_comparison")
SEED = 42
SCHEDULE = (1, 5, 10, 20, 30, 40, 50)
ATOL, RTOL = 1e-9, 1e-8
MEASUREMENTS = ("validation_rmse", "validation_mae", "train_loss", "effective_missing_pct", "remasked_available_pct")


def weights_hash(weights):
    return fingerprint_config({name: fingerprint(value.cpu().numpy()) for name, value in weights.items()})


def historical_files():
    return {p.as_posix(): file_hash(p) for directory in sorted(Path("results").glob("exp0[1-7]_*"))
            for p in sorted(directory.rglob("*")) if p.is_file()}


def verified_inputs():
    selected_path = HISTORY / "selection.json"
    manifest = load_json(HISTORY / "run_manifest.json")
    require(file_hash(selected_path) == manifest["selection_sha256"], "Historical selection fingerprint changed")
    selection = load_json(selected_path)
    spec = load_json(Path("configs/exp07_remasker_comparison.yaml"))["training"]
    require(spec == selection["spec"] == load_json(HISTORY / "config.json")["training"],
            "Historical training configuration changed")
    credit, credit_cases, _, _ = load_inputs(Path("results/exp02_dae_architectures"))
    gas_root = Path("results/exp05_cross_dataset")
    gas_cfg = load_json(gas_root / "config.json")
    require(file_hash(gas_root / "config.json") == load_json(gas_root / "run_manifest.json")["config_sha256"],
            "Gas configuration fingerprint changed")
    gas, gas_cases, split_meta, masks_meta = generate_cases(gas_cfg["config"])
    require(split_meta == load_json(gas_root / "split_manifest.json") and masks_meta == load_json(gas_root / "mask_manifest.json")
            and fingerprint_config(split_meta) == gas_cfg["splits_sha256"] and
            fingerprint_config(masks_meta) == gas_cfg["masks_sha256"], "Gas input identity changed")
    cases, metadata = {}, {}
    for record in selection["runs"]:
        if record["seed"] != SEED:
            continue
        name, protocol = record["dataset"], record["protocol"]
        data, case = (credit, credit_cases[protocol, SEED]) if name == "credit_card" else (gas, gas_cases["random", protocol, SEED])
        validation = case["masks"]["validation"]
        mask = validation[20] if isinstance(validation, dict) else validation
        path = Path(record["path"])
        require(file_hash(path) == record["model_sha256"], "Historical checkpoint changed")
        old = torch.load(path, map_location="cpu", weights_only=True)
        rows, val_rows = (case["indices"][x] for x in ("train","validation"))
        low, scale = fit_range(data.values[rows], case["available"])
        np.testing.assert_array_equal(low, old["low"])
        np.testing.assert_array_equal(scale, old["scale"])
        available_hash = fingerprint(case["available"])
        mask_hash = fingerprint(mask)
        require(available_hash == record["training_mask_sha256"] == old["training_mask_sha256"]
                and mask_hash == record["validation_mask_sha256"] == old["validation_mask_sha256"],
                "Availability or validation mask differs from historical checkpoint")
        identity = {"spec": spec, "train": fingerprint(rows), "available": available_hash,
                    "validation": fingerprint(data.values[val_rows]), "mask": mask_hash,
                    "low": low.tolist(), "scale": scale.tolist(), "seed": SEED}
        require(fingerprint_config(identity) == old["identity"] and len(old["history"]) == 5, "Historical training identity differs")
        for group in old["optimizer"]["param_groups"]:
            require(group["lr"] == .001 and group["betas"] == (.9,.95) and group["weight_decay"] == .01,
                    "Historical AdamW settings changed")
        seed_training(SEED)
        model = MaskedTable(len(data.names), **spec["architecture"])
        require(sum(v.numel() for v in model.parameters()) == record["parameters"] == 10257,
                "Historical parameter count changed")
        key = f"{name}_{protocol}_42"
        case = {**case, "indices": {"train": rows, "validation": val_rows}, "masks": {"validation": mask}}
        cases[key] = (data, case, record, old)
        metadata[key] = {"training_identity_sha256": old["identity"], "validation_indices_sha256": fingerprint(val_rows),
                         "training_indices_sha256": fingerprint(rows), "training_mask_sha256": available_hash,
                         "validation_mask_sha256": mask_hash, "validation_data_sha256": identity["validation"],
                         "feature_order": list(data.names), "initial_weights_sha256": weights_hash(model.state_dict()),
                         "historical_checkpoint": record["path"], "historical_checkpoint_sha256": record["model_sha256"],
                         "historical_selection_sha256": file_hash(selected_path),
                         "scaler_mean": case["scaler"].mean_.tolist(), "scaler_scale": case["scaler"].scale_.tolist(),
                         "train_min": low.tolist(), "train_scale": scale.tolist()}
    require(len(cases) == 4, "Expected all four seed-42 cases")
    return cases, metadata, spec


def check_trajectory(history, old):
    checks = []
    for expected, actual in zip(old, history[:5]):
        require(actual["epoch"] == expected["epoch"], "Historical epoch mismatch")
        for metric in MEASUREMENTS:
            np.testing.assert_allclose(actual[metric], expected[metric], atol=ATOL, rtol=RTOL,
                                       err_msg=f"Epoch {actual['epoch']} differs for {metric}")
            checks.append({"epoch": actual["epoch"], "metric": metric, "historical": expected[metric],
                           "diagnostic": actual[metric], "absolute_difference": abs(actual[metric]-expected[metric])})
    return checks


def run(root):
    cases, metadata, historical_spec = verified_inputs()
    spec = {**historical_spec, "epochs":50, "min_epochs":30, "patience":10}
    freeze(root / "config.json", {"spec":spec, "seed":SEED, "cpu_threads":1, "schedule":list(SCHEDULE),
                                  "optimizer":{"name":"AdamW","betas":[.9,.95],"weight_decay":.01},
                                  "phase":"validation_only", "trajectory_atol":ATOL,"trajectory_rtol":RTOL})
    freeze(root / "input_fingerprints.json", metadata)
    snapshot = root / "historical_sha256_before.json"
    if not snapshot.exists():
        save_json(snapshot, historical_files())
    manifest_path = root / "run_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {key: {"status":"pending","epochs":0} for key in cases}
    require(set(manifest) == set(cases), "Unexpected diagnostic manifest")
    save_json(manifest_path, manifest)
    for key, (data, case, _, old) in cases.items():
        print(key, "training or resuming", flush=True)
        latest = root / "checkpoints" / "latest" / f"{key}.pt"
        best_path = root / "checkpoints" / "best" / f"{key}.pt"

        def record(state):
            history = state["history"]
            checks = check_trajectory(history, old["history"])
            if len(history) == 5:
                require(weights_hash(state["model"]) == weights_hash(old["model"]), "Epoch-five weights differ")
            write_csv(root/"histories"/f"{key}.csv", history)
            write_csv(root/"reproduction"/f"{key}.csv", checks)
            best = state["best"]
            if not best_path.exists() or best["epoch"] == history[-1]["epoch"]:
                save_checkpoint(best_path, {"identity":state["identity"], **best})
            manifest[key] = {"status": "completed" if state["finished"] else "running", "epochs":len(history),
                "best_epoch":best["epoch"], "best_rmse":best["rmse"],
                "stop_reason":("epoch_limit" if len(history)==spec["epochs"] else "patience") if state["finished"] else None,
                "latest_sha256":file_hash(latest), "best_sha256":file_hash(best_path)}
            if len(history) == 5:
                manifest[key]["epoch_five_weights_sha256"] = weights_hash(state["model"])
            elif key in prior_epoch_five:
                manifest[key]["epoch_five_weights_sha256"] = prior_epoch_five[key]
            if "epoch_five_weights_sha256" in manifest[key]:
                prior_epoch_five[key] = manifest[key]["epoch_five_weights_sha256"]
            save_json(manifest_path, manifest)

        prior_epoch_five = {key:manifest[key]["epoch_five_weights_sha256"]} if "epoch_five_weights_sha256" in manifest[key] else {}
        if manifest[key]["status"] == "completed":
            require(file_hash(latest) == manifest[key]["latest_sha256"]
                    and file_hash(best_path) == manifest[key]["best_sha256"], "Completed checkpoint changed")
            continue
        # Reconcile an interrupted epoch between the atomic latest write and manifest update.
        if latest.exists():
            cached = torch.load(latest, map_location="cpu", weights_only=True)
            if not best_path.exists() or torch.load(best_path, weights_only=True)["epoch"] != cached["best"]["epoch"]:
                save_checkpoint(best_path, {"identity":cached["identity"], **cached["best"]})
            record(cached)
        train_case(data, case, SEED, spec, latest, None, on_epoch=record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "active.lock"
    require(not (HISTORY / "active.lock").exists(), "Historical experiment still has an active lock")
    with lock.open("x") as handle:
        handle.write(str(os.getpid()))
    try:
        resources = {"available_ram_bytes":psutil.virtual_memory().available,
                     "free_disk_bytes":shutil.disk_usage(root).free, "torch":str(torch.__version__)}
        require(resources["available_ram_bytes"] > 1024**3 and resources["free_disk_bytes"] > 256*1024**2,
                "Insufficient free resources for the validation diagnostic")
        save_json(root/"resources_latest.json", resources)
        torch.set_num_threads(1)
        with threadpool_limits(1):
            run(root)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()

