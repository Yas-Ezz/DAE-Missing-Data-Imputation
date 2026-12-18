"""Verify frozen selection and replay holdout metrics without neural fitting."""
import argparse
from pathlib import Path

import numpy as np

from src.experiments.exp01_classical_baselines import file_hash, load_json, save_json
from src.experiments.exp02_verify import verify_prediction
from src.experiments.exp03_hyperparameter_tuning import (
    fingerprint_config, rank, read_rows, search_design,
)
from src.experiments.exp03_inputs import load_inputs


def verify(root):
    manifest = load_json(root / "run_manifest.json")
    identity = load_json(root / "config.json")
    config = identity["config"]
    if (manifest["status"] != "completed" or manifest["run_sha256"] != file_hash(root / "config.json")
            or manifest["selection_sha256"] != file_hash(root / "final_selection.json")):
        raise ValueError("Full run or frozen selection is incomplete")
    exp02 = Path(config["exp02_dir"])
    dataset, cases, previous, _ = load_inputs(exp02)
    if (file_hash(exp02 / "config.json") != identity["exp02_config_sha256"]
            or file_hash(exp02 / "validation_selection.json") != identity["exp02_validation_sha256"]
            or identity["inputs"] != [case["meta"] for key, case in cases.items() if key[0] == "A"]):
        raise ValueError("Reference changed")
    exp01 = Path(previous["config"]["exp01_dir"])
    if file_hash(exp01 / "metrics_per_seed.csv") != previous["reference"]["exp01_metrics_sha256"]:
        raise ValueError("Exp01 test results have changed")
    for stage in ("loss_ablation", "validation_search", "confirmation", "corruption_sensitivity"):
        exported = load_json(root / f"{stage}.json")
        if len(exported) != manifest["stages"][stage]["attempts"]:
            raise ValueError(f"Stage {stage} is incomplete")
    reference_hashes = {file_hash(exp02 / "predictions" / f"{r['protocol']}_{r['seed']}_{r['architecture']}.npz")
                        for r in load_json(exp02 / "validation_selection.json")["runs"]}
    exp02_test = [load_json(f) for f in (exp02 / "test_runs").glob("*.json")]
    if len(exp02_test) != 24 or {r["artifact_sha256"] for r in exp02_test} != reference_hashes:
        raise ValueError("Exp02 historical predictions differ")
    for row in read_rows(exp02 / "metrics_per_seed.csv"):
        key = (row["protocol"], int(row["seed"]), row["architecture"])
        saved = next(r for r in exp02_test if (r["protocol"], r["seed"], r["architecture"]) == key)
        for m in ("rmse", "mae", "continuous_rmse", "continuous_mae"):
            np.testing.assert_equal(float(row[m]), saved[m])
    ablation = load_json(root / "loss_ablation.json")
    loss_rankings = {p: {a: rank([r for r in ablation if r["protocol"] == p and r["spec"]["architecture"] == a])
                         for a in ("DAE-02", "DAE-04")} for p in ("A", "B")}
    if search_design(config, previous["training"], loss_rankings) != load_json(root / "search_plan.json"):
        raise ValueError("Screening sample cannot be reproduced")
    selection = load_json(root / "final_selection.json")
    confirmed = load_json(root / "confirmation.json")
    sensitivity = load_json(root / "corruption_sensitivity.json")
    replay_ranking = {p: rank([r for r in confirmed if r["protocol"] == p], config["tie_tolerance"])
                      for p in ("A", "B")}
    replay_corruption = rank(sensitivity)
    if selection["confirmation_rankings"] != replay_ranking or selection["corruption_ranking"] != replay_corruption:
        raise ValueError("Frozen rankings do not reproduce")
    expected_b = replay_ranking["B"][0]
    if replay_corruption[0]["mean"] < expected_b["mean"] - config["tie_tolerance"]:
        expected_b = replay_corruption[0]
    expected = {"A": replay_ranking["A"][0], "B": expected_b}
    scored, verified = 0, {}
    for protocol, selected in selection["selected"].items():
        if fingerprint_config(selected["spec"]) != expected[protocol]["configuration"]:
            raise ValueError("Frozen architecture was not selected by validation")
        for entry in selected["runs"]:
            seed = entry["seed"]
            case = cases[protocol, seed]
            key = f"{protocol}_{seed}"
            record = load_json(root / "test_runs" / f"{key}.json")
            path = root / "predictions" / f"{key}.npz"
            meta = case["meta"]
            if (record["selection_sha256"] != manifest["selection_sha256"]
                    or record["artifact_sha256"] != file_hash(path)
                    or record["split_sha256"] != meta["split_hashes"]["test"]
                    or record["mask_sha256"] != meta["mask_hashes"]["test"]
                    or record["training_mask_sha256"] != case["training_mask_sha256"]
                    or file_hash(Path(entry["checkpoint"])) != entry["checkpoint_sha256"]):
                raise ValueError(f"Changed held-out artifacts for {key}")
            raw = dataset.values[case["indices"]["test"]]
            scaler = case["scaler"]
            with np.load(path, allow_pickle=False) as artifact:
                metrics, features, count = verify_prediction(
                    artifact, raw, scaler.transform(raw), case["masks"]["test"], scaler,
                    dataset.names, dataset.feature_types, case["books"])
            if record["per_feature"] != features or any(record[k] != v for k, v in metrics.items()):
                raise ValueError(f"Replayed metrics differ for {key}")
            verified[protocol, seed] = record
            scored += count
    if set(verified) != set(cases):
        raise ValueError("Some expected test configurations were not checked")
    for summary in read_rows(root / "metrics_summary.csv") + read_rows(root / "runtime_summary.csv"):
        values = [v[summary["metric"]] for (p, _), v in verified.items()
                  if p == summary["protocol"] and v[summary["metric"]] is not None]
        np.testing.assert_equal(len(values), int(summary["count"]))
        np.testing.assert_allclose(float(summary["mean"]), np.mean(values), rtol=1e-12)
        if len(values) > 1:
            np.testing.assert_allclose(float(summary["std"]), np.std(values, ddof=1), rtol=1e-12)
    historical = {(r["protocol"], int(r["seed"]), r["architecture"]): r
                  for r in exp02_test if r["architecture"] == "DAE-04"}
    historical.update({(r["protocol"], int(r["seed"]), r["model"]): r
                       for r in read_rows(exp01 / "metrics_per_seed.csv")})
    paired = read_rows(root / "paired_comparisons.csv")
    if len(paired) != 24 or len({(r["protocol"], r["seed"], r["reference"]) for r in paired}) != 24:
        raise ValueError("Expected one result per seed, protocol and historical comparator")
    for item in paired:
        p, seed = item["protocol"], int(item["seed"])
        reference = historical[p, seed, item["reference"]]
        for metric in ("rmse", "mae"):
            np.testing.assert_allclose(float(item[f"{metric}_delta"]),
                                       verified[p, seed][metric] - float(reference[metric]), rtol=1e-12)
    return {"verified_prediction_artifacts": len(verified), "scored_entries": scored,
            "verified_pairs": len(paired), "verified_reference_inputs": len(cases),
            "frozen_selection_sha256": manifest["selection_sha256"],
            "exp01_metrics_sha256": file_hash(exp01 / "metrics_per_seed.csv"),
            "exp02_metrics_sha256": file_hash(exp02 / "metrics_per_seed.csv")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp03_hyperparameter_tuning"))
    path = parser.parse_args().output
    result = verify(path)
    save_json(path / "integrity.json", result)
    print(result)


if __name__ == "__main__":
    main()

