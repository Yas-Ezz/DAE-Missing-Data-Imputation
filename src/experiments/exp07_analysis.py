"""Aggregate the frozen reference and bounded ReMasker comparison."""
import argparse
from pathlib import Path

import numpy as np

from src.experiments.exp01_classical_baselines import file_hash, load_json, write_csv
from src.experiments.exp04_analysis import METRICS, collect, group_summary
from src.experiments.exp06_analysis import IDENTITY, paired_changes
from src.experiments.exp06_mar_evaluation import residual_stats
from src.experiments.exp06_verify import verify_csv
from src.experiments.exp07_remasker_comparison import inputs, require


def tables(root):
    config = load_json(root / "config.json")
    reference = Path(config["reference"])
    records = collect(root, "evaluations")
    prior = collect(reference, "evaluations")
    manifest = load_json(root / "run_manifest.json")
    require(manifest["evaluations"] == len(records) == 48 and len(prior) == 240, "Incomplete benchmark")
    verify_csv(reference / "metrics_per_seed.csv", [
        {k: v for k, v in row.items() if k not in ("per_feature", "gas_residuals", "feature_missing_counts")}
        for row in prior])
    _, _, originals, _, hashes = inputs(reference)
    require(hashes == load_json(root / "references.json"), "Reference identity changed")
    key_fields = ("dataset", "protocol", "seed", "requested_pct", "mechanism")
    def key(r):
        return tuple(r[k] for k in key_fields)
    groups = {}
    for row in prior:
        groups.setdefault(key(row), {})[row["model"]] = row
    paired, runtime, tails = [], [], []
    for r in records:
        name, p, seed, _, _ = key(r)
        fields = {k: r[k] for k in key_fields}
        baselines = groups[key(r)]
        require(len(baselines) == 5, "Incomplete reference group")
        for m, b in baselines.items():
            require(all(r[k] == b[k] for k in ("split_sha256", "mask_sha256", "training_mask_sha256",
                                               "missing_cells", "eligible_pct", "overall_pct")),
                    "Mismatched held-out conditions")
            require(b["model_sha256"] == originals[name,p,seed,m]["sha256"], "Reference model fingerprint changed")
            paired.append({**fields, "model": m,
                           **{f"{v}_delta": r[v] - b[v] for v in ("rmse", "mae")},
                           **{f"{v}_relative_pct": 100*(r[v]-b[v])/b[v] if b[v] else None for v in ("rmse", "mae")}})
        dae = originals[name, p, seed, "optimized_dae"]
        runtime.append({**fields, "remasker_seconds": r["remasker_seconds"], "dae_seconds": r["dae_seconds"],
                        "remasker_to_dae_ratio": r["remasker_seconds"]/r["dae_seconds"],
                        "remasker_parameters": r["parameters"], "dae_parameters": dae["parameters"],
                        "remasker_training_seconds": r["train_seconds"],
                        "dae_training_seconds": dae.get("training_seconds", dae.get("fit_seconds"))})
        baseline = baselines["optimized_dae"]
        path = reference / "predictions" / f"{name}_{p}_{seed}_optimized_dae_{r['requested_pct']}_{r['mechanism']}.npz"
        require(file_hash(path) == baseline["artifact_sha256"], "Historical DAE prediction archive changed")
        with np.load(path, allow_pickle=False) as archive:
            dae_residuals = residual_stats(archive["truth_std"], archive["prediction_std"], [5,10,25,100])
        tails.extend([{**fields, "model": "remasker", **r["residuals"]},
                      {**fields, "model": "optimized_dae", **dae_residuals}])
    result = records + prior
    drops = ("per_feature", "gas_residuals", "feature_missing_counts", "residuals", "timing_samples")
    metrics = [{k: v for k, v in r.items() if k not in drops} for r in result]
    keys = IDENTITY[:-1]
    deltas = ("rmse_delta", "mae_delta", "rmse_relative_pct", "mae_relative_pct")
    sensitivity = paired_changes(result)
    return {"metrics_per_seed": metrics,
            "metrics_summary": group_summary(metrics, keys, (*METRICS, "eligible_pct", "overall_pct")),
            "paired_comparisons": paired, "paired_summary": group_summary(paired, keys, deltas),
            "mechanism_per_seed": sensitivity, "mechanism_summary": group_summary(sensitivity, keys[:-1], deltas),
            "runtime_per_seed": runtime, "runtime_summary": group_summary(runtime, tuple(k for k in key_fields if k != "seed"),
                     tuple(k for k in runtime[0] if k not in key_fields)),
            "per_feature_metrics": [{**{k: r[k] for k in IDENTITY}, **f} for r in result for f in r["per_feature"]],
            "residual_diagnostics": tails}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    for name, rows in tables(root).items():
        write_csv(root / f"{name}.csv", rows)

