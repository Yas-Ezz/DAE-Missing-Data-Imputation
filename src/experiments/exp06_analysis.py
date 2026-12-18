"""Aggregate complete paired MAR and matched-MCAR evaluations."""
import argparse
from pathlib import Path

from src.experiments.exp01_classical_baselines import load_json, write_csv
from src.experiments.exp04_analysis import METRICS, collect, group_summary
from src.experiments.exp04_mcar_robustness import MODELS

IDENTITY = ("dataset", "protocol", "requested_pct", "model", "mechanism", "seed")


def paired_changes(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in IDENTITY if k != "mechanism")
        pair = groups.setdefault(key, {})
        if row["mechanism"] in pair:
            raise ValueError("Duplicate paired condition")
        pair[row["mechanism"]] = row
    output = []
    for (dataset, protocol, rate, model, seed), pair in sorted(groups.items()):
        mar, mcar = pair["MAR"], pair["MCAR"]
        if any(mar[k] != mcar[k] for k in ("split_sha256", "missing_cells", "model_sha256")):
            raise ValueError("Unmatched mechanism comparison")
        output.append(dict(dataset=dataset, protocol=protocol, requested_pct=rate, model=model, seed=seed,
                           **{f"{metric}_delta": mar[metric] - mcar[metric] for metric in ("rmse", "mae")},
                           **{f"{metric}_relative_pct": 100 * (mar[metric] - mcar[metric]) / mcar[metric]
                              if mcar[metric] else None for metric in ("rmse", "mae")}))
    return output


def derived(rows):
    flat = []
    for row in rows:
        fields = {k: v for k, v in row.items() if k not in ("per_feature", "gas_residuals", "feature_missing_counts")}
        flat.append(fields)
    keys = IDENTITY[:-1]
    summary = group_summary(flat, keys, (*METRICS, "eligible_pct", "overall_pct", "inference_seconds"))
    paired = paired_changes(rows)
    paired_summary = group_summary(paired, keys[:-1],
                                   ("rmse_delta", "mae_delta", "rmse_relative_pct", "mae_relative_pct"))
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in IDENTITY if k != "model")
        group = groups.setdefault(key, {})
        group[row["model"]] = row
    comparisons = []
    for key, models in sorted(groups.items()):
        dae = models["optimized_dae"]
        for model in MODELS[:-1]:
            ref = models[model]
            if ref["mask_sha256"] != dae["mask_sha256"]:
                raise ValueError("Different masks across models")
            comparisons.append({**dict(zip((k for k in IDENTITY if k != "model"), key)), "model": model,
                                **{f"{m}_dae_minus_classical": dae[m] - ref[m] for m in ("rmse", "mae")},
                                **{f"{m}_dae_improvement_pct": 100 * (ref[m] - dae[m]) / ref[m]
                                   if ref[m] else None for m in ("rmse", "mae")}})
    rankings = {}
    for row in summary:
        if row["metric"] in ("rmse", "mae"):
            key = tuple(row[k] for k in ("dataset", "protocol", "requested_pct", "mechanism", "metric"))
            rankings.setdefault(key, []).append(row)
    ranks = [{**r, "rank": i} for group in rankings.values()
             for i, r in enumerate(sorted(group, key=lambda r: (r["mean"], r["model"])), 1)]
    return {
        "metrics_per_seed": flat, "metrics_summary": summary,
        "paired_mechanism_per_seed": paired, "paired_mechanism_summary": paired_summary,
        "dae_vs_classical_per_seed": comparisons,
        "dae_vs_classical_summary": group_summary(comparisons, keys, tuple(k for k in comparisons[0] if k.startswith(("rmse_", "mae_")))),
        "rankings": ranks,
        "per_feature_metrics": [{**{k: r[k] for k in IDENTITY}, **feature}
                                for r in rows for feature in r["per_feature"]],
        "gas_residual_diagnostics": [{**{k: r[k] for k in IDENTITY}, **r["gas_residuals"]}
                                     for r in rows if r["gas_residuals"] is not None],
    }


def summarize(root):
    manifest = load_json(root / "run_manifest.json")
    rows = collect(root, "evaluations")
    if manifest["status"] != "completed" or len(rows) != manifest["expected"]:
        raise ValueError("Full grid required for analysis")
    for file, rows in derived(rows).items():
        write_csv(root / f"{file}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)

