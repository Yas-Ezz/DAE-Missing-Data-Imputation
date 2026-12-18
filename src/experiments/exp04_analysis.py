"""Aggregate primary and secondary robustness runs separately."""
import argparse
from pathlib import Path

import numpy as np

from src.evaluation import aggregate_seeds
from src.experiments.exp01_classical_baselines import load_json, write_csv
from src.experiments.exp04_metrics import area, relative_improvement, residual_quantiles

METRICS = ("rmse", "mae", "continuous_rmse", "continuous_mae", "categorical_accuracy_all",
           "categorical_accuracy_documented", "categorical_count", "categorical_documented_count",
           "ordinal_accuracy_all", "ordinal_accuracy_documented", "ordinal_count", "ordinal_documented_count",
           "ordinal_rank_mae", "ordinal_rank_count", "achieved_pct")
TIMES = ("fit_or_train_seconds", "inference_median_seconds", "inference_sd_seconds")


def collect(root, directory):
    return [load_json(p) for p in sorted((root / directory).glob("*.json"))]


def group_summary(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    summary = []
    for condition, records in sorted(groups.items()):
        for metric in metrics:
            scores = {r["seed"]: r[metric] for r in records if r.get(metric) is not None}
            if scores:
                summary.append({**dict(zip(keys, condition)), "metric": metric, **aggregate_seeds(scores)})
    return summary


def summarize(root):
    manifest = load_json(root / "run_manifest.json")
    if manifest["status"] != "completed":
        raise ValueError("Complete the run before aggregating")
    primary = collect(root, "primary")
    matched = collect(root, "secondary")
    keys = ("protocol", "model", "requested_pct")
    lookup = {(r["protocol"], r["seed"], r["model"], r["requested_pct"]): r for r in primary}
    format_rows = lambda rows: [{k: v for k, v in r.items() if k != "per_feature"} for r in rows]
    write_csv(root / "metrics_per_seed.csv", format_rows(primary))
    summary = group_summary(primary, keys, METRICS)
    write_csv(root / "metrics_summary.csv", summary)
    write_csv(root / "runtime_summary.csv", group_summary(primary, keys, TIMES))
    write_csv(root / "per_feature_metrics.csv", [
        {**{k: r[k] for k in ("protocol", "model", "requested_pct", "seed")}, **f}
        for r in primary for f in r["per_feature"]])
    write_csv(root / "per_feature_summary.csv", group_summary([
        {**{k: r[k] for k in (*keys, "seed")}, **f} for r in primary for f in r["per_feature"]
    ], (*keys, "feature"), ("rmse", "mae", "raw_rmse", "raw_mae", "ordinal_rank_mae")))
    accuracy_rankings = []
    for protocol in ("A", "B"):
        for rate in (10, 20, 30, 40, 50):
            for metric in ("rmse", "mae"):
                candidates = sorted([r for r in summary if (r["protocol"], r["requested_pct"], r["metric"])
                                     == (protocol, rate, metric)], key=lambda r: (r["mean"], r["model"]))
                accuracy_rankings += [{**r, "rank": rank} for rank, r in enumerate(candidates, 1)]
    write_csv(root / "model_rankings.csv", accuracy_rankings)
    pairs, robust, residuals, tails = [], [], [], []
    for r in primary:
        p, seed, model, rate = (r[k] for k in ("protocol", "seed", "model", "requested_pct"))
        if model != "optimized_dae":
            dae = lookup[p, seed, "optimized_dae", rate]
            if dae["mask_sha256"] != r["mask_sha256"]:
                raise ValueError("Unpaired comparison")
            pairs.append({"protocol": p, "seed": seed, "requested_pct": rate, "baseline": model,
                          "relative_rmse_improvement_pct": relative_improvement(r["rmse"], dae["rmse"]),
                          "rmse_delta": dae["rmse"] - r["rmse"], "mae_delta": dae["mae"] - r["mae"]})
        if model in ("optimized_dae", "iterative_forest"):
            with np.load(root / "predictions" / f"{p}_{seed}_{model}_{rate}.npz", allow_pickle=False) as artifact:
                quantile = residual_quantiles(artifact["truth_std"], artifact["prediction_std"])
                absolute = np.sort(np.abs(artifact["prediction_std"] - artifact["truth_std"]))
                top_count = max(1, int(np.ceil(.01 * len(absolute))))
                core, tail = absolute[:-top_count], absolute[-top_count:]
                squared = np.square(absolute).sum()
                tails.append({"protocol": p, "seed": seed, "model": model, "requested_pct": rate,
                              "top_one_pct_count": top_count,
                              "top_one_pct_mean_error": float(tail.mean()),
                              "top_one_pct_squared_error_share": float(np.square(tail).sum() / squared),
                              "rmse_excluding_model_top_one_pct": float(np.sqrt(np.mean(core ** 2)))})
            residuals.append({"protocol": p, "seed": seed, "model": model, "requested_pct": rate, **quantile})
        if rate == 10:
            rates = sorted(k[3] for k in lookup if k[:3] == (p, seed, model))
            for metric in ("rmse", "mae"):
                data = [lookup[p, seed, model, p0][metric] for p0 in rates]
                robust.append({"protocol": p, "seed": seed, "model": model, "metric": metric,
                               "normalized_area": area(rates, data), "absolute_degradation": data[-1] - data[0],
                               "relative_degradation_pct": -relative_improvement(data[0], data[-1])})
    write_csv(root / "relative_improvement_per_seed.csv", pairs)
    write_csv(root / "relative_improvement_summary.csv",
              group_summary(pairs, ("protocol", "baseline", "requested_pct"),
                            ("relative_rmse_improvement_pct", "rmse_delta", "mae_delta")))
    write_csv(root / "robustness_per_seed.csv", robust)
    # Keep error type in its own column.
    grouped = group_summary([{"error": r["metric"], **r} for r in robust],
                            ("protocol", "model", "error"),
                            ("normalized_area", "absolute_degradation", "relative_degradation_pct"))
    write_csv(root / "robustness_summary.csv", grouped)
    write_csv(root / "residual_quantiles_per_seed.csv", residuals)
    write_csv(root / "residual_quantiles_summary.csv", group_summary(residuals, keys, ("p50", "p75", "p90", "p95", "p99")))
    write_csv(root / "residual_tail_per_seed.csv", tails)
    write_csv(root / "residual_tail_summary.csv", group_summary(tails, keys, (
        "top_one_pct_mean_error", "top_one_pct_squared_error_share", "rmse_excluding_model_top_one_pct")))
    feature_differences = []
    for (p, s, model, rate), r in lookup.items():
        if model != "optimized_dae":
            continue
        forest = lookup[p, s, "iterative_forest", rate]
        for a, b in zip(r["per_feature"], forest["per_feature"]):
            if (a["feature"], a["count"]) != (b["feature"], b["count"]):
                raise ValueError("Per-feature forest and DAE records are unpaired")
            if a["count"]:
                feature_differences.append({"protocol": p, "seed": s, "requested_pct": rate,
                    "feature": a["feature"], "rmse_delta": a["rmse"] - b["rmse"],
                    "mae_delta": a["mae"] - b["mae"],
                    "contribution_to_pooled_mse_delta": a["count"] / r["missing_cells"] * (a["rmse"]**2 - b["rmse"]**2),
                    "contribution_to_pooled_mae_delta": a["count"] / r["missing_cells"] * (a["mae"] - b["mae"])})
    write_csv(root / "forest_dae_feature_deltas.csv", feature_differences)
    write_csv(root / "forest_dae_feature_summary.csv", group_summary(
        feature_differences, ("protocol", "requested_pct", "feature"),
        ("rmse_delta", "mae_delta", "contribution_to_pooled_mse_delta", "contribution_to_pooled_mae_delta")))
    write_csv(root / "secondary_metrics_per_seed.csv", format_rows(matched))
    write_csv(root / "secondary_per_feature_metrics.csv", [
        {**{k: r[k] for k in (*keys, "seed")}, **feature} for r in matched for feature in r["per_feature"]])
    write_csv(root / "secondary_metrics_summary.csv", group_summary(matched, keys, (*METRICS, "training_seconds",
                        "inference_median_seconds", "inference_sd_seconds", "training_effective_pct", "training_additional_pct")))
    paired = []
    for r in matched:
        p, s, rate = (r[k] for k in ("protocol", "seed", "requested_pct"))
        fixed = lookup[p, s, "optimized_dae", rate]
        if fixed["mask_sha256"] != r["mask_sha256"]:
            raise ValueError("Unpaired rate-matched evaluation")
        paired.append({"protocol": p, "seed": s, "requested_pct": rate,
                       "rmse_delta": r["rmse"] - fixed["rmse"], "mae_delta": r["mae"] - fixed["mae"]})
    write_csv(root / "secondary_paired.csv", paired)
    write_csv(root / "secondary_paired_summary.csv", group_summary(paired, ("protocol", "requested_pct"), ("rmse_delta", "mae_delta")))
    write_csv(root / "secondary_reference_20pct.csv", format_rows([
        r for r in primary if r["model"] == "optimized_dae" and r["requested_pct"] == 20
    ]))

 
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp04_mcar_robustness"))
    summarize(p.parse_args().output)


if __name__ == "__main__":
    main()

