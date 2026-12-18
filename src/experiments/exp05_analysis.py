"""Summarize masked Gas Sensor results and fixed Credit Card reference comparisons."""
import argparse
from pathlib import Path

import numpy as np

from src.evaluation import aggregate_seeds
from src.experiments.exp01_classical_baselines import load_json, save_json, write_csv
from src.experiments.exp03_hyperparameter_tuning import read_rows
from src.experiments.exp04_analysis import collect, group_summary
from src.experiments.exp04_metrics import area, relative_improvement
from src.experiments.exp05_inputs import generate_cases

GROUP = ("dataset", "strategy", "protocol", "model", "requested_pct")
METRICS = ("rmse", "mae", "achieved_pct")
TIMING = ("fit_seconds", "inference_median_seconds", "inference_sd_seconds")


def progress(root):
    plan = load_json(root / "work_plan.json")
    selection = root / "selection.json"
    chosen = load_json(selection)["selected"] if selection.exists() else {}
    report = {}
    for stage, names in plan.items():
        folder = stage.split("_", 1)[1]
        actual = {path.stem for path in (root / folder).glob("*.json")}
        expected = [
            name.replace("_selected", "_" + chosen[name.split("_")[1]])
            if name.endswith("_selected") and name.split("_")[1] in chosen else name
            for name in names
        ]
        report[stage] = {"completed": [n for n in expected if n in actual],
                         "pending": [n for n in expected if n not in actual]}
    save_json(root / "progress_manifest.json", report)
    return report


def summarize(root):
    manifest = load_json(root / "run_manifest.json")
    if manifest["status"] not in ("completed", "primary_completed"):
        raise ValueError("Complete at least the primary benchmark before aggregation")
    progress(root)
    config = load_json(root / "config.json")["config"]
    results = [{"dataset": "Gas Sensor", **r} for r in collect(root, "evaluations")]
    gas, cases, _, _ = generate_cases(config)
    credit = [{"dataset": "Credit Card", "strategy": "random", "protocol": r["protocol"],
               "seed": int(r["seed"]), "requested_pct": int(r["requested_pct"]), "model": r["model"],
               **{k: float(r[k]) for k in (*METRICS, "inference_median_seconds", "inference_sd_seconds", "fit_or_train_seconds")},
               "mask_sha256": r["mask_sha256"], "rows": int(r["rows"])}
              for r in read_rows(Path(config["exp04_dir"]) / "metrics_per_seed.csv")]
    for row in credit:
        row["fit_seconds"] = row["fit_or_train_seconds"]
    combined = results + credit
    write_csv(root / "metrics_per_seed.csv",
              [{k: v for k, v in r.items() if k not in ("per_feature", "batch_scores")} for r in results])
    summary = group_summary(results, GROUP, METRICS)
    write_csv(root / "metrics_summary.csv", summary)
    write_csv(root / "runtime_summary.csv", group_summary(combined, GROUP, TIMING))
    features = [{**{k: r[k] for k in (*GROUP, "seed")}, **f} for r in results for f in r["per_feature"]]
    write_csv(root / "per_feature_metrics.csv", features)
    write_csv(root / "per_feature_summary.csv", group_summary(features, (*GROUP, "feature"),
                                                             ("rmse", "mae", "raw_rmse", "raw_mae")))
    batch = [{**{k: r[k] for k in (*GROUP, "seed")}, **f} for r in results for f in r["batch_scores"]]
    write_csv(root / "batch_metrics.csv", batch)
    write_csv(root / "batch_summary.csv", group_summary(batch, (*GROUP, "batch"), ("rmse", "mae", "rows", "missing_cells")))
    lookup = {(r["dataset"], r["strategy"], r["protocol"], r["seed"], r["model"], r["requested_pct"]): r
              for r in combined}
    rankings = []
    paired = []
    for dataset, strategy, p, rate in sorted({(r["dataset"], r["strategy"], r["protocol"], r["requested_pct"])
                                             for r in combined}):
        group = [r for r in combined if (r["dataset"], r["strategy"], r["protocol"], r["requested_pct"])
                 == (dataset, strategy, p, rate)]
        models = sorted({r["model"] for r in group})
        context = {"dataset": dataset, "strategy": strategy, "protocol": p, "requested_pct": rate}
        for metric in ("rmse", "mae"):
            ordered = sorted((np.mean([r[metric] for r in group if r["model"] == m]), m) for m in models)
            strongest = next(m for _, m in ordered if m != "optimized_dae")
            for rank, (mean, m) in enumerate(ordered, 1):
                rankings.append({**context, "metric": metric, "rank": rank, "model": m, "mean": float(mean),
                                 "strongest_classical": strongest})
            for r in group:
                if r["model"] == "optimized_dae":
                    continue
                dae = lookup[dataset, strategy, p, r["seed"], "optimized_dae", rate]
                if r["mask_sha256"] != dae["mask_sha256"]:
                    raise ValueError("Unpaired Gas or Credit Card predictors")
                paired.append({**context, "seed": r["seed"], "baseline": r["model"], "metric": metric,
                               "strongest_classical": r["model"] == strongest,
                               "delta": dae[metric] - r[metric],
                               "relative_improvement_pct": relative_improvement(r[metric], dae[metric])})
    write_csv(root / "model_rankings.csv", rankings)
    write_csv(root / "paired_per_seed.csv", paired)
    pkeys = ("dataset", "strategy", "protocol", "requested_pct", "baseline", "metric", "strongest_classical")
    # group_summary uses the metric column as the measured outcome name.
    pairs = group_summary([{**r, "error": r["metric"]} for r in paired],
                          tuple("error" if k == "metric" else k for k in pkeys), ("delta", "relative_improvement_pct"))
    write_csv(root / "paired_summary.csv", pairs)
    lookup_relative = {(r["dataset"], r["strategy"], r["protocol"], r["requested_pct"], r["baseline"], r["error"]): r
                       for r in pairs if r["metric"] == "relative_improvement_pct"}
    cross = []
    for r in pairs:
        if (r["dataset"], r["strategy"], r["metric"]) != ("Gas Sensor", "random", "relative_improvement_pct"):
            continue
        card = lookup_relative["Credit Card", "random", r["protocol"], r["requested_pct"], r["baseline"], r["error"]]
        cross.append({**{k: r[k] for k in ("protocol", "requested_pct", "baseline", "error")},
                      "gas_relative_mean_pct": r["mean"], "gas_relative_std_pct": r["std"],
                      "credit_relative_mean_pct": card["mean"], "credit_relative_std_pct": card["std"],
                      "gas_minus_credit_percentage_points": r["mean"] - card["mean"]})
    write_csv(root / "cross_dataset_relative.csv", cross)
    robustness = []
    rates = config["rates"]
    for r in combined:
        if r["strategy"] != "random" or r["requested_pct"] != rates[0]:
            continue
        p, d, s, m = (r[k] for k in ("protocol", "dataset", "seed", "model"))
        for metric in ("rmse", "mae"):
            values = [lookup[d, "random", p, s, m, rate][metric] for rate in rates]
            robustness.append({"dataset": d, "protocol": p, "model": m, "seed": s, "error": metric,
                "normalized_area": area(rates, values), "absolute_degradation": values[-1] - values[0],
                "relative_degradation_pct": -relative_improvement(values[0], values[-1])})
    write_csv(root / "robustness_per_seed.csv", robustness)
    write_csv(root / "robustness_summary.csv", group_summary(robustness, ("dataset", "protocol", "model", "error"),
                   ("normalized_area", "absolute_degradation", "relative_degradation_pct")))

    # Descriptive shifts use each split's training scaler; these values never drive selection.
    shift = []
    for (strategy, protocol, seed), case in cases.items():
        if protocol != "A":
            continue
        for split, idx in case["indices"].items():
            std = case["scaler"].transform(gas.values[idx])
            mean, sd = std.mean(axis=0), std.std(axis=0)
            maximum = np.max(np.abs(std), axis=0)
            shift.extend({"strategy": strategy, "seed": seed, "split": split, "feature": f, "rows": len(idx),
                          "mean_shift_in_training_sd": float(a), "sd_ratio_to_train": float(b),
                          "max_abs_training_standardized": float(c)}
                         for f, a, b, c in zip(gas.names, mean, sd, maximum))
    write_csv(root / "distribution_shift.csv", shift)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp05_cross_dataset"))
    p.add_argument("--progress", action="store_true")
    args = p.parse_args()
    if args.progress:
        for stage, work in progress(args.output).items():
            print(stage, len(work["completed"]), "completed,", len(work["pending"]), "pending")
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()

