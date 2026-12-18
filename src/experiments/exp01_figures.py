"""Render figures from saved exp01 results."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import aggregate_seeds
from src.experiments.exp01_classical_baselines import MODELS, PROTOCOLS, write_csv

COLORS = ("#17677d", "#a54826")
PROTOCOL_LABELS = ("A · complete training", "B · incomplete training")


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def generate(root):
    summary = {(r["protocol"], r["model"], r["metric"]): r for r in read_rows(root / "metrics_summary.csv")}
    runtime = {(r["protocol"], r["model"]): float(r["mean"]) for r in read_rows(root / "runtime_summary.csv")
               if r["metric"] == "total_seconds"}
    seeds = read_rows(root / "metrics_per_seed.csv")
    features = read_rows(root / "per_feature_metrics.csv")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})

    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=240, bbox_inches="tight")
        fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def numeric(protocol, model, metric, field):
        row = summary.get((protocol, model, metric))
        return float(row[field]) if row and row[field] else np.nan

    x = np.arange(len(MODELS))
    for metric in ("rmse", "mae"):
        fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
        for j, protocol in enumerate(PROTOCOLS):
            means = [numeric(protocol, model, metric, "mean") for model in MODELS]
            errors = [numeric(protocol, model, metric, "std") for model in MODELS]
            if np.isfinite(means).any():
                ax.bar(x + (j - 0.5) * 0.34, means, 0.34, yerr=np.nan_to_num(errors), capsize=4,
                       color=COLORS[j], label=PROTOCOL_LABELS[j], zorder=3)
        ax.set_xticks(x, MODELS.values())
        ax.set(title=f"Credit Card imputation at 20% MCAR", ylabel=f"Masked {metric.upper()} (standardized units)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        ax.set_xlabel("Bars show mean across seeds. Error bars show sample SD.", fontsize=9, labelpad=10)
        save(fig, f"masked_{metric}")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    for j, protocol in enumerate(PROTOCOLS):
        for marker, model in zip(("o", "s", "^", "D"), MODELS):
            if (protocol, model) in runtime:
                ax.scatter(runtime[protocol, model], numeric(protocol, model, "categorical_accuracy_all", "mean") * 100,
                           marker=marker, color=COLORS[j], s=75, label=f"{MODELS[model]} · {protocol}")
    ax.set(xscale="log", ylim=(0, 100), xlabel="Mean fit + test imputation (seconds, log scale)",
           ylabel="Masked categorical exact match (%)", title="Categorical accuracy and execution time")
    ax.grid(alpha=0.25, which="both")
    ax.legend(bbox_to_anchor=(1.03, 1), loc="upper left", frameon=False, fontsize=9)
    save(fig, "categorical_accuracy_runtime")

    names = [name for _, name in sorted({(int(r["feature_index"]), r["feature"]) for r in features})]
    conditions = [(p, m) for p in PROTOCOLS for m in MODELS if (p, m) in runtime]
    grid = np.full((len(conditions), len(names)), np.nan)
    per_feature_summary = []
    for i, (p, m) in enumerate(conditions):
        for j, name in enumerate(names):
            subset = [r for r in features if r["protocol"] == p and r["model"] == m and r["feature"] == name]
            for metric in ("rmse", "mae", "raw_rmse", "raw_mae", "accuracy_all",
                           "accuracy_documented", "ordinal_rank_mae"):
                values = {r["seed"]: float(r[metric]) for r in subset if r.get(metric)}
                if values:
                    aggregate = aggregate_seeds(values)
                    per_feature_summary.append({"protocol": p, "model": m, "feature": name,
                                                "metric": metric, **aggregate})
                    if metric == "rmse":
                        grid[i, j] = aggregate["mean"]
    write_csv(root / "per_feature_summary.csv", per_feature_summary)
    fig, ax = plt.subplots(figsize=(12.5, 5), layout="constrained")
    image = ax.imshow(grid, cmap="cividis", aspect="auto", vmin=0)
    fig.colorbar(image, ax=ax, label="Mean masked RMSE (standardized units)", shrink=0.9)
    ax.set_xticks(np.arange(len(names)), names, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(conditions)), [f"{p} · {MODELS[m]}" for p, m in conditions])
    ax.set_title("Per-feature imputation error")
    save(fig, "per_feature_rmse")

    values = {(r["protocol"], r["model"], r["seed"]): float(r["rmse"]) for r in seeds}
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    for i, model in enumerate(MODELS):
        deltas = [value - values["A", m, seed] for (p, m, seed), value in values.items()
                  if p == "B" and m == model and ("A", m, seed) in values]
        if deltas:
            spread = np.linspace(-0.09, 0.09, len(deltas))
            ax.scatter(deltas, i + spread, color="#6e8185", alpha=0.8, s=34, label="Seed" if i == 0 else None)
            ax.scatter(np.mean(deltas), i, color=COLORS[1], marker="D", s=58,
                       label="Mean paired difference" if i == 0 else None)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set_yticks(x, MODELS.values())
    ax.invert_yaxis()
    ax.set(xlabel="Incomplete minus complete masked RMSE (standardized units)",
           title="Effect of limiting training information")
    ax.grid(axis="x", alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False)
    save(fig, "training_protocol_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp01_classical_baselines"))
    generate(parser.parse_args().output)


if __name__ == "__main__":
    main()

