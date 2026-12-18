"""Render fixed-training and rate-adaptation plots sized for a two-column page."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from src.experiments.exp03_hyperparameter_tuning import read_rows

MODELS = {"mean": "Mean", "knn": "KNN", "iterative_bayesian": "Iterative Bayes",
          "iterative_forest": "Iterative forest", "optimized_dae": "Optimized DAE"}
SHORT = ["Mean", "KNN", "Bayes", "Forest", "DAE"]
COLORS = ("#59636e", "#79549a", "#58733f", "#a54b32", "#155e75")
MARKERS = ("v", "^", "s", "D", "o")
RATES = (10, 20, 30, 40, 50)
PROTOCOLS = ("A", "B")


def plot(root):
    summary = {(r["protocol"], r["model"], int(r["requested_pct"]), r["metric"]): r
               for r in read_rows(root / "metrics_summary.csv")}
    runtime = {(r["protocol"], r["model"], int(r["requested_pct"])): r
               for r in read_rows(root / "runtime_summary.csv") if r["metric"] == "inference_median_seconds"}
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(figdir / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def panels(title, ylabel, *, xticks=RATES, sharey=True):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained", sharey=sharey)
        fig.suptitle(title, fontsize=10)
        for p, ax in zip(PROTOCOLS, axes):
            ax.set(title=f"Protocol {p}", xlabel="Requested test MCAR (%)", ylabel=ylabel)
            ax.set_xticks(xticks)
            ax.grid(axis="y", alpha=.22)
        return fig, axes

    def errorbar(ax, xs, rows, color, marker, label):
        ax.errorbar(xs, [float(r["mean"]) for r in rows], yerr=[float(r["std"]) for r in rows],
                    color=color, marker=marker, linewidth=1.1, markersize=3, capsize=2, label=label)

    for metric in ("rmse", "mae"):
        fig, axes = panels(f"Fixed training · mean ± sample SD", f"Masked {metric.upper()} (standardized)")
        for p, ax in zip(PROTOCOLS, axes):
            for (model, label), color, marker in zip(MODELS.items(), COLORS, MARKERS):
                errorbar(ax, RATES, [summary[p, model, rate, metric] for rate in RATES], color, marker, label)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
        save(fig, f"{metric}_curves")

    relative = {(r["protocol"], int(r["requested_pct"])): r
                for r in read_rows(root / "relative_improvement_summary.csv")
                if r["baseline"] == "iterative_forest" and r["metric"] == "relative_rmse_improvement_pct"}
    fig, axes = panels("DAE relative RMSE improvement over iterative forest", "Seed-level improvement (%)")
    for p, ax in zip(PROTOCOLS, axes):
        ax.axhline(0, color="#404040", linewidth=1, linestyle="--")
        errorbar(ax, RATES, [relative[p, rate] for rate in RATES], COLORS[-1], "o", "Mean ± sample SD")
        ax.legend(frameon=False)
    save(fig, "relative_forest")

    matched = {(r["protocol"], int(r["requested_pct"])): r for r in read_rows(root / "secondary_metrics_summary.csv")
               if r["metric"] == "rmse"}
    fig, axes = panels("Fixed checkpoints and rate-adapted endpoint checkpoints", "Masked RMSE (standardized)")
    for p, ax in zip(PROTOCOLS, axes):
        errorbar(ax, RATES, [summary[p, "optimized_dae", rate, "rmse"] for rate in RATES],
                 COLORS[-1], "o", "Fixed training")
        for rate in sorted(rate for protocol, rate in matched if protocol == p):
            row = matched[p, rate]
            ax.errorbar(rate, float(row["mean"]), float(row["std"]), color=COLORS[3],
                        fmt="x" if p == "B" and rate == 10 else "s", markersize=4, capsize=3,
                        label="Floor-constrained endpoint" if p == "B" and rate == 10 else
                              "Rate matched" if rate == 50 else None)
        ax.legend(frameon=False)
    save(fig, "rate_adaptation")

    fig, axes = panels("Inference-only timing · mean of per-seed medians", "Inference time (ms, log)")
    for p, ax in zip(PROTOCOLS, axes):
        for (model, name), color, marker in zip(MODELS.items(), COLORS, MARKERS):
            ax.plot(RATES, [1000 * float(runtime[p, model, rate]["mean"]) for rate in RATES],
                    color=color, marker=marker, linewidth=1.1, markersize=3, label=name)
        ax.set_yscale("log")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
    save(fig, "inference_curves")

    quantile = {(r["protocol"], r["model"], r["metric"]): r
                for r in read_rows(root / "residual_quantiles_summary.csv") if r["requested_pct"] == "20"}
    fig, axes = panels("Absolute masked residuals at 20% MCAR", "Absolute standardized error",
                       xticks=[0, 1, 2, 3, 4])
    for p, ax in zip(PROTOCOLS, axes):
        for model, color, marker in (("iterative_forest", COLORS[3], "D"), ("optimized_dae", COLORS[-1], "o")):
            errorbar(ax, range(5), [quantile[p, model, f"p{i}"] for i in (50, 75, 90, 95, 99)],
                     color, marker, MODELS[model])
        ax.set_xticks(range(5), ["50th", "75th", "90th", "95th", "99th"])
        ax.set_xlabel("Percentile")
        ax.legend(frameon=False)
    save(fig, "residual_quantiles")

    records = read_rows(root / "forest_dae_feature_summary.csv")
    raw_features = read_rows(root / "per_feature_metrics.csv")
    features = [name for _, name in sorted({(int(r["feature_index"]), r["feature"]) for r in raw_features})]
    values = {(r["protocol"], int(r["requested_pct"]), r["feature"], r["metric"]): float(r["mean"])
              for r in records}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.0), layout="constrained", sharex=True, sharey=True)
    fig.suptitle("Per-feature DAE minus forest error (standardized units)", fontsize=10)
    for j, error in enumerate(("rmse", "mae")):
        arrays = [np.array([[values[p, rate, f, f"{error}_delta"] for f in features] for rate in RATES])
                  for p in PROTOCOLS]
        bound = max(float(np.abs(v).max()) for v in arrays)
        for i, (p, matrix) in enumerate(zip(PROTOCOLS, arrays)):
            ax = axes[i, j]
            heat = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0, -bound, bound))
            ax.set(title=f"Protocol {p} · Δ{error.upper()}", ylabel="Test MCAR (%)")
            ax.set_yticks(range(5), RATES)
            ax.set_xticks(range(len(features)), features, rotation=70, ha="right", fontsize=5.5)
        fig.colorbar(heat, ax=axes[:, j], fraction=.04, pad=.04)
    save(fig, "per_feature")

    areas = {(r["protocol"], r["model"], r["error"]): r for r in read_rows(root / "robustness_summary.csv")
             if r["metric"] == "normalized_area"}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.5), layout="constrained", sharey="col")
    fig.suptitle("Normalized area across the 10–50% MCAR grid", fontsize=10)
    for i, p in enumerate(PROTOCOLS):
        for j, metric in enumerate(("rmse", "mae")):
            ax = axes[i, j]
            rows = [areas[p, m, metric] for m in MODELS]
            ax.bar(SHORT, [float(r["mean"]) for r in rows], yerr=[float(r["std"]) for r in rows],
                   color=COLORS, capsize=2)
            ax.set(title=f"Protocol {p} · {metric.upper()} area", ylim=(0, None), ylabel="Normalized area")
            ax.grid(axis="y", alpha=.22)
    save(fig, "normalized_area")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp04_mcar_robustness"))
    plot(p.parse_args().output)


if __name__ == "__main__":
    main()

