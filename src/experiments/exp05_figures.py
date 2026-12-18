"""Render two-column Gas Sensor and cross-dataset figures from measured results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.exp01_classical_baselines import load_json
from src.experiments.exp03_hyperparameter_tuning import read_rows
from src.experiments.exp04_figures import COLORS, MARKERS, MODELS, SHORT

RATES = (10, 20, 30, 40, 50)
DATASETS = ("Credit Card", "Gas Sensor")


def plot(root):
    manifest = load_json(root / "run_manifest.json")
    if manifest["status"] not in ("completed", "primary_completed"):
        raise ValueError("At least the primary grid must be complete")
    summary = {(r["strategy"], r["protocol"], r["model"], int(r["requested_pct"]), r["metric"]): r
               for r in read_rows(root / "metrics_summary.csv")}
    runtime = {(r["dataset"], r["protocol"], r["model"], int(r["requested_pct"])): r
               for r in read_rows(root / "runtime_summary.csv")
               if r["strategy"] == "random" and r["metric"] == "inference_median_seconds"}
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def panels(title, labels=("Protocol A", "Protocol B"), ylabel=None, *, sharey=True):
        fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout="constrained", sharey=sharey)
        fig.suptitle(title, fontsize=10)
        for label, ax in zip(labels, axes):
            ax.set(title=label, ylabel=ylabel)
            ax.grid(axis="y", alpha=.23)
        return fig, axes

    def bars(ax, x, series, width, color, label):
        ax.bar(x, [float(r["mean"]) for r in series], width,
               yerr=[float(r["std"]) for r in series], color=color, capsize=2, label=label)

    def series(ax, x, rows, color, marker, label):
        ax.errorbar(x, [float(r["mean"]) for r in rows], [float(r["std"]) for r in rows],
                    color=color, marker=marker, linewidth=1.1, markersize=3, capsize=2, label=label)

    for error in ("rmse", "mae"):
        fig, axes = panels("Gas Sensor random split · mean ± sample SD", ylabel=f"Masked {error.upper()}")
        for p, ax in zip("AB", axes):
            for (m, name), color, marker in zip(MODELS.items(), COLORS, MARKERS):
                series(ax, RATES, [summary["random", p, m, rate, error] for rate in RATES], color, marker, name)
            ax.set(xticks=RATES, xlabel="Requested test MCAR (%)")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False)
        save(fig, f"gas_{error}_curves")

    cross = {(r["protocol"], int(r["requested_pct"]), r["error"]): r
             for r in read_rows(root / "cross_dataset_relative.csv") if r["baseline"] == "iterative_forest"}
    fig, axes = panels("Paired DAE relative improvement over iterative forest", ylabel="Relative RMSE improvement (%)")
    for p, ax in zip("AB", axes):
        for prefix, dataset, color in zip(("credit", "gas"), DATASETS, (COLORS[3], COLORS[-1])):
            rows = [{"mean": cross[p, rate, "rmse"][f"{prefix}_relative_mean_pct"],
                     "std": cross[p, rate, "rmse"][f"{prefix}_relative_std_pct"]} for rate in RATES]
            series(ax, RATES, rows, color, "o", dataset)
        ax.axhline(0, linestyle="--", color="#555555", linewidth=.7)
        ax.set(xlabel="Requested test MCAR (%)", xticks=RATES)
        ax.legend(frameon=False)
    save(fig, "cross_dataset_relative")

    selection = load_json(root / "selection.json")
    fig, axes = panels("Gas Sensor architecture selection · validation only", ylabel="Validation masked RMSE")
    for p, ax in zip("AB", axes):
        rows = sorted(selection["ranking"][p], key=lambda r: r["architecture"])
        bars(ax, range(2), rows, .56, COLORS[-1], "Mean ± sample SD")
        ax.set_xticks(range(2), [r["architecture"].capitalize() for r in rows])
        ax.set_ylim(bottom=0)
    save(fig, "validation_architectures")

    robust = {(r["dataset"], r["protocol"], r["model"], r["error"]): r
              for r in read_rows(root / "robustness_summary.csv") if r["metric"] == "normalized_area"}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), layout="constrained", sharey="col")
    fig.suptitle("Cross-dataset normalized area · 10–50% MCAR", fontsize=10)
    x = np.arange(5)
    for i, p in enumerate("AB"):
        for j, error in enumerate(("rmse", "mae")):
            ax = axes[i, j]
            for k, (dataset, color) in enumerate(zip(DATASETS, (COLORS[3], COLORS[-1]))):
                bars(ax, x + (k - .5) * .36, [robust[dataset, p, m, error] for m in MODELS], .36, color, dataset)
            ax.set_xticks(x, SHORT)
            ax.set(title=f"Protocol {p} · {error.upper()}", ylabel="Normalized area", ylim=(0, None))
            ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    save(fig, "cross_dataset_area")

    if manifest["status"] == "completed":
        fig, axes = panels("Gas Sensor random and chronological splits · Protocol A",
                           ("20% test MCAR", "50% test MCAR"), "Masked RMSE")
        for rate, ax in zip((20, 50), axes):
            for j, (strategy, color) in enumerate(zip(("random", "chronological"), (COLORS[0], COLORS[-1]))):
                bars(ax, x + (j - .5) * .36, [summary[strategy, "A", m, rate, "rmse"] for m in MODELS],
                     .36, color, strategy.capitalize())
            ax.set_xticks(x, SHORT)
            ax.set_ylim(bottom=0)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
        save(fig, "chronological_comparison")

        batch = {(int(r["batch"]), int(r["requested_pct"]), r["model"]): r for r in read_rows(root / "batch_summary.csv")
                 if (r["strategy"], r["protocol"], r["metric"]) == ("chronological", "A", "rmse")}
        fig, axes = panels("Chronological test batches · Protocol A", ("20% test MCAR", "50% test MCAR"),
                           "Masked RMSE")
        for rate, ax in zip((20, 50), axes):
            for j, b in enumerate((9, 10)):
                bars(ax, x + (j - .5) * .36, [batch[b, rate, m] for m in MODELS], .36,
                     (COLORS[2], COLORS[-1])[j], f"Batch {b}")
            ax.set_xticks(x, SHORT)
            ax.set_ylim(bottom=0)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
        save(fig, "batch_errors")

    positions = {(r["dataset"], r["protocol"], r["model"]): float(r["mean"])
                 for r in read_rows(root / "model_rankings.csv")
                 if r["strategy"] == "random" and r["metric"] == "rmse" and r["requested_pct"] == "20"}
    fig, axes = panels("Accuracy and inference cost at 20% MCAR", ylabel="Held-out masked RMSE", sharey=False)
    for p, ax in zip("AB", axes):
        for dataset, fill in zip(DATASETS, (False, True)):
            for (m, name), color, marker in zip(MODELS.items(), COLORS, MARKERS):
                ax.scatter(1000 * float(runtime[dataset, p, m, 20]["mean"]), positions[dataset, p, m],
                           edgecolors=color, facecolors=color if fill else "none", marker=marker,
                           label=name if fill else None)
        ax.set(xscale="log", xlabel="Mean inference median (ms, log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
    # The x-label announces dataset coding rather than using a floating caption.
    for ax in axes:
        ax.set_xlabel("Inference (ms, log) · filled Gas / open Credit")
    save(fig, "accuracy_inference")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("results/exp05_cross_dataset"))
    plot(p.parse_args().output)


if __name__ == "__main__":
    main()

