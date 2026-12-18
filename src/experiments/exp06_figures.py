"""Generate publication figures from verified exp06 tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.exp01_classical_baselines import load_json
from src.experiments.exp03_hyperparameter_tuning import read_rows
from src.experiments.exp04_figures import COLORS, MODELS, SHORT
from src.experiments.exp06_mar_evaluation import require


DATASETS = {"credit_card": "Credit Card", "gas_sensor": "Gas Sensor"}
RATES = (20, 40)
MECHANISMS = ("MCAR", "MAR")


def plot(root):
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    require((root / "integrity.json").exists(), "Verify the complete benchmark before plotting")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 350})
    x = np.arange(5)

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
        plt.close(fig)

    def facets():
        return plt.subplots(2, 2, figsize=(7, 4.4), constrained_layout=True)

    rows = read_rows(root / "mechanism_diagnostics.csv")
    fig, axes = facets()
    for i, (dataset, title) in enumerate(DATASETS.items()):
        for j, rate in enumerate(RATES):
            ax = axes[i, j]
            for mechanism, color in zip(MECHANISMS, (COLORS[0], COLORS[-1])):
                for seed in (42, 123, 2026):
                    rates = [float(r["achieved_pct"]) for r in rows if
                             (r["dataset"], r["requested_pct"], r["mechanism"], r["seed"])
                             == (dataset, str(rate), mechanism, str(seed))]
                    ax.plot(x + 1, rates, "o-", color=color, lw=1, ms=3, alpha=.69,
                            label=mechanism if seed == 42 else None)
            ax.set(title=f"{title} | {rate}% target", xlabel="Training-defined conditioning quintile",
                   ylabel="Eligible missingness (%)", xticks=x + 1, ylim=(0, 100))
    axes[0, 0].legend(frameon=False)
    save(fig, "01_conditioning_quantiles")

    summary = {(r["dataset"], r["protocol"], int(r["requested_pct"]), r["mechanism"], r["model"], r["metric"]): r
               for r in read_rows(root / "metrics_summary.csv")}
    def bars(ax, dataset, p, rate, metric):
        for offset, mechanism, color in zip((-.18, .18), MECHANISMS, (COLORS[0], COLORS[-1])):
            group = [summary[dataset, p, rate, mechanism, model, metric] for model in MODELS]
            ax.bar(x + offset, [float(r["mean"]) for r in group], .35,
                   yerr=[float(r["std"]) for r in group], color=color, capsize=2, label=mechanism)
        ax.set(xticks=x, xticklabels=SHORT, ylabel=f"Masked {metric.upper()}",
               title=f"{DATASETS[dataset]} | {p} | {rate}%")
        ax.set_ylim(bottom=0)
    for number, dataset in enumerate(DATASETS, 2):
        fig, axes = facets()
        for ax, (p, rate) in zip(axes.flat, ((p, rate) for p in "AB" for rate in RATES)):
            bars(ax, dataset, p, rate, "rmse")
        axes[0, 0].legend(frameon=False)
        save(fig, f"0{number}_{dataset}_rmse")
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 4.3), constrained_layout=True)
    for i, dataset in enumerate(DATASETS):
        for ax, (p, rate) in zip(axes[i], ((p, rate) for p in "AB" for rate in RATES)):
            bars(ax, dataset, p, rate, "mae")
            ax.set_xticklabels(SHORT, rotation=45)
    axes[0, 0].legend(frameon=False)
    save(fig, "04_mae_comparison")

    paired = read_rows(root / "paired_mechanism_summary.csv")
    fig, axes = facets()
    for i, dataset in enumerate(DATASETS):
        for j, p in enumerate("AB"):
            ax = axes[i, j]
            for offset, rate, color in zip((-.13, .13), RATES, (COLORS[0], COLORS[-1])):
                group = [next(r for r in paired if (r["dataset"], r["protocol"], r["requested_pct"], r["model"], r["metric"])
                              == (dataset, p, str(rate), model, "rmse_delta")) for model in MODELS]
                ax.errorbar(x + offset, [float(r["mean"]) for r in group], yerr=[float(r["std"]) for r in group],
                            fmt="o", ms=4, capsize=2, color=color, label=f"{rate}%")
            ax.axhline(0, color="black", lw=.7)
            ax.set(xticks=x, xticklabels=SHORT, ylabel="MAR − MCAR RMSE", title=f"{DATASETS[dataset]} | {p}")
    axes[0, 0].legend(frameon=False)
    save(fig, "05_paired_rmse_penalty")

    ranks = {(r["dataset"], r["protocol"], r["requested_pct"], r["mechanism"], r["metric"], r["model"]): int(r["rank"])
             for r in read_rows(root / "rankings.csv")}
    fig, axes = facets()
    conditions = [(p, str(rate), mechanism) for p in "AB" for rate in RATES for mechanism in MECHANISMS]
    for i, dataset in enumerate(DATASETS):
        for j, metric in enumerate(("rmse", "mae")):
            ax = axes[i, j]
            matrix = [[ranks[dataset, p, rate, mechanism, metric, model] for p, rate, mechanism in conditions] for model in MODELS]
            ax.imshow(matrix, cmap="Blues_r", vmin=1, vmax=5, aspect="auto")
            for index, rank in np.ndenumerate(np.array(matrix)):
                ax.text(index[1], index[0], str(rank), ha="center", va="center", color="white" if rank < 3 else "black")
            ax.set(title=f"{DATASETS[dataset]} | {metric.upper()}", yticks=x, yticklabels=SHORT, xticks=np.arange(8),
                   xticklabels=[f"{p}{r}\n{m}" for p, r, m in conditions])
    save(fig, "06_ranking_changes")

    gas = [r for r in read_rows(root / "metrics_per_seed.csv") if r["dataset"] == "gas_sensor"]
    residual = read_rows(root / "gas_residual_diagnostics.csv")
    fig, axes = facets()
    for i, p in enumerate("AB"):
        for k, model in enumerate(MODELS):
            for mechanism, style in zip(MECHANISMS, ("--", "-")):
                group = sorted((r for r in gas if (r["protocol"], r["requested_pct"], r["model"], r["mechanism"])
                                == (p, "20", model, mechanism)), key=lambda r: int(r["seed"]))
                axes[i, 0].plot(range(3), [float(r["rmse"]) for r in group], style, color=COLORS[k], marker=".",
                                label=SHORT[k] if mechanism == "MAR" else None)
        for seed, color in zip(("42", "123", "2026"), COLORS):
            for mechanism, style in zip(MECHANISMS, ("--", "-")):
                record = next(r for r in residual if (r["protocol"], r["requested_pct"], r["model"], r["seed"], r["mechanism"])
                              == (p, "20", "optimized_dae", seed, mechanism))
                q = [50, 75, 90, 95, 99, 100]
                axes[i, 1].plot(q, [float(record[f"absolute_q{n}"]) for n in q], style, color=color, marker=".",
                                label=seed if mechanism == "MAR" else None)
        axes[i, 0].set(title=f"Protocol {p} | 20% target", ylabel="Masked RMSE", xticks=range(3), xticklabels=(42, 123, 2026))
        axes[i, 0].set_ylim(bottom=0)
        axes[i, 1].set(title=f"DAE | Protocol {p}", xlabel="Absolute residual percentile", ylabel="Absolute residual", yscale="log")
    axes[0, 0].legend(frameon=False, ncol=2)
    axes[0, 1].legend(frameon=False, title="Seed")
    fig.suptitle("Gas Sensor | dashed MCAR, solid MAR")
    save(fig, "07_gas_residual_diagnostics")

    rows = read_rows(root / "per_feature_metrics.csv")
    evaluation_sizes = {(r["dataset"], str(r["seed"])): r["rows"]
                        for r in load_json(root / "mask_manifest.json")}
    fig, axes = facets()
    for i, dataset in enumerate(DATASETS):
        for mechanism, style in zip(MECHANISMS, ("--", "-")):
            subset = [r for r in rows if (r["dataset"], r["protocol"], r["model"], r["requested_pct"], r["mechanism"])
                      == (dataset, "A", "optimized_dae", "40", mechanism)]
            indices = sorted({int(r["feature_index"]) for r in subset})
            by_index = [[r for r in subset if int(r["feature_index"]) == index] for index in indices]
            axes[i, 0].plot(indices, [100 * np.mean([int(r["count"]) / evaluation_sizes[dataset, r["seed"]]
                                                    for r in group]) for group in by_index],
                            style, label=mechanism)
            axes[i, 1].plot(indices, [np.mean([float(r["rmse"]) for r in group if r["rmse"]])
                                     if any(r["rmse"] for r in group) else np.nan for group in by_index], style)
        axes[i, 0].set(title=DATASETS[dataset], ylabel="Missing cells (%)", xlabel="Feature index", ylim=(0, 100))
        axes[i, 1].set(title=DATASETS[dataset], ylabel="Masked RMSE", xlabel="Feature index", ylim=(0, None))
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Optimized DAE | Protocol A | 40% eligible target")
    save(fig, "08_feature_coverage_and_error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    plot(parser.parse_args().root)

