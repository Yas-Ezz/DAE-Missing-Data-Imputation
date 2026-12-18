"""Publication figures derived from verified saved exp03 measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.exp01_classical_baselines import load_json, save_json
from src.experiments.exp03_hyperparameter_tuning import read_rows

COLORS = ("#155e75", "#a54b32", "#58733f", "#7954a1")
PROTOCOLS = ("A", "B")


def objective(spec):
    return spec["objective"] if spec["alpha"] is None else f'Hybrid α={spec["alpha"]}'


def plot_results(root):
    if load_json(root / "run_manifest.json")["status"] != "completed":
        raise ValueError("Complete exp03 before producing held-out figures")
    selection = load_json(root / "final_selection.json")
    losses = load_json(root / "loss_rankings.json")
    screening = load_json(root / "screening_rankings.json")
    design = load_json(root / "search_plan.json")
    current = read_rows(root / "metrics_per_seed.csv")
    conf = selection["confirmation_rankings"]
    exp02 = Path(load_json(root / "config.json")["config"]["exp02_dir"])
    exp01 = Path(load_json(exp02 / "config.json")["config"]["exp01_dir"])
    neural_reference = [r for r in read_rows(exp02 / "metrics_per_seed.csv") if r["architecture"] == "DAE-04"]
    classical = read_rows(exp01 / "metrics_per_seed.csv")
    figure_dir = root / "figures"
    figure_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(figure_dir / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
        plt.close(fig)

    def panels(title, ylabel):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), layout="constrained", sharey=True)
        fig.suptitle(title)
        for protocol, ax in zip(PROTOCOLS, axes):
            ax.set(title=f"Protocol {protocol}", ylabel=ylabel)
            ax.grid(axis="y", alpha=.23)
        return fig, axes

    fig, axes = panels("Controlled loss ablation · mean ± sample SD", "Best validation masked RMSE")
    order = ["full", "missing", "Hybrid α=0.5", "Hybrid α=0.8"]
    xs = np.arange(len(order))
    for p, ax in zip(PROTOCOLS, axes):
        for j, a in enumerate(("DAE-02", "DAE-04")):
            values = {objective(r["spec"]): r for r in losses[p][a]}
            ax.errorbar(xs + (j - .5) * .12, [values[x]["mean"] for x in order],
                        yerr=[values[x]["std"] for x in order], fmt="o", capsize=3, color=COLORS[j], label=a)
        ax.set_xticks(xs, order, rotation=15)
        ax.legend(frameon=False)
    save(fig, "loss_ablation")

    fig, axes = panels("Screening at seed 42", "Best validation masked RMSE")
    for p, ax in zip(PROTOCOLS, axes):
        for i, row in enumerate(screening[p], 1):
            ax.scatter(i, row["mean"], color=COLORS[row["spec"]["architecture"] == "DAE-04"],
                       marker="D" if row["spec"] == design["reference"] else "o")
        ax.set_xlabel("Rank among completed screening trials")
        ax.scatter([], [], color=COLORS[0], label="DAE-02")
        ax.scatter([], [], color=COLORS[1], label="DAE-04")
        ax.scatter([], [], color="#444444", marker="D", label="Reference")
        ax.legend(frameon=False)
    save(fig, "screening")

    fig, axes = panels("Multi-seed confirmation", "Best validation masked RMSE")
    for p, ax in zip(PROTOCOLS, axes):
        for i, row in enumerate(conf[p]):
            seeds = list(row["seed_metrics"])
            ax.plot(seeds, list(row["seed_metrics"].values()), "-o", color=COLORS[i],
                    label=f'{i + 1} · {row["spec"]["architecture"]} · {row["configuration"][:6]}')
        ax.set_xlabel("Seed")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "confirmation")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    for i, p in enumerate(PROTOCOLS):
        for j, run in enumerate(selection["selected"][p]["runs"]):
            history = read_rows(root / "histories" / f"{run['trial']}.csv")
            for k, name in enumerate(("train_mse", "validation_rmse")):
                ax = axes[i, k]
                ax.plot([int(r["epoch"]) for r in history], [float(r[name]) for r in history],
                        color=COLORS[j], label=f'Seed {run["seed"]}')
                if k:
                    best = history[run["best_epoch"] - 1]
                    ax.scatter(run["best_epoch"], float(best[name]), color=COLORS[j], s=18)
                ax.set(ylabel=f"Protocol {p}", xlabel="Epoch")
    axes[0, 0].set_title("Training objective")
    axes[0, 1].set_title("Validation masked RMSE")
    axes[0, 1].legend(frameon=False)
    save(fig, "convergence")

    fig, axes = panels("Exp02 DAE-04 and optimized DAE", "Held-out masked RMSE")
    for p, ax in zip(PROTOCOLS, axes):
        old = {r["seed"]: float(r["rmse"]) for r in neural_reference if r["protocol"] == p}
        for r in current:
            if r["protocol"] == p:
                ax.plot(["Exp02 DAE-04", "Optimized DAE"], [old[r["seed"]], float(r["rmse"])],
                        "-o", label=f'Seed {r["seed"]}')
        ax.legend(frameon=False)
    save(fig, "original_optimized")

    comparisons = {"knn": "KNN", "iterative_bayesian": "Iterative Bayes", "iterative_forest": "Forest"}
    fig, axes = panels("Optimized DAE and classical baselines · mean ± sample SD", "Held-out masked RMSE")
    for p, ax in zip(PROTOCOLS, axes):
        groups = [[float(r["rmse"]) for r in classical if r["protocol"] == p and r["model"] == model]
                  for model in comparisons]
        groups += [[float(r["rmse"]) for r in current if r["protocol"] == p]]
        ax.bar([*comparisons.values(), "Optimized DAE"], [np.mean(x) for x in groups],
               color=COLORS, yerr=[np.std(x, ddof=1) for x in groups], capsize=3)
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", rotation=19)
    save(fig, "classical_comparison")

    rows = load_json(root / "corruption_sensitivity.json")
    rates = sorted(selection["corruption_ranking"], key=lambda r: r["spec"]["dynamic_rate"])
    fig, ax = plt.subplots(figsize=(7.8, 4.6), layout="constrained")
    for row in rates:
        dose = row["spec"]["dynamic_rate"]
        effective = np.mean([r["effective_pct"] for r in rows if r["spec"]["dynamic_rate"] == dose])
        ax.errorbar(100 * dose, row["mean"], yerr=row["std"], fmt="o", color=COLORS[0], capsize=4)
        ax.annotate(f'{effective:.1f}% effective', (100 * dose, row["mean"]), xytext=(8, 8),
                    textcoords="offset points", fontsize=9)
    ax.set(xlabel="Additional corruption of available entries (%)", ylabel="Best validation masked RMSE",
           title="Protocol B corruption sensitivity · mean ± sample SD")
    ax.set_xticks([5, 10, 20])
    ax.margins(x=.24)
    ax.grid(alpha=.25)
    save(fig, "corruption_sensitivity")

    fig, axes = panels("Reconstruction accuracy and inference cost", "Held-out masked RMSE")
    for p, ax in zip(PROTOCOLS, axes):
        items = [(title, [r for r in classical if r["protocol"] == p and r["model"] == key], "impute_seconds")
                 for key, title in comparisons.items()]
        items += [("Optimized DAE", [r for r in current if r["protocol"] == p], "test_inference_seconds")]
        for i, (title, records, time) in enumerate(items):
            ax.scatter(1000 * np.mean([float(r[time]) for r in records]),
                       np.mean([float(r["rmse"]) for r in records]), color=COLORS[i], label=title)
        ax.set(xscale="log", xlabel="Mean test transform time (ms, log scale)")
        ax.legend(frameon=False, fontsize=8)
    save(fig, "accuracy_inference")

    descriptive = {}
    for p in PROTOCOLS:
        rows = screening[p]
        groups = {}
        for field in ("dropout", "weight_decay", "hidden"):
            values = sorted({json.dumps(r["spec"][field]) for r in rows})
            groups[field] = {value: {"n": len(matches), "mean_validation_rmse": float(np.mean(matches))}
                             for value in values if (matches := [r["mean"] for r in rows
                                                                if json.dumps(r["spec"][field]) == value])}
        specs = design["by_protocol"][p]["matched_mask_pair"]
        matched = [next((r["mean"] for r in rows if r["spec"] == s), None) for s in specs]
        descriptive[p] = {"marginal_screening": groups,
                          "matched_mask_pair": [{"spec": s, "validation_rmse": rmse}
                                                for s, rmse in zip(specs, matched)]}
    save_json(root / "screening_descriptive.json", descriptive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp03_hyperparameter_tuning"))
    plot_results(parser.parse_args().output)


if __name__ == "__main__":
    main()

