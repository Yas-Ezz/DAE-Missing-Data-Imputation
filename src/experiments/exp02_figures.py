"""Generate figures and validation ablations using completed saved measurements."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation import aggregate_seeds
from src.experiments.exp01_classical_baselines import load_json, write_csv
from src.experiments.exp01_figures import read_rows

COLORS = ["#17677d", "#a54826", "#597c3d", "#7954a1"]
PROTOCOLS = ("A", "B")
ARCHITECTURES = ("DAE-01", "DAE-02", "DAE-03", "DAE-04")


def generate(root):
    manifest = load_json(root / "run_manifest.json")
    if manifest["status"] != "completed":
        raise ValueError("Exp02 figures require a completed full run")
    identity = load_json(root / "config.json")
    selection = load_json(root / "validation_selection.json")
    rows = read_rows(root / "metrics_per_seed.csv")
    classical = read_rows(Path(identity["config"]["exp01_dir"]) / "metrics_per_seed.csv")
    if len(rows) != manifest["expected_training"]:
        raise ValueError("Exp02 test summary is incomplete")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    figure_dir = root / "figures"
    figure_dir.mkdir(exist_ok=True)

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(figure_dir / f"{name}.{extension}", dpi=240, bbox_inches="tight")
        plt.close(fig)

    def two_panels(**kwargs):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained", **kwargs)
        for protocol, ax in zip(PROTOCOLS, axes):
            ax.set_title(f"Protocol {protocol}")
            ax.grid(axis="y", alpha=0.25)
        return fig, axes

    seed = identity["config"]["seeds"][0]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True)
    for i, protocol in enumerate(PROTOCOLS):
        for color, architecture in zip(COLORS, ARCHITECTURES):
            history = read_rows(root / "histories" / f"{protocol}_{seed}_{architecture}.csv")
            for j, metric in enumerate(("train_mse", "validation_rmse")):
                axes[i, j].plot([int(r["epoch"]) for r in history], [float(r[metric]) for r in history],
                                color=color, label=architecture)
        axes[i, 0].set_ylabel(f"Protocol {protocol}")
    axes[0, 0].set_title("Training MSE on eligible targets")
    axes[0, 1].set_title("Validation masked RMSE")
    axes[0, 1].legend(frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.suptitle(f"Convergence histories for seed {seed}")
    save(fig, "convergence")

    def bars(ax, groups, ylabel):
        summaries = [aggregate_seeds(group) for group in groups.values()]
        ax.bar(list(groups), [s["mean"] for s in summaries], color=COLORS[0],
               yerr=[s["std"] for s in summaries], capsize=3)
        ax.set(ylabel=ylabel, ylim=(0, None))

    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        bars(ax, {a: {r["seed"]: r["best_validation_rmse"] for r in selection["runs"]
                      if (r["protocol"], r["architecture"]) == (protocol, a)}
                  for a in ARCHITECTURES}, "Best validation masked RMSE")
    save(fig, "validation_architectures")

    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        bars(ax, {a: {r["seed"]: float(r["rmse"]) for r in rows
                      if (r["protocol"], r["architecture"]) == (protocol, a)}
                  for a in ARCHITECTURES}, "Held-out masked RMSE")
    save(fig, "test_architectures")

    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        best = selection["ranking"][protocol][0]["architecture"]
        groups = {name: {r["seed"]: float(r["rmse"]) for r in classical
                         if (r["protocol"], r["model"]) == (protocol, model)}
                  for model, name in (("mean", "Mean"), ("knn", "KNN"),
                                      ("iterative_bayesian", "Bayes"), ("iterative_forest", "Forest"))}
        groups[best] = {r["seed"]: float(r["rmse"]) for r in rows
                        if (r["protocol"], r["architecture"]) == (protocol, best)}
        bars(ax, groups, "Held-out masked RMSE")
    fig.suptitle("Classical baselines and the validation-ranked DAE")
    save(fig, "classical_comparison")

    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        for color, a in zip(COLORS, ARCHITECTURES):
            group = [r for r in rows if (r["protocol"], r["architecture"]) == (protocol, a)]
            ax.scatter(int(group[0]["parameters"]), np.mean([float(r["best_validation_rmse"]) for r in group]),
                       color=color, label=a)
        ax.set(xlabel="Trainable parameters", ylabel="Best validation masked RMSE")
    axes[1].legend(frameon=False)
    save(fig, "accuracy_parameters")

    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        for color, a in zip(COLORS, ARCHITECTURES):
            group = [r for r in rows if (r["protocol"], r["architecture"]) == (protocol, a)]
            ax.scatter(np.mean([float(r["train_seconds"]) for r in group]),
                       np.mean([1000 * float(r["test_inference_seconds"]) for r in group]),
                       color=color, label=a)
        ax.set(xlabel="Training time (s)", ylabel="Test inference time (ms)")
    axes[1].legend(frameon=False)
    save(fig, "training_inference_time")

    comparisons = (("DAE-01", "DAE-02"), ("DAE-03", "DAE-04"),
                   ("DAE-01", "DAE-03"), ("DAE-02", "DAE-04"))
    value = {(r["protocol"], r["seed"], r["architecture"]): r["best_validation_rmse"]
             for r in selection["runs"]}
    ablation = []
    fig, axes = two_panels(sharey=True)
    for protocol, ax in zip(PROTOCOLS, axes):
        for i, (left, right) in enumerate(comparisons):
            deltas = {seed: value[protocol, seed, right] - value[protocol, seed, left]
                      for seed in identity["config"]["seeds"]}
            stats = aggregate_seeds(deltas)
            ax.errorbar(i, stats["mean"], yerr=stats["std"], fmt="o", capsize=4, color=COLORS[i])
            ablation.append({"protocol": protocol, "reference": left, "comparison": right,
                             **stats, "seeds_improved": sum(delta < 0 for delta in deltas.values())})
        ax.axhline(0, linewidth=1, color="#444444")
        ax.set_xticks(range(len(comparisons)), [f"{b[-2:]} minus {a[-2:]}" for a, b in comparisons], rotation=25)
        ax.set_ylabel("Paired validation RMSE difference")
    fig.suptitle("Width and mask-input comparisons")
    write_csv(root / "validation_ablation.csv", ablation)
    save(fig, "mask_width_ablation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/exp02_dae_architectures"))
    args = parser.parse_args()
    generate(args.output)


if __name__ == "__main__":
    main()

