"""Render eight publication figures from verified measured results."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.experiments.exp01_classical_baselines import load_json
from src.experiments.exp03_hyperparameter_tuning import read_rows

NEURAL = ("optimized_dae", "remasker")
DATASETS = {"credit_card": "Credit Card", "gas_sensor": "Gas Sensor"}
LABELS = {"optimized_dae": "DAE", "remasker": "ReMasker", "mean": "Mean", "knn": "KNN",
          "iterative_bayesian": "Bayes", "iterative_forest": "Forest"}
CONDITIONS = list(product((20,40), ("MCAR","MAR")))


def render(root):
    if load_json(root / "integrity.json")["verified_predictions"] != 48:
        raise ValueError("Run integrity verification before plotting")
    directory = root / "figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 8, "savefig.dpi": 350, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    summary = {(r["dataset"],r["protocol"],int(r["requested_pct"]),r["mechanism"],r["model"],r["metric"]): r
               for r in read_rows(root/"metrics_summary.csv")}
    timing = {(r["dataset"],r["protocol"],int(r["requested_pct"]),r["mechanism"],r["metric"]): float(r["mean"])
              for r in read_rows(root/"runtime_summary.csv")}
    mechanism = {(r["dataset"],r["protocol"],int(r["requested_pct"]),r["model"],r["metric"]): r
                 for r in read_rows(root/"mechanism_summary.csv")}
    x = np.arange(4)
    xlabels = [f"{m}\n{r}%" for r,m in CONDITIONS]
    colors = ("#406a83","#9d4c34","#7f6b91","#58905a","#727272","#bc8030")

    def save(figure, name):
        for ext in ("png","pdf"):
            figure.savefig(directory/f"{name}.{ext}",bbox_inches="tight")
        plt.close(figure)

    def error_line(ax, xx, group, color, label, marker="o", style="-"):
        means, sd = ([float(r[k]) for r in group] for k in ("mean","std"))
        ax.errorbar(xx,means,yerr=sd,label=label,color=color,fmt=marker+style,capsize=2,ms=4)

    def evaluation(ax,d,p,metric,models=NEURAL):
        for i,model in enumerate(models):
            error_line(ax,x, [summary[d,p,r,m,model,metric] for r,m in CONDITIONS],colors[i],LABELS[model],
                       marker=("o","s","^","D","v","P")[i])
        ax.set(xticks=x,xticklabels=xlabels,ylabel=f"Masked {metric.upper()}",title=f"{DATASETS[d]} | {p}")
        ax.set_ylim(bottom=0)

    for i,d in enumerate(DATASETS,1):
        fig,axes = plt.subplots(1,2,figsize=(7,2.5),layout="constrained")
        for p,ax in zip("AB",axes):
            evaluation(ax,d,p,"rmse")
        axes[0].legend(frameon=False)
        save(fig,f"0{i}_{d}_rmse")
    fig, axes = plt.subplots(2,2,figsize=(7,4.4),layout="constrained")
    for (d,p),ax in zip(product(DATASETS,"AB"),axes.flat):
        evaluation(ax,d,p,"mae")
    axes[0,0].legend(frameon=False)
    save(fig,"03_neural_mae")

    fig,axes = plt.subplots(2,2,figsize=(7,4.3),layout="constrained")
    for (d,metric),ax in zip(product(DATASETS,("rmse","mae")),axes.flat):
        for i,model in enumerate(NEURAL):
            for p,style in zip("AB",("-","--")):
                error_line(ax,[20,40],[mechanism[d,p,r,model,metric+"_delta"] for r in (20,40)],
                           colors[i],f"{LABELS[model]} {p}",style=style)
        ax.axhline(0,color="black",lw=.6)
        ax.set(title=DATASETS[d],ylabel=f"MAR − MCAR {metric.upper()}",xticks=[20,40],xlabel="Target (%)")
    axes[0,0].legend(frameon=False,ncol=2)
    save(fig,"04_mechanism_sensitivity")

    fig,axes = plt.subplots(1,2,figsize=(7,2.5),layout="constrained")
    for d,ax in zip(DATASETS,axes):
        for i,model in enumerate(NEURAL):
            for p,style in zip("AB",("-","--")):
                error_line(ax,x,[summary[d,p,r,m,model,"rmse"] for r,m in CONDITIONS],colors[i],
                           f"{LABELS[model]} {p}",style=style)
        ax.set(title=DATASETS[d],xticks=x,xticklabels=xlabels,ylabel="Masked RMSE")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False,ncol=2)
    save(fig,"05_training_regimes")

    fig,axes = plt.subplots(1,2,figsize=(7,2.6),layout="constrained")
    for d,ax in zip(DATASETS,axes):
        for i,model in enumerate(NEURAL):
            for p,marker in zip("AB",("o","s")):
                times = [1000*timing[d,p,r,m,("dae" if i==0 else "remasker")+"_seconds"] for r,m in CONDITIONS]
                errors = [float(summary[d,p,r,m,model,"rmse"]["mean"]) for r,m in CONDITIONS]
                ax.scatter(times,errors,label=f"{LABELS[model]} {p}",color=colors[i],marker=marker)
        ax.set(title=DATASETS[d],xscale="log",xlabel="CPU inference (ms, log scale)",ylabel="Masked RMSE")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False)
    save(fig,"06_accuracy_and_inference")

    fig,axes = plt.subplots(1,2,figsize=(7,2.5),layout="constrained")
    for ax,metric,title in zip(axes,("parameters","training_seconds"),("Trainable parameters","Training time (s)")):
        for i, model in enumerate(("dae","remasker")):
            data = [timing[d,p,20,"MCAR",f"{model}_{metric}"] for d,p in product(DATASETS,"AB")]
            ax.bar(x+(i-.5)*.35,data,.34,color=colors[i],label=LABELS[NEURAL[i]])
        ax.set(xticks=x,xticklabels=["Credit A","Credit B","Gas A","Gas B"],ylabel=title)
    axes[0].legend(frameon=False)
    save(fig,"07_parameter_and_training_cost")

    fig,axes = plt.subplots(2,2,figsize=(7,4.5),layout="constrained")
    for (d,p),ax in zip(product(DATASETS,"AB"),axes.flat):
        evaluation(ax,d,p,"rmse",tuple(LABELS))
    axes[0,0].legend(frameon=False,ncol=3)
    save(fig,"08_all_models")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    render(parser.parse_args().root)

