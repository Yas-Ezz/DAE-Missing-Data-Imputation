"""Build traceable audit tables and matching publication figure candidates."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.experiments.exp01_classical_baselines import file_hash, load_json, write_csv
from src.experiments.exp04_analysis import group_summary

ROOT = Path("results")
OUT = ROOT / "research_summary"
EXPS = {p.name[:5]: p for p in sorted(ROOT.glob("exp0[1-7]_*"))}
MODELS = {"optimized_dae": "DAE", "iterative_forest": "Iterative forest", "knn": "KNN",
          "iterative_bayesian": "Iterative Bayes", "mean": "Mean"}
COLORS = dict(zip(MODELS, ("#146481", "#a44730", "#81569a", "#477045", "#666666")))
MARKERS = dict(zip(MODELS, ("o","s","^","D","v")))


def source(exp, filename):
    return EXPS[exp] / filename


def cite(path):
    return path.as_posix()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def traced(path, condition=lambda row: True, statistics="seed arithmetic mean and sample SD", phase="test"):
    return [{**r, "phase": phase, "aggregation": statistics,
             "source_path": cite(path), "source_line": i}
            for i,r in enumerate(read(path),2) if condition(r)]


def losses():
    path = source("exp03","loss_ablation.csv")
    records = []
    for row in read(path):
        spec = json.loads(row["spec"])
        records.append(dict(protocol=row["protocol"], seed=int(row["seed"]),
                            architecture=spec["architecture"], objective=spec["objective"],
                            alpha="" if spec["alpha"] is None else str(spec["alpha"]),
                            validation_rmse=float(row["validation_rmse"]), validation_mae=float(row["validation_mae"])))
    return [{**r, "phase":"validation", "aggregation":"seed arithmetic mean and sample SD",
             "source_path":cite(path), "source_row_key":"protocol + architecture + objective + alpha"}
            for r in group_summary(records,("protocol","architecture","objective","alpha"),("validation_rmse","validation_mae"))]


def architecture():
    rows = [{"stage":"archived prototype", "protocol":"historical exploratory", "seed":"split 42 only",
             "hidden":[30,37,44,37,30], "mask_input":False, "objective":"full MSE",
             "activation":"BatchNorm + Tanh", "learning_rate":.001, "batch_size":64,
             "max_epochs":50, "dynamic_rate":.2, "source_path":"notebooks/archive/DAE_research.ipynb",
             "settings_source":"documentation/project_audit.md"}]
    path = source("exp02","validation_selection.json")
    config = load_json(source("exp02","config.json"))["config"]
    from src.models import ARCHITECTURES
    for r in load_json(path)["runs"]:
        model = ARCHITECTURES[r["architecture"]]
        if r["architecture"] == "DAE-04":
            rows.append({"stage":"exp02 DAE-04", "protocol":r["protocol"], "seed":r["seed"],
                         "hidden":list(model[1:-1]), "parameters":r["parameters"], "mask_input":model[0] == 2 * model[-1],
                         "objective":"full available MSE", "activation":"ReLU", **config["training"],
                         "source_path":cite(path), "settings_source":cite(source("exp02","config.json"))})
    path = source("exp03","final_selection.json")
    for p, r in load_json(path)["selected"].items():
        rows.append({"stage":"exp03 optimized", "protocol":p, "seed":"all", "parameters":r["parameters"],
                     "mask_input":True, **r["spec"], "source_path":cite(path)})
    return rows


def make_tables():
    dataset_rows = []
    path = source("exp01","run_manifest.json")
    for r in load_json(path)["partitions"]:
        dataset_rows.append(dict(dataset="Credit Card", strategy="group-safe random",rows=30000,features=23,seed=r["seed"],
                                 quantitative=14,categorical=3,ordinal=6,exact_duplicate_extra_rows=56,
                                 **r["sizes"], source_path=cite(path),
                                 characteristics_source="results/foundation_real_data/verification.json"))
    path = source("exp05","split_manifest.json")
    for r in load_json(path):
        if r["protocol"]=="A":
            dataset_rows.append(dict(dataset="Gas Sensor",strategy=r["strategy"],rows=13910,features=128,
                                     quantitative=128,categorical=0,ordinal=0,exact_duplicate_extra_rows=0,
                                     seed=r["seed"], **r["sizes"], source_path=cite(path),
                                     characteristics_source=cite(source("exp05","dataset_metadata.json"))))
    metrics = lambda r: r["metric"] in ("rmse","mae")
    gas = lambda r: metrics(r) and r["dataset"].lower().replace("_"," ")=="gas sensor"
    b = architecture()
    credit = traced(source("exp04","metrics_summary.csv"),metrics)
    for row in credit:
        row["prediction_origin"] = "exp01/03 reused reference" if row["requested_pct"]=="20" else "exp04 new"
    remasker = traced(source("exp07","metrics_summary.csv"),metrics)
    for row in remasker:
        row["prediction_origin"] = "exp07 new" if row["model"]=="remasker" else "exp06 reused reference"
    return {
        "A_datasets": dataset_rows,
        "B_credit_dae_architectures":b,
        "C_loss_ablation":losses(),
        "D_credit_mcar":credit,
        "E_gas_mcar":traced(source("exp05","metrics_summary.csv"), lambda r: gas(r) and r["strategy"]=="random"),
        "F_forest_robustness":traced(source("exp05","cross_dataset_relative.csv"),lambda r:r["baseline"]=="iterative_forest",
                                    "dataset columns are mean and sample SD of seed ratios; final column subtracts means"),
        "G_gas_chronological":traced(source("exp05","metrics_summary.csv"),lambda r:gas(r) and r["strategy"]=="chronological"),
        "H_matched_mechanisms":traced(source("exp06","metrics_summary.csv"),metrics),
        "I_remasker_comparison":remasker+
             traced(source("exp07","paired_summary.csv"),statistics="seed paired difference or relative change, see metric"),
        "J_inference_timing":traced(source("exp04","runtime_summary.csv"),lambda r:r["metric"]=="inference_median_seconds",
                                    "seed mean and sample SD of within-seed timed-transform median")+
             traced(source("exp05","runtime_summary.csv"),lambda r:r["metric"]=="inference_median_seconds" and r["dataset"]=="Gas Sensor",
                    "seed mean and sample SD of within-seed timed-transform median")+
             traced(source("exp07","runtime_summary.csv"),lambda r:r["metric"] in ("remasker_seconds","dae_seconds","remasker_to_dae_ratio"),
                    "seed mean and sample SD of paired within-seed timing medians or ratios"),
        "K_residual_distributions":traced(source("exp04","residual_quantiles_summary.csv"))+
             traced(source("exp04","residual_tail_summary.csv"))+
             traced(source("exp06","gas_residual_diagnostics.csv"),statistics="per seed masked residual statistics")+
             traced(source("exp07","residual_diagnostics.csv"),statistics="per seed masked residual statistics"),
        "L_model_budgets":traced(source("exp02","validation_results.csv"),statistics="per seed realized budget",phase="validation")+
             traced(source("exp03","confirmation.csv"),statistics="per seed realized budget",phase="validation")+
             traced(source("exp05","validation_architectures.csv"),statistics="per seed realized budget",phase="validation")+
             traced(source("exp07","validation.csv"),statistics="per seed realized budget",phase="validation"),
    }


def figures(tables):
    dest = OUT / "figures"
    dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"savefig.dpi":350,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(dest/f"{name}.{ext}",bbox_inches="tight")
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout="constrained",sharey=True)
    order=[("full",""),("missing",""),("hybrid","0.5"),("hybrid","0.8")]
    for p,ax in zip("AB",axes):
        for a,color,marker in (("DAE-02","#a44730","s"),("DAE-04","#146481","o")):
            rows=[next(r for r in tables["C_loss_ablation"] if
                       (r["protocol"],r["architecture"],r["objective"],r["alpha"],r["metric"])==(p,a,obj,alpha,"validation_rmse"))
                  for obj,alpha in order]
            ax.errorbar(range(4),[r["mean"] for r in rows],yerr=[r["std"] for r in rows],
                        color=color,marker=marker,capsize=2,label=a)
        ax.set(title=f"Protocol {p}",xticks=range(4),xticklabels=["Full","Missing","Hybrid .5","Hybrid .8"],ylim=(0,None))
    axes[0].set_ylabel("Validation masked RMSE")
    axes[0].legend(frameon=False)
    save(fig,"01_loss_ablation")

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout="constrained",sharey=True)
    for p,ax in zip("AB",axes):
        for m in MODELS:
            rows=[r for r in tables["D_credit_mcar"] if (r["model"],r["protocol"],r["metric"])==(m,p,"rmse")]
            rows.sort(key=lambda r:int(r["requested_pct"]))
            ax.errorbar([int(r["requested_pct"]) for r in rows],[float(r["mean"]) for r in rows],
                        yerr=[float(r["std"]) for r in rows],label=MODELS[m],color=COLORS[m],marker=MARKERS[m],capsize=2)
        ax.set(title=f"Protocol {p}",xlabel="MCAR target (%)",ylim=(0,None))
    axes[0].set_ylabel("Credit Card test RMSE")
    axes[0].legend(frameon=False,fontsize=7,ncol=2)
    save(fig,"02_credit_mcar_robustness")

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout="constrained",sharey=True)
    for p,ax in zip("AB",axes):
        data=[r for r in tables["F_forest_robustness"] if r["protocol"]==p and r["error"]=="rmse"]
        for dataset,color,marker in (("credit","#146481","o"),("gas","#81569a","^")):
            ax.errorbar([int(r["requested_pct"]) for r in data], [float(r[f"{dataset}_relative_mean_pct"]) for r in data],
                        yerr=[float(r[f"{dataset}_relative_std_pct"]) for r in data], color=color,
                        marker=marker,label={"credit":"Credit Card","gas":"Gas Sensor"}[dataset],capsize=2)
        ax.axhline(0,color="black",lw=.7)
        ax.set(title=f"Protocol {p}",xlabel="MCAR target (%)")
    axes[0].set_ylabel("DAE vs. forest RMSE gain (%)")
    axes[0].legend(frameon=False)
    save(fig,"03_cross_dataset_forest")

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout="constrained")
    src=source("exp06","paired_mechanism_summary.csv")
    for d,ax in zip(("credit_card","gas_sensor"),axes):
        for m in MODELS:
            rows=[r for r in read(src) if (r["dataset"],r["model"],r["requested_pct"],r["metric"])==(d,m,"20","rmse_delta")]
            ax.errorbar([0,1],[float(r["mean"]) for r in rows],yerr=[float(r["std"]) for r in rows],
                        label=MODELS[m],color=COLORS[m],marker=MARKERS[m],capsize=2,ls="none")
        ax.axhline(0,color="black",lw=.7)
        ax.set(title=d.replace("_"," ").title(),xticks=[0,1],xticklabels=["Protocol A","Protocol B"])
    axes[0].set_ylabel("MAR − matched MCAR RMSE")
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,"04_matched_mechanisms")

    fig,axes=plt.subplots(1,2,figsize=(6.9,2.55),layout="constrained")
    for key,ax in zip(("D_credit_mcar","E_gas_mcar"),axes):
        file=source("exp04" if key.startswith("D") else "exp05","runtime_summary.csv")
        for m in MODELS:
            metric=next(r for r in tables[key] if (r["protocol"],r["requested_pct"],r["metric"],r["model"])==("A","20","rmse",m))
            time=next(r for r in read(file) if (r["protocol"],r["requested_pct"],r["metric"],r["model"])==
                      ("A","20","inference_median_seconds",m) and (key.startswith("D") or (r["dataset"]=="Gas Sensor" and r["strategy"]=="random")))
            ax.errorbar(1000*float(time["mean"]),float(metric["mean"]),yerr=float(metric["std"]),label=MODELS[m],
                        color=COLORS[m],marker=MARKERS[m],capsize=2,ls="none")
        ax.set(xscale="log",title="Credit Card" if key.startswith("D") else "Gas Sensor",
               xlabel="Inference (ms, log scale)",ylim=(0,None))
    axes[0].set_ylabel("Test masked RMSE")
    axes[0].legend(frameon=False,fontsize=7)
    save(fig,"05_accuracy_and_inference")


def deliver():
    tables = make_tables()
    for name, rows in tables.items():
        if not rows:
            raise ValueError(f"Empty master table {name}")
        write_csv(OUT/"tables"/f"{name}.csv", rows)
    paths = {name: sorted({r[field] for r in rows for field in
                           ("source_path", "settings_source", "characteristics_source") if field in r})
             for name, rows in tables.items()}
    paths["Figure 04 paired mechanism"] = [cite(source("exp06", "paired_mechanism_summary.csv"))]
    write_csv(OUT/"source_mapping.csv", [{"table":name,"source_path":path,"source_sha256":file_hash(Path(path))}
                                          for name,sources in paths.items() for path in sources])
    figures(tables)


if __name__ == "__main__":
    deliver()


