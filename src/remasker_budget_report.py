"""Replay validation-only checkpoints and generate the budget sensitivity evidence."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.evaluation import per_feature_errors, preserve_observed, reconstruction_errors
from src.experiments.exp01_classical_baselines import file_hash, load_json, save_json, write_csv
from src.experiments.exp06_mar_evaluation import require, transform_for
from src.experiments.exp07_model import MaskedTable
from src.experiments.exp07_remasker_comparison import predict_standardized
from src.remasker_budget_sensitivity import ROOT, SEED, check_trajectory, historical_files, verified_inputs, weights_hash
from src.training import seed_training


def dae_reference(key, truth, mask, fingerprint):
    if key.startswith("credit_card"):
        path = Path("results/exp03_hyperparameter_tuning/final_selection.json")
        selected = load_json(path)["selected"][key.split("_")[-2]]["runs"]
    else:
        path = Path("results/exp05_cross_dataset/selection.json")
        selected = load_json(path)["checkpoints"]
        selected = [r for r in selected if r["protocol"] == key.split("_")[-2]]
    record = next(r for r in selected if r["seed"] == SEED)
    name = key.rsplit("_",2)[0]
    checkpoint = Path(record["checkpoint"])
    sha = record.get("checkpoint_sha256",record.get("model_sha256"))
    if name == "gas_sensor":
        require(record["validation_mask_sha256"] == fingerprint, "Gas DAE validation mask differs")
    model = transform_for(name, "optimized_dae", dict(record, path=str(checkpoint), sha256=sha))
    output = model(truth, mask)
    values = reconstruction_errors(truth, output, mask)
    np.testing.assert_allclose(values["rmse"], record["validation_rmse"], rtol=1e-7)
    return output, str(path)


def summarize(root):
    cases, metadata, old_spec = verified_inputs()
    require(metadata == load_json(root/"input_fingerprints.json"), "Frozen inputs changed")
    config = load_json(root/"config.json")
    require(config["spec"] == {**old_spec,"epochs":50,"min_epochs":30,"patience":10},
            "Unexpected diagnostic configuration")
    manifest = load_json(root/"run_manifest.json")
    require(set(manifest) == set(cases) and all(r["status"] == "completed" for r in manifest.values()),
            "Diagnostic training is unfinished")
    references, rows, features, residuals, runtime, schedules, verified = [], [], [], [], [], [], {}
    for key, (data, case, old_record, old) in cases.items():
        row = manifest[key]
        latest_path = root/"checkpoints"/"latest"/f"{key}.pt"
        best_path = root/"checkpoints"/"best"/f"{key}.pt"
        require(file_hash(latest_path) == row["latest_sha256"] and file_hash(best_path) == row["best_sha256"],
                "Diagnostic checkpoint fingerprint changed")
        latest = torch.load(latest_path,weights_only=True,map_location="cpu")
        best = torch.load(best_path,weights_only=True,map_location="cpu")
        history = latest["history"]
        checks = check_trajectory(history, old["history"])
        require(len(checks)==25 and row["epoch_five_weights_sha256"] == weights_hash(old["model"]),
                "Did not reproduce five historical epochs")
        require([h["epoch"] for h in history] == list(range(1,len(history)+1))
                and len(history) == row["epochs"] and 30 <= len(history) <= 50 and latest["finished"],
                "Epoch accounting differs")
        np.testing.assert_array_equal(latest["low"],old["low"])
        np.testing.assert_array_equal(latest["scale"],old["scale"])
        require(latest["training_mask_sha256"] == metadata[key]["training_mask_sha256"]
                and latest["validation_mask_sha256"] == metadata[key]["validation_mask_sha256"],
                "Diagnostic checkpoint mask differs")
        chosen = min(history, key=lambda r: (r["validation_rmse"],r["epoch"]))
        require(chosen["epoch"] == row["best_epoch"] == best["epoch"]
                and chosen["validation_rmse"] == best["rmse"] == row["best_rmse"]
                and best["identity"] == latest["identity"]
                and weights_hash(best["weights"]) == weights_hash(latest["best"]["weights"]),
                "Best checkpoint no longer matches validation minimum")
        for h in history[:-1]:
            epoch = h["epoch"]
            best_so_far = min(history[:epoch],key=lambda v:v["validation_rmse"])["epoch"]
            require(epoch < 30 or epoch-best_so_far < 10, "Training should have stopped sooner")
        require(len(history)==50 or len(history)-chosen["epoch"]>=10, "Training stopped before patience elapsed")

        val = data.values[case["indices"]["validation"]]
        mask = case["masks"]["validation"]
        truth = case["scaler"].transform(val)
        low, scale = np.asarray(old["low"]), np.asarray(old["scale"])
        train = np.where(case["available"], data.values[case["indices"]["train"]], np.nan)
        seed_training(SEED)
        model = MaskedTable(len(data.names),**old_spec["architecture"])
        require(weights_hash(model.state_dict()) == metadata[key]["initial_weights_sha256"],
                "Seeded initialization changed")

        def predict():
            return predict_standardized(model,val,mask,case["scaler"],low,scale,old_spec["batch"])

        predictions = {label: (0, case["scaler"].transform(np.broadcast_to(function(train,axis=0),val.shape).copy()),
                              "originally available training cells")
                       for label,function in (("training_mean",np.nanmean),("training_median",np.nanmedian))}
        predictions["untrained"] = (0,predict(),"seeded initialization")
        for label, checkpoint, weights, epoch in (
                ("original_best",old_record["path"],old["best"]["weights"],old_record["best_epoch"]),
                ("epoch_five",old_record["path"],old["model"],5),
                ("extended_best",str(best_path),best["weights"],best["epoch"]),
                ("extended_latest",str(latest_path),latest["model"],len(history))):
            model.load_state_dict(weights)
            predictions[label] = (epoch,predict(),checkpoint)
        output, origin = dae_reference(key, truth, mask, metadata[key]["validation_mask_sha256"])
        predictions["optimized_dae"] = (None,output,origin)
        missing = mask==0
        outside = (val < low) | (val > low+scale)
        outliers = (np.abs(truth)>10) & missing
        for label,(epoch,estimate,source) in predictions.items():
            require(np.isfinite(estimate).all(),"Nonfinite validation prediction")
            estimate = preserve_observed(truth,estimate,mask)
            np.testing.assert_array_equal(estimate[~missing],truth[~missing])
            scores = reconstruction_errors(truth,estimate,mask)
            expected = {"extended_best":chosen,"extended_latest":history[-1],"original_best":old_record,
                        "epoch_five":old["history"][-1]}.get(label)
            if expected is not None:
                np.testing.assert_allclose([scores["rmse"],scores["mae"]],
                                           [expected["validation_rmse"],expected["validation_mae"]],rtol=1e-7)
            base = {"case":key,"predictor":label,"epoch":epoch,"source":source}
            references.append({**base,**scores})
            delta = estimate-truth
            absolute = np.abs(delta[missing])
            squared = absolute**2
            total = squared.sum()
            count = max(1,int(np.ceil(.01*len(absolute))))
            per_feature = (delta**2 * missing).sum(axis=0)
            top = np.argsort(per_feature)[::-1][:3]
            residuals.append({**base,**{f"absolute_q{q}":float(np.percentile(absolute,q)) for q in (50,90,95,99)},
                              "top_1pct_sse_share":float(np.sort(squared)[-count:].sum()/total),
                              "outside_training_range_cells": int((outside&missing).sum()),
                              "outside_training_range_sse_share":float((delta[outside&missing]**2).sum()/total),
                              "extreme_abs_truth_gt_10_cells":int(outliers.sum()),
                              "extreme_truth_sse_share":float((delta[outliers]**2).sum()/total),
                              "top_three_features":";".join(data.names[i] for i in top),
                              "top_three_features_sse_share":float(per_feature[top].sum()/total)})
            for position,r in enumerate(per_feature_errors(truth,estimate,mask)):
                features.append({**base,"feature":data.names[position],**r,"sse":float(per_feature[position]),
                                 "sse_share":float(per_feature[position]/total),
                                 "training_range_in_standard_units":float(scale[position]/case["scaler"].scale_[position])})
        elapsed = 0.
        for epoch in history:
            elapsed += epoch["train_seconds"]
            rows.append({"case":key,**epoch,"cumulative_training_seconds":elapsed})
        for epoch in config["schedule"]:
            if epoch <=len(history):
                schedules.append({"case":key,"status":"measured",**history[epoch-1]})
            else:
                schedules.append({"case":key,"status":"not reached","epoch":epoch})
        runtime.append({"case":key,"epochs":len(history),"best_epoch":best["epoch"],"stop_reason":row["stop_reason"],
                        "training_seconds":elapsed,"validation_seconds":sum(r["validation_seconds"] for r in history),
                        "process_peak_working_set_bytes":max(r["peak_bytes"] for r in history)})
        verified[key] = {"first_five_comparisons":len(checks),"max_trajectory_difference":max(r["absolute_difference"] for r in checks),
                         "epoch_five_weights_identical":True,"deterministic_initialization_verified":True,
                         "checkpoint_predictions_replayed":4,"masked_validation_cells":int(missing.sum())}
    previous = load_json(root/"historical_sha256_before.json")
    current = historical_files()
    require(previous == current,"A historical experiment artifact changed")
    for filename,data in (("validation_metrics",rows),("baseline_references",references),("scheduled_epochs",schedules),
                          ("per_feature_validation",features),("residual_analysis",residuals),("runtime_summary",runtime)):
        write_csv(root/f"{filename}.csv",data)
    save_json(root/"integrity.json",{"validation_only":True,"runs":verified,"historical_artifacts_unchanged":len(previous)})
    figures(root,rows,references)
    write_summary(root,schedules,references,residuals,runtime)


def write_summary(root, schedules, references, residuals, runtime):
    refs = {(r["case"],r["predictor"]):r for r in references}
    tails = {(r["case"],r["predictor"]):r for r in residuals}
    cells = {(r["case"],r["epoch"]):r for r in schedules}
    epochs = sorted({r["epoch"] for r in schedules})
    def metric(r, prefix=""):
        return f"{r[prefix+'rmse']:.4f} / {r[prefix+'mae']:.4f}"

    lines = ["# Measured seed-42 validation results", "", "Cells report masked RMSE / MAE. All cases use 20% MCAR validation.", "",
             "| Case | " + " | ".join(map(str,epochs)) + " |",
             "|---|" + "---:|"*len(epochs)]
    for r in runtime:
        key = r["case"]
        items = [metric(cell,"validation_") if cell["status"]=="measured" else "Not reached"
                 for epoch in epochs if (cell:=cells[key,epoch])]
        lines.append("| " + " | ".join([key,*items]) + " |")
    lines += ["", "## Reference comparisons", "",
              "The percentage reductions compare the extended checkpoint with the original best within five epochs. "
              "Both checkpoints were selected by validation RMSE.", "",
              "| Case | Mean | Median | Untrained | Epoch 5 | Original best | Extended best | DAE | RMSE / MAE reduction |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runtime:
        key = r["case"]
        labels = ("training_mean","training_median","untrained","epoch_five","original_best","extended_best","optimized_dae")
        values = [metric(refs[key,label]) for label in labels]
        original, extended = (refs[key,label] for label in ("original_best","extended_best"))
        reductions = [100*(original[m]-extended[m])/original[m] for m in ("rmse","mae")]
        lines.append(f"| {key} | " + " | ".join(values) + f" | {reductions[0]:.1f}% / {reductions[1]:.1f}% |")
    lines += ["", "## Runtime and residuals", "",
              "| Case | Epochs | Best epoch | Stop | Training s | Validation s | Peak MB | Top-three feature SSE share, original → extended |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in runtime:
        key = r["case"]
        old,new = (tails[key,label]["top_three_features_sse_share"] for label in ("original_best","extended_best"))
        lines.append(f"| {key} | {r['epochs']} | {r['best_epoch']} | {r['stop_reason']} | {r['training_seconds']:.1f} | "
                     f"{r['validation_seconds']:.1f} | {r['process_peak_working_set_bytes']/1e6:.1f} | {old:.1%} → {new:.1%} |")
    (root/"measured_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def figures(root, rows, references):
    folder = root/"figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"savefig.dpi":350,
                         "axes.spines.top":False,"axes.spines.right":False})
    cases = list(dict.fromkeys(r["case"] for r in rows))
    labels = {"credit_card":"Credit Card","gas_sensor":"Gas Sensor"}

    def title(case):
        dataset, protocol, _ = case.rsplit("_",2)
        return f"{labels[dataset]} | Protocol {protocol}"

    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(folder/f"{name}.{ext}",bbox_inches="tight")
        plt.close(fig)

    for xcol,xlabel,name in (("epoch","Epoch","01_validation_over_epochs"),
                            ("cumulative_training_seconds","Cumulative training (s)","03_validation_over_time")):
        fig,axes = plt.subplots(2,2,figsize=(6.9,4.5),layout="constrained")
        for case,ax in zip(cases,axes.flat):
            points = [r for r in rows if r["case"]==case]
            ax.plot([r[xcol] for r in points],[r["validation_rmse"] for r in points],color="#146481")
            best = min(points,key=lambda r:r["validation_rmse"])
            ax.scatter(best[xcol],best["validation_rmse"],color="#a44730",marker="D",s=16,label="Selected minimum")
            if xcol=="epoch":
                ax.axvline(5,color="#666666",ls=":",lw=1)
            ax.set(title=title(case),xlabel=xlabel,ylabel="Masked validation RMSE",ylim=(0,None))
        axes[0,0].legend(frameon=False)
        save(fig,name)

    fig,axes = plt.subplots(2,2,figsize=(6.9,4.5),layout="constrained")
    order = ("training_mean","training_median","optimized_dae","epoch_five","original_best","extended_best")
    for case,ax in zip(cases,axes.flat):
        data = {r["predictor"]:r["rmse"] for r in references if r["case"]==case}
        ax.bar(range(6),[data[m] for m in order],color=["#666666"]*2+["#477045"]+["#a44730"]*2+["#146481"])
        ax.set(xticks=range(6),xticklabels=["Mean","Median","DAE","Epoch 5","Best ≤5","Extended"],
               title=title(case),ylabel="Masked validation RMSE",ylim=(0,None))
    save(fig,"02_budget_and_references")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        summarize(parser.parse_args().output)

