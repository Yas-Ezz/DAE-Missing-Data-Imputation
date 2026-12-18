"""Validation-only staged search followed by a separate frozen holdout phase."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
import csv
from itertools import product
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.models import ARCHITECTURES, count_parameters
from src.training import predict
from src.utils import load_config
from src.evaluation import aggregate_seeds
from src.experiments.exp01_classical_baselines import checkpoint, file_hash, load_json, save_json, write_csv
from src.experiments.exp02_dae_architectures import resources, score_test
from src.experiments.exp03_inputs import load_inputs
from src.experiments.exp03_training import fit, model_for

PROTOCOLS = ("A", "B")
ARCHS = ("DAE-02", "DAE-04")
OBJECTIVES = (("full", None), ("missing", None), ("hybrid", .5), ("hybrid", .8))
DEFAULT_CONFIG = "configs/exp03_hyperparameter_tuning.yaml"


def fingerprint_config(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def make_spec(training, architecture, objective="full", alpha=None):
    return {**training, "architecture": architecture, "objective": objective, "alpha": alpha,
            "activation": "ReLU", "hidden": list(ARCHITECTURES[architecture][1:-1])}


def rank(rows, tolerance=0):
    table = []
    for key in sorted({fingerprint_config(r["spec"]) for r in rows}):
        subset = [r for r in rows if fingerprint_config(r["spec"]) == key]
        table.append({"configuration": key, "spec": subset[0]["spec"],
                      "parameters": subset[0]["parameters"],
                      "seed_metrics": {str(r["seed"]): r["validation_rmse"] for r in subset},
                      "training_seconds": sum(r["training_seconds"] for r in subset),
                      **aggregate_seeds({r["seed"]: r["validation_rmse"] for r in subset})})
    ordered = []
    while table:
        best = min(r["mean"] for r in table)
        tied = [r for r in table if r["mean"] <= best + tolerance]
        chosen = min(tied, key=lambda r: (r["parameters"], r["configuration"]))
        ordered.append(chosen)
        table.remove(chosen)
    return ordered


def search_design(config, training, loss_rankings):
    space = config["space"]
    keys = list(space)
    choices = [dict(zip(keys, values)) for values in product(*(space[k] for k in keys))]
    budget = config["screen_budget_per_protocol"]
    if not 4 <= budget <= len(choices):
        raise ValueError("Screen budget must allow the reference and matched pair")
    screening = {**training, "max_epochs": config["screen_epochs"], "patience": config["screen_patience"]}
    reference = make_spec(screening, "DAE-04")
    plan, complete_space = {}, {}
    for number, protocol in enumerate(PROTOCOLS):
        rng = np.random.default_rng(config["search_seed"] + number)
        losses = {architecture: loss_rankings[protocol][architecture][0]["spec"] for architecture in ARCHS}
        pool = {
            arch: [{**losses[arch], **screening, **choice} for choice in choices] for arch in ARCHS
        }
        # Keep the architecture/objective from the ablation. Include one matched mask pair.
        matched = rng.integers(len(choices)).item()
        shared_loss = losses["DAE-04"]
        candidates = [reference]
        for arch in ARCHS:
            paired = {**shared_loss, "architecture": arch, **screening, **choices[matched]}
            if paired not in candidates:
                candidates.append(paired)
        orders = {arch: iter(rng.permutation(len(choices))) for arch in ARCHS}
        while len(candidates) < budget:
            for arch in ARCHS:
                candidate = pool[arch][next(orders[arch])]
                if candidate not in candidates:
                    candidates.append(candidate)
                if len(candidates) == budget:
                    break
        plan[protocol] = candidates
        complete_space[protocol] = {"winning_losses": losses, "combinations_per_architecture": len(choices),
                                    "matched_mask_pair": candidates[1:3]}
    return {"space": space, "by_protocol": complete_space, "sampled": plan,
            "reference": reference, "screen_seed": 42, "search_seed": config["search_seed"]}


def trial_identity(protocol, seed, spec, run_sha):
    return fingerprint_config({"protocol": protocol, "seed": seed, "spec": spec, "run_sha": run_sha})


def legacy_result(entry, state, spec, path, trial):
    best_epoch = entry["best_epoch"]
    history = state["history"]
    chosen = history[best_epoch - 1]
    if (state["architecture"] != spec["architecture"] or not state["finished"]
            or state["best"]["epoch"] != best_epoch or state["best"]["rmse"] != entry["best_validation_rmse"]
            or chosen["validation_rmse"] != entry["best_validation_rmse"] or len(history) != entry["epochs"]):
        raise ValueError("Incompatible exp02 checkpoint")
    return {"trial": trial, "protocol": entry["protocol"], "seed": entry["seed"], "spec": spec,
            "parameters": entry["parameters"], "best_epoch": best_epoch, "epochs": entry["epochs"],
            "validation_rmse": chosen["validation_rmse"], "validation_mae": chosen["validation_mae"],
            "training_seconds": entry["train_seconds"], "validation_seconds": entry["validation_seconds"],
            "dynamic_pct": entry["dynamic_train_missing_pct"], "effective_pct": entry["combined_train_missing_pct"],
            "stop_reason": entry["stop_reason"], "reused_from": "exp02",
            "checkpoint": str(path), "checkpoint_sha256": file_hash(path), "status": "completed"}


WORKER = None


def configure_worker(exp02, root, run_sha, pilot=None):
    global WORKER
    torch.set_num_threads(1)
    threadpool_limits(1)
    data, cases, _, _ = load_inputs(exp02)
    WORKER = data, cases, root, run_sha, pilot


def run_trial(job):
    data, cases, root, run_sha, pilot = WORKER
    protocol, seed, spec = job
    key = trial_identity(protocol, seed, spec, run_sha)
    record_path = root / "trials" / f"{key}.json"
    model_path = root / "checkpoints" / f"{key}.pt"
    if record_path.exists():
        prior = load_json(record_path)
        if prior["status"] == "completed" and model_path.exists() and file_hash(model_path) == prior["checkpoint_sha256"]:
            return prior
    result = {"trial": key, "protocol": protocol, "seed": seed, "spec": spec}
    try:
        case = cases[protocol, seed]
        train, available = case["train"], case["available"]
        validation = case["scaler"].transform(data.values[case["indices"]["validation"]])
        mask = case["masks"]["validation"]
        if pilot:
            train, available = train[:pilot["train_rows"]], available[:pilot["train_rows"]]
            validation, mask = validation[:pilot["validation_rows"]], mask[:pilot["validation_rows"]]
        state = fit(spec, seed, train, available, validation, mask, model_path, key)
        history = state["history"]
        write_csv(root / "histories" / f"{key}.csv", history)
        best = history[state["best"]["epoch"] - 1]
        if pilot:
            import numpy.testing as npt
            model = model_for(spec)
            model.load_state_dict(state["best"]["weights"])
            restored = predict(model, validation, mask, spec["batch_size"])
            from src.evaluation import reconstruction_errors
            npt.assert_allclose(reconstruction_errors(validation, restored, mask)["rmse"], best["validation_rmse"])
        result.update(status="completed", parameters=count_parameters(model_for(spec)), best_epoch=best["epoch"],
                      epochs=len(history), validation_rmse=best["validation_rmse"], validation_mae=best["validation_mae"],
                      training_seconds=sum(r["train_seconds"] for r in history),
                      validation_seconds=sum(r["validation_seconds"] for r in history),
                      effective_pct=100 * float(np.mean([r["combined_missing_rate"] for r in history])),
                      dynamic_pct=100 * float(np.mean([r["dynamic_rate"] for r in history])),
                      stop_reason=state["stop_reason"], checkpoint=str(model_path),
                      checkpoint_sha256=file_hash(model_path), reused_from=None)
    except (ValueError, RuntimeError, OSError) as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    save_json(record_path, result)
    return result


def phase(root, name, jobs, pool, existing=None):
    existing = existing or {}
    output = [None] * len(jobs)
    pending = {}
    for i, job in enumerate(jobs):
        p, s, spec = job
        old = existing.get((p, s, fingerprint_config(spec)))
        if old:
            output[i] = old
        elif pool is not None:
            pending[pool.submit(run_trial, job)] = i
        else:
            output[i] = run_trial(job)
            print(f"{name}: {i + 1}/{len(jobs)} {output[i]['status']}", flush=True)
    for future in as_completed(pending):
        i = pending[future]
        output[i] = future.result()
        print(f"{name}: {sum(r is not None for r in output)}/{len(jobs)} {output[i]['status']}", flush=True)
    save_json(root / f"{name}.json", output)
    write_csv(root / f"{name}.csv", [{**row, "spec": json.dumps(row["spec"], sort_keys=True)} for row in output])
    return output


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_frozen(data, cases, root, selection, exp02, exp01):
    # Historical test metrics are opened only after the final selection is on disk.
    frozen_path = root / "final_selection.json"
    if load_json(frozen_path) != selection:
        raise ValueError("Frozen selection mismatch")
    selection_sha = file_hash(frozen_path)
    rows = []
    for protocol, selected in selection["selected"].items():
        for run in selected["runs"]:
            seed, spec = run["seed"], run["spec"]
            case = cases[protocol, seed]
            key = f"{protocol}_{seed}"
            path = root / "predictions" / f"{key}.npz"

            def evaluate():
                model_path = Path(run["checkpoint"])
                if file_hash(model_path) != run["checkpoint_sha256"]:
                    raise ValueError("Frozen checkpoint was modified")
                state = torch.load(model_path, weights_only=True, map_location="cpu")
                model = model_for(spec)
                model.load_state_dict(state["best"]["weights"])

                def infer(truth, mask):
                    started = perf_counter()
                    result = predict(model, truth, mask, spec["batch_size"])
                    return result, perf_counter() - started

                meta = case["meta"]
                return {**run, "selection_sha256": selection_sha,
                        "split_sha256": meta["split_hashes"]["test"],
                        "mask_sha256": meta["mask_hashes"]["test"],
                        "training_mask_sha256": case["training_mask_sha256"],
                        **score_test(data, case, infer, path)}

            row = checkpoint(root / "test_runs" / f"{key}.json", evaluate, path)
            if row["selection_sha256"] != selection_sha:
                raise ValueError("Test record belongs to another selection")
            rows.append(row)
    write_csv(root / "metrics_per_seed.csv", [{k: v for k, v in r.items() if k != "per_feature"} for r in rows])
    write_csv(root / "per_feature_metrics.csv", [{"protocol": r["protocol"], "seed": r["seed"], **f}
                                                  for r in rows for f in r["per_feature"]])
    metrics = ("rmse", "mae", "continuous_rmse", "continuous_mae", "categorical_accuracy_all",
               "categorical_accuracy_documented", "ordinal_accuracy_all", "ordinal_accuracy_documented",
               "ordinal_rank_mae", "actual_test_missing_pct")
    times = ("training_seconds", "validation_seconds", "test_inference_seconds")
    for filename, names in (("metrics_summary.csv", metrics), ("runtime_summary.csv", times)):
        groups = []
        for p in PROTOCOLS:
            for name in names:
                scores = {x["seed"]: x[name] for x in rows if x["protocol"] == p and x[name] is not None}
                if scores:
                    groups.append({"protocol": p, "metric": name, **aggregate_seeds(scores)})
        write_csv(root / filename, groups)
    refs = [r for r in read_rows(exp02 / "metrics_per_seed.csv") if r["architecture"] == "DAE-04"]
    refs += [r for r in read_rows(exp01 / "metrics_per_seed.csv")
             if r["model"] in ("knn", "iterative_bayesian", "iterative_forest")]
    paired = []
    for row in rows:
        for ref in refs:
            if (ref["protocol"], int(ref["seed"])) != (row["protocol"], row["seed"]):
                continue
            for key in ("split_sha256", "mask_sha256", "training_mask_sha256"):
                if row[key] != ref[key]:
                    raise ValueError(f"Historical pairing mismatch for {key}")
            paired.append({"protocol": row["protocol"], "seed": row["seed"],
                           "reference": ref.get("architecture") or ref["model"],
                           **{f"{metric}_delta": row[metric] - float(ref[metric]) for metric in ("rmse", "mae")}})
    write_csv(root / "paired_comparisons.csv", paired)
    write_csv(root / "paired_summary.csv", [
        {"protocol": p, "reference": ref, "metric": metric,
         **aggregate_seeds({r["seed"]: r[metric] for r in paired if r["protocol"] == p and r["reference"] == ref})}
        for p in PROTOCOLS for ref in sorted({r["reference"] for r in paired})
        for metric in ("rmse_delta", "mae_delta")])
    return len(rows)


def run_search(config, root, pilot, resume, workers):
    torch.set_num_threads(1)
    threadpool_limits(1)
    exp02 = Path(config["exp02_dir"])
    data, cases, previous, old_selection = load_inputs(exp02)
    training = previous["training"]
    seeds = previous["config"]["seeds"]
    sources = [Path(__file__), Path(__file__).with_name("exp03_inputs.py"),
               Path(__file__).with_name("exp03_training.py")]
    identity = {"config": config, "mode": "pilot" if pilot else "full", "torch": str(torch.__version__),
                "exp02_config_sha256": file_hash(exp02 / "config.json"),
                "exp02_validation_sha256": file_hash(exp02 / "validation_selection.json"),
                "inputs": [case["meta"] for key, case in cases.items() if key[0] == "A"],
                "sources": {f.name: file_hash(f) for f in sources}}
    path = root / "config.json"
    if path.exists():
        if not resume or load_json(path) != identity:
            raise ValueError("Use --resume with identical configuration and sources")
    else:
        save_json(path, identity)
    run_sha = file_hash(path)
    manifest = {"status": "running", "mode": identity["mode"], "run_sha256": run_sha,
                "resources": resources(root), "workers": workers, "stages": {}}

    def progress(stage, rows):
        manifest["stages"][stage] = {"attempts": len(rows),
                                     "completed": sum(r["status"] == "completed" for r in rows),
                                     "failed": sum(r["status"] == "failed" for r in rows)}
        save_json(root / "run_manifest.json", manifest)
        return [r for r in rows if r["status"] == "completed"]

    configure_worker(exp02, root, run_sha, config["pilot"] if pilot else None)
    if pilot:
        specs = [make_spec(training, "DAE-04", objective, alpha) for objective, alpha in OBJECTIVES]
        specs += [{**specs[-1], "activation": act, "hidden": [64, 128, 64], "dropout": .2, "batch_size": 64}
                  for act in ("LeakyReLU", "Tanh")]
        jobs = [(p, 42, {**spec, **{k: config["pilot"][k] for k in ("max_epochs", "patience")}})
                for p in PROTOCOLS for spec in specs]
        rows = phase(root, "pilot", jobs, None)
        progress("pilot", rows)
        manifest.update(status="pilot_completed" if all(r["status"] == "completed" for r in rows) else "pilot_failed",
                        resources_after=resources(root))
        save_json(root / "run_manifest.json", manifest)
        if manifest["status"] != "pilot_completed":
            raise ValueError("Pilot failed")
        return

    previous_sources = {f.name: f for d in (Path(__file__).parent, Path(__file__).parents[1])
                        for f in d.glob("*.py")}
    compatible = (previous["torch"] == str(torch.__version__) and previous["mode"] == "full"
                  and previous["activation"] == {"hidden": "ReLU", "output": "linear"}
                  and previous["optimizer"] == "Adam"
                  and all(file_hash(previous_sources[name]) == digest for name, digest in previous["sources"].items()))
    legacy = {}
    if compatible:
        for entry in old_selection["runs"]:
            p, s, a = (entry[k] for k in ("protocol", "seed", "architecture"))
            if a not in ARCHS:
                continue
            spec = make_spec(training, a)
            model_path = exp02 / "checkpoints" / f"{p}_{s}_{a}.pt"
            case = cases[p, s]
            if (file_hash(model_path) == entry["checkpoint_sha256"]
                    and entry["training_mask_sha256"] == case["training_mask_sha256"]
                    and entry["validation_mask_sha256"] == case["meta"]["mask_hashes"]["validation"]):
                state = torch.load(model_path, weights_only=True, map_location="cpu")
                if state["identity"] == identity["exp02_config_sha256"]:
                    record = legacy_result(entry, state, spec, model_path,
                                           trial_identity(p, s, spec, run_sha))
                    legacy[p, s, fingerprint_config(spec)] = record
    manifest["legacy_reuse"] = {"compatible_sources": compatible, "reused": len(legacy),
                                "reason": "Verified source, settings, dataset inputs and checkpoint" if compatible
                                else "Exp02 training environment or source fingerprint differs"}
    save_json(root / "run_manifest.json", manifest)
    pool = (ProcessPoolExecutor(max_workers=workers, initializer=configure_worker,
                                initargs=(exp02, root, run_sha)) if workers > 1 else None)
    try:
        jobs = [(p, s, make_spec(training, a, loss, alpha))
                for p in PROTOCOLS for a in ARCHS for loss, alpha in OBJECTIVES for s in seeds]
        ablation = progress("loss_ablation", phase(root, "loss_ablation", jobs, pool, legacy))
        loss_rankings = {p: {a: rank([r for r in ablation if r["protocol"] == p and r["spec"]["architecture"] == a])
                             for a in ARCHS} for p in PROTOCOLS}
        if len(ablation) != len(jobs):
            raise ValueError("Loss ablation incomplete")
        save_json(root / "loss_rankings.json", loss_rankings)
        design = search_design(config, training, loss_rankings)
        plan_path = root / "search_plan.json"
        if plan_path.exists() and load_json(plan_path) != design:
            raise ValueError("Search plan changed during resume")
        if not plan_path.exists():
            save_json(plan_path, design)
        jobs = [(p, 42, spec) for p in PROTOCOLS for spec in design["sampled"][p]]
        screened = progress("validation_search", phase(root, "validation_search", jobs, pool))
        screening = {p: rank([r for r in screened if r["protocol"] == p]) for p in PROTOCOLS}
        save_json(root / "screening_rankings.json", screening)
        confirm_specs = {}
        for p in PROTOCOLS:
            if len(screening[p]) < 3:
                raise ValueError("Fewer than three valid screening candidates")
            picked = [r["spec"] for r in screening[p][:3]]
            confirm_specs[p] = picked if design["reference"] in picked else picked + [design["reference"]]
        jobs = [(p, s, spec) for p in PROTOCOLS for spec in confirm_specs[p] for s in seeds]
        confirmed = progress("confirmation", phase(root, "confirmation", jobs, pool))
        if len(confirmed) != len(jobs):
            raise ValueError("Confirmation incomplete")
        rankings = {p: rank([r for r in confirmed if r["protocol"] == p], config["tie_tolerance"]) for p in PROTOCOLS}
        save_json(root / "confirmation_rankings.json", rankings)
        shared = {r["configuration"]: r for r in rankings["B"]}
        common = [{"configuration": a["configuration"], "spec": a["spec"],
                   "A": a["mean"], "B": shared[a["configuration"]]["mean"],
                   "largest_gap_from_protocol_winner": max(a["mean"] - rankings["A"][0]["mean"],
                       shared[a["configuration"]]["mean"] - rankings["B"][0]["mean"])}
                  for a in rankings["A"] if a["configuration"] in shared]
        common.sort(key=lambda r: (r["largest_gap_from_protocol_winner"], r["configuration"]))
        b_base = rankings["B"][0]["spec"]
        jobs = [("B", s, {**b_base, "dynamic_rate": rate}) for rate in config["corruption_rates"] for s in seeds]
        sensitivity = progress("corruption_sensitivity", phase(root, "corruption_sensitivity", jobs, pool))
        if len(sensitivity) != len(jobs):
            raise ValueError("Corruption sensitivity incomplete")
        corruption_rank = rank(sensitivity)
        save_json(root / "corruption_rankings.json", corruption_rank)
        winners = {"A": rankings["A"][0], "B": next(r for r in corruption_rank
                   if r["spec"] == b_base)}
        if corruption_rank[0]["mean"] < winners["B"]["mean"] - config["tie_tolerance"]:
            winners["B"] = corruption_rank[0]
        selection = {"confirmation_rankings": rankings, "corruption_ranking": corruption_rank,
                     "common_confirmed": common, "selected": {},
                     "ranking_rule": "Mean validation RMSE; within tolerance prefer fewer parameters then hash",
                     "corruption_rule": "Change 20% rate only for an improvement greater than tie tolerance"}
        for p in PROTOCOLS:
            records = confirmed if p == "A" else sensitivity
            selection["selected"][p] = {**winners[p], "runs": [
                r for r in records if r["protocol"] == p and r["spec"] == winners[p]["spec"]]}
        frozen = root / "final_selection.json"
        if frozen.exists() and load_json(frozen) != selection:
            raise ValueError("Frozen final selection changed")
        if not frozen.exists():
            save_json(frozen, selection)
        manifest.update(status="test_scoring", selection_sha256=file_hash(frozen))
        save_json(root / "run_manifest.json", manifest)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    count = test_frozen(data, cases, root, selection, exp02, Path(previous["config"]["exp01_dir"]))
    manifest.update(status="completed", test_runs=count, trained_checkpoints=len(list((root / "checkpoints").glob("*.pt"))))
    save_json(root / "run_manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.output or Path(config["output_dir"]) / ("pilot" if args.pilot else "")
    workers = args.workers or config["workers"]
    try:
        run_search(config, root, args.pilot, args.resume, workers)
    except BrokenProcessPool:
        print("Worker pool failed; resuming in the main process", flush=True)
        run_search(config, root, args.pilot, True, 1)


if __name__ == "__main__":
    main()

