"""Run Credit Card baselines with paired holdouts and resumable checkpoints."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import psutil
import sklearn
from threadpoolctl import threadpool_limits

from src.baselines import build_imputer, fit_imputer
from src.data_loader import load_dataset
from src.evaluation import aggregate_seeds, missingness_percentage, preserve_observed, record_time
from src.experiments.exp01_scoring import codebooks, score_predictions
from src.masking import mcar_mask
from src.preprocessing import SPLITS, group_split, scale_available_training
from src.utils import load_config

PROTOCOLS = ("A", "B")
MODELS = {
    "mean": "Mean", "knn": "KNN", "iterative_bayesian": "Iterative Bayes",
    "iterative_forest": "Iterative forest",
}


def fingerprint(array):
    array = np.ascontiguousarray(array)
    header = json.dumps([array.dtype.str, array.shape]).encode()
    return hashlib.sha256(header + array.tobytes()).hexdigest()


def atomic_save(path, write, *, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="wb" if binary else "w", delete=False, dir=path.parent,
                                **({} if binary else {"encoding": "utf-8", "newline": ""})) as handle:
            temporary = Path(handle.name)
            write(handle)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_json(path, payload):
    atomic_save(path, lambda handle: json.dump(payload, handle, indent=2, allow_nan=False))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_npz(path, **arrays):
    atomic_save(path, lambda handle: np.savez_compressed(handle, **arrays), binary=True)


def checkpoint(path, compute, artifact=None):
    """Commit a completed run after its associated artifact has been written."""
    if path.is_file():
        result = load_json(path)
        if artifact is None or (artifact.is_file() and result["artifact_sha256"] == file_hash(artifact)):
            return result
        print(f"Recomputing {path.stem}: prediction artifact missing or changed", flush=True)
    result = compute()
    if artifact is not None:
        result["artifact_sha256"] = file_hash(artifact)
    save_json(path, result)
    return result


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    atomic_save(path, write)


def partitions(data, config, seed, root, pilot):
    indices = group_split(data, seed, config["ratios"])
    if pilot:
        indices = {name: indices[name][:size] for name, size in config["pilot"].items()}
    clean = {name: data[rows] for name, rows in indices.items()}
    masks = {name: mcar_mask(part.shape, config["rate"], np.random.SeedSequence([seed, 101, SPLITS.index(name)]))
             for name, part in clean.items()}
    split_hashes = {name: fingerprint(rows.astype("<i8")) for name, rows in indices.items()}
    mask_hashes = {name: fingerprint(mask) for name, mask in masks.items()}
    metadata = {
        "seed": seed, "sizes": {name: len(rows) for name, rows in indices.items()},
        "row_index_overlap": 0, "exact_group_overlap": 0,
        "split_hashes": split_hashes, "mask_hashes": mask_hashes,
        "missing_pct": {name: missingness_percentage(mask) for name, mask in masks.items()},
    }
    path = root / "splits" / config["split_version"] / f"seed_{seed}"
    save_npz(path / "indices_and_masks.npz", **indices,
             **{f"{key}_mask": mask for key, mask in masks.items()})
    save_json(path / "metadata.json", metadata)
    return clean, masks, metadata


def prepare_protocol(clean, masks, protocol, names, root, seed):
    available = np.ones_like(masks["train"]) if protocol == "A" else masks["train"]
    scaler, train = scale_available_training(clean["train"], available)
    books = codebooks(names, np.where(available == 1, clean["train"], np.nan))
    hashes = {"training_mask_sha256": fingerprint(available),
              "training_missing_pct": missingness_percentage(available)}
    save_json(root / "preprocessing" / f"{protocol}_{seed}.json", {
        **hashes, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "variance": scaler.var_.tolist(), "available_counts": available.sum(axis=0).tolist(),
        "codebooks": {names[j]: codes.tolist() for j, codes in books.items()},
    })
    return train, scaler, books, hashes


def evaluate(model, params, seed, train, scaler, raw, mask, dataset, books, artifact=None):
    estimator = build_imputer(model, params, seed)
    result = {}
    with record_time(result, "fit_seconds"):
        result.update(fit_imputer(estimator, train))
    truth = scaler.transform(raw)
    inputs = np.where(mask == 1, truth, np.nan)
    with record_time(result, "impute_seconds"):
        prediction = estimator.transform(inputs)
    if prediction.shape != raw.shape or not np.isfinite(prediction).all():
        raise ValueError(f"{model} produced invalid reconstruction")
    prediction = preserve_observed(inputs, prediction, mask)
    raw_prediction = preserve_observed(raw, scaler.inverse_transform(prediction), mask)
    np.testing.assert_array_equal(prediction[mask == 1], truth[mask == 1])
    np.testing.assert_array_equal(raw_prediction[mask == 1], raw[mask == 1])
    scores, features, decoded = score_predictions(
        truth, prediction, raw, mask, raw_prediction, dataset.names, dataset.feature_types, books
    )
    np.testing.assert_array_equal(decoded[mask == 1], raw[mask == 1])
    result.update(scores)
    result["total_seconds"] = result["fit_seconds"] + result["impute_seconds"]
    result["missing_pct"] = missingness_percentage(mask)
    if artifact is not None:
        row, feature = np.nonzero(mask == 0)
        coordinates = (row, feature)
        save_npz(artifact, row=row.astype(np.int32), feature=feature.astype(np.int16),
                 truth_std=truth[coordinates], prediction_std=prediction[coordinates],
                 truth_raw=raw[coordinates], prediction_raw=raw_prediction[coordinates],
                 prediction_decoded=decoded[coordinates])
        result["per_feature"] = features
    return result


def tables(root):
    records = [load_json(path) for path in sorted((root / "checkpoints" / "test").glob("*.json"))]
    validation = [load_json(path) for path in sorted((root / "checkpoints" / "validation").glob("*.json"))]
    selected = {entry["validation_key"] for entry in records}
    for path in (root / "selections").glob("*.json"):
        selected.update(load_json(path).values())
    write_csv(root / "validation_search.csv", [{**entry, "selected": entry["key"] in selected}
                                                for entry in validation])
    finish = [{k: v for k, v in record.items() if k != "per_feature"} for record in records]
    write_csv(root / "metrics_per_seed.csv", finish)
    write_csv(root / "per_feature_metrics.csv", [
        {"protocol": r["protocol"], "model": r["model"], "seed": r["seed"], **feature}
        for r in records for feature in r["per_feature"]
    ])
    summary, runtimes = [], []
    for protocol in PROTOCOLS:
        for model in MODELS:
            subset = [r for r in records if r["protocol"] == protocol and r["model"] == model]
            if not subset:
                continue
            for metric in ("rmse", "mae", "continuous_rmse", "continuous_mae",
                           "categorical_accuracy_all", "categorical_accuracy_documented",
                           "ordinal_accuracy_all", "ordinal_accuracy_documented", "ordinal_rank_mae",
                           "missing_pct"):
                scores = {r["seed"]: r[metric] for r in subset if r[metric] is not None}
                if scores:
                    summary.append({"protocol": protocol, "model": model, "metric": metric,
                                    **aggregate_seeds(scores)})
            for metric in ("fit_seconds", "impute_seconds", "total_seconds"):
                runtimes.append({"protocol": protocol, "model": model, "metric": metric,
                                 **aggregate_seeds({r["seed"]: r[metric] for r in subset})})
    write_csv(root / "metrics_summary.csv", summary)
    write_csv(root / "runtime_summary.csv", runtimes)
    return len(records), len(validation)


def run(config, root, pilot, resume, protocols):
    root.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(config["dataset"], config["raw_dir"], download=False)
    source_files = [
        Path(__file__), Path(__file__).with_name("exp01_scoring.py"),
        *(Path(__file__).parents[1] / filename for filename in
          ("baselines.py", "preprocessing.py", "masking.py", "evaluation.py", "data_loader.py")),
    ]
    identity = {
        "settings": config, "mode": "pilot" if pilot else "full", "provenance": dataset.provenance,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__},
        "source_sha256": {path.name: file_hash(path) for path in source_files},
        "features": dataset.feature_types, "outside_documented_codes": dataset.quality["outside_documented_codes"],
    }
    config_path = root / "config.json"
    if config_path.exists():
        if not resume:
            raise ValueError(f"{root} already contains a run. Use --resume or a new output directory.")
        if load_json(config_path) != identity:
            raise ValueError("Existing run configuration, inputs or source differ")
    else:
        save_json(config_path, identity)
    seeds = config["seeds"][:1] if pilot else config["seeds"]
    available = psutil.virtual_memory()
    resources = {"logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
                 "total_ram_bytes": available.total, "available_ram_bytes": available.available}
    print(f"Resources {resources}", flush=True)
    splits = {seed: partitions(dataset.values, config, seed, root, pilot) for seed in seeds}
    manifest_path = root / "run_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {
        "mode": identity["mode"], "protocols_completed": [], "split_version": config["split_version"],
        "resources": resources, "config_sha256": file_hash(config_path),
        "partitions": [splits[seed][2] for seed in seeds],
        "expected_test_runs": 0 if pilot else len(PROTOCOLS) * len(seeds) * len(config["models"]),
    }
    save_json(manifest_path, manifest)
    for protocol in protocols:
        prepared = {seed: prepare_protocol(*splits[seed][:2], protocol, dataset.names, root, seed)
                    for seed in seeds}
        chosen = {}
        for seed in seeds:
            clean, masks, meta = splits[seed]
            train, scaler, books, hashes = prepared[seed]
            for model, candidates in config["models"].items():
                attempts = []
                pilot_candidate = min(1, len(candidates) - 1)
                choices = [(pilot_candidate, candidates[pilot_candidate])] if pilot else enumerate(candidates)
                for index, params in choices:
                    key = f"{protocol}_{seed}_{model}_{index}"
                    path = root / "checkpoints" / "validation" / f"{key}.json"

                    def validate():
                        print(f"Validation {key}", flush=True)
                        return {"key": key, "protocol": protocol, "seed": seed, "model": model,
                                "params": params, **hashes, "split_sha256": meta["split_hashes"]["validation"],
                                "mask_sha256": meta["mask_hashes"]["validation"],
                                **evaluate(model, params, seed, train, scaler, clean["validation"],
                                           masks["validation"], dataset, books)}

                    attempts.append(checkpoint(path, validate))
                    tables(root)
                chosen[(seed, model)] = min(attempts, key=lambda item: item["rmse"])
        save_json(root / "selections" / f"{protocol}.json",
                  {f"{seed}_{model}": entry["key"] for (seed, model), entry in chosen.items()})
        if not pilot:
            for (seed, model), choice in chosen.items():
                clean, masks, meta = splits[seed]
                train, scaler, books, hashes = prepared[seed]
                key = f"{protocol}_{seed}_{model}"
                artifact = root / "predictions" / f"{key}.npz"

                def test():
                    print(f"Test {key}", flush=True)
                    params = choice["params"]
                    result = evaluate(model, params, seed, train, scaler, clean["test"],
                                      masks["test"], dataset, books, artifact)
                    return {**result, "protocol": protocol, "seed": seed, "model": model,
                            "params": params, "validation_key": choice["key"],
                            "validation_rmse": choice["rmse"], "validation_mae": choice["mae"],
                            "validation_mask_sha256": meta["mask_hashes"]["validation"], **hashes,
                            "split_sha256": meta["split_hashes"]["test"], "mask_sha256": meta["mask_hashes"]["test"]}

                checkpoint(root / "checkpoints" / "test" / f"{key}.json", test, artifact)
                tables(root)
        finished, attempted = tables(root)
        manifest["protocols_completed"] = sorted(set(manifest["protocols_completed"]) | {protocol})
        manifest.update(completed_test_runs=finished, completed_validation_trials=attempted)
        save_json(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp01_classical_baselines.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--protocol", choices=("A", "B", "both"), default="both")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    root = args.output or Path(config["output_dir"]) / ("pilot" if args.pilot else "")
    protocols = PROTOCOLS if args.protocol == "both" else (args.protocol,)
    with sklearn.config_context(working_memory=config["working_memory_mib"]):
        with threadpool_limits(config["native_threads"]):
            run(config, root, args.pilot, args.resume, protocols)


if __name__ == "__main__":
    main()

