"""Load and verify immutable exp01 inputs for the neural runs."""
from pathlib import Path

import numpy as np

from src.data_loader import load_dataset
from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json
from src.experiments.exp01_scoring import codebooks
from src.preprocessing import SPLITS, scale_available_training


def verify_partition(arrays, metadata, dataset_shape):
    indices, masks = {}, {}
    for split in SPLITS:
        rows = arrays[split]
        mask = arrays[f"{split}_mask"]
        if (rows.ndim != 1 or rows.dtype.kind not in "iu"
                or len(rows) != metadata["sizes"][split]
                or mask.shape != (len(rows), dataset_shape[1]) or not np.isin(mask, (0, 1)).all()
                or fingerprint(rows.astype("<i8")) != metadata["split_hashes"][split]
                or fingerprint(mask) != metadata["mask_hashes"][split]):
            raise ValueError(f"Saved exp01 split or mask differs for seed {metadata['seed']} ({split})")
        indices[split], masks[split] = rows, mask
    np.testing.assert_array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(dataset_shape[0]))
    return indices, masks


def load_reference(config):
    root = Path(config["exp01_dir"])
    manifest = load_json(root / "run_manifest.json")
    identity = load_json(root / "config.json")
    dataset = load_dataset(identity["settings"]["dataset"], config["raw_dir"], download=False)
    if (file_hash(root / "config.json") != manifest["config_sha256"]
            or dataset.provenance != identity["provenance"]
            or identity["settings"]["seeds"] != config["seeds"]
            or manifest["mode"] != "full" or set(manifest["protocols_completed"]) != {"A", "B"}
            or dataset.values.shape != (30000, 23)
            or [meta["seed"] for meta in manifest["partitions"]] != config["seeds"]):
        raise ValueError("Dataset, seed or exp01 manifest mismatch")
    data = dataset.values
    _, groups = np.unique(data, axis=0, return_inverse=True)
    cases = {}
    checked = []
    for meta in manifest["partitions"]:
        seed = meta["seed"]
        path = root / "splits" / manifest["split_version"] / f"seed_{seed}"
        if load_json(path / "metadata.json") != meta:
            raise ValueError(f"Exp01 split metadata mismatch for {seed}")
        with np.load(path / "indices_and_masks.npz", allow_pickle=False) as archive:
            indices, masks = verify_partition(archive, meta, data.shape)
        if sum(len(np.unique(groups[rows])) for rows in indices.values()) != len(np.unique(groups)):
            raise ValueError(f"Exact predictor group leakage for seed {seed}")
        train_raw = data[indices["train"]]
        for protocol in ("A", "B"):
            pre_path = root / "preprocessing" / f"{protocol}_{seed}.json"
            saved = load_json(pre_path)
            available = np.ones_like(masks["train"]) if protocol == "A" else masks["train"]
            scaler, train = scale_available_training(train_raw, available)
            books = codebooks(dataset.names, np.where(available == 1, train_raw, np.nan))
            for attr, key in (("mean_", "mean"), ("scale_", "scale"), ("var_", "variance")):
                np.testing.assert_array_equal(getattr(scaler, attr), saved[key])
            np.testing.assert_array_equal(available.sum(axis=0), saved["available_counts"])
            if (fingerprint(available) != saved["training_mask_sha256"]
                    or {dataset.names[j]: codes.tolist() for j, codes in books.items()} != saved["codebooks"]):
                raise ValueError(f"Exp01 training information mismatch for {protocol}/{seed}")
            scaler.mean_, scaler.scale_, scaler.var_ = (np.asarray(saved[key]) for key in ("mean", "scale", "variance"))
            cases[protocol, seed] = {
                "train": train, "available": available, "indices": indices, "masks": masks,
                "meta": meta, "scaler": scaler, "books": books,
                "training_mask_sha256": saved["training_mask_sha256"],
            }
            checked.append({"seed": seed, "protocol": protocol,
                            "training_mask_sha256": saved["training_mask_sha256"],
                            "preprocessing_sha256": file_hash(pre_path), **meta})
    return dataset, cases, {
        "exp01_manifest_sha256": file_hash(root / "run_manifest.json"),
        "exp01_metrics_sha256": file_hash(root / "metrics_per_seed.csv"),
        "dataset": dataset.provenance, "split_version": manifest["split_version"], "cases": checked,
    }

