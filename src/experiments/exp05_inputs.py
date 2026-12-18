"""Gas Sensor identity, fixed partitions, and compatible nested MCAR masks."""
import hashlib
from pathlib import Path

import numpy as np

from src.data_loader import load_dataset
from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json, save_json, save_npz
from src.experiments.exp04_metrics import nested_masks
from src.masking import mcar_mask
from src.preprocessing import SPLITS, scale_available_training


def chronological_indices(batches, allocation):
    if list(allocation) != list(SPLITS) or any(not allocation[s] for s in SPLITS):
        raise ValueError("Chronological protocol requires nonempty train, validation and test batch lists")
    flattened = [b for split in SPLITS for b in allocation[split]]
    if flattened != sorted(np.unique(batches).tolist()):
        raise ValueError("Chronological partitions must be contiguous and cover each observed batch once")
    return {split: np.flatnonzero(np.isin(batches, allocation[split])) for split in SPLITS}


def verify_indices(data, indices):
    np.testing.assert_array_equal(np.sort(np.concatenate(list(indices.values()))), np.arange(len(data.values)))
    _, groups = np.unique(data.values, axis=0, return_inverse=True)
    if sum(len(np.unique(groups[part])) for part in indices.values()) != len(np.unique(groups)):
        raise ValueError("Identical predictor rows cross partitions")


def load_gas(config):
    gas = load_dataset("gas_sensor", config["raw_dir"], download=False)
    found = load_json(Path(config["foundation"]))["datasets"]["gas_sensor"]
    if (gas.values.shape != (13910, 128) or gas.provenance != found["provenance"]
            or gas.quality != found["quality"] or len(gas.batches) != len(gas.values)
            or tuple(gas.names) != tuple(f"sensor_feature_{j}" for j in range(1, 129))
            or not np.isfinite(gas.values).all()):
        raise ValueError("Gas Sensor identity or characteristics differ from foundation verification")
    return gas, found


def generate_cases(config, root=None):
    gas, foundation = load_gas(config)
    chronological = chronological_indices(gas.batches, config["chrono_batches"])
    verify_indices(gas, chronological)
    cases, masks_meta, splits_meta = {}, [], []
    for strategy, protocols in (("random", ["A", "B"]), ("chronological", config["chrono_protocols"])):
        for seed in config["seeds"]:
            old = next(r for r in foundation["runs"] if r["seed"] == seed)
            if strategy == "random":
                p = Path(config["foundation_processed"]) / f"seed_{seed}" / "split_indices.npz"
                with np.load(p, allow_pickle=False) as saved:
                    indices = {split: saved[split] for split in SPLITS}
                for split, rows in indices.items():
                    digest = hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()
                    if digest != old["split_indices_sha256_int64_le"][split]:
                        raise ValueError("Saved Gas foundation split differs")
                verify_indices(gas, indices)
            else:
                indices = chronological
            masks = {}
            for split, tag in (("validation", 1), ("test", 2)):
                shape = (len(indices[split]), 128)
                if strategy == "random":
                    reference = next(r for r in old["masks"] if r["split"] == split
                                     and r["mechanism"] == "mcar" and r["target_rate"] == .2)
                    anchor = mcar_mask(shape, .2, np.random.SeedSequence(reference["seed_entropy"]))
                    np.testing.assert_allclose(100 * np.mean(anchor == 0), reference["overall_missing_pct"],
                                               rtol=1e-12)
                else:
                    anchor = mcar_mask(shape, .2, np.random.SeedSequence([config["mask_namespace"], seed, 2, tag]))
                rates = config["rates"] if strategy == "random" else config["chrono_rates"]
                masks[split] = nested_masks(anchor, rates, seed, config["mask_namespace"] + (strategy == "chronological"), tag)
                for rate, mask in masks[split].items():
                    count = int(np.count_nonzero(mask == 0))
                    masks_meta.append({"strategy": strategy, "seed": seed, "split": split, "requested_pct": rate,
                        "achieved_pct": 100 * count / mask.size, "missing_cells": count, "sha256": fingerprint(mask),
                        "foundation_anchor": strategy == "random" and rate == 20})
            raw_train = gas.values[indices["train"]]
            for protocol in protocols:
                available = (np.ones(raw_train.shape, dtype=np.uint8) if protocol == "A" else
                    mcar_mask(raw_train.shape, .2, np.random.SeedSequence([config["mask_namespace"], seed, 3,
                                                                         int(strategy != "random")])))
                scaler, train = scale_available_training(raw_train, available)
                split_hashes = {s: fingerprint(rows.astype("<i8")) for s, rows in indices.items()}
                info = {"strategy": strategy, "seed": seed, "protocol": protocol,
                    "sizes": {s: len(rows) for s, rows in indices.items()}, "split_sha256": split_hashes,
                    "batch_counts": {s: {str(b): int((gas.batches[rows] == b).sum()) for b in np.unique(gas.batches[rows])}
                                     for s, rows in indices.items()},
                    "training_mask_sha256": fingerprint(available), "training_missing_pct": 100 * float(np.mean(available == 0)),
                    "scaler": {"mean": scaler.mean_.tolist(), "variance": scaler.var_.tolist(),
                               "scale": scaler.scale_.tolist(), "available_counts": available.sum(axis=0).tolist()}}
                cases[strategy, protocol, seed] = {"indices": indices, "masks": masks,
                    "available": available, "scaler": scaler, "train": train, "meta": info}
                splits_meta.append(info)
                if root is not None:
                    save_npz(root / "splits" / f"{strategy}_{protocol}_{seed}.npz", **indices, available=available,
                             **{f"{split}_{rate}": mask for split, mapping in masks.items() for rate, mask in mapping.items()})
    if root is not None:
        save_json(root / "split_manifest.json", splits_meta)
        save_json(root / "mask_manifest.json", masks_meta)
        save_json(root / "dataset_metadata.json", {"provenance": gas.provenance, "quality": gas.quality,
                  "features": gas.names, "shape": gas.values.shape, "chrono_batches": config["chrono_batches"],
                  "foundation_sha256": file_hash(Path(config["foundation"])),
                  "excluded": ["gas class target", "batch identifier"]})
    return gas, cases, splits_meta, masks_meta

