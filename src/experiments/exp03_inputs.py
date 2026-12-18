"""The validation-only loader deliberately avoids opening earlier test metric files."""
from pathlib import Path

import numpy as np

from src.data_loader import load_dataset
from src.experiments.exp01_classical_baselines import file_hash, fingerprint, load_json
from src.experiments.exp01_scoring import codebooks
from src.experiments.exp02_inputs import verify_partition
from src.preprocessing import scale_available_training


def load_inputs(exp02):
    identity = load_json(exp02 / "config.json")
    manifest = load_json(exp02 / "run_manifest.json")
    selection_path = exp02 / "validation_selection.json"
    if (manifest["status"] != "completed"
            or file_hash(exp02 / "config.json") != manifest["configuration_sha256"]
            or file_hash(selection_path) != manifest["validation_selection_sha256"]):
        raise ValueError("Exp02 provenance or validation selection differs")
    config = identity["config"]
    exp01 = Path(config["exp01_dir"])
    ref = identity["reference"]
    manifest01 = load_json(exp01 / "run_manifest.json")
    source01 = load_json(exp01 / "config.json")
    data = load_dataset("credit_card", config["raw_dir"], download=False)
    if (data.provenance != ref["dataset"] or data.provenance != source01["provenance"]
            or file_hash(exp01 / "config.json") != manifest01["config_sha256"]
            or file_hash(exp01 / "run_manifest.json") != ref["exp01_manifest_sha256"]
            or [m["seed"] for m in manifest01["partitions"]] != config["seeds"]):
        raise ValueError("Exp01 inputs or dataset changed")
    _, groups = np.unique(data.values, axis=0, return_inverse=True)
    checked = {(m["protocol"], m["seed"]): m for m in ref["cases"]}
    cases = {}
    for meta in manifest01["partitions"]:
        seed = meta["seed"]
        path = exp01 / "splits" / manifest01["split_version"] / f"seed_{seed}"
        if load_json(path / "metadata.json") != meta:
            raise ValueError("Split metadata changed")
        with np.load(path / "indices_and_masks.npz", allow_pickle=False) as archive:
            indices, masks = verify_partition(archive, meta, data.values.shape)
        if sum(len(np.unique(groups[i])) for i in indices.values()) != len(np.unique(groups)):
            raise ValueError("Predictor group overlap")
        for protocol in ("A", "B"):
            expected = checked[protocol, seed]
            prepath = exp01 / "preprocessing" / f"{protocol}_{seed}.json"
            pre = load_json(prepath)
            available = np.ones_like(masks["train"]) if protocol == "A" else masks["train"]
            raw = data.values[indices["train"]]
            scaler, train = scale_available_training(raw, available)
            books = codebooks(data.names, np.where(available, raw, np.nan))
            if (expected != {**meta, "protocol": protocol, "preprocessing_sha256": file_hash(prepath),
                            "training_mask_sha256": fingerprint(available)}
                    or fingerprint(available) != pre["training_mask_sha256"]
                    or {data.names[j]: v.tolist() for j, v in books.items()} != pre["codebooks"]):
                raise ValueError("Exp02 input fingerprints differ")
            np.testing.assert_array_equal(available.sum(axis=0), pre["available_counts"])
            for attr, name in (("mean_", "mean"), ("scale_", "scale"), ("var_", "variance")):
                np.testing.assert_array_equal(getattr(scaler, attr), pre[name])
            cases[protocol, seed] = {"train": train, "available": available, "indices": indices,
                                     "masks": masks, "meta": meta, "scaler": scaler, "books": books,
                                     "training_mask_sha256": fingerprint(available)}
    return data, cases, identity, load_json(selection_path)

