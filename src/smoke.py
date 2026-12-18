"""Run the data and masking pipeline without training any models."""
import argparse
import json
from pathlib import Path

import numpy as np

from .data_loader import DOCUMENTED_CODES, load_dataset
from .evaluation import (
    categorical_accuracy, missingness_percentage, preserve_observed, reconstruction_errors, record_time,
)
from .masking import mar_mask, masked_inputs, mcar_mask
from .preprocessing import SPLITS, prepare
from .utils import load_config


def _check_preprocessing(dataset, prepared):
    indices = prepared.indices
    np.testing.assert_array_equal(
        np.sort(np.concatenate(list(indices.values()))), np.arange(len(dataset.values))
    )
    train = dataset.values[indices["train"]]
    np.testing.assert_allclose(prepared.scaler.mean_, train.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(prepared.scaler.var_, train.var(axis=0), atol=1e-12)
    if prepared.scaler.n_samples_seen_ != len(train):
        raise ValueError("Scaler fit row count differs from the training split")
    reproduced = prepare(dataset.values, prepared.seed, prepared.ratios)
    for split in SPLITS:
        np.testing.assert_array_equal(indices[split], reproduced.indices[split])
        np.testing.assert_array_equal(prepared.standardized[split], reproduced.standardized[split])
        if dataset.quality["code_counts"]:
            columns = [dataset.names.index(name) for name in dataset.quality["code_counts"]]
            decoded = prepared.scaler.inverse_transform(prepared.standardized[split])[:, columns]
            np.testing.assert_allclose(decoded, dataset.values[indices[split]][:, columns], atol=1e-12)


def _check_reconstruction(clean, mask):
    classical, neural, explicit = masked_inputs(clean, mask)
    missing = mask == 0
    np.testing.assert_array_equal(np.isnan(classical), missing)
    np.testing.assert_array_equal(neural, np.where(missing, 0, clean))
    np.testing.assert_array_equal(explicit, mask)
    residuals = np.resize([1.0, 3.0], np.count_nonzero(missing))
    predictions = np.full(clean.shape, np.nan)
    predictions[missing] = clean[missing] + residuals
    restored = preserve_observed(classical, predictions, mask)
    np.testing.assert_array_equal(restored[~missing], clean[~missing])
    np.testing.assert_array_equal(restored[missing], predictions[missing])
    if missing.any():
        expected = [np.sqrt(np.mean(residuals ** 2)), np.mean(residuals)]
        for result in (predictions, restored):
            scores = reconstruction_errors(clean, result, mask)
            np.testing.assert_allclose([scores["rmse"], scores["mae"]], expected, rtol=1e-12, atol=1e-12)


def _check_discrete_scoring(raw, mask, names):
    for name, codes in DOCUMENTED_CODES.items():
        column = names.index(name)
        # Score only documented codes for this plumbing check. Count ambiguous codes in quality metadata.
        documented_mask = np.where(np.isin(raw[:, column], codes), mask[:, column], 1)[:, None]
        values = raw[:, column, None]
        expected = 1.0 if (documented_mask == 0).any() else None
        if categorical_accuracy(values, values, documented_mask, {0: codes})[0] != expected:
            raise ValueError(f"Unexpected exact-match accuracy for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--dataset", default="credit_card")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dataset not in config["datasets"]:
        parser.error(f"Dataset {args.dataset!r} is absent from the configuration")
    if config["mask"] != {"observed": 1, "missing": 0}:
        parser.error("Mask encoding must be one observed and zero missing")
    seed = config["seeds"][0] if args.seed is None else args.seed
    paths = config["paths"]
    summary = {}
    try:
        with record_time(summary):
            dataset = load_dataset(args.dataset, paths["raw"], download=not args.offline)
            metadata = {
                "provenance": dataset.provenance, "quality": dataset.quality,
                "features": dataset.feature_types, "feature_order": dataset.names,
            }
            print(json.dumps({"shape": dataset.values.shape, **metadata}))
            prepared = prepare(dataset.values, seed, [config["split_ratios"][name] for name in SPLITS])
            _check_preprocessing(dataset, prepared)
            summary["split_sizes"] = {name: len(rows) for name, rows in prepared.indices.items()}
            conditioning = [dataset.names.index(name) for name in config["mar_conditioning"][args.dataset]]
            eligible = np.ones(len(dataset.names), dtype=bool)
            eligible[conditioning] = False
            metadata["mask_settings"] = {
                "mcar_rates": config["mcar_rates"], "mar_rates": config["mar_rates"],
                "mar_conditioning": config["mar_conditioning"][args.dataset],
                "convention": config["mask"],
            }
            summary["masks"] = []
            for split in ("validation", "test"):
                clean = prepared.standardized[split]
                for mechanism, rates in (("mcar", config["mcar_rates"]), ("mar", config["mar_rates"])):
                    for index, rate in enumerate(rates):
                        mask_seed = np.random.SeedSequence([
                            seed, SPLITS.index(split), int(mechanism == "mar"), index
                        ])
                        if mechanism == "mcar":
                            generate, inputs = mcar_mask, (clean.shape, rate)
                        else:
                            generate, inputs = mar_mask, (clean, rate, conditioning)
                        mask = generate(*inputs, seed=mask_seed)
                        np.testing.assert_array_equal(mask, generate(*inputs, seed=mask_seed))
                        if mechanism == "mar":
                            np.testing.assert_array_equal(mask[:, conditioning], 1)
                        _check_reconstruction(clean, mask)
                        if args.dataset == "credit_card":
                            _check_discrete_scoring(prepared.clean[split], mask, dataset.names)
                        achieved = missingness_percentage(mask)
                        eligible_mask = mask[:, eligible] if mechanism == "mar" else mask
                        eligible_achieved = missingness_percentage(eligible_mask)
                        if abs(eligible_achieved / 100 - rate) > 2.5 / np.sqrt(eligible_mask.size):
                            raise ValueError(f"Unexpected realized {mechanism} rate in {split}")
                        summary["masks"].append({
                            "split": split, "mechanism": mechanism, "target_rate": rate,
                            "overall_missing_pct": achieved, "seed_entropy": mask_seed.entropy,
                            "eligible_missing_pct": eligible_achieved,
                        })
            metadata["evaluation_masks"] = summary["masks"]
            prepared.save(Path(paths["processed"]) / args.dataset / f"seed_{seed}", metadata)
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.exit(1, f"Smoke test failed: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

