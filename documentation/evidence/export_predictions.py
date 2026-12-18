"""Export review evidence from existing non-pilot archives without fitting or scoring."""

import csv
import hashlib
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parent
ROOT = DEST.parents[1]


def export(folder):
    """Join each local prediction archive to its recorded metric row by file hash."""
    records = {}
    for name in ("metrics_per_seed.csv", "secondary_metrics_per_seed.csv"):
        table = folder / name
        if table.exists():
            with table.open(encoding="utf-8-sig", newline="") as stream:
                for line, row in enumerate(csv.DictReader(stream), 2):
                    records[row["artifact_sha256"]] = (name, line, row)

    archives = sorted((folder / "predictions").glob("*.npz"))
    if not archives:
        raise FileNotFoundError(folder / "predictions")
    examples = {
        "exp01": "A_42_iterative_forest",
        "exp02": "A_42_DAE-04",
        "exp03": "A_42",
        "exp04": "A_42_optimized_dae_20",
        "exp05": "random_A_42_optimized_dae_20",
        "exp06": "credit_card_A_42_optimized_dae_20_MAR",
        "exp07": "credit_card_A_42_20_MAR",
    }
    example = folder / "predictions" / (examples[folder.name[:5]] + ".npz")
    if example not in archives:
        raise FileNotFoundError(example)
    output = []
    for path in archives:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        table, line, row = records[digest]
        with np.load(path, allow_pickle=False) as saved:
            predictions = saved["prediction_std"].reshape(-1)
        if path == example:
            np.savez_compressed(DEST / (folder.name + ".npz"), prediction_std=predictions)
        output.append(dict(
            archive=path.name, archive_sha256=digest, metrics_file=table, csv_line=line,
            protocol=row["protocol"], seed=row["seed"], model=row.get("model") or
            row.get("architecture") or "optimized_dae", rmse=row["rmse"], mae=row["mae"],
            cells=predictions.size, example_vector=int(path == example),
            **{f"prediction_std_{i}": float(x) for i, x in enumerate(predictions[:3])}
        ))
    with (DEST / (folder.name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(folder.name, len(output), example.name)


if __name__ == "__main__":
    for directory in sorted((ROOT / "results").glob("exp0[1-7]_*")):
        export(directory)
