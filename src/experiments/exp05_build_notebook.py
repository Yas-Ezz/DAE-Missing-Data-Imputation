import base64
from contextlib import redirect_stdout
from io import StringIO

import nbformat as nb

cells = [
    nb.v4.new_markdown_cell("""# Exp05 · Gas Sensor and Credit Card comparison

The two mask-aware architectures are trained on Gas Sensor with the exp03 optimizer settings. Architecture choice uses only mean masked validation RMSE at 20% MCAR over three seeds. Each selected random-split checkpoint is used at every test rate. The Credit Card numbers are frozen exp04 results.

The random split reuses all three verified Gas Sensor partitions. The chronological sensitivity uses batches 1–6 for training, 7–8 for validation, and 9–10 for testing, under Protocol A. Paired masks, train-only scaling and separate timing boundaries follow the shared evaluation policy. In B, originally unavailable training values never enter preprocessing or loss.

The datasets differ in feature types, correlations, sample sizes and distributions. The comparison measures retrained methods on two datasets rather than a causal dimensionality effect. No controlled dimensionality subset or chronological B experiment was included in the budget."""),
    nb.v4.new_markdown_cell("""## Reproduce

Retain the local foundation and exp01–04 artifacts. In the existing CPU environment, run from the project root.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp05_cross_dataset --pilot
.venv/Scripts/python -m src.experiments.exp05_cross_dataset --full
.venv/Scripts/python -m src.experiments.exp05_analysis
.venv/Scripts/python -m src.experiments.exp05_verify
.venv/Scripts/python -m src.experiments.exp05_figures
```

Use `--full --resume` after an interruption. The code cells below read saved measurements and plots without fitting models."""),
]
sources = [
    """
import csv
from pathlib import Path
import sys

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))
from src.experiments.exp01_classical_baselines import load_json

base = root / "results" / "exp05_cross_dataset"
manifest = load_json(base / "run_manifest.json")
dataset = load_json(base / "dataset_metadata.json")
selection = load_json(base / "selection.json")
integrity = load_json(base / "integrity.json")

def rows(name):
    with (base / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def fmt(row, scale=1, places=4):
    return f'{scale * float(row["mean"]):.{places}f} ± {scale * float(row["std"]):.{places}f}'

class Table:
    def __init__(self, header, data):
        self.text = chr(10).join("| " + " | ".join(map(str, row)) + " |"
                                for row in [header, ["---"] * len(header), *data])

    def _repr_markdown_(self):
        return self.text

class SavedFigure:
    def __init__(self, name):
        self.path = base / "figures" / f"{name}.png"

    def _repr_png_(self):
        return self.path.read_bytes()

labels = {"mean": "Mean", "knn": "KNN", "iterative_bayesian": "Iterative Bayes",
          "iterative_forest": "Iterative forest", "optimized_dae": "Selected DAE"}
rates = (10, 20, 30, 40, 50)
print(f'Gas Sensor shape {tuple(dataset["shape"])}')
print(f'{manifest["primary_evaluations"]} primary and {manifest.get("chronological_evaluations", 0)} chronological evaluations.')
print(f'{integrity["masked_cells_replayed"]:,} saved masked cells independently replayed.')
display(Table(["Strategy", "Train", "Validation", "Test"], [
    [r["strategy"], *(r["sizes"][s] for s in ("train", "validation", "test"))]
    for r in load_json(base / "split_manifest.json") if r["seed"] == 42 and r["protocol"] == "A"
]))
""",
    """
parameters = {r["architecture"]: r["parameters"] for r in rows("validation_architectures")}
display(Table(["Protocol", "Validation rank", "Architecture", "Parameters", "20% validation RMSE"], [
    [p, i, r["architecture"], parameters[r["architecture"]], fmt(r)]
    for p, ranking in selection["ranking"].items() for i, r in enumerate(ranking, 1)
]))
summary = {(r["strategy"], r["protocol"], r["model"], int(r["requested_pct"]), r["metric"]): r
           for r in rows("metrics_summary")}
for metric in ("rmse", "mae"):
    display(Table(["Protocol", f"Model · {metric.upper()}", *[f"{r}%" for r in rates]], [
        [p, label, *[fmt(summary["random", p, m, r, metric]) for r in rates]]
        for p in ("A", "B") for m, label in labels.items()
    ]))
""",
    """
relative = {(r["protocol"], int(r["requested_pct"]), r["error"]): r for r in rows("cross_dataset_relative")
           if r["baseline"] == "iterative_forest"}
display(Table(["Protocol", "Rate", "Gas RMSE improvement vs forest", "Credit RMSE improvement vs forest"], [
    [p, r, f'{float(relative[p, r, "rmse"]["gas_relative_mean_pct"]):+.2f}%',
     f'{float(relative[p, r, "rmse"]["credit_relative_mean_pct"]):+.2f}%']
    for p in ("A", "B") for r in rates
]))
robust = {(r["dataset"], r["protocol"], r["model"], r["error"]): r for r in rows("robustness_summary")
          if r["metric"] == "normalized_area"}
display(Table(["Dataset", "Protocol", "Model", "Normalized RMSE area", "Normalized MAE area"], [
    [d, p, label, fmt(robust[d, p, m, "rmse"]), fmt(robust[d, p, m, "mae"])]
    for d in ("Gas Sensor", "Credit Card") for p in ("A", "B") for m, label in labels.items()
]))
timing = {(r["dataset"], r["protocol"], r["model"]): r for r in rows("runtime_summary")
          if r["strategy"] == "random" and r["requested_pct"] == "20"
          and r["metric"] == "inference_median_seconds"}
display(Table(["Protocol", "Model", "Gas inference ms", "Credit inference ms"], [
    [p, label, fmt(timing["Gas Sensor", p, m], 1000, 2), fmt(timing["Credit Card", p, m], 1000, 2)]
    for p in ("A", "B") for m, label in labels.items()
]))
""",
    """
if manifest["status"] == "completed":
    display(Table(["Protocol A", "20% RMSE", "20% MAE", "50% RMSE", "50% MAE"], [
        [label, *[fmt(summary["chronological", "A", m, r, metric])
                  for r in (20, 50) for metric in ("rmse", "mae")]] for m, label in labels.items()
    ]))
    batch = {(int(r["batch"]), r["model"], int(r["requested_pct"])): r for r in rows("batch_summary")
             if r["strategy"] == "chronological" and r["metric"] == "rmse"}
    display(Table(["Chronological batch", "Model", "20% RMSE", "50% RMSE"], [
        [b, label, fmt(batch[b, m, 20]), fmt(batch[b, m, 50])]
        for b in (9, 10) for m, label in labels.items()
    ]))
for name in ("gas_rmse_curves", "gas_mae_curves", "cross_dataset_relative", "validation_architectures",
             "cross_dataset_area", "chronological_comparison", "batch_errors", "accuracy_inference"):
    if (base / "figures" / f"{name}.png").exists():
        display(SavedFigure(name))
""",
]
scope = {}
for i, source in enumerate(sources, 1):
    outputs = []

    def display(value):
        if hasattr(value, "_repr_markdown_"):
            data = {"text/markdown": value._repr_markdown_()}
        else:
            data = {"image/png": base64.b64encode(value._repr_png_()).decode("ascii")}
        outputs.append(nb.v4.new_output("display_data", data=data))

    scope["display"] = display
    with redirect_stdout(StringIO()) as stream:
        exec(compile(source.strip(), f"exp05_cell_{i}", "exec"), scope)
    if stream.getvalue():
        outputs.append(nb.v4.new_output("stream", name="stdout", text=stream.getvalue()))
    cells.append(nb.v4.new_code_cell(source.strip(), execution_count=i, outputs=outputs))
notebook = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nb.validate(notebook)
nb.write(notebook, "notebooks/exp05_cross_dataset.ipynb")

