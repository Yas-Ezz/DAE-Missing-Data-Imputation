"""Build the notebook and populate it by executing the result-display cells."""
import base64
from pathlib import Path

import nbformat as nb


def markdown(source):
    return nb.v4.new_markdown_cell(source.strip())


def code(source):
    return nb.v4.new_code_cell(source.strip())


cells = [
    markdown("""
# Exp01 · Classical baselines on UCI Credit Card

Measure how four classical imputers recover artificially missing predictors under the same 20% MCAR validation and test masks.

- **A · Complete training** gives all methods the complete training predictors and a scaler fitted on those rows.
- **B · Incomplete training** gives all methods the same fixed availability mask. The scaler and codebooks use only available training cells.

Exact duplicate predictor vectors stay together during the seeded split. The benchmark uses validation RMSE to choose the KNN configuration before evaluating each protocol's test data. The cells below display saved measurements from the command-line experiment. DAE experiments are future work.

See the [scoring protocol](../documentation/evaluation_protocol.md) for decoding, denominators and timing definitions.
"""),
    markdown("""
## Reproduce from the repository root

Use the workspace's Python environment and prepare the UCI files as described in the [data guide](../data/README.md). Run the pilot before a fresh full run. The full command uses all three configured seeds. Add `--resume` to reuse existing validated checkpoints. Use `--output <directory>` for a new benchmark directory.

```powershell
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m src.experiments.exp01_classical_baselines --pilot
.venv/Scripts/python -m src.experiments.exp01_classical_baselines --full
.venv/Scripts/python -m src.experiments.exp01_figures
.venv/Scripts/python -m src.experiments.exp01_verify
```

Run the cells below from the project root or the notebooks directory. Prediction, split and checkpoint files are local research outputs.
"""),
    code("""
from pathlib import Path
import sys

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))

from src.experiments.exp01_classical_baselines import MODELS, load_json
from src.experiments.exp01_figures import read_rows

results = root / "results" / "exp01_classical_baselines"
manifest = load_json(results / "run_manifest.json")
summary = {(r["protocol"], r["model"], r["metric"]): r
           for r in read_rows(results / "metrics_summary.csv")}
timings = {(r["protocol"], r["model"], r["metric"]): r
           for r in read_rows(results / "runtime_summary.csv")}


class MarkdownTable:
    def __init__(self, text):
        self.text = text

    def _repr_markdown_(self):
        return self.text


class SavedFigure:
    def __init__(self, path):
        self.path = path

    def _repr_png_(self):
        return self.path.read_bytes()


lines = [
    f'{manifest["completed_test_runs"]} of {manifest["expected_test_runs"]} test runs completed.',
    "",
    "| Seed | Train | Validation | Test | Exact predictor group overlap |",
    "|---:|---:|---:|---:|---:|",
]
for partition in manifest["partitions"]:
    train, validation, test = (partition["sizes"][s] for s in ("train", "validation", "test"))
    lines.append(f'| {partition["seed"]} | {train:,} | {validation:,} | {test:,} | {partition["exact_group_overlap"]} |')
display(MarkdownTable(chr(10).join(lines)))
"""),
    code("""
metrics = ("rmse", "mae", "continuous_rmse", "continuous_mae")
lines = [
    "| Protocol | Model | RMSE | MAE | Continuous RMSE | Continuous MAE |",
    "|---|---|---:|---:|---:|---:|",
]
for protocol in manifest["protocols_completed"]:
    for key, model in MODELS.items():
        formatted = []
        for metric in metrics:
            row = summary[protocol, key, metric]
            formatted.append(f'{float(row["mean"]):.4f} ± {float(row["std"]):.4f}')
        lines.append(f"| {protocol} | {model} | " + " | ".join(formatted) + " |")
display(MarkdownTable(chr(10).join(lines)))
"""),
    code("""
lines = [
    "| Protocol | Model | Categorical all | Categorical documented | Ordinal all | Ordinal documented | Ordinal rank MAE | Fit + transform (s) |",
    "|---|---|---:|---:|---:|---:|---:|---:|",
]
accuracy = ("categorical_accuracy_all", "categorical_accuracy_documented",
            "ordinal_accuracy_all", "ordinal_accuracy_documented")
for protocol in manifest["protocols_completed"]:
    for key, model in MODELS.items():
        percentages = [f'{float(summary[protocol, key, metric]["mean"]):.1%}' for metric in accuracy]
        rank_row = summary.get((protocol, key, "ordinal_rank_mae"))
        rank = f'{float(rank_row["mean"]):.3f}' if rank_row else "Undefined"
        seconds = float(timings[protocol, key, "total_seconds"]["mean"])
        lines.append(f"| {protocol} | {model} | " + " | ".join(percentages) + f" | {rank} | {seconds:.3f} |")
display(MarkdownTable(chr(10).join(lines)))
"""),
    code("""
for name in ("masked_rmse", "masked_mae", "categorical_accuracy_runtime",
             "per_feature_rmse", "training_protocol_comparison"):
    display(SavedFigure(results / "figures" / f"{name}.png"))
"""),
]
notebook = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "file_extension": ".py"},
})
scope = {}
count = 0
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    count += 1
    outputs = []

    def display(value):
        if hasattr(value, "_repr_markdown_"):
            bundle = {"text/markdown": value._repr_markdown_()}
        else:
            bundle = {"image/png": base64.b64encode(value._repr_png_()).decode("ascii")}
        outputs.append(nb.v4.new_output("display_data", data=bundle))

    scope["display"] = display
    exec(compile(cell.source, f"notebook_cell_{count}", "exec"), scope)
    cell.execution_count = count
    cell.outputs = outputs
nb.validate(notebook)
nb.write(notebook, Path("notebooks/exp01_classical_baselines.ipynb"))

