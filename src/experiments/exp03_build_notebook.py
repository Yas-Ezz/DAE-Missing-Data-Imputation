import base64
from pathlib import Path

import nbformat as nb

path = Path("notebooks/exp03_hyperparameter_tuning.ipynb")
cells = [
    nb.v4.new_markdown_cell("""# Exp03 · Loss ablation and hyperparameter optimization

The study reuses the frozen Credit Card splits and 20% MCAR validation and test masks from exp01 and exp02. Protocol A has complete training targets. Protocol B uses fixed training availability and supervises only available targets. See the [evaluation protocol](../documentation/evaluation_protocol.md) for the objective definitions and empty-component handling.

Four objective configurations are compared on DAE-02 and DAE-04. Each protocol then screens a seeded random sample at seed 42, confirms the top three distinct candidates plus the DAE-04 reference across all three seeds, and ranks by validation RMSE. The Protocol B winner also enters a three-rate corruption sensitivity comparison. The final selection is frozen before test scoring and historical test pairing.

Validation outcomes support model selection. Held-out metrics describe a repeated benchmark, since prior experiments evaluated the same test masks. A new dataset or untouched reserved partition is needed for independent external evaluation. Joint search settings support descriptive comparisons of sampled candidates. The matched mask comparison still changes input parameter count."""),
    nb.v4.new_markdown_cell("""## Reproduction

From the repository root with the existing virtual environment and local exp01/exp02 artifacts:

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp03_hyperparameter_tuning --pilot
.venv/Scripts/python -m src.experiments.exp03_hyperparameter_tuning --full
.venv/Scripts/python -m src.experiments.exp03_verify
.venv/Scripts/python -m src.experiments.exp03_figures
```

Use `--resume` after interruption. Run the cells below from the repository root or from the notebooks folder. These cells display saved measurements without fitting models."""),
]
sources = [
    """
from pathlib import Path
import csv
import json
import sys

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))
from src.experiments.exp01_classical_baselines import load_json

result = root / "results" / "exp03_hyperparameter_tuning"
manifest = load_json(result / "run_manifest.json")
assert manifest["status"] == "completed"
selection = load_json(result / "final_selection.json")
integrity = load_json(result / "integrity.json")

def read_rows(name):
    with (result / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

class Table:
    def __init__(self, head, rows):
        self.text = chr(10).join("| " + " | ".join(map(str, row)) + " |"
                                 for row in (head, ["---"] * len(head), *rows))

    def _repr_markdown_(self):
        return self.text

class SavedFigure:
    def __init__(self, key):
        self.path = result / "figures" / f"{key}.png"

    def _repr_png_(self):
        return self.path.read_bytes()

def fmt(row):
    return f'{float(row["mean"]):.4f} ± {float(row["std"]):.4f}'

def short_spec(spec):
    loss = spec["objective"] if spec["alpha"] is None else f'hybrid {spec["alpha"]}'
    return (f'{spec["architecture"]}, {loss}, {spec["activation"]}, '
            f'{spec["hidden"]}, lr {spec["learning_rate"]}, batch {spec["batch_size"]}, '
            f'dropout {spec["dropout"]}, decay {spec["weight_decay"]}')

display(Table(["Stage", "Completed", "Failed"], [
    [name, counts["completed"], counts["failed"]] for name, counts in manifest["stages"].items()
]))
print(f'{manifest["trained_checkpoints"]} newly trained checkpoints and {manifest["legacy_reuse"]["reused"]} exp02 checkpoints reused.')
print(f'{integrity["verified_prediction_artifacts"]} held-out prediction artifacts and {integrity["scored_entries"]:,} masked entries reproduced.')
""",
    """
losses = load_json(result / "loss_rankings.json")
order = [("full", None), ("missing", None), ("hybrid", .5), ("hybrid", .8)]
ablation = []
for p, models in losses.items():
    for architecture, rows in models.items():
        lookup = {(r["spec"]["objective"], r["spec"]["alpha"]): r for r in rows}
        ablation.append([p, architecture, *[fmt(lookup[key]) for key in order]])
display(Table(["Protocol", "Architecture", "Full RMSE", "Missing-only RMSE", "Hybrid 0.5", "Hybrid 0.8"], ablation))
screen = load_json(result / "screening_rankings.json")
display(Table(["Protocol", "Screen rank", "Seed 42 validation RMSE", "Configuration"], [
    [p, i, f'{r["mean"]:.4f}', short_spec(r["spec"])]
    for p, ranks in screen.items() for i, r in enumerate(ranks[:4], 1)
]))
""",
    """
display(Table(["Protocol", "Confirmation rank", "Configuration", "Validation RMSE ± SD", "Per-seed validation RMSE"], [
    [p, i, short_spec(r["spec"]), fmt(r), ", ".join(f'{s}: {v:.4f}' for s, v in r["seed_metrics"].items())]
    for p, ranks in selection["confirmation_rankings"].items() for i, r in enumerate(ranks, 1)
]))
sensitivity = load_json(result / "corruption_sensitivity.json")
display(Table(["Additional corruption", "Mean effective missingness", "Validation RMSE ± SD"], [
    [f'{r["spec"]["dynamic_rate"]:.0%}',
     f'{sum(s["effective_pct"] for s in sensitivity if s["spec"] == r["spec"]) / 3:.2f}%',
     fmt(r)] for r in sorted(selection["corruption_ranking"], key=lambda q: q["spec"]["dynamic_rate"])
]))
display(Table(["Protocol", "Frozen configuration", "Parameters", "Validation RMSE ± SD"], [
    [p, short_spec(row["spec"]) + f', dynamic rate {row["spec"]["dynamic_rate"]:.0%}',
     row["parameters"], fmt(row)] for p, row in selection["selected"].items()
]))
""",
    """
summary = {(r["protocol"], r["metric"]): r for r in read_rows("metrics_summary.csv")}
timing = {(r["protocol"], r["metric"]): r for r in read_rows("runtime_summary.csv")}
display(Table(["Protocol", "Test RMSE ± SD", "Test MAE ± SD", "Continuous RMSE", "Continuous MAE",
               "Categorical accuracy", "Ordinal accuracy", "Training s", "Inference ms"], [
    [p, *[fmt(summary[p, key]) for key in ("rmse", "mae", "continuous_rmse", "continuous_mae")],
     f'{float(summary[p, "categorical_accuracy_all"]["mean"]):.2%}',
     f'{float(summary[p, "ordinal_accuracy_all"]["mean"]):.2%}',
     f'{float(timing[p, "training_seconds"]["mean"]):.2f}',
     f'{1000 * float(timing[p, "test_inference_seconds"]["mean"]):.2f}']
    for p in ("A", "B")
]))
display(Table(["Protocol", "Seed", "Historical comparator", "RMSE difference", "MAE difference"], [
    [r["protocol"], r["seed"], r["reference"], f'{float(r["rmse_delta"]):+.4f}',
     f'{float(r["mae_delta"]):+.4f}'] for r in read_rows("paired_comparisons.csv")
]))
""",
    """
for name in ("loss_ablation", "screening", "confirmation", "convergence", "original_optimized",
             "classical_comparison", "corruption_sensitivity", "accuracy_inference"):
    display(SavedFigure(name))
""",
]
scope = {}
for number, source in enumerate(sources, 1):
    outputs = []

    def display(value):
        if hasattr(value, "_repr_markdown_"):
            bundle = {"text/markdown": value._repr_markdown_()}
        else:
            bundle = {"image/png": base64.b64encode(value._repr_png_()).decode("ascii")}
        outputs.append(nb.v4.new_output("display_data", data=bundle))

    from contextlib import redirect_stdout
    from io import StringIO

    scope["display"] = display
    with redirect_stdout(StringIO()) as stream:
        exec(compile(source.strip(), f"exp03_cell_{number}", "exec"), scope)
    if stream.getvalue():
        outputs.append(nb.v4.new_output("stream", name="stdout", text=stream.getvalue()))
    cells.append(nb.v4.new_code_cell(source.strip(), execution_count=number, outputs=outputs))
notebook = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
})
nb.validate(notebook)
nb.write(notebook, path)

