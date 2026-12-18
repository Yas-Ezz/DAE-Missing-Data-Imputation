import base64
from contextlib import redirect_stdout
from io import StringIO

import nbformat as nb

cells = [
    nb.v4.new_markdown_cell("""# Exp04 · Credit Card MCAR robustness

The primary experiment evaluates five fixed models on deterministic nested MCAR test masks at 10%, 20%, 30%, 40%, and 50%. It preserves the original 20% validation and test masks exactly, restores the exp03 DAEs, and fits each classical baseline once per seed and protocol. Protocol B keeps the original fixed training-availability mask at every test rate.

The secondary experiment trains separate DAE checkpoints at the 10% and 50% endpoints, changing only dynamic corruption and using rate-specific validation masks for early stopping. Its 20% point is the existing fixed-training reference. Protocol B's 10% target is infeasible given fixed training unavailability, so the endpoint uses a 5% additional-corruption floor. No secondary retraining is planned here for 30% and 40%.

The evaluation repeats held-out Credit Card rows used in exp01–03. New masks on those rows are useful for paired robustness comparisons and remain part of the same benchmark. H2 predicts that the DAE's advantage grows as MCAR increases. The tables below compare the measured grid points without inferring an exact crossing threshold or statistical significance from three seeds."""),
    nb.v4.new_markdown_cell("""## Reproduce the saved results

From the project root in the existing CPU environment, keep the saved exp01–03 artifacts in place.

```powershell
.venv/Scripts/python -m unittest discover -s tests -v
.venv/Scripts/python -m src.experiments.exp04_mcar_robustness --pilot
.venv/Scripts/python -m src.experiments.exp04_mcar_robustness --full
.venv/Scripts/python -m src.experiments.exp04_analysis
.venv/Scripts/python -m src.experiments.exp04_verify
.venv/Scripts/python -m src.experiments.exp04_figures
```

Use `--full --resume` after interruption. The [evaluation protocol](../documentation/evaluation_protocol.md#exp04-fixed-training-robustness-and-rate-adaptation) records the RNG formula, timing boundary and historical tolerances. These cells read existing artifacts and do not fit models."""),
]
sources = [
    """
from pathlib import Path
import csv
import sys

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))
from src.experiments.exp01_classical_baselines import load_json

results = root / "results" / "exp04_mcar_robustness"
manifest = load_json(results / "run_manifest.json")
integrity = load_json(results / "integrity.json")

def read_rows(filename):
    with (results / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

class Table:
    def __init__(self, head, rows):
        self.text = chr(10).join("| " + " | ".join(map(str, row)) + " |"
                                 for row in (head, ["---"] * len(head), *rows))

    def _repr_markdown_(self):
        return self.text

class SavedFigure:
    def __init__(self, name):
        self.path = results / "figures" / f"{name}.png"

    def _repr_png_(self):
        return self.path.read_bytes()

def fmt(record, scale=1, places=4):
    return f'{scale * float(record["mean"]):.{places}f} ± {scale * float(record["std"]):.{places}f}'

labels = {"mean": "Mean", "knn": "KNN", "iterative_bayesian": "Iterative Bayes",
          "iterative_forest": "Iterative forest", "optimized_dae": "Optimized DAE"}
rates = [10, 20, 30, 40, 50]
protocols = ["A", "B"]
print(f'{manifest["primary_completed"]} primary evaluations, with {manifest["primary_reused_predictions"]} reused predictions at 20%.')
print(f'{manifest["secondary_new_checkpoints"]} new rate-adapted checkpoints and {manifest["secondary_test_evaluations"]} secondary evaluations.')
print(f'{integrity["scored_entries"]:,} masked entries independently replayed from {integrity["verified_prediction_artifacts"]} prediction files.')
""",
    """
summary = {(r["protocol"], r["model"], int(r["requested_pct"]), r["metric"]): r
           for r in read_rows("metrics_summary.csv")}
for metric in ("rmse", "mae"):
    display(Table(["Protocol", f"Model · {metric.upper()}", *[f"{rate}%" for rate in rates]], [
        [p, label, *[fmt(summary[p, key, rate, metric]) for rate in rates]]
        for p in protocols for key, label in labels.items()
    ]))
forest = {(r["protocol"], int(r["requested_pct"])): r for r in read_rows("relative_improvement_summary.csv")
          if r["baseline"] == "iterative_forest" and r["metric"] == "relative_rmse_improvement_pct"}
display(Table(["Protocol · seed-level DAE improvement vs forest", *[f"{r}%" for r in rates]], [
    [p, *[fmt(forest[p, r], places=2) + "%" for r in rates]] for p in protocols
]))
robust = {(r["protocol"], r["model"], r["error"], r["metric"]): r for r in read_rows("robustness_summary.csv")}
display(Table(["Protocol", "Model", "RMSE area", "MAE area", "RMSE degradation 10 to 50%",
               "MAE degradation 10 to 50%"], [
    [p, label, fmt(robust[p, m, "rmse", "normalized_area"]), fmt(robust[p, m, "mae", "normalized_area"]),
     fmt(robust[p, m, "rmse", "absolute_degradation"]), fmt(robust[p, m, "mae", "absolute_degradation"])]
    for p in protocols for m, label in labels.items()
]))
""",
    """
adapted = {(r["protocol"], int(r["requested_pct"]), r["metric"]): r
           for r in read_rows("secondary_metrics_summary.csv")}
paired = {(r["protocol"], int(r["requested_pct"]), r["metric"]): r
          for r in read_rows("secondary_paired_summary.csv")}
display(Table(["Protocol", "Test MCAR", "Fixed RMSE", "Rate-adapted RMSE", "Paired ΔRMSE",
               "Paired ΔMAE", "Effective training input missingness"], [
    [p, r, fmt(summary[p, "optimized_dae", r, "rmse"]), fmt(adapted[p, r, "rmse"]),
     fmt(paired[p, r, "rmse_delta"]), fmt(paired[p, r, "mae_delta"]),
     fmt(adapted[p, r, "training_effective_pct"], places=2) + "%"]
    for p in protocols for r in (10, 50)
]))
quantile = {(r["protocol"], r["model"], r["metric"]): r
            for r in read_rows("residual_quantiles_summary.csv") if r["requested_pct"] == "20"}
display(Table(["Protocol", "Model at 20% MCAR", "Median", "75th", "90th", "95th", "99th"], [
    [p, labels[m], *[fmt(quantile[p, m, f"p{q}"]) for q in (50, 75, 90, 95, 99)]]
    for p in protocols for m in ("iterative_forest", "optimized_dae")
]))
timing = {(r["protocol"], r["model"], int(r["requested_pct"])): r
          for r in read_rows("runtime_summary.csv") if r["metric"] == "inference_median_seconds"}
display(Table(["Protocol", "Model · inference ms", *[f"{rate}%" for rate in rates]], [
    [p, label, *[fmt(timing[p, key, rate], scale=1000, places=2) for rate in rates]]
    for p in protocols for key, label in labels.items()
]))
""",
    """
for name in ("rmse_curves", "mae_curves", "relative_forest", "rate_adaptation",
             "inference_curves", "residual_quantiles", "per_feature", "normalized_area"):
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
        exec(compile(source.strip(), f"exp04_cell_{i}", "exec"), scope)
    if stream.getvalue():
        outputs.append(nb.v4.new_output("stream", name="stdout", text=stream.getvalue()))
    cells.append(nb.v4.new_code_cell(source.strip(), execution_count=i, outputs=outputs))
notebook = nb.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
nb.validate(notebook)
nb.write(notebook, "notebooks/exp04_mcar_robustness.ipynb")

