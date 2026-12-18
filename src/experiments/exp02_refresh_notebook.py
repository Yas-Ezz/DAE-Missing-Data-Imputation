import base64
from pathlib import Path

import nbformat as nb


path = Path("notebooks/exp02_dae_architectures.ipynb")
book = nb.read(path, as_version=4)
book.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
book.cells = book.cells[:2]
book.cells[0].source += (
    "\n\nRead the held-out tables as a planned ablation. The validation ranking alone determines "
    "the exp03 recommendation. Width, depth and parameter count vary together. Protocol B combines "
    "fixed unavailability with dynamic corruption and uses separately fitted scales."
)
book.cells[1].source += "\n\nThe cells below read saved experiment artifacts and do not train models."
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

results = root / "results" / "exp02_dae_architectures"
status = load_json(results / "execution_status.json")
manifest = load_json(results / "run_manifest.json")
report = load_json(results / "integrity.json")

def read_rows(filename):
    with (results / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

class Table:
    def __init__(self, headers, rows):
        lines = [headers, ["---"] * len(headers), *rows]
        self.text = chr(10).join("| " + " | ".join(map(str, line)) + " |" for line in lines)

    def _repr_markdown_(self):
        return self.text

class SavedFigure:
    def __init__(self, name):
        self.path = results / "figures" / f"{name}.png"

    def _repr_png_(self):
        return self.path.read_bytes()

display(Table(["Check", "Observed"], [
    ["PyTorch", status["torch_version"]],
    ["Automated tests passed", status["successful_tests"]],
    ["Verified exp01 seed/protocol inputs", status["verified_seed_protocol_inputs"]],
    ["Pilot runs", status["pilot_runs"]],
    ["Training / held-out runs", f'{manifest["completed_training"]} / {manifest["completed_tests"]}'],
    ["Replayed predictions / masked entries",
     f'{report["verified_prediction_artifacts"]} / {report["scored_entries_across_artifacts"]:,}'],
]))
pilot = read_rows("pilot/validation_results.csv")
display(Table(["Pilot protocol", "Architecture", "Epochs", "Validation RMSE", "Train + validation seconds"], [
    [r["protocol"], r["architecture"], r["epochs"], f'{float(r["best_validation_rmse"]):.4f}',
     f'{float(r["train_seconds"]) + float(r["validation_seconds"]):.3f}'] for r in pilot
]))
""",
    """
selection = load_json(results / "validation_selection.json")
summary = {(r["protocol"], r["architecture"], r["metric"]): r for r in read_rows("metrics_summary.csv")}
runtime = {(r["protocol"], r["architecture"], r["metric"]): float(r["mean"])
           for r in read_rows("runtime_summary.csv")}
table = []
for protocol, ranking in selection["ranking"].items():
    for rank, entry in enumerate(ranking, 1):
        arch = entry["architecture"]
        def metric(name):
            return summary[protocol, arch, name]
        def error(name):
            r = metric(name)
            return f'{float(r["mean"]):.4f} ± {float(r["std"]):.4f}'
        table.append([protocol, rank, arch, error("best_validation_rmse"), error("rmse"), error("mae"),
                      error("continuous_rmse"), f'{float(metric("categorical_accuracy_all")["mean"]):.1%}',
                      f'{float(metric("ordinal_accuracy_all")["mean"]):.1%}'])
display(Table(["Protocol", "Validation rank", "Architecture", "Validation RMSE", "Test RMSE", "Test MAE",
               "Continuous RMSE", "Categorical accuracy", "Ordinal accuracy"], table))
display(Table(["Protocol", "Architecture", "Train seconds", "Validation seconds", "Test inference ms"], [
    [p, r["architecture"], f'{runtime[p, r["architecture"], "train_seconds"]:.2f}',
     f'{runtime[p, r["architecture"], "validation_seconds"]:.2f}',
     f'{1000 * runtime[p, r["architecture"], "test_inference_seconds"]:.2f}']
    for p, ranking in selection["ranking"].items() for r in ranking
]))
""",
    """
ablation = read_rows("validation_ablation.csv")
display(Table(["Protocol", "Reference", "Comparison", "Validation RMSE difference ± SD", "Seeds improved"], [
    [r["protocol"], r["reference"], r["comparison"],
     f'{float(r["mean"]):+.4f} ± {float(r["std"]):.4f}', r["seeds_improved"]]
    for r in ablation
]))
winners = {p: ranking[0]["architecture"] for p, ranking in selection["ranking"].items()}
paired = read_rows("paired_classical.csv")
display(Table(["Protocol", "Seed", "Validation-ranked architecture", "RMSE difference vs iterative forest",
               "MAE difference vs iterative forest"], [
    [r["protocol"], r["seed"], r["architecture"],
     f'{float(r["rmse_delta"]):+.4f}', f'{float(r["mae_delta"]):+.4f}']
    for r in paired if r["baseline"] == "iterative_forest" and r["architecture"] == winners[r["protocol"]]
]))
""",
    """
for name in ("convergence", "validation_architectures", "test_architectures", "classical_comparison",
             "accuracy_parameters", "training_inference_time", "mask_width_ablation"):
    display(SavedFigure(name))
""",
]
scope = {}
for number, source in enumerate(sources, 1):
    outputs = []

    def display(value):
        if hasattr(value, "_repr_markdown_"):
            data = {"text/markdown": value._repr_markdown_()}
        else:
            data = {"image/png": base64.b64encode(value._repr_png_()).decode("ascii")}
        outputs.append(nb.v4.new_output("display_data", data=data))

    scope["display"] = display
    exec(compile(source.strip(), f"exp02_cell_{number}", "exec"), scope)
    book.cells.append(nb.v4.new_code_cell(source.strip(), execution_count=number, outputs=outputs))
nb.validate(book)
nb.write(book, path)
