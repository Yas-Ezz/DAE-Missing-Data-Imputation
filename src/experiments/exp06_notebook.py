"""Build and execute a read-only report over verified exp06 measurements."""
import argparse
import base64
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import nbformat as nb


def build(root, output):
    intro = """# Exp06 · Frozen-model evaluation under MAR

Credit Card uses the observed LIMIT_BAL predictor and Gas Sensor uses the first serialized sensor feature. The shared transformation and logistic intercept are fitted on the originally available Protocol B training conditioning cells for each dataset and seed. A one-SD increase multiplies the missingness odds by e. Test conditioning values determine each row's eligible-cell probability.

The uniform MCAR control protects the same feature and masks exactly as many eligible cells as that seed's MAR draw. Models and training protocols receive the same masks. Error differences include changes in which values are scored. The original frozen model training and scaling remain unchanged.

This report uses three seeds and repeated held-out rows. It measures frozen-MCAR-model generalization under one synthetic MAR design. It provides no MNAR, MAR-specific training or chronological MAR results."""
    instructions = """## Reproduce from the repository root

Retain the local exp04 and exp05 models, checkpoints and data. Use the existing CPU environment.

```powershell
$py = '.venv/Scripts/python.exe'
$r = 'results/exp06_mar_evaluation'
& $py -m src.experiments.exp06_mar_evaluation --mode pilot
& $py -m src.experiments.exp06_verify "$r/pilot" --pilot
& $py -m src.experiments.exp06_mar_evaluation --mode full
& $py -m src.experiments.exp06_analysis $r
& $py -m src.experiments.exp06_verify $r
& $py -m src.experiments.exp06_figures $r
& $py -m src.experiments.exp06_notebook $r
```

Use `--mode resume` after an interrupted full run. The report cells read existing files."""
    setup = f"""from pathlib import Path
import csv
import json

root = Path({root.as_posix()!r})
if not root.exists():
    root = Path('..') / root

def rows(filename):
    with (root / filename).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))

verified = json.loads((root / 'integrity.json').read_text(encoding='utf-8'))
print({{key: value for key, value in verified.items() if key != 'verified_reference_hashes'}})
for record in rows('mechanism_diagnostics.csv'):
    if record['seed'] == '42' and record['requested_pct'] == '20':
        print(record['dataset'], record['mechanism'], record['quintile'], round(float(record['achieved_pct']), 2))
"""
    tables = """summary = rows('metrics_summary.csv')
for dataset in ('credit_card', 'gas_sensor'):
    for protocol in ('A', 'B'):
        print(dataset, 'protocol', protocol)
        print('model | target | mechanism | metric | mean ± sample SD')
        for r in summary:
            if (r['dataset'], r['protocol']) == (dataset, protocol) and r['metric'] in ('rmse', 'mae'):
                print(r['model'], r['requested_pct'], r['mechanism'], r['metric'],
                      f"{float(r['mean']):.4f} ± {float(r['std']):.4f}", sep=' | ')
"""
    paired = """for r in rows('paired_mechanism_summary.csv'):
    if r['model'] == 'optimized_dae':
        print(r['dataset'], r['protocol'], r['requested_pct'], r['metric'],
              f"{float(r['mean']):+.3f} ± {float(r['std']):.3f}")
"""
    figures = """class PNG:
    def __init__(self, path):
        self.path = path

    def _repr_png_(self):
        return self.path.read_bytes()

for figure in sorted((root / 'figures').glob('*.png')):
    display(PNG(figure))
"""
    cells = [nb.v4.new_markdown_cell(intro), nb.v4.new_markdown_cell(instructions),
             nb.v4.new_code_cell(setup), nb.v4.new_code_cell(tables),
             nb.v4.new_code_cell(paired), nb.v4.new_code_cell(figures)]
    namespace = {}
    for number, cell in enumerate(cells[2:5], 1):
        buffer = StringIO()
        with redirect_stdout(buffer):
            exec(cell.source, namespace)
        cell.execution_count = number
        cell.outputs = [nb.v4.new_output("stream", name="stdout", text=buffer.getvalue())]
    def display(image):
        cells[-1].outputs.append(nb.v4.new_output("display_data",
            data={"image/png": base64.b64encode(image._repr_png_()).decode("ascii")}, metadata={}))

    cells[-1].execution_count = 4
    namespace["display"] = display
    exec(cells[-1].source, namespace)
    if len(cells[-1].outputs) != 8:
        raise ValueError("Expected eight measured-result figures")
    notebook = nb.v4.new_notebook(cells=cells, metadata={"kernelspec":
        {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nb.validate(notebook)
    nb.write(notebook, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("notebooks/exp06_mar_evaluation.ipynb"))
    args = parser.parse_args()
    build(args.root, args.output)

