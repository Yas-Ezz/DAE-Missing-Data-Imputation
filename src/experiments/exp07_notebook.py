"""Execute and save a notebook displaying measured exp07 artifacts."""
import argparse
import base64
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import nbformat as nb


def build(root, output):
    intro = """# Exp07 · ReMasker (inductive adaptation)

The reduced CPU budget uses an independent implementation of tabular masked autoencoding. A transformer encoder consumes the observed feature tokens. A transformer decoder restores feature order and reconstructs the full row. Training combines visible and deliberately re-masked reconstruction error. Originally unavailable Protocol B cells enter neither the encoder nor the loss or normalization fit.

Use only the original training rows for fitting. Select the earliest checkpoint with the minimum masked validation RMSE. The holdout section uses the exact matched MCAR and MAR masks from exp06. Historical scores in the holdout tables come directly from the verified exp06 records. Timing here reruns only the frozen DAE and selected ReMasker models with identical preprocessing boundaries, CPU threads, masks and test rows.

Run instructions and the original ReMasker settings are in [the execution protocol](../documentation/exp07_execution.md). This is a reduced-budget comparison on a repeated benchmark."""
    validation = f"""from pathlib import Path
import csv, json

root = Path({root.as_posix()!r})
if not root.exists():
    root = Path('..') / root

def read(name):
    with (root / (name + '.csv')).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

print('Validation selection | dataset | protocol | seed | epoch | RMSE')
for r in read('validation'):
    print(r['dataset'], r['protocol'], r['seed'], r['best_epoch'], round(float(r['validation_rmse']), 4))
"""
    holdout = """print('Held-out scores | dataset | protocol | rate | mechanism | model | metric | mean ± sample SD')
for r in read('metrics_summary'):
    if r['metric'] in ('rmse', 'mae'):
        print(*(r[k] for k in ('dataset','protocol','requested_pct','mechanism','model','metric')),
              f"{float(r['mean']):.4f} ± {float(r['std']):.4f}")
"""
    paired = """for r in read('paired_summary'):
    if r['model']=='optimized_dae' and r['metric'] in ('rmse_delta','mae_delta'):
        print(r['dataset'],r['protocol'],r['requested_pct'],r['mechanism'],r['metric'],
              f"{float(r['mean']):+.4f} ± {float(r['std']):.4f}")
print({k:v for k,v in json.loads((root/'integrity.json').read_text()).items() if k!='verified_reference_hashes'})
"""
    figures = """class PNG:
    def __init__(self, path):
        self.path = path
    def _repr_png_(self):
        return self.path.read_bytes()

for path in sorted((root/'figures').glob('*.png')):
    display(PNG(path))
"""
    cells = [nb.v4.new_markdown_cell(intro), nb.v4.new_code_cell(validation),
             nb.v4.new_markdown_cell("## Held-out evaluation"), nb.v4.new_code_cell(holdout),
             nb.v4.new_markdown_cell("## Paired changes relative to the frozen DAE"), nb.v4.new_code_cell(paired),
             nb.v4.new_code_cell(figures)]
    scope = {}
    for i,cell in enumerate((cells[1], cells[3], cells[5]),1):
        out = StringIO()
        with redirect_stdout(out):
            exec(cell.source,scope)
        cell.execution_count = i
        cell.outputs = [nb.v4.new_output("stream",name="stdout",text=out.getvalue())]

    def display(image):
        output = nb.v4.new_output("display_data", metadata={},
                                  data={"image/png":base64.b64encode(image._repr_png_()).decode("ascii")})
        cells[-1].outputs.append(output)

    scope["display"] = display
    cells[-1].execution_count = 4
    exec(cells[-1].source,scope)
    if len(cells[-1].outputs)!=8:
        raise ValueError("Eight figure outputs required")
    notebook = nb.v4.new_notebook(cells=cells,metadata={"kernelspec":
        {"display_name":"Python 3","language":"python","name":"python3"}})
    nb.validate(notebook)
    nb.write(notebook,output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path,default=Path("notebooks/exp07_remasker_comparison.ipynb"))
    args = parser.parse_args()
    build(args.root,args.output)

