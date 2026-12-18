"""Inventory saved outputs and check the audit reruns against existing reports."""
from pathlib import Path

import nbformat

from src.experiments.exp01_classical_baselines import load_json, write_csv

ROOT = Path("results")
AUDIT = ROOT / "research_summary"
NEW = (24,24,6,132,180,240,48)
REUSED = (0,0,0,30,0,0,240)


def inventory():
    replay = load_json(AUDIT / "integrity_replay.json")
    rows = []
    for path, new, reused in zip(sorted(ROOT.glob("exp0[1-7]_*")), NEW, REUSED, strict=True):
        code = path.name[:5]
        historic = load_json(path / "integrity.json")
        result = replay[code]
        expected = next(historic[k] for k in ("verified_predictions","verified_prediction_artifacts") if k in historic)
        entries = next(historic[k] for k in ("masked_cells_replayed","scored_entries","scored_entries_across_artifacts") if k in historic)
        notebook = Path("notebooks") / f"{path.name}.ipynb"
        parsed = nbformat.read(notebook,as_version=4)
        nbformat.validate(parsed)
        cells = [c for c in parsed.cells if c.cell_type=="code"]
        errors = sum(o.output_type=="error" for c in cells for o in c.outputs)
        executed = sum(c.execution_count is not None and bool(c.outputs) for c in cells)
        figures = path/"figures"
        pngs = {p.stem for p in figures.glob("*.png") if p.stat().st_size}
        pdfs = {p.stem for p in figures.glob("*.pdf") if p.stat().st_size}
        if (result != {"status":"passed", **historic} or errors or not executed or not pdfs or pdfs != pngs):
            raise ValueError(f"Historical integrity or output inventory differs: {path}")
        rows.append(dict(experiment=path.name,replay=result["status"],verified_archives=expected,
                         scored_cells_in_replay=entries,new_holdout_predictions=new,reused_reference_predictions=reused,
                         epochs_or_fits_from_new_evaluations="see run manifest",
                         notebook=str(notebook.as_posix()),executed_cells_with_output=executed,
                         notebook_code_cells=len(cells),notebook_error_outputs=errors,figure_pairs=len(pdfs),
                         manifest=str((path/"run_manifest.json").as_posix()),
                         source_report=str((path/"integrity.json").as_posix())))
    write_csv(AUDIT/"experiment_completion.csv", rows)


if __name__=="__main__":
    inventory()

