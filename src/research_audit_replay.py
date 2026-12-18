"""Replay experiment verifiers without replacing their historical integrity reports."""
import importlib
import json
from pathlib import Path

from src.experiments.exp01_classical_baselines import save_json

ROOT = Path("results")


def replay():
    results = {}
    for path in sorted(ROOT.glob("exp0[1-7]_*")):
        exp = path.name.split("_")[0]
        try:
            results[exp] = {"status": "passed", **importlib.import_module(f"src.experiments.{exp}_verify").verify(path)}
        except Exception as error:
            results[exp] = {"status": "failed", "error": repr(error)}
        print(exp, results[exp]["status"], flush=True)
        save_json(ROOT / "research_summary" / "integrity_replay.json", results)


if __name__ == "__main__":
    replay()

