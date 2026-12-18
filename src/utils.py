"""Experiment configuration."""
import json
from pathlib import Path


def load_config(path="configs/experiment_config.yaml"):
    """Read the repository's JSON-compatible YAML configuration."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

