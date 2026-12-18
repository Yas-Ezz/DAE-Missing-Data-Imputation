"""Load official UCI files and flag data-quality issues."""
import csv
import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

UCI = "https://archive.ics.uci.edu/static/public"
SOURCES = {
    "credit_card": (f"{UCI}/350/data.csv", "credit_card.csv", "10.24432/C55S3H"),
    "gas_sensor": (f"{UCI}/224/gas%2Bsensor%2Barray%2Bdrift%2Bdataset.zip", "gas_sensor.zip", "10.24432/C5RP6W"),
}
WORKBOOK = "default of credit card clients.xls"
WORKSHEET_CSV = "credit_card_from_xls.csv"
GAS_DOWNLOAD_NAME = "gas+sensor+array+drift+dataset.zip"
PAY = ("PAY_0", *(f"PAY_{i}" for i in range(2, 7)))
CREDIT_NAMES = (
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", *PAY,
    *(f"BILL_AMT{i}" for i in range(1, 7)), *(f"PAY_AMT{i}" for i in range(1, 7)),
)
DOCUMENTED_CODES = {
    "SEX": (1, 2), "EDUCATION": (1, 2, 3, 4), "MARRIAGE": (1, 2, 3),
    **{name: (-1, *range(1, 10)) for name in PAY},
}


@dataclass
class Dataset:
    values: np.ndarray
    names: tuple[str, ...]
    feature_types: dict
    provenance: dict
    quality: dict
    batches: np.ndarray | None


def _download(url, path):
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=30) as response:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
        temporary.replace(path)
    except OSError as exc:
        raise RuntimeError(f"Acquisition failed for {url}; download it to {path}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _number(token):
    return np.nan if token.strip().lower() in {"", "?", "na", "nan", "null", "n/a"} else float(token)


def _credit(path):
    columns = [f"X{i}" for i in range(1, 24)]
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["ID", *columns, "Y"]:
            raise ValueError("Unexpected UCI Credit Card CSV header")
        rows = []
        for line, row in enumerate(reader, 2):
            if len(row) != 25:
                raise ValueError(f"Incorrect column count at CSV line {line}")
            rows.append([_number(value) for value in row[1:-1]])
    return np.array(rows), CREDIT_NAMES, None


def _gas(path):
    rows, batches = [], []
    with zipfile.ZipFile(path) as archive:
        for batch in range(1, 11):
            matches = [name for name in archive.namelist()
                       if PurePosixPath(name).name == f"batch{batch}.dat"]
            if len(matches) != 1:
                raise ValueError(f"Expected one batch{batch}.dat in the Gas Sensor archive")
            with io.TextIOWrapper(archive.open(matches[0]), encoding="ascii") as handle:
                for line, record in enumerate(handle, 1):
                    fields = record.split()
                    if not fields or fields[0] not in {"1", "2", "3", "4", "5", "6"}:
                        raise ValueError(f"Invalid gas class in batch {batch}, line {line}")
                    row = np.full(128, np.nan)
                    seen = set()
                    for pair in fields[1:]:
                        key, value = pair.split(":")
                        index = int(key)
                        if not 1 <= index <= 128 or index in seen:
                            raise ValueError(f"Invalid feature index in batch {batch}, line {line}")
                        row[index - 1] = _number(value)
                        seen.add(index)
                    rows.append(row)
                    batches.append(batch)
    return np.array(rows), tuple(f"sensor_feature_{i}" for i in range(1, 129)), np.array(batches)


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_dataset(name, raw_dir="data/raw", *, download=True):
    """Read a cached or official downloadable file and return a quality report."""
    if name not in SOURCES:
        raise ValueError(f"Unknown dataset {name!r}")
    url, filename, doi = SOURCES[name]
    raw_dir = Path(raw_dir)
    path = raw_dir / filename
    workbook = raw_dir / WORKBOOK
    worksheet_csv = raw_dir / WORKSHEET_CSV
    is_credit = name == "credit_card"
    converted = is_credit and not path.is_file() and worksheet_csv.is_file()
    if converted:
        if not workbook.is_file():
            raise FileNotFoundError(f"Keep the source workbook at {workbook} for provenance.")
        path = worksheet_csv
        url = f"{UCI}/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip"
    elif not is_credit and not path.is_file() and (raw_dir / GAS_DOWNLOAD_NAME).is_file():
        path = raw_dir / GAS_DOWNLOAD_NAME
    if not path.is_file():
        if not download:
            hint = " Or run data/convert_credit_workbook.ps1." if is_credit and workbook.is_file() else ""
            raise FileNotFoundError(f"{path} is absent. Download {url} to this path.{hint}")
        _download(url, path)
    try:
        values, names, batches = (_credit if is_credit else _gas)(path)
        expected = (30000, 23) if is_credit else (13910, 128)
        if values.shape != expected:
            raise ValueError(f"Expected {expected}, got {values.shape}")
        provenance = {"url": url, "doi": doi, "sha256": _sha256(path), "file": path.name}
        if converted:
            provenance["source_workbook"] = {"file": workbook.name, "sha256": _sha256(workbook)}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f"Invalid dataset file {path}: {exc}") from exc
    complete = values[np.isfinite(values).all(axis=1)]
    _, multiplicities = np.unique(complete, axis=0, return_counts=True)
    quality = {
        "missing_by_feature": dict(zip(names, np.isnan(values).sum(axis=0).tolist())),
        "infinite_by_feature": dict(zip(names, np.isinf(values).sum(axis=0).tolist())),
        "outside_documented_codes": {},
        "code_counts": {},
        "duplicate_feature_rows": {
            "complete_rows_checked": len(complete),
            "extra_rows": int((multiplicities - 1).sum()),
            "groups": int((multiplicities > 1).sum()),
            "rows_in_groups": int(multiplicities[multiplicities > 1].sum()),
        },
    }
    if batches is not None:
        quality["batch_sizes"] = dict(zip(map(str, range(1, 11)), np.bincount(batches, minlength=11)[1:].tolist()))
    types = dict.fromkeys(names, "continuous")
    if is_credit:
        for column, codes in DOCUMENTED_CODES.items():
            types[column] = "ordinal" if column in PAY else "categorical"
            data = values[:, names.index(column)]
            counts_by_code = np.unique(data[np.isfinite(data)], return_counts=True)
            quality["code_counts"][column] = dict(zip(
                map(str, counts_by_code[0]), counts_by_code[1].tolist()
            ))
            invalid = data[np.isfinite(data) & ~np.isin(data, codes)]
            codes_found, counts = np.unique(invalid, return_counts=True)
            quality["outside_documented_codes"][column] = dict(zip(
                map(str, codes_found), counts.tolist()
            ))
    return Dataset(values, names, types, provenance, quality, batches)

