from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.data_loader import GAS_DOWNLOAD_NAME, WORKBOOK, WORKSHEET_CSV, load_dataset


class LocalDatasetTests(TestCase):
    def test_official_gas_download_name_is_selected(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / GAS_DOWNLOAD_NAME
            archive.write_bytes(b"invalid archive")
            with self.assertRaisesRegex(RuntimeError, "Invalid dataset file"):
                load_dataset("gas_sensor", directory, download=False)

    def test_workbook_requires_explicit_conversion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / WORKBOOK).touch()
            with self.assertRaisesRegex(FileNotFoundError, "convert_credit_workbook"):
                load_dataset("credit_card", root, download=False)

    def test_converted_csv_requires_its_source_workbook(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / WORKSHEET_CSV).touch()
            with self.assertRaisesRegex(FileNotFoundError, "for provenance"):
                load_dataset("credit_card", root, download=False)
