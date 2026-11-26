"""Pengaturan jalur file."""
import os
from pathlib import Path


def find_data_path(root: Path) -> Path:
    """Cari CSV Kaggle: variabel lingkungan TTKI_DATA, atau CSV pertama di folder data/."""
    env = os.environ.get("TTKI_DATA")
    if env:
        return Path(env)
    csvs = sorted((root / "data").glob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            "CSV tidak ditemukan. Unduh dari Kaggle (lihat data/README.md) dan taruh di folder data/, "
            "atau set variabel lingkungan TTKI_DATA ke jalur file CSV."
        )
    return csvs[0]
