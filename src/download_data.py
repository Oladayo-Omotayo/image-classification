"""Download the CIFAR-10 dataset (Python version) from the University of Toronto.

The dataset itself is never committed to this repository (see .gitignore);
this script fetches it into ``data/`` and verifies its checksum.

Source: https://www.cs.toronto.edu/~kriz/cifar.html
Citation: Krizhevsky, A., Nair, V. & Hinton, G. (2009).
"Learning Multiple Layers of Features from Tiny Images."
"""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
# MD5 published for cifar-10-python.tar.gz; verified against a fresh download.
EXPECTED_MD5 = "c58f30108f718f92721af3b95e74349a"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARCHIVE = DATA_DIR / "cifar-10-python.tar.gz"
EXTRACTED = DATA_DIR / "cifar-10-batches-py"


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_data() -> Path:
    """Download (if needed), verify and extract CIFAR-10. Returns the batch dir."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE.exists() or _md5(ARCHIVE) != EXPECTED_MD5:
        print(f"Downloading CIFAR-10 (~163 MB) from {URL} ...")
        urllib.request.urlretrieve(URL, ARCHIVE)
        actual = _md5(ARCHIVE)
        if actual != EXPECTED_MD5:
            raise RuntimeError(
                f"Checksum mismatch for {ARCHIVE.name}: got {actual}, "
                f"expected {EXPECTED_MD5}. Delete the file and retry."
            )
        print("Checksum verified.")

    if not (EXTRACTED / "data_batch_1").exists():
        print(f"Extracting to {DATA_DIR} ...")
        with tarfile.open(ARCHIVE, "r:gz") as tar:
            tar.extractall(DATA_DIR, filter="data")

    return EXTRACTED


if __name__ == "__main__":
    print(f"CIFAR-10 ready at: {ensure_data()}")
