"""Download, load and split the PlantVillage subset used in this project.

The images come from the PlantVillage dataset (Mohanty, Hughes and Salathé, 2016),
pulled one by one from the GitHub copy at spMohanty/PlantVillage-Dataset. Which
images are used is fixed by ``manifest.csv``, so every run sees the same 1,652 files.

PlantVillage photographs most leaves several times (usually four shots per leaf).
The ``group`` column holds the leaf id from the dataset's own leaf map where it
exists, so photos of one leaf never end up on both sides of a split.
"""

from __future__ import annotations

import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.csv"
DATA_DIR = HERE / "data" / "images"
BASE_URL = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/"
IMAGE_SIZE = 128
CLASS_NAMES = [
    "corn_common_rust",
    "corn_healthy",
    "potato_early_blight",
    "potato_healthy",
    "tomato_bacterial_spot",
    "tomato_healthy",
]


def read_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fetch(row: dict, data_dir: Path, session: requests.Session) -> bool:
    target = data_dir / row["path"]
    if target.exists() and target.stat().st_size > 0:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(BASE_URL + quote(row["path"]), timeout=60)
    resp.raise_for_status()
    target.write_bytes(resp.content)
    return True


def download(data_dir: Path = DATA_DIR, workers: int = 16) -> int:
    """Download every image in the manifest that is not on disk yet. Returns the number fetched."""
    rows = read_manifest()
    with requests.Session() as session, ThreadPoolExecutor(workers) as pool:
        fetched = sum(pool.map(lambda r: _fetch(r, data_dir, session), rows))
    return fetched


def load_image(path: Path | str, size: int = IMAGE_SIZE) -> np.ndarray:
    """Read one image as an RGB uint8 array of shape (size, size, 3)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def load_dataset(size: int = IMAGE_SIZE, data_dir: Path = DATA_DIR):
    """Return images (N, size, size, 3) uint8, labels (N,) str and leaf groups (N,) str.

    Labels are read from the manifest, never inferred from folder order.
    """
    rows = read_manifest()
    images = np.stack([load_image(data_dir / r["path"], size) for r in rows])
    labels = np.array([r["label"] for r in rows])
    groups = np.array([r["label"] + "/" + r["group"] for r in rows])
    return images, labels, groups


def grouped_split(labels, groups, test_size: float = 0.2, seed: int = 42):
    """Split indices so that each class keeps roughly ``test_size`` of its leaves in the test part
    and no leaf is on both sides."""
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(labels):
        cls_groups = np.unique(groups[labels == cls])
        rng.shuffle(cls_groups)
        n_test = max(1, round(len(cls_groups) * test_size))
        test_groups = set(cls_groups[:n_test])
        for i in np.flatnonzero(labels == cls):
            (test_idx if groups[i] in test_groups else train_idx).append(i)
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


if __name__ == "__main__":
    n = download()
    print(f"fetched {n} images into {DATA_DIR}", file=sys.stderr)
