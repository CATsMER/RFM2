from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from experiments.dataset_screening.specs import DATASET_ROOT, DatasetSpec


class DatasetUnavailable(RuntimeError):
    pass


def ensure_dataset_available(spec: DatasetSpec, *, skip_download: bool) -> Path:
    if spec.archive_path is None:
        raise DatasetUnavailable("No local archive path is configured.")
    if spec.archive_path.exists():
        return spec.archive_path

    if skip_download:
        if spec.key == "cdnow" and (DATASET_ROOT / "CDNOW_master.txt").exists():
            return DATASET_ROOT / "CDNOW_master.txt"
        raise DatasetUnavailable(f"Missing local archive: {spec.archive_path}")

    spec.archive_path.parent.mkdir(parents=True, exist_ok=True)
    if spec.direct_url:
        try:
            print(f"downloading {spec.direct_url} -> {spec.archive_path}", flush=True)
            _download_url(spec.direct_url, spec.archive_path)
            return spec.archive_path
        except (HTTPError, URLError, OSError) as exc:
            if spec.key == "cdnow" and (DATASET_ROOT / "CDNOW_master.txt").exists():
                return DATASET_ROOT / "CDNOW_master.txt"
            raise DatasetUnavailable(f"Direct download failed: {exc}") from exc

    if spec.kaggle_slug:
        return _download_with_kaggle(spec)

    raise DatasetUnavailable(spec.notes or "No direct download is available for this dataset.")


def _download_url(url: str, path: Path) -> None:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=120) as response, path.open("wb") as f:
        shutil.copyfileobj(response, f)


def _download_with_kaggle(spec: DatasetSpec) -> Path:
    kaggle = shutil.which("kaggle")
    if kaggle is None:
        raise DatasetUnavailable(
            "Kaggle CLI is not installed. Install/configure it, then run: "
            f"kaggle datasets download -d {spec.kaggle_slug} -p {spec.archive_path.parent}"
        )
    env = os.environ.copy()
    cmd = [kaggle, "datasets", "download", "-d", str(spec.kaggle_slug), "-p", str(spec.archive_path.parent)]
    completed = subprocess.run(cmd, check=False, text=True, capture_output=True, env=env)
    if completed.returncode != 0:
        raise DatasetUnavailable(f"Kaggle download failed: {completed.stderr.strip() or completed.stdout.strip()}")
    if spec.archive_path.exists():
        return spec.archive_path
    candidates = sorted(spec.archive_path.parent.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise DatasetUnavailable("Kaggle command finished but no zip archive was found.")
    candidates[0].rename(spec.archive_path)
    return spec.archive_path
