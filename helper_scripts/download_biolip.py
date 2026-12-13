#!/usr/bin/env python3
"""Download the BioLiP3 data needed for ConGLUDe generalization testing.

Downloads annotations, ligand metadata, experimental affinity data, and the
experimental receptor/ligand structures. FASTA files and the full weekly
structure archives are intentionally skipped.

Output:
    data/biolip/
    ├── annotations/
    ├── ligands/
    ├── affinity/
    └── structures/

Usage:
    python helper_scripts/download_biolip.py
    python helper_scripts/download_biolip.py --skip-structures
    python helper_scripts/download_biolip.py --overwrite
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "data" / "biolip"
BASE = "https://zhanggroup.org/BioLiP"
CHUNK_SIZE = 8 * 1024 * 1024
USER_AGENT = "AI4DRUGS-BioLiP-Downloader/1.0"

FILES = [
    {
        "url": f"{BASE}/download/BioLiP.txt.gz",
        "path": "annotations/BioLiP.txt.gz",
        "size": 85_506_180,
        "kind": "gzip",
    },
    {
        "url": f"{BASE}/download/BioLiP_nr.txt.gz",
        "path": "annotations/BioLiP_nr.txt.gz",
        "size": 15_207_756,
        "kind": "gzip",
    },
    {
        "url": f"{BASE}/download/readme.txt",
        "path": "annotations/readme.txt",
        "size": None,
        "kind": "text",
    },
    {
        "url": f"{BASE}/data/ligand.tsv.gz",
        "path": "ligands/ligand.tsv.gz",
        "size": 8_915_324,
        "kind": "gzip",
    },
    {
        "url": f"{BASE}/download/readme_ligand.txt",
        "path": "ligands/readme_ligand.txt",
        "size": None,
        "kind": "text",
    },
    {
        "url": f"{BASE}/lh_3affinity_data/00_Experiments/experiments_affinity.tsv",
        "path": "affinity/experiments_affinity.tsv",
        "size": 36_087_375,
        "kind": "text",
    },
    {
        "url": f"{BASE}/download/readme_structure.txt",
        "path": "structures/readme_structure.txt",
        "size": None,
        "kind": "text",
    },
    {
        "url": f"{BASE}/lh_3affinity_data/00_Experiments/receptor.zip",
        "path": "structures/experimental_receptor.zip",
        "size": 1_599_456_225,
        "kind": "zip",
        "structures": True,
    },
    {
        "url": f"{BASE}/lh_3affinity_data/00_Experiments/ligand.zip",
        "path": "structures/experimental_ligand.zip",
        "size": 26_243_764,
        "kind": "zip",
        "structures": True,
    },
]


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} TB"


def download(url: str, target: Path, expected_size: int | None, overwrite: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not overwrite:
        current = target.stat().st_size
        if expected_size is None or current == expected_size:
            print(f"Already present: {target} ({human_size(current)})")
            return
        if current > expected_size:
            raise SystemExit(f"Existing file is larger than expected: {target}")
        print(f"Resuming {target.name} at {human_size(current)}")

    if overwrite and target.exists():
        target.unlink()

    start = target.stat().st_size if target.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"

    print(f"Downloading {url}")
    try:
        response = urlopen(Request(url, headers=headers), timeout=120)
    except (HTTPError, URLError) as exc:
        raise SystemExit(f"Download failed for {url}: {exc}") from exc

    mode = "wb"
    if start and response.status == 206:
        mode = "ab"
    elif start:
        print("Server did not honor resume; restarting from byte 0")
        start = 0

    downloaded = start
    last_report = 0.0
    began = time.monotonic()
    with target.open(mode) as handle, response:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)

            now = time.monotonic()
            if now - last_report >= 5.0:
                speed = (downloaded - start) / max(now - began, 1e-9)
                print(
                    f"  {human_size(downloaded)}"
                    + (f" / {human_size(expected_size)}" if expected_size else "")
                    + f"  {human_size(speed)}/s",
                    flush=True,
                )
                last_report = now

    final_size = target.stat().st_size
    if expected_size is not None and final_size != expected_size:
        raise SystemExit(
            f"Size mismatch for {target}: got {final_size:,}, expected {expected_size:,}"
        )
    print(f"Complete: {target} ({human_size(final_size)})")


def verify(path: Path, kind: str) -> None:
    if kind == "gzip":
        with gzip.open(path, "rb") as handle:
            while handle.read(CHUNK_SIZE):
                pass
    elif kind == "zip":
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise SystemExit(f"Corrupt ZIP member in {path}: {bad}")
    elif kind == "text":
        if path.stat().st_size == 0:
            raise SystemExit(f"Empty text file: {path}")
    print(f"Verified: {path.name}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download BioLiP3 annotations, affinity data, and experimental structures.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-structures", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = [
        item for item in FILES if not (args.skip_structures and item.get("structures"))
    ]

    for item in selected:
        target = output_dir / item["path"]
        download(item["url"], target, item["size"], args.overwrite)

    print("\nVerifying downloads...")
    for item in selected:
        verify(output_dir / item["path"], item["kind"])

    metadata = {
        "source": "BioLiP3",
        "base_url": BASE,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "output_dir": str(output_dir),
        "files": [
            {
                "path": item["path"],
                "url": item["url"],
                "bytes": (output_dir / item["path"]).stat().st_size,
            }
            for item in selected
        ],
    }
    metadata_path = output_dir / "download_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    total = sum((output_dir / item["path"]).stat().st_size for item in selected)
    print(f"\nBioLiP download complete: {human_size(total)}")
    print(f"Folder: {output_dir}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
