#!/usr/bin/env python3
"""Download the BindCLIP/DrugCLIP retrieval ligand library.

Downloads ``mols.lmdb`` from the public DrugCLIP Google Drive ``retrieval``
folder and stores it under ``data/screening library 2.0``.

The download supports resuming an interrupted transfer.

Usage:
    python "screening library scripts/download_bindclip_mols_lmdb.py"
    python "screening library scripts/download_bindclip_mols_lmdb.py" --force
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
FILE_ID = "17OjIF7_HgDcC72m-nyLU26o5jcR9U801"
URL = (
    "https://drive.usercontent.google.com/download"
    f"?id={FILE_ID}&export=download&confirm=t"
)
EXPECTED_SIZE = 4_684_730_368
DEFAULT_OUTPUT_DIR = ROOT / "data" / "screening library 2.0"
TARGET_NAME = "mols.lmdb"
CHUNK_SIZE = 8 * 1024 * 1024


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} TB"


def download(target: Path, expected_size: int, force: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        current = target.stat().st_size
        if current == expected_size:
            print(f"Already complete: {target} ({human_size(current)})")
            return
        if current > expected_size:
            raise SystemExit(
                f"Existing file is larger than expected: {current:,} > {expected_size:,}. "
                "Use --force to replace it."
            )
        print(f"Resuming partial download at {human_size(current)}")

    if force and target.exists():
        target.unlink()

    start = target.stat().st_size if target.exists() else 0
    headers = {"User-Agent": "AI4DRUGS-BindCLIP-LMDB-Downloader/1.0"}
    if start:
        headers["Range"] = f"bytes={start}-"

    request = Request(URL, headers=headers)
    print(f"Downloading: {URL}")
    print(f"Destination: {target}")
    print(f"Expected size: {human_size(expected_size)}")

    try:
        response = urlopen(request, timeout=120)
    except (HTTPError, URLError) as exc:
        raise SystemExit(f"Download request failed: {exc}") from exc

    mode = "wb"
    if start and response.status == 206:
        mode = "ab"
    elif start:
        print("Server did not honor resume; restarting from byte 0")
        start = 0

    downloaded = start
    last_report = 0.0
    started = time.monotonic()

    with target.open(mode) as handle, response:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)

            now = time.monotonic()
            if now - last_report >= 5.0:
                elapsed = max(now - started, 1e-9)
                speed = (downloaded - start) / elapsed
                percent = 100.0 * downloaded / expected_size
                print(
                    f"\r{percent:6.2f}%  {human_size(downloaded)} / "
                    f"{human_size(expected_size)}  {human_size(speed)}/s",
                    end="",
                    flush=True,
                )
                last_report = now

    print()
    final_size = target.stat().st_size
    if final_size != expected_size:
        raise SystemExit(
            f"Size mismatch: got {final_size:,} bytes, expected {expected_size:,}. "
            "Re-run the script to resume, or use --force."
        )

    print(f"Complete: {target} ({human_size(final_size)})")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the BindCLIP/DrugCLIP mols.lmdb ligand library.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete an existing partial/complete file and download from scratch.",
    )
    args = parser.parse_args()

    target = args.output_dir.expanduser().resolve() / TARGET_NAME
    download(target, EXPECTED_SIZE, args.force)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run the script to resume.", file=sys.stderr)
        raise SystemExit(130)
