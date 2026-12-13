#!/usr/bin/env python3
"""Download the ConGLUDe training data and the structures it references.

The script downloads:

1. ``SB_train_val.zip`` and ``LB_train_val.zip`` from Zenodo record 20354834.
2. All PDB structures listed in ``SB_train_val`` and ``LB_train_val``.
3. AlphaFold v4 structures listed in ``LB_train_val``.

The official ``LB_train_val`` archive already contains processed protein
graphs, raw ligand SMILES, ligand features, and protein sequences. The
``SB_train_val`` archive contains only PDB IDs, so its protein structures are
downloaded from RCSB and its ligands are extracted later by ConGLUDe's
``process_data.py``.

Usage:
    python helper_scripts/download_conglude_training.py
    python helper_scripts/download_conglude_training.py --skip-lb-structures
    python helper_scripts/download_conglude_training.py --skip-sb-structures
    python helper_scripts/download_conglude_training.py --retry-failed
    python helper_scripts/download_conglude_training.py --process-sb
    python helper_scripts/download_conglude_training.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CONGLUDE_DIR = ROOT / "conglude"
DEFAULT_DATA_DIR = CONGLUDE_DIR / "data"
ZENODO_BASE = "https://zenodo.org/api/records/20354834/files"
RCSB_BASE = "https://files.rcsb.org/download"
ALPHAFOLD_BASE = "https://alphafold.ebi.ac.uk/files"
USER_AGENT = "AI4DRUGS-ConGLUDe-Training-Downloader/1.0"
CHUNK_SIZE = 8 * 1024 * 1024

ARCHIVES = {
    "SB_train_val": {
        "size": 252_961,
        "md5": "070df6bb4a959fbfda5481f77bf77a72",
    },
    "LB_train_val": {
        "size": 7_855_192_840,
        "md5": "cfd25fcc9c275b994560b0a6d0dd1147",
    },
}

EXPECTED_PROTEINS = {
    "SB_train_val": 23_553,
    "LB_train_val": 2_216,
}


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1000
    return f"{size:.2f} TB"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_ids(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"Required ID file not found: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        return sum(1 for line in handle if line.strip())


def read_failed_ids(path: Path) -> list[str]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [row["protein_id"] for row in csv.DictReader(handle, delimiter="\t") if row.get("protein_id")]


def fetch_to_file(url: str, target: Path, timeout: int, retries: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(retries):
        delay = 2**attempt
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response, target.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            if target.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            last_error = None
            return
        except HTTPError as exc:
            last_error = exc
            target.unlink(missing_ok=True)
            if exc.code in (404, 410):
                break
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = max(10.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = 10.0 * (attempt + 1)
        except (URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            target.unlink(missing_ok=True)
        if attempt + 1 < retries:
            time.sleep(delay)
    if isinstance(last_error, HTTPError):
        raise last_error
    raise RuntimeError(str(last_error) if last_error else "download failed")


def download_archive(name: str, url: str, target: Path, overwrite: bool) -> None:
    info = ARCHIVES[name]
    expected_size = info["size"]
    expected_md5 = info["md5"]

    if target.exists() and not overwrite:
        if target.stat().st_size == expected_size and md5_file(target) == expected_md5:
            print(f"Archive already present and verified: {target}")
            return
        if target.stat().st_size > expected_size:
            target.unlink()

    target.parent.mkdir(parents=True, exist_ok=True)
    start = 0 if overwrite else (target.stat().st_size if target.exists() else 0)
    if overwrite and target.exists():
        target.unlink()

    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"

    print(f"Downloading {url}")
    try:
        response = urlopen(Request(url, headers=headers), timeout=120)
    except HTTPError:
        if not start:
            raise
        start = 0
        response = urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)

    mode = "ab" if start and response.status == 206 else "wb"
    if mode == "wb":
        start = 0

    digest = hashlib.md5()
    if start:
        with target.open("rb") as existing:
            while True:
                chunk = existing.read(CHUNK_SIZE)
                if not chunk:
                    break
                digest.update(chunk)

    downloaded = start
    began = time.monotonic()
    last_report = 0.0
    with target.open(mode) as handle, response:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)

            now = time.monotonic()
            if now - last_report >= 5.0:
                speed = (downloaded - start) / max(now - began, 1e-9)
                print(
                    f"  {human_size(downloaded)} / {human_size(expected_size)}  "
                    f"{human_size(speed)}/s",
                    flush=True,
                )
                last_report = now

    final_size = target.stat().st_size
    if final_size != expected_size:
        raise SystemExit(f"Size mismatch for {target}: got {final_size:,}, expected {expected_size:,}")
    if digest.hexdigest() != expected_md5:
        raise SystemExit(f"MD5 mismatch for {target}")
    print(f"Verified: {target} ({human_size(final_size)})")


def expected_extracted_file(archive_name: str, archive_dir: Path) -> Path:
    return archive_dir / archive_name / "info" / "protein_ids.txt"


def extract_archive(zip_path: Path, archive_dir: Path, archive_name: str, overwrite: bool) -> None:
    target_dir = archive_dir / archive_name
    expected = expected_extracted_file(archive_name, archive_dir)

    if expected.is_file() and not overwrite:
        print(f"Archive already extracted: {target_dir}")
        return

    if target_dir.exists() and overwrite:
        shutil.rmtree(target_dir)

    archive_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path} -> {archive_dir}")
    root = archive_dir.resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.infolist():
            destination = (archive_dir / member.filename).resolve()
            if destination != root and root not in destination.parents:
                raise SystemExit(f"Unsafe path in archive: {member.filename}")
        archive.extractall(archive_dir)

    if not expected.is_file():
        raise SystemExit(f"Extraction did not produce expected file: {expected}")
    print(f"Extracted: {target_dir}")


def download_gzip_member(url: str, target: Path, timeout: int, retries: int) -> None:
    temporary_gz = target.with_name(target.name + ".part.gz")
    temporary_pdb = target.with_name(target.name + ".part")
    try:
        fetch_to_file(url, temporary_gz, timeout, retries)
        with gzip.open(temporary_gz, "rb") as source, temporary_pdb.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        os.replace(temporary_pdb, target)
    finally:
        temporary_gz.unlink(missing_ok=True)
        temporary_pdb.unlink(missing_ok=True)


def convert_cif_to_pdb(cif_path: Path, pdb_path: Path) -> None:
    try:
        from Bio.PDB import MMCIFParser, PDBIO
    except ImportError as exc:
        raise RuntimeError("Biopython is required for mmCIF-to-PDB conversion") from exc

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("structure", str(cif_path))
    if not structure:
        raise RuntimeError("empty mmCIF structure")
    writer = PDBIO()
    writer.set_structure(structure[0])
    writer.save(str(pdb_path))


def download_cif_structure(pdb_id: str, target: Path, timeout: int, retries: int) -> None:
    cif_gz = target.with_name(target.name + ".part.cif.gz")
    cif_path = target.with_name(target.name + ".part.cif")
    pdb_tmp = target.with_name(target.name + ".part")
    try:
        fetch_to_file(f"{RCSB_BASE}/{pdb_id}.cif.gz", cif_gz, timeout, retries)
        with gzip.open(cif_gz, "rb") as source, cif_path.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=1024 * 1024)
        convert_cif_to_pdb(cif_path, pdb_tmp)
        os.replace(pdb_tmp, target)
    finally:
        cif_gz.unlink(missing_ok=True)
        cif_path.unlink(missing_ok=True)
        pdb_tmp.unlink(missing_ok=True)


def download_pdb_structure(pdb_id: str, target: Path, timeout: int, retries: int) -> tuple[str, str]:
    errors = []
    for suffix, source in (("pdb1.gz", "pdb1"), ("pdb.gz", "pdb")):
        try:
            download_gzip_member(f"{RCSB_BASE}/{pdb_id}.{suffix}", target, timeout, retries)
            return "downloaded", source
        except HTTPError as exc:
            if exc.code in (404, 410):
                errors.append(f"{source}: HTTP {exc.code}")
                continue
            errors.append(f"{source}: HTTP {exc.code}")
        except Exception as exc:
            errors.append(f"{source}: {exc}")

    try:
        download_cif_structure(pdb_id, target, timeout, retries)
        return "downloaded", "cif"
    except HTTPError as exc:
        errors.append(f"cif: HTTP {exc.code}")
    except Exception as exc:
        errors.append(f"cif: {exc}")

    raise RuntimeError("; ".join(errors))


def download_alphaFold_structure(alphaFold_id: str, target: Path, timeout: int, retries: int) -> tuple[str, str]:
    temporary = target.with_name(target.name + ".part")
    errors = []
    urls = [
        f"{ALPHAFOLD_BASE}/{alphaFold_id}-F1-model_v4.pdb",
        f"{ALPHAFOLD_BASE}/{alphaFold_id}-F1-model_v6.pdb",
    ]
    try:
        for url in urls:
            try:
                fetch_to_file(url, temporary, timeout, retries)
                os.replace(temporary, target)
                return "downloaded", url.rsplit("_", 1)[-1].removesuffix(".pdb")
            except HTTPError as exc:
                errors.append(f"{url}: HTTP {exc.code}")
            except Exception as exc:
                errors.append(f"{url}: {exc}")

        uniprot = alphaFold_id.removeprefix("AF-")
        try:
            with urlopen(
                Request(
                    f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}",
                    headers={"User-Agent": USER_AGENT},
                ),
                timeout=timeout,
            ) as response:
                predictions = json.load(response)
            for prediction in predictions:
                url = prediction.get("pdbUrl")
                if not url:
                    continue
                try:
                    fetch_to_file(url, temporary, timeout, retries)
                    os.replace(temporary, target)
                    return "downloaded", "alphafold-api"
                except Exception as exc:
                    errors.append(f"{url}: {exc}")
        except Exception as exc:
            errors.append(f"AlphaFold API: {exc}")

        raise RuntimeError("; ".join(errors))
    finally:
        temporary.unlink(missing_ok=True)


def download_structure(
    protein_id: str,
    pdb_dir: Path,
    overwrite: bool,
    timeout: int,
    retries: int,
) -> tuple[str, str, str, str]:
    target = pdb_dir / f"{protein_id}.pdb"
    if target.is_file() and target.stat().st_size > 0 and not overwrite:
        return protein_id, "skipped", "existing", ""

    try:
        if protein_id.startswith("AF-"):
            status, source = download_alphaFold_structure(protein_id, target, timeout, retries)
        else:
            status, source = download_pdb_structure(protein_id, target, timeout, retries)
        return protein_id, status, source, ""
    except Exception as exc:
        return protein_id, "failed", "none", str(exc)


def download_structures(
    protein_ids: list[str],
    pdb_dir: Path,
    workers: int,
    overwrite: bool,
    timeout: int,
    retries: int,
    failures_path: Path,
) -> dict[str, int]:
    pdb_dir.mkdir(parents=True, exist_ok=True)
    unique_ids = sorted(set(protein_ids))
    counts = {"requested": len(unique_ids), "downloaded": 0, "skipped": 0, "failed": 0}
    failures: list[tuple[str, str, str, str]] = []

    print(f"Downloading {len(unique_ids):,} unique protein structures with {workers} workers")
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(download_structure, protein_id, pdb_dir, overwrite, timeout, retries)
            for protein_id in unique_ids
        ]
        for future in as_completed(futures):
            protein_id, status, source, error = future.result()
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failures.append((protein_id, status, source, error))
            completed += 1
            if completed % 100 == 0 or completed == len(unique_ids):
                print(
                    f"  structures {completed:,}/{len(unique_ids):,} "
                    f"downloaded={counts['downloaded']:,} "
                    f"skipped={counts['skipped']:,} "
                    f"failed={counts['failed']:,}",
                    flush=True,
                )

    with failures_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["protein_id", "status", "source", "error"])
        writer.writerows(failures)

    return counts


def run_process_sb(data_dir: Path, python: Path) -> None:
    if data_dir.resolve() != DEFAULT_DATA_DIR.resolve():
        print(
            "Skipping process_data.py: it uses the default conglude/data paths. "
            "Run it manually with --data-dir equal to conglude/data.",
            file=sys.stderr,
        )
        return
    script = CONGLUDE_DIR / "process_data.py"
    if not script.is_file():
        raise SystemExit(f"ConGLUDe process_data.py not found: {script}")
    command = [str(python), str(script), "--dataset_name", "SB_train_val"]
    print("Running:", " ".join(command))
    subprocess.run(command, cwd=CONGLUDE_DIR, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download ConGLUDe training archives, PDB structures, and AlphaFold structures.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--download-dir", type=Path, default=None)
    parser.add_argument("--pdb-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-archives", action="store_true")
    parser.add_argument("--skip-sb-structures", action="store_true")
    parser.add_argument("--skip-lb-structures", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry only failed or missing structures; existing files are skipped.",
    )
    parser.add_argument("--process-sb", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    download_dir = (args.download_dir or data_dir / "downloads").expanduser().resolve()
    archive_dir = data_dir / "datasets" / "train_val_datasets"
    pdb_dir = (args.pdb_dir or data_dir / "pdb_files").expanduser().resolve()
    manifest_path = (args.manifest or data_dir / "conglude_training_download.json").expanduser().resolve()
    failures_path = data_dir / "conglude_training_structure_failures.tsv"

    if args.workers < 1 or args.workers > 64:
        raise SystemExit("--workers must be between 1 and 64")
    if args.retries < 1:
        raise SystemExit("--retries must be at least 1")

    if args.dry_run:
        print("DRY RUN")
        print(f"data_dir: {data_dir}")
        print(f"download_dir: {download_dir}")
        print(f"archive_dir: {archive_dir}")
        print(f"pdb_dir: {pdb_dir}")
        print(f"manifest: {manifest_path}")
        for name, info in ARCHIVES.items():
            print(f"archive: {name} ({info['size']:,} bytes, md5 {info['md5']})")
        print(f"skip_archives: {args.skip_archives}")
        print(f"skip_sb_structures: {args.skip_sb_structures}")
        print(f"skip_lb_structures: {args.skip_lb_structures}")
        print(f"retry_failed: {args.retry_failed}")
        print(f"process_sb: {args.process_sb}")
        return 0

    data_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(parents=True, exist_ok=True)

    archive_results = {}
    sb_ids: list[str] = []
    lb_ids: list[str] = []
    structure_ids: list[str] = []

    if args.retry_failed:
        failed_ids = read_failed_ids(failures_path)
        archive_ids: list[str] = []
        for name in ARCHIVES:
            ids_path = archive_dir / name / "info" / "protein_ids.txt"
            if ids_path.is_file():
                archive_ids.extend(read_ids(ids_path))
        missing_ids = [
            protein_id
            for protein_id in set(archive_ids)
            if not (pdb_dir / f"{protein_id}.pdb").is_file()
        ]
        structure_ids = sorted(set(failed_ids) | set(missing_ids))
        print(
            f"Retry mode: {len(failed_ids):,} failed IDs, "
            f"{len(missing_ids):,} missing IDs, "
            f"{len(structure_ids):,} unique structures to check"
        )
    else:
        if not args.skip_archives:
            for name in ARCHIVES:
                zip_path = download_dir / f"{name}.zip"
                if args.overwrite or not expected_extracted_file(name, archive_dir).is_file():
                    download_archive(
                        name,
                        f"{ZENODO_BASE}/{name}.zip/content",
                        zip_path,
                        args.overwrite,
                    )
                    extract_archive(zip_path, archive_dir, name, args.overwrite)
                else:
                    print(f"Archive already extracted: {archive_dir / name}")

                counts = {
                    "protein_ids": count_lines(expected_extracted_file(name, archive_dir)),
                }
                archive_results[name] = counts
                expected = EXPECTED_PROTEINS[name]
                if counts["protein_ids"] != expected:
                    print(
                        f"Warning: {name} has {counts['protein_ids']:,} protein IDs, "
                        f"expected {expected:,}",
                        file=sys.stderr,
                    )

        sb_ids_path = archive_dir / "SB_train_val" / "info" / "protein_ids.txt"
        lb_ids_path = archive_dir / "LB_train_val" / "info" / "protein_ids.txt"

        sb_ids = read_ids(sb_ids_path) if sb_ids_path.is_file() else []
        lb_ids = read_ids(lb_ids_path) if lb_ids_path.is_file() else []

        if args.process_sb and not sb_ids:
            raise SystemExit(f"Cannot process SB_train_val without IDs: {sb_ids_path}")

        if not args.skip_sb_structures:
            structure_ids.extend(sb_ids)
        if not args.skip_lb_structures:
            structure_ids.extend(lb_ids)

    structure_counts = {}
    if structure_ids:
        structure_counts = download_structures(
            structure_ids,
            pdb_dir,
            args.workers,
            args.overwrite,
            args.timeout,
            args.retries,
            failures_path,
        )
    else:
        print("Skipping structure downloads")

    if args.process_sb:
        run_process_sb(data_dir, Path(sys.executable))

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "ConGLUDe Zenodo record 20354834",
        "data_dir": str(data_dir),
        "archive_dir": str(archive_dir),
        "pdb_dir": str(pdb_dir),
        "archives": archive_results,
        "structures": structure_counts,
        "structure_failures": str(failures_path),
        "expected_proteins": EXPECTED_PROTEINS,
        "notes": [
            "SB_train_val contains only PDB ID lists; ligands are extracted from downloaded PDBs by process_data.py.",
            "LB_train_val contains processed protein graphs, raw ligand SMILES, and ligand features.",
            "LB_train_val raw PDB and AlphaFold structures are downloaded only when --skip-lb-structures is not set.",
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\nCONGLUDE TRAINING DOWNLOAD COMPLETE")
    print(json.dumps(manifest, indent=2))
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
