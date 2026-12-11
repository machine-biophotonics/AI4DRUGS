#!/usr/bin/env python3
"""Prepare an external ConGLUDe dataset from AlphaFold PDBs and embed it.

This helper does not modify anything inside conglude/. It creates the dataset
under data/conglude_datasets/<name>/ConGLUDe/data, writes ConGLUDe-safe protein
IDs, hardlinks the PDBs, and calls the existing conglude/embed_proteins.py.

Examples:
    python helper_scripts/embed_alphafold_proteome.py
    python helper_scripts/embed_alphafold_proteome.py --prepare-only
    python helper_scripts/embed_alphafold_proteome.py --smoke-only --smoke-count 2
    python helper_scripts/embed_alphafold_proteome.py --skip-smoke-test
    python helper_scripts/embed_alphafold_proteome.py --shard-size 2000
    python helper_scripts/embed_alphafold_proteome.py --shard-size 0
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AF_PDB_RE = re.compile(
    r"^AF-(?P<accession>[A-Za-z0-9]+)(?:-(?P<isoform>\d+))?(?:-(?P<fragment>F\d+))?-model_v(?P<version>\d+)\.pdb$"
)
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9-]+$")

COMBINE_SHARDS_CODE = r"""
import sys
from pathlib import Path
import numpy as np

final = Path(sys.argv[1])
shards = [Path(path) for path in sys.argv[2:]]
embeddings_dir = final / "embeddings"
predictions_dir = final / "predictions"
embeddings_dir.mkdir(parents=True, exist_ok=True)
predictions_dir.mkdir(parents=True, exist_ok=True)

protein_names = []
protein_arrays = []
pocket_names = []
pocket_arrays = []
pp_lines = []

for shard in shards:
    shard_embeddings = shard / "embeddings"
    protein_names.extend(
        (shard_embeddings / "protein_names.txt").read_text(encoding="utf-8").splitlines()
    )
    protein_arrays.append(np.load(shard_embeddings / "protein_embeddings.npy"))
    pocket_names.extend(
        (shard_embeddings / "pocket_names.txt").read_text(encoding="utf-8").splitlines()
    )
    pocket_arrays.append(np.load(shard_embeddings / "pocket_embeddings.npy"))
    lines = (shard / "predictions" / "pp_predictions.csv").read_text(encoding="utf-8").splitlines()
    if not pp_lines:
        pp_lines.extend(lines)
    else:
        pp_lines.extend(lines[1:])

protein = np.concatenate(protein_arrays, axis=0)
pocket = np.concatenate(pocket_arrays, axis=0)
np.save(embeddings_dir / "protein_embeddings.npy", protein)
np.save(embeddings_dir / "pocket_embeddings.npy", pocket)
(embeddings_dir / "protein_names.txt").write_text(
    "\n".join(protein_names) + "\n", encoding="utf-8"
)
(embeddings_dir / "pocket_names.txt").write_text(
    "\n".join(pocket_names) + "\n", encoding="utf-8"
)
(predictions_dir / "pp_predictions.csv").write_text(
    "\n".join(pp_lines) + "\n", encoding="utf-8"
)
print(f"Combined {len(shards)} shards: proteins={protein.shape}, pockets={pocket.shape}")
"""


def human_size(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} TB"


def slugify(value: str, separator: str = "-") -> str:
    return separator.join(re.findall(r"[A-Za-z0-9]+", value)).lower() or "dataset"


def parse_pdb_files(pdb_dir: Path) -> list[dict]:
    if not pdb_dir.is_dir():
        raise SystemExit(f"PDB directory not found: {pdb_dir}")

    paths = sorted(path for path in pdb_dir.iterdir() if path.is_file() and path.suffix == ".pdb")
    if not paths:
        raise SystemExit(f"No .pdb files found in {pdb_dir}")

    parsed = []
    for path in paths:
        match = AF_PDB_RE.match(path.name)
        if match:
            parsed.append(
                {
                    "source": path,
                    "accession": match.group("accession"),
                    "isoform": match.group("isoform") or "",
                    "fragment": match.group("fragment") or "",
                }
            )
            continue

        if "_" in path.stem:
            raise SystemExit(
                f"Unsupported PDB filename with underscore: {path.name}. "
                "ConGLUDe uses '_' as a delimiter, so IDs must not contain underscores."
            )
        parsed.append({"source": path, "accession": path.stem, "isoform": "", "fragment": ""})

    accession_counts = Counter(entry["accession"] for entry in parsed)
    used_ids: set[str] = set()

    for entry in parsed:
        base_parts = [entry["accession"]]
        if entry["isoform"]:
            base_parts.append(f"iso{entry['isoform']}")
        if accession_counts[entry["accession"]] > 1 or entry["isoform"]:
            if entry["fragment"]:
                base_parts.append(entry["fragment"])
        base_id = "-".join(base_parts)

        protein_id = base_id
        suffix = 2
        while protein_id in used_ids:
            protein_id = f"{base_id}-{suffix}"
            suffix += 1

        if not SAFE_ID_RE.match(protein_id):
            raise SystemExit(
                f"Unsafe protein ID '{protein_id}' from {entry['source'].name}. "
                "Only letters, digits, and hyphens are allowed."
            )

        entry["id"] = protein_id
        used_ids.add(protein_id)

    return sorted(parsed, key=lambda entry: entry["id"])


def prepare_dataset(entries: list[dict], dataset_dir: Path, force_links: bool = False) -> Path:
    started = time.time()
    data_dir = dataset_dir / "ConGLUDe" / "data"
    info_dir = data_dir / "info"
    pdb_dir = data_dir / "raw" / "pdb_files"
    info_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    protein_ids_path = info_dir / "protein_ids.txt"
    protein_ids_path.write_text("\n".join(entry["id"] for entry in entries) + "\n", encoding="utf-8")

    linked = 0
    copied = 0
    skipped = 0
    for entry in entries:
        source = entry["source"]
        target = pdb_dir / f"{entry['id']}.pdb"

        if target.exists():
            if not force_links:
                try:
                    if os.path.samefile(source, target):
                        entry["link_type"] = "hardlink"
                        skipped += 1
                        continue
                except FileNotFoundError:
                    pass
                if target.stat().st_size == source.stat().st_size:
                    entry["link_type"] = "existing"
                    skipped += 1
                    continue
            target.unlink()

        try:
            os.link(source, target)
            entry["link_type"] = "hardlink"
            linked += 1
        except OSError:
            shutil.copy2(source, target)
            entry["link_type"] = "copy"
            copied += 1

    mapping_lines = ["protein_id\tsource_file\taccession\tisoform\tfragment\tlink_type"]
    for entry in entries:
        mapping_lines.append(
            "\t".join(
                [
                    entry["id"],
                    str(entry["source"]),
                    entry["accession"],
                    entry.get("isoform", ""),
                    entry["fragment"],
                    entry.get("link_type", ""),
                ]
            )
        )
    (info_dir / "mapping.tsv").write_text("\n".join(mapping_lines) + "\n", encoding="utf-8")

    total_size = sum(entry["source"].stat().st_size for entry in entries)
    print(
        f"Prepared {len(entries)} protein IDs ({human_size(total_size)}) in {time.time() - started:.1f}s\n"
        f"  Dataset: {dataset_dir}\n"
        f"  PDB links: {linked} new, {copied} copied, {skipped} existing\n"
        f"  IDs: {protein_ids_path}\n"
        f"  Mapping: {info_dir / 'mapping.tsv'}"
    )
    return pdb_dir


def build_command(
    args: argparse.Namespace,
    dataset_dir: Path,
    results_dir: Path,
    pdb_dir: Path,
    num_workers: int,
) -> list[str]:
    command = [
        str(args.python),
        "-u",
        "embed_proteins.py",
        "--dataset_dir",
        str(dataset_dir),
        "--pdb_dir",
        str(pdb_dir),
        "--results_dir",
        str(results_dir),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(num_workers),
        "--device",
        args.device,
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def run_embedding(
    args: argparse.Namespace,
    dataset_dir: Path,
    results_dir: Path,
    pdb_dir: Path,
    label: str,
    protein_count: int,
) -> Path:
    started = time.time()
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = results_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = logs_dir / f"embed_{label}_{timestamp}.log"
    num_workers = max(1, min(args.num_workers, protein_count))

    command = build_command(args, dataset_dir, results_dir, pdb_dir, num_workers)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["PYTHONUNBUFFERED"] = "1"

    print(f"\n[{label}] Running {protein_count} proteins with {num_workers} workers:")
    print("  " + " ".join(command))
    print(f"[{label}] Log: {log_path}")

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=args.conglude_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                print(line, end="")
                log_file.write(line)
                log_file.flush()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
        return_code = process.wait()

    if return_code != 0:
        raise SystemExit(f"[{label}] embed_proteins.py failed with exit code {return_code}. See {log_path}")
    print(f"[{label}] Completed in {time.time() - started:.1f}s")
    return log_path


def read_npy_header(path: Path) -> tuple[tuple[int, ...], str]:
    with path.open("rb") as handle:
        magic = handle.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"Not a .npy file: {path}")
        major = handle.read(1)[0]
        handle.read(1)
        if major == 1:
            header_length = struct.unpack("<H", handle.read(2))[0]
        else:
            header_length = struct.unpack("<I", handle.read(4))[0]
        header = ast.literal_eval(handle.read(header_length).decode("latin1"))
    return tuple(header["shape"]), header["descr"]


def count_lines(path: Path) -> int | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def verify_results(dataset_dir: Path, results_dir: Path, label: str) -> bool:
    data_dir = dataset_dir / "ConGLUDe" / "data"
    embeddings_dir = results_dir / "embeddings"
    protein_names_path = embeddings_dir / "protein_names.txt"
    pocket_names_path = embeddings_dir / "pocket_names.txt"
    protein_embedding_path = embeddings_dir / "protein_embeddings.npy"
    pocket_embedding_path = embeddings_dir / "pocket_embeddings.npy"
    processed_ids_path = data_dir / "info" / "processed_protein_ids.txt"
    failed_path = data_dir / "info" / "processing_failed.csv"
    input_ids_path = data_dir / "info" / "protein_ids.txt"
    pp_path = results_dir / "predictions" / "pp_predictions.csv"

    missing = [
        str(path)
        for path in (
            protein_names_path,
            pocket_names_path,
            protein_embedding_path,
            pocket_embedding_path,
        )
        if not path.is_file()
    ]
    if missing:
        print(f"[{label}] Verification failed; missing files:")
        for path in missing:
            print(f"  {path}")
        return False

    protein_names = protein_names_path.read_text(encoding="utf-8").splitlines()
    pocket_names = pocket_names_path.read_text(encoding="utf-8").splitlines()
    protein_shape, protein_dtype = read_npy_header(protein_embedding_path)
    pocket_shape, pocket_dtype = read_npy_header(pocket_embedding_path)

    input_count = count_lines(input_ids_path)
    processed_count = count_lines(processed_ids_path)
    failed_count = count_lines(failed_path)
    pp_count = count_lines(pp_path)

    print(f"\n[{label}] Verification")
    print(f"  Protein embeddings: {protein_shape} {protein_dtype}")
    print(f"  Protein names: {len(protein_names)}")
    print(f"  Pocket embeddings: {pocket_shape} {pocket_dtype}")
    print(f"  Pocket names: {len(pocket_names)}")
    print(f"  Input IDs: {input_count}")
    print(f"  Processed IDs: {processed_count}")
    print(f"  Processing failures: {max((failed_count or 1) - 1, 0)}")
    print(f"  Pocket prediction rows: {max((pp_count or 1) - 1, 0)}")

    valid = True
    if protein_shape[0] != len(protein_names):
        print(f"[{label}] ERROR: protein embedding rows do not match protein_names.txt")
        valid = False
    if pocket_shape[0] != len(pocket_names):
        print(f"[{label}] ERROR: pocket embedding rows do not match pocket_names.txt")
        valid = False
    if protein_shape[0] == 0:
        print(f"[{label}] ERROR: no protein embeddings were produced")
        valid = False

    return valid


def combine_shard_results(
    args: argparse.Namespace,
    shard_results_dirs: list[Path],
    final_results_dir: Path,
) -> None:
    print(f"\nCombining {len(shard_results_dirs)} shard results into {final_results_dir}")
    command = [
        str(args.python),
        "-c",
        COMBINE_SHARDS_CODE,
        str(final_results_dir),
        *[str(path) for path in shard_results_dirs],
    ]
    subprocess.run(command, check=True)

    embeddings_dir = final_results_dir / "embeddings"
    protein_names = (embeddings_dir / "protein_names.txt").read_text(encoding="utf-8").splitlines()
    pocket_names = (embeddings_dir / "pocket_names.txt").read_text(encoding="utf-8").splitlines()
    protein_shape, protein_dtype = read_npy_header(embeddings_dir / "protein_embeddings.npy")
    pocket_shape, pocket_dtype = read_npy_header(embeddings_dir / "pocket_embeddings.npy")

    print("\n[combined] Verification")
    print(f"  Protein embeddings: {protein_shape} {protein_dtype}")
    print(f"  Protein names: {len(protein_names)}")
    print(f"  Pocket embeddings: {pocket_shape} {pocket_dtype}")
    print(f"  Pocket names: {len(pocket_names)}")

    if protein_shape[0] == 0:
        raise SystemExit("Combined verification failed: no protein embeddings.")
    if protein_shape[0] != len(protein_names):
        raise SystemExit("Combined verification failed: protein embedding/name count mismatch.")
    if pocket_shape[0] != len(pocket_names):
        raise SystemExit("Combined verification failed: pocket embedding/name count mismatch.")


def run_sharded_embedding(
    args: argparse.Namespace,
    entries: list[dict],
    final_results_dir: Path,
) -> None:
    shard_size = args.shard_size
    total = len(entries)
    num_shards = (total + shard_size - 1) // shard_size
    shard_results_dirs: list[Path] = []

    print(f"\nRunning {total} proteins in {num_shards} shards of up to {shard_size}")

    for index, start in enumerate(range(0, total, shard_size)):
        stop = min(start + shard_size, total)
        shard_entries = entries[start:stop]
        shard_name = f"{args.name}-shard-{shard_size}-{index:02d}"
        shard_dataset_dir = args.dataset_root / shard_name
        shard_results_dir = args.results_root / shard_name
        marker = shard_results_dir / "shard_complete.json"
        label = f"shard-{index:02d}"

        if marker.is_file() and not args.overwrite:
            print(f"\n[{label}] Found completed shard marker; verifying existing output")
            if verify_results(shard_dataset_dir, shard_results_dir, label):
                shard_results_dirs.append(shard_results_dir)
                print(f"[{label}] Skipping completed shard")
                continue
            print(f"[{label}] Existing output is invalid; reprocessing shard")
            marker.unlink()

        pdb_dir = prepare_dataset(shard_entries, shard_dataset_dir, args.force_links)
        run_embedding(
            args,
            shard_dataset_dir,
            shard_results_dir,
            pdb_dir,
            label,
            len(shard_entries),
        )
        if not verify_results(shard_dataset_dir, shard_results_dir, label):
            raise SystemExit(f"Shard verification failed: {label}")

        marker_data = {
            "shard": index,
            "shard_size": shard_size,
            "start": start,
            "stop": stop,
            "input_count": len(shard_entries),
            "completed_at": datetime.now().isoformat(timespec="seconds"),
        }
        temporary_marker = marker.with_suffix(".tmp")
        temporary_marker.write_text(json.dumps(marker_data, indent=2) + "\n", encoding="utf-8")
        temporary_marker.replace(marker)
        shard_results_dirs.append(shard_results_dir)

    combine_shard_results(args, shard_results_dirs, final_results_dir)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare and embed AlphaFold proteins with ConGLUDe (no ConGLUDe code changes).",
    )
    parser.add_argument("--pdb-dir", type=Path, default=ROOT / "data" / "alphafold_proteins" / "Escherichia_coli")
    parser.add_argument("--name", help="Dataset name (default: derived from the PDB directory).")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "conglude_datasets")
    parser.add_argument("--results-root", type=Path, default=ROOT / "data" / "conglude_results")
    parser.add_argument("--conglude-dir", type=Path, default=ROOT / "conglude")
    parser.add_argument(
        "--python",
        type=Path,
        help="Python interpreter for ConGLUDe (default: ~/.venvs/conglude, then conglude/.venv).",
    )
    parser.add_argument("--prepare-only", action="store_true", help="Create the ConGLUDe dataset but do not run embedding.")
    parser.add_argument("--smoke-only", action="store_true", help="Run only the smoke test and stop.")
    parser.add_argument("--skip-smoke-test", action="store_true", help="Skip the smoke test before the full run.")
    parser.add_argument("--smoke-count", type=int, default=5, help="Number of proteins in the smoke test (default: 5).")
    parser.add_argument("--limit", type=int, help="Limit the full dataset to the first N proteins.")
    parser.add_argument(
        "--shard-size",
        type=int,
        default=2000,
        help="Process proteins in shards of this size and combine outputs (default: 2000; 0 disables sharding).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size (default: 8).")
    parser.add_argument("--num-workers", type=int, default=16, help="Preprocessing workers (default: 16).")
    parser.add_argument("--device", default="cuda:0", help="ConGLUDe inference device (default: cuda:0).")
    parser.add_argument("--gpu", default="0", help="Value for CUDA_VISIBLE_DEVICES (default: 0).")
    parser.add_argument("--overwrite", action="store_true", help="Forward --overwrite to embed_proteins.py.")
    parser.add_argument("--force-links", action="store_true", help="Recreate all PDB hardlinks.")
    args = parser.parse_args()

    if args.prepare_only and args.smoke_only:
        parser.error("--prepare-only and --smoke-only cannot be combined")
    if args.skip_smoke_test and args.smoke_only:
        parser.error("--skip-smoke-test and --smoke-only cannot be combined")
    if args.smoke_count < 1:
        parser.error("--smoke-count must be at least 1")
    if args.shard_size < 0:
        parser.error("--shard-size must be 0 or greater")

    args.pdb_dir = args.pdb_dir.expanduser().resolve()
    args.conglude_dir = args.conglude_dir.expanduser().resolve()
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.results_root = args.results_root.expanduser().resolve()
    nvme_python = Path.home() / ".venvs" / "conglude" / "bin" / "python"
    default_python = nvme_python if nvme_python.is_file() else args.conglude_dir / ".venv" / "bin" / "python"
    args.python = args.python.expanduser().resolve() if args.python else default_python
    args.name = args.name or slugify(args.pdb_dir.name)

    embed_script = args.conglude_dir / "embed_proteins.py"
    checkpoint = args.conglude_dir / "checkpoints" / "best_model" / "vnegnn.pth"
    if not embed_script.is_file():
        raise SystemExit(f"ConGLUDe embed script not found: {embed_script}")
    if not args.python.is_file():
        raise SystemExit(f"Python interpreter not found: {args.python}")
    if not checkpoint.is_file():
        raise SystemExit(f"ConGLUDe checkpoint not found: {checkpoint}")

    entries = parse_pdb_files(args.pdb_dir)
    if args.limit:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit("No proteins selected.")

    if args.prepare_only:
        dataset_dir = args.dataset_root / args.name
        prepare_dataset(entries, dataset_dir, args.force_links)
        print("\nPrepare-only requested; stopping before embedding.")
        return 0

    if not args.skip_smoke_test:
        smoke_entries = entries[: args.smoke_count]
        smoke_name = f"{args.name}-smoke"
        smoke_dataset_dir = args.dataset_root / smoke_name
        smoke_pdb_dir = prepare_dataset(smoke_entries, smoke_dataset_dir, args.force_links)
        smoke_results_dir = args.results_root / smoke_name
        run_embedding(
            args,
            smoke_dataset_dir,
            smoke_results_dir,
            smoke_pdb_dir,
            "smoke",
            len(smoke_entries),
        )
        if not verify_results(smoke_dataset_dir, smoke_results_dir, "smoke"):
            raise SystemExit("Smoke test verification failed; stopping before the full run.")
        print(f"\nSmoke test passed. Results: {smoke_results_dir}")
        if args.smoke_only:
            return 0

    results_dir = args.results_root / args.name
    if args.shard_size > 0:
        run_sharded_embedding(args, entries, results_dir)
    else:
        dataset_dir = args.dataset_root / args.name
        pdb_dir = prepare_dataset(entries, dataset_dir, args.force_links)
        run_embedding(args, dataset_dir, results_dir, pdb_dir, "full", len(entries))
        if not verify_results(dataset_dir, results_dir, "full"):
            raise SystemExit("Full embedding verification failed.")

    print(f"\nDone. Embeddings: {results_dir / 'embeddings'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
