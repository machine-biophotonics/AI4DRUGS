#!/usr/bin/env python3
"""Compute full ligand cosine similarities for selected protein embeddings.

The ligand library is processed shard-by-shard so memory stays low. Each ligand
vector uses the first 256 columns (protein/VS half). Similarities are computed
in float32 and saved as float16 by default.

Examples:
    /home/student/.venvs/conglude/bin/python helper_scripts/compute_protein_ligand_similarity.py \
        --protein-index 0 --top-k 20

    /home/student/.venvs/conglude/bin/python helper_scripts/compute_protein_ligand_similarity.py \
        --all-proteins --protein-embeddings data/conglude_results/arabidopsis-thaliana/embeddings/protein_embeddings.npy \
        --protein-names data/conglude_results/arabidopsis-thaliana/embeddings/protein_names.txt \
        --output-matrix data/screening_library/results/arabidopsis-thaliana/arabidopsis_protein_ligand_similarities_float16.npy \
        --dtype float16 --device cuda:0 --resume
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
import struct
import time
import zipfile
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTEIN_EMBEDDINGS = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_embeddings.npy"
DEFAULT_PROTEIN_NAMES = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_names.txt"
DEFAULT_LIGAND_DIR = ROOT / "data" / "screening_library" / "ligand_embeddings"
DEFAULT_SMILES_DIR = ROOT / "data" / "screening_library" / "smiles_index"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "screening_library" / "results" / "ecoli-single-protein"


def shard_number(path: Path) -> int:
    match = re.search(r"_(\d+)\.(?:npz|json)$", path.name)
    if not match:
        raise ValueError(f"Cannot determine shard number from {path.name}")
    return int(match.group(1))


def list_shards(directory: Path, suffix: str) -> list[Path]:
    paths = sorted(directory.glob(f"*{suffix}"), key=shard_number)
    if not paths:
        raise SystemExit(f"No {suffix} files found in {directory}")
    return paths


def npz_rows(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        member = archive.namelist()[0]
        with archive.open(member) as handle:
            handle.read(6)
            major = handle.read(1)[0]
            handle.read(1)
            if major == 1:
                header_length = struct.unpack("<H", handle.read(2))[0]
            else:
                header_length = struct.unpack("<I", handle.read(4))[0]
            header = ast.literal_eval(handle.read(header_length).decode("latin1"))
    return int(header["shape"][0])


def normalize_rows(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    array /= norms
    return array


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def load_ligand_matrix(ligand_dir: Path) -> tuple[np.ndarray, list[int], list[str]]:
    shard_paths = list_shards(ligand_dir, ".npz")
    offsets = [0]
    for path in shard_paths:
        offsets.append(offsets[-1] + npz_rows(path))

    total_ligands = offsets[-1]
    ligands = np.empty((total_ligands, 256), dtype=np.float32)
    for index, path in enumerate(shard_paths):
        shard_start = time.perf_counter()
        with np.load(path) as data:
            block = np.asarray(data["embeddings"][:, :256], dtype=np.float32)
        if block.shape[1] != 256:
            raise SystemExit(f"Expected 256 VS columns in {path.name}, got {block.shape[1]}")
        normalize_rows(block)
        start = offsets[index]
        ligands[start : start + block.shape[0]] = block
        print(
            f"  loaded ligand shard {index:02d}: {block.shape[0]:,} rows "
            f"in {time.perf_counter() - shard_start:.2f}s"
        )
    return ligands, offsets, [path.name for path in shard_paths]


def run_full_matrix(args: argparse.Namespace) -> int:
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite cannot be combined")
    if args.block_size < 1:
        raise SystemExit("--block-size must be at least 1")

    protein_embeddings = args.protein_embeddings.expanduser().resolve()
    protein_names_path = args.protein_names.expanduser().resolve()
    ligand_dir = args.ligand_dir.expanduser().resolve()
    smiles_dir = args.smiles_dir.expanduser().resolve()
    if not args.output_matrix:
        raise SystemExit("--output-matrix is required with --all-proteins")
    output_path = args.output_matrix.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path.with_name(output_path.stem + "_checkpoint.json")
    metadata_path = output_path.with_name(output_path.stem + "_metadata.json")
    names_output_path = output_path.with_name(output_path.stem + "_protein_names.txt")

    proteins_raw = np.load(protein_embeddings, mmap_mode="r")
    names = protein_names_path.read_text(encoding="utf-8").splitlines()
    if proteins_raw.ndim != 2 or proteins_raw.shape[1] != 256:
        raise SystemExit(f"Expected protein embeddings of shape (N, 256), got {proteins_raw.shape}")
    if proteins_raw.shape[0] != len(names):
        raise SystemExit(
            f"Protein embedding rows ({proteins_raw.shape[0]}) do not match names ({len(names)})"
        )

    total_proteins = proteins_raw.shape[0]
    if args.limit_proteins is not None:
        if args.limit_proteins < 1:
            raise SystemExit("--limit-proteins must be at least 1")
        total_proteins = min(total_proteins, args.limit_proteins)
    proteins = np.array(proteins_raw[:total_proteins], dtype=np.float32, copy=True)
    normalize_rows(proteins)
    names_output_path.write_text("\n".join(names[:total_proteins]) + "\n", encoding="utf-8")

    npz_shards = list_shards(ligand_dir, ".npz")
    json_shards = list_shards(smiles_dir, ".json")
    if len(npz_shards) != len(json_shards):
        raise SystemExit(f"Embedding shards ({len(npz_shards)}) and JSON shards ({len(json_shards)}) differ")

    print(f"Proteins: {total_proteins:,}")
    print(f"Ligand shards: {len(npz_shards)}")
    print("Loading and normalizing ligand VS matrix...")
    load_started = time.perf_counter()
    ligands, offsets, shard_names = load_ligand_matrix(ligand_dir)
    total_ligands = offsets[-1]
    print(
        f"Ligand VS matrix: {ligands.shape} float32 "
        f"({ligands.nbytes / 1e9:.2f} GB) in {time.perf_counter() - load_started:.2f}s"
    )

    dtype = np.dtype(args.dtype)
    if output_path.exists():
        if args.overwrite:
            mode = "w+"
            next_row = 0
        elif args.resume:
            if not checkpoint_path.is_file():
                raise SystemExit(f"Output exists but checkpoint is missing: {checkpoint_path}")
            checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if tuple(checkpoint.get("shape", ())) != (total_proteins, total_ligands):
                raise SystemExit(
                    f"Checkpoint shape {checkpoint.get('shape')} does not match "
                    f"{(total_proteins, total_ligands)}"
                )
            if checkpoint.get("dtype") != dtype.name:
                raise SystemExit(
                    f"Checkpoint dtype {checkpoint.get('dtype')} does not match {dtype.name}"
                )
            next_row = int(checkpoint.get("next_row", 0))
            mode = "r+"
        else:
            raise SystemExit(
                f"Output already exists: {output_path}. Use --resume or --overwrite."
            )
    else:
        mode = "w+"
        next_row = 0

    matrix = np.lib.format.open_memmap(
        output_path,
        mode=mode,
        dtype=dtype,
        shape=(total_proteins, total_ligands),
    )

    import torch

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    device = torch.device(args.device)
    block_size = args.block_size if device.type == "cuda" else min(args.block_size, 64)
    print(f"Device: {device} | block size: {block_size} | output: {output_path}")
    print(f"Output matrix: {matrix.shape} {matrix.dtype} ({output_path.stat().st_size / 1e9:.2f} GB)")

    torch.set_grad_enabled(False)
    ligand_tensor = torch.from_numpy(ligands).to(device)
    compute_started = time.perf_counter()
    processed = max(next_row, 0)

    for start in range(next_row, total_proteins, block_size):
        stop = min(start + block_size, total_proteins)
        protein_block = torch.from_numpy(proteins[start:stop]).to(device)
        similarities = protein_block @ ligand_tensor.T
        if dtype == np.float16:
            result = similarities.to(torch.float16)
        else:
            result = similarities
        matrix[start:stop] = result.cpu().numpy()
        matrix.flush()

        processed = stop
        checkpoint = {
            "next_row": processed,
            "shape": [total_proteins, total_ligands],
            "dtype": dtype.name,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        temporary_checkpoint = checkpoint_path.with_suffix(".tmp")
        temporary_checkpoint.write_text(json.dumps(checkpoint, indent=2) + "\n", encoding="utf-8")
        temporary_checkpoint.replace(checkpoint_path)

        elapsed = time.perf_counter() - compute_started
        rows_per_second = processed / elapsed if elapsed > 0 else 0.0
        remaining = total_proteins - processed
        eta = remaining / rows_per_second if rows_per_second > 0 else 0.0
        print(
            f"block {start // block_size + 1:04d}: rows {processed:,}/{total_proteins:,} "
            f"| {rows_per_second:,.1f} proteins/s | ETA {eta / 60:.1f} min"
        )

    matrix.flush()
    del ligand_tensor

    sample_rows = sorted({0, total_proteins // 2, total_proteins - 1})
    check_columns = min(1000, total_ligands)
    max_error = 0.0
    for row in sample_rows:
        expected = proteins[row] @ ligands[:check_columns].T
        if dtype == np.float16:
            expected = expected.astype(np.float16)
        actual = np.asarray(matrix[row, :check_columns])
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))

    metadata = {
        "mode": "full_protein_ligand_matrix",
        "protein_embeddings": str(protein_embeddings),
        "protein_names": str(protein_names_path),
        "protein_names_used": str(names_output_path),
        "ligand_dir": str(ligand_dir),
        "smiles_dir": str(smiles_dir),
        "ligand_shards": shard_names,
        "shard_offsets": offsets,
        "output_matrix": str(output_path),
        "shape": [total_proteins, total_ligands],
        "dtype": dtype.name,
        "ligand_columns_used": 256,
        "normalized": True,
        "device": str(device),
        "block_size": block_size,
        "verification_max_abs_error": max_error,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_seconds": time.perf_counter() - load_started,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    checkpoint_path.write_text(
        json.dumps(
            {
                "next_row": total_proteins,
                "shape": [total_proteins, total_ligands],
                "dtype": dtype.name,
                "completed": True,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nSaved matrix: {output_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Verification max abs error (first {check_columns} columns): {max_error:.6g}")
    print(f"Total: {time.perf_counter() - load_started:.2f}s")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute full protein-vs-ligand cosine similarities for one protein.",
    )
    parser.add_argument("--protein-embeddings", type=Path, default=DEFAULT_PROTEIN_EMBEDDINGS)
    parser.add_argument("--protein-names", type=Path, default=DEFAULT_PROTEIN_NAMES)
    parser.add_argument("--ligand-dir", type=Path, default=DEFAULT_LIGAND_DIR)
    parser.add_argument("--smiles-dir", type=Path, default=DEFAULT_SMILES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--protein-index", type=int, default=0)
    parser.add_argument("--protein-name", help="Select protein by name instead of index.")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--all-proteins", action="store_true", help="Compute the full protein x ligand matrix.")
    parser.add_argument("--output-matrix", type=Path, help="Output .npy path for --all-proteins.")
    parser.add_argument("--block-size", type=int, default=256, help="Protein rows per matrix block (default: 256).")
    parser.add_argument("--device", default="cuda:0", help="Matrix device: cuda:0 or cpu.")
    parser.add_argument("--resume", action="store_true", help="Resume a full matrix from its checkpoint.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing full matrix.")
    parser.add_argument("--limit-proteins", type=int, help="Limit the matrix to the first N proteins.")
    args = parser.parse_args()

    if args.all_proteins:
        return run_full_matrix(args)

    args.protein_embeddings = args.protein_embeddings.expanduser().resolve()
    args.protein_names = args.protein_names.expanduser().resolve()
    args.ligand_dir = args.ligand_dir.expanduser().resolve()
    args.smiles_dir = args.smiles_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()

    proteins = np.load(args.protein_embeddings, mmap_mode="r")
    names = args.protein_names.read_text(encoding="utf-8").splitlines()
    if proteins.ndim != 2 or proteins.shape[1] != 256:
        raise SystemExit(f"Expected protein embeddings of shape (N, 256), got {proteins.shape}")
    if proteins.shape[0] != len(names):
        raise SystemExit(
            f"Protein embedding rows ({proteins.shape[0]}) do not match names ({len(names)})"
        )

    if args.protein_name:
        try:
            protein_index = names.index(args.protein_name)
        except ValueError:
            raise SystemExit(f"Protein name not found: {args.protein_name}")
    else:
        protein_index = args.protein_index
        if not 0 <= protein_index < proteins.shape[0]:
            raise SystemExit(f"Protein index out of range: {protein_index}")

    protein_name = names[protein_index]
    protein = np.array(proteins[protein_index], dtype=np.float32, copy=True)
    norm = float(np.linalg.norm(protein))
    if norm == 0:
        raise SystemExit(f"Protein embedding is all zeros: {protein_name}")
    protein /= norm

    npz_shards = list_shards(args.ligand_dir, ".npz")
    json_shards = list_shards(args.smiles_dir, ".json")
    if len(npz_shards) != len(json_shards):
        raise SystemExit(f"Embedding shards ({len(npz_shards)}) and JSON shards ({len(json_shards)}) differ")

    offsets = [0]
    for path in npz_shards:
        rows = npz_rows(path)
        offsets.append(offsets[-1] + rows)

    total_ligands = offsets[-1]
    similarities = np.empty(total_ligands, dtype=np.float32)

    print(f"Protein: {protein_name} (index {protein_index})")
    print(f"Ligand shards: {len(npz_shards)} | ligands: {total_ligands:,}")
    print(f"Output dtype: {args.dtype}")

    compute_start = time.perf_counter()
    for index, path in enumerate(npz_shards):
        shard_start = time.perf_counter()
        with np.load(path) as data:
            block = np.asarray(data["embeddings"][:, :256], dtype=np.float32)
        normalize_rows(block)
        rows = block.shape[0]
        start = offsets[index]
        similarities[start : start + rows] = block @ protein
        elapsed = time.perf_counter() - shard_start
        print(
            f"  shard {index:02d}: {rows:,} ligands in {elapsed:.2f}s "
            f"({rows / elapsed:,.0f} ligands/s)"
        )
    compute_elapsed = time.perf_counter() - compute_start

    save_start = time.perf_counter()
    output_path = args.output_dir / f"{safe_name(protein_name)}_similarities_{args.dtype}.npy"
    np.save(output_path, similarities.astype(args.dtype))
    save_elapsed = time.perf_counter() - save_start

    top_k = min(max(args.top_k, 1), total_ligands)
    order = np.argpartition(-similarities, top_k - 1)[:top_k]
    order = order[np.argsort(similarities[order])[::-1]]

    smiles_cache: dict[int, dict] = {}
    top_path = args.output_dir / f"{safe_name(protein_name)}_top{top_k}.csv"
    with top_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["protein_name", "ligand_index", "ligand_shard", "ligand_row", "score", "smiles"])
        for ligand_index in order:
            global_index = int(ligand_index)
            shard_index = bisect_right(offsets, global_index) - 1
            local_index = global_index - offsets[shard_index]
            if shard_index not in smiles_cache:
                with json_shards[shard_index].open(encoding="utf-8") as mapping_handle:
                    smiles_cache[shard_index] = json.load(mapping_handle)
            smiles = smiles_cache[shard_index].get(str(local_index), "")
            writer.writerow(
                [
                    protein_name,
                    global_index,
                    shard_index,
                    local_index,
                    f"{float(similarities[global_index]):.8f}",
                    smiles,
                ]
            )

    metadata = {
        "protein_name": protein_name,
        "protein_index": protein_index,
        "protein_embedding_norm": norm,
        "ligand_count": total_ligands,
        "ligand_columns_used": 256,
        "similarity": "cosine",
        "dtype": args.dtype,
        "shards": len(npz_shards),
        "shard_offsets": offsets,
        "timing_seconds": {
            "compute": compute_elapsed,
            "save": save_elapsed,
            "total": time.perf_counter() - total_start,
        },
        "output_file": str(output_path),
        "top_k_file": str(top_path),
    }
    metadata_path = args.output_dir / f"{safe_name(protein_name)}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nTop ligands:")
    for ligand_index in order[: min(10, top_k)]:
        global_index = int(ligand_index)
        shard_index = bisect_right(offsets, global_index) - 1
        local_index = global_index - offsets[shard_index]
        if shard_index not in smiles_cache:
            with json_shards[shard_index].open(encoding="utf-8") as mapping_handle:
                smiles_cache[shard_index] = json.load(mapping_handle)
        smiles = smiles_cache[shard_index].get(str(local_index), "")
        print(f"  {global_index:>10,}  {float(similarities[global_index]): .6f}  {smiles}")

    print(f"\nSaved: {output_path}")
    print(f"Top hits: {top_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Compute: {compute_elapsed:.2f}s | Save: {save_elapsed:.2f}s | Total: {time.perf_counter() - total_start:.2f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
