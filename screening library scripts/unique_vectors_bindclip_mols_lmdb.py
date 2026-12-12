#!/usr/bin/env python3
"""Find unique ConGLUDe vectors for the BindCLIP ligand library.

Reads the sharded embeddings produced by embed_bindclip_mols_lmdb.py and
deduplicates vectors by exact equality on the first ``--dim`` columns.
Defaults to the 256-d VS half used for protein scoring.

Outputs under <output-dir>:
    unique_vectors.npy
    unique_smiles.txt
    unique_index.tsv
    duplicate_vectors.tsv
    unique_stats.json

Usage:
    python "screening library scripts/unique_vectors_bindclip_mols_lmdb.py"
    python "screening library scripts/unique_vectors_bindclip_mols_lmdb.py" --dim 512
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EMBEDDING_DIR = (
    ROOT / "data" / "conglude_results" / "bindclip_mols_lmdb" / "processed" / "ligand_embeddings"
)
DEFAULT_OUTPUT_DIR = ROOT / "data" / "conglude_results" / "bindclip_mols_lmdb" / "unique_vectors"


def shard_index(path: Path) -> int:
    match = re.search(r"embeddings_(\d+)(?:_fp16)?\.npz$", path.name)
    if not match:
        raise ValueError(f"Cannot parse shard index from {path.name}")
    return int(match.group(1))


def embedding_shards(emb_dir: Path) -> list[Path]:
    fp16 = sorted(emb_dir.glob("embeddings_*_fp16.npz"), key=shard_index)
    if fp16:
        return fp16
    return sorted(emb_dir.glob("embeddings_*.npz"), key=shard_index)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deduplicate ConGLUDe embeddings for the BindCLIP LMDB library.",
    )
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dim", type=int, default=256, help="Number of leading dimensions to compare.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    emb_dir = args.embedding_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    shards = embedding_shards(emb_dir)
    if not shards:
        raise SystemExit(f"No embedding shards found in {emb_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "vectors": output_dir / "unique_vectors.npy",
        "smiles": output_dir / "unique_smiles.txt",
        "index": output_dir / "unique_index.tsv",
        "duplicates": output_dir / "duplicate_vectors.tsv",
        "stats": output_dir / "unique_stats.json",
    }
    if not args.overwrite:
        existing = [path for path in output_paths.values() if path.exists()]
        if existing:
            raise SystemExit(
                "Output exists. Use --overwrite:\n" + "\n".join(str(path) for path in existing)
            )

    temp_paths = {
        name: path.with_name(path.name + ".tmp")
        for name, path in output_paths.items()
    }
    temp_paths["vectors"] = output_dir / "unique_vectors.tmp.npy"
    for path in temp_paths.values():
        if path.exists():
            path.unlink()

    seen: dict[bytes, tuple[int, str, int, int]] = {}
    unique_vectors: list[np.ndarray] = []
    unique_records: list[tuple[int, int, int, str]] = []
    total = 0
    started = time.monotonic()

    with (
        temp_paths["smiles"].open("w", encoding="utf-8") as smiles_handle,
        temp_paths["index"].open("w", encoding="utf-8", newline="") as index_handle,
        temp_paths["duplicates"].open("w", encoding="utf-8", newline="") as duplicate_handle,
    ):
        index_writer = csv.writer(index_handle, delimiter="\t", lineterminator="\n")
        duplicate_writer = csv.writer(duplicate_handle, delimiter="\t", lineterminator="\n")
        index_writer.writerow(["unique_index", "global_index", "shard", "row", "smiles"])
        duplicate_writer.writerow(
            ["global_index", "first_global_index", "shard", "row", "smiles", "first_smiles"]
        )

        for shard in shards:
            idx = shard_index(shard)
            index_path = emb_dir / f"index2smiles_{idx}.json"
            if not index_path.is_file():
                raise SystemExit(f"Missing index mapping: {index_path}")
            index2smiles = json.loads(index_path.read_text(encoding="utf-8"))

            with np.load(shard) as data:
                embeddings = data["embeddings"]

            if embeddings.ndim != 2:
                raise SystemExit(f"Expected 2D embeddings in {shard}, got {embeddings.shape}")
            if args.dim > embeddings.shape[1]:
                raise SystemExit(
                    f"--dim {args.dim} exceeds embedding width {embeddings.shape[1]}"
                )
            if len(index2smiles) != embeddings.shape[0]:
                raise SystemExit(
                    f"Index/embedding mismatch in {shard.name}: "
                    f"{len(index2smiles)} vs {embeddings.shape[0]}"
                )

            for row in range(embeddings.shape[0]):
                smiles = index2smiles[str(row)]
                vector = np.ascontiguousarray(embeddings[row, : args.dim], dtype=np.float16)
                key = vector.tobytes()
                global_index = total
                total += 1

                first = seen.get(key)
                if first is not None:
                    first_global, first_smiles, first_shard, first_row = first
                    duplicate_writer.writerow(
                        [global_index, first_global, idx, row, smiles, first_smiles]
                    )
                    continue

                unique_index = len(unique_vectors)
                seen[key] = (global_index, smiles, idx, row)
                unique_vectors.append(vector.copy())
                unique_records.append((unique_index, global_index, idx, row))
                smiles_handle.write(smiles + "\n")
                index_writer.writerow([unique_index, global_index, idx, row, smiles])

            print(
                f"processed shard={idx} rows={embeddings.shape[0]:,} "
                f"total={total:,} unique={len(unique_vectors):,}",
                flush=True,
            )

    unique_array = np.stack(unique_vectors, axis=0) if unique_vectors else np.empty((0, args.dim), dtype=np.float16)
    np.save(temp_paths["vectors"], unique_array)

    stats = {
        "embedding_dir": str(emb_dir),
        "dim": args.dim,
        "embedding_shards": len(shards),
        "total_vectors": total,
        "unique_vectors": len(unique_vectors),
        "duplicate_vectors": total - len(unique_vectors),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    temp_paths["stats"].write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    for name, temp_path in temp_paths.items():
        temp_path.replace(output_paths[name])

    print("\nUNIQUE VECTOR ANALYSIS")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"\nSaved: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
