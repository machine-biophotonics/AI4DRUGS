#!/usr/bin/env python3
"""Embed the preprocessed BindCLIP ligand library with ConGLUDe.

Wraps ConGLUDe's ``embed_ligands_scalable.py`` for the deduplicated
``bindclip_mols_lmdb`` dataset.

Outputs:
    <output-dir>/processed/ligand_embeddings/embeddings_<shard>_fp16.npz
    <output-dir>/processed/ligand_embeddings/metadata_embeddings_<shard>.json

Usage:
    python "screening library scripts/embed_bindclip_mols_lmdb.py"
    python "screening library scripts/embed_bindclip_mols_lmdb.py" --overwrite
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONGLUDE_DIR = ROOT / "conglude"
DEFAULT_INPUT = ROOT / "data" / "conglude_datasets" / "bindclip_mols_lmdb" / "info" / "smiles.txt"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "conglude_results" / "bindclip_mols_lmdb"
NVME_PYTHON = Path.home() / ".venvs" / "conglude" / "bin" / "python"


def shard_embeddings(emb_dir: Path) -> list[Path]:
    paths = []
    for pattern in ("embeddings_*_fp16.npz", "embeddings_*.npz"):
        paths.extend(emb_dir.glob(pattern))
        if paths:
            break
    return sorted(paths, key=lambda path: int(path.stem.split("_")[1]))


def verify(output_dir: Path, input_count: int) -> None:
    emb_dir = output_dir / "processed" / "ligand_embeddings"
    shards = shard_embeddings(emb_dir)
    if not shards:
        raise SystemExit(f"No embedding shards found in {emb_dir}")

    total = 0
    dims = set()
    for path in shards:
        with np.load(path) as data:
            embeddings = data["embeddings"]
        total += embeddings.shape[0]
        dims.add(embeddings.shape[1])

    index_files = sorted(emb_dir.glob("index2smiles_*.json"))
    index_total = 0
    for path in index_files:
        index_total += len(json.loads(path.read_text(encoding="utf-8")))

    print("\nEMBEDDING VERIFICATION")
    print(f"input_smiles: {input_count:,}")
    print(f"embedding_shards: {len(shards)}")
    print(f"embedding_rows: {total:,}")
    print(f"index2smiles_rows: {index_total:,}")
    print(f"embedding_dims: {sorted(dims)}")

    if total != input_count:
        raise SystemExit(f"Embedding row mismatch: {total:,} != {input_count:,}")
    if index_total != input_count:
        raise SystemExit(f"Index row mismatch: {index_total:,} != {input_count:,}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embed the preprocessed BindCLIP LMDB ligand library with ConGLUDe.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Preprocessed smiles.txt.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Embedding output directory.")
    parser.add_argument("--conglude-dir", type=Path, default=DEFAULT_CONGLUDE_DIR)
    parser.add_argument("--shard-size", type=int, default=500_000)
    parser.add_argument("--n-parallel", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--python", type=Path, default=NVME_PYTHON)
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    conglude_dir = args.conglude_dir.expanduser().resolve()
    python = args.python.expanduser()

    if not input_path.is_file():
        raise SystemExit(f"Input SMILES not found: {input_path}")
    if not python.is_file():
        raise SystemExit(f"Python interpreter not found: {python}")

    embed_script = conglude_dir / "embed_ligands_scalable.py"
    if not embed_script.is_file():
        raise SystemExit(f"ConGLUDe scalable embed script not found: {embed_script}")

    smiles_dir = output_dir / "smiles_shards"
    output_dir.mkdir(parents=True, exist_ok=True)
    smiles_dir.mkdir(parents=True, exist_ok=True)

    command = [
        str(python),
        "-u",
        str(embed_script),
        "--input_file",
        str(input_path),
        "--smiles_dir",
        str(smiles_dir),
        "--output_dir",
        str(output_dir),
        "--shard_size",
        str(args.shard_size),
        "--smiles_column",
        "0",
        "--delimiter",
        "\t",
        "--no_header",
        "--save_f16",
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--n_parallel",
        str(args.n_parallel),
        "--device",
        args.device,
    ]
    if args.overwrite:
        command.append("--overwrite")

    print("Running ConGLUDe embedding:")
    print(" ".join(command))
    result = subprocess.run(command, cwd=conglude_dir)
    if result.returncode != 0:
        raise SystemExit(f"ConGLUDe embedding failed with exit code {result.returncode}")

    input_count = sum(1 for line in input_path.open(encoding="utf-8") if line.strip())
    verify(output_dir, input_count)
    print(f"\nSaved embeddings under: {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run to resume.", file=sys.stderr)
        raise SystemExit(130)
