#!/usr/bin/env python3
"""Score specific ligand SMILES against a selected ConGLUDe protein embedding.

The script embeds the query SMILES with ConGLUDe's ligand encoder, takes the
first 256 columns (protein/VS half), L2-normalizes them, and computes cosine
similarity against the selected protein embedding.

Run with the ConGLUDe environment:
    /home/student/.venvs/conglude/bin/python helper_scripts/score_ligand_smiles.py \
        --protein-name A0A385XJ53 \
        --smiles "CCO" "c1ccccc1"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTEIN_EMBEDDINGS = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_embeddings.npy"
DEFAULT_PROTEIN_NAMES = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_names.txt"
DEFAULT_CONGLUDE_DIR = ROOT / "conglude"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "screening_library" / "results" / "query_ligands"
NVME_PYTHON = Path.home() / ".venvs" / "conglude" / "bin" / "python"
DEFAULT_PYTHON = NVME_PYTHON if NVME_PYTHON.is_file() else Path(sys.executable)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def load_smiles(args: argparse.Namespace) -> list[str]:
    smiles: list[str] = []
    if args.smiles:
        smiles.extend(value.strip() for value in args.smiles if value.strip())
    if args.smiles_file:
        for line in args.smiles_file.read_text(encoding="utf-8").splitlines():
            value = line.strip()
            if value and not value.startswith("#"):
                smiles.append(value)
    if not smiles:
        raise SystemExit("No SMILES provided. Use --smiles and/or --smiles-file.")
    return smiles


def main() -> int:
    started = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Score specific ligand SMILES against one protein embedding.",
    )
    parser.add_argument("--protein-embeddings", type=Path, default=DEFAULT_PROTEIN_EMBEDDINGS)
    parser.add_argument("--protein-names", type=Path, default=DEFAULT_PROTEIN_NAMES)
    parser.add_argument("--protein-name", help="Protein ID/name to score against.")
    parser.add_argument("--protein-index", type=int, default=0, help="Protein row index if --protein-name is not given.")
    parser.add_argument("--smiles", nargs="+", help="One or more SMILES strings.")
    parser.add_argument("--smiles-file", type=Path, help="Text file with one SMILES per line.")
    parser.add_argument("--conglude-dir", type=Path, default=DEFAULT_CONGLUDE_DIR)
    parser.add_argument("--checkpoint-path", type=Path, help="Checkpoint directory (default: conglude/checkpoints/best_model).")
    parser.add_argument(
        "--python",
        type=Path,
        default=DEFAULT_PYTHON,
        help="Python interpreter for embed_ligands.py (default: ~/.venvs/conglude).",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.protein_embeddings = args.protein_embeddings.expanduser().resolve()
    args.protein_names = args.protein_names.expanduser().resolve()
    args.conglude_dir = args.conglude_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.python = args.python.expanduser()
    if args.smiles_file:
        args.smiles_file = args.smiles_file.expanduser().resolve()
    args.checkpoint_path = (
        args.checkpoint_path.expanduser().resolve()
        if args.checkpoint_path
        else args.conglude_dir / "checkpoints" / "best_model"
    )

    embed_script = args.conglude_dir / "embed_ligands.py"
    ligand_checkpoint = args.checkpoint_path / "ligand_encoder.pth"
    if not embed_script.is_file():
        raise SystemExit(f"ConGLUDe embed_ligands.py not found: {embed_script}")
    if not ligand_checkpoint.is_file():
        raise SystemExit(f"Ligand encoder checkpoint not found: {ligand_checkpoint}")
    if not args.python.is_file():
        raise SystemExit(f"Python interpreter not found: {args.python}")

    proteins = np.load(args.protein_embeddings, mmap_mode="r")
    names = args.protein_names.read_text(encoding="utf-8").splitlines()
    if proteins.ndim != 2 or proteins.shape[1] != 256:
        raise SystemExit(f"Expected protein embeddings of shape (N, 256), got {proteins.shape}")
    if proteins.shape[0] != len(names):
        raise SystemExit(f"Protein rows ({proteins.shape[0]}) do not match names ({len(names)})")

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

    smiles = load_smiles(args)
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    query_root = args.output_dir / "query_datasets" / run_id
    query_data_dir = query_root / "ConGLUDe" / "data"
    info_dir = query_data_dir / "info"
    info_dir.mkdir(parents=True, exist_ok=True)
    smiles_path = info_dir / "smiles.txt"
    smiles_path.write_text("\n".join(smiles) + "\n", encoding="utf-8")
    query_results_dir = query_root / "results"

    command = [
        str(args.python),
        "-u",
        "embed_ligands.py",
        "--dataset_dir",
        str(query_root),
        "--smiles_path",
        str(smiles_path),
        "--results_dir",
        str(query_results_dir),
        "--checkpoint_path",
        str(args.checkpoint_path),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--device",
        args.device,
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    environment["PYTHONUNBUFFERED"] = "1"

    print(f"Protein: {protein_name} (index {protein_index})")
    print(f"Query SMILES: {len(smiles)}")
    print("Embedding query SMILES with ConGLUDe ligand encoder...")
    subprocess.run(command, cwd=args.conglude_dir, env=environment, check=True)

    embeddings_path = query_results_dir / "embeddings" / "ligand_embeddings.npy"
    embeddings = np.load(embeddings_path)
    if embeddings.ndim != 2 or embeddings.shape[1] != 512:
        raise SystemExit(f"Expected ligand embeddings of shape (N, 512), got {embeddings.shape}")

    index2smiles_path = query_data_dir / "processed" / "ligand_embeddings" / "index2smiles.json"
    index2smiles = json.loads(index2smiles_path.read_text(encoding="utf-8"))
    if len(index2smiles) != embeddings.shape[0]:
        raise SystemExit(
            f"Ligand embedding/JSON count mismatch: {embeddings.shape[0]} vs {len(index2smiles)}"
        )
    query_smiles = [index2smiles[str(index)] for index in range(len(index2smiles))]

    ligand_vs = np.asarray(embeddings[:, :256], dtype=np.float32)
    ligand_norms = np.linalg.norm(ligand_vs, axis=1, keepdims=True)
    ligand_norms[ligand_norms == 0] = 1.0
    ligand_vs /= ligand_norms

    scores = ligand_vs @ protein
    order = np.argsort(scores)[::-1]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"{safe_name(protein_name)}_query_similarities.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["protein_name", "query_index", "smiles", "score"])
        for index in order:
            writer.writerow([protein_name, int(index), query_smiles[index], f"{float(scores[index]):.8f}"])

    metadata = {
        "protein_name": protein_name,
        "protein_index": protein_index,
        "protein_embedding_norm": norm,
        "query_count": len(query_smiles),
        "device": args.device,
        "checkpoint_path": str(args.checkpoint_path),
        "query_dataset": str(query_root),
        "output_csv": str(csv_path),
        "elapsed_seconds": time.perf_counter() - started,
    }
    metadata_path = args.output_dir / f"{safe_name(protein_name)}_query_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nScores (descending):")
    for index in order:
        print(f"  {float(scores[index]): .6f}  {query_smiles[index]}")

    print(f"\nSaved: {csv_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Total: {time.perf_counter() - started:.2f}s")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
