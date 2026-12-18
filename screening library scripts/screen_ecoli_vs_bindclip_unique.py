#!/usr/bin/env python3
"""Screen protein embeddings against the unique BindCLIP ligand vectors.

Computes cosine similarities between protein embeddings and deduplicated
256-d ligand vectors and saves the full float16 matrix. Optionally writes the
top ligand hits per protein.

Outputs:
    <prefix>_protein_ligand_similarities_float16.npy
    protein_names.txt
    ligand_smiles.txt
    top_hits.tsv                  (only when top-k is enabled)
    metadata.json

Usage:
    python "screening library scripts/screen_ecoli_vs_bindclip_unique.py"
    python "screening library scripts/screen_ecoli_vs_bindclip_unique.py" \
        --dataset-name biolip --output-prefix biolip \
        --protein-embeddings ... --protein-names ... \
        --output-dir ... --no-top-k
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTEIN_EMBEDDINGS = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_embeddings.npy"
DEFAULT_PROTEIN_NAMES = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_names.txt"
DEFAULT_LIGAND_VECTORS = ROOT / "data" / "conglude_results" / "bindclip_mols_lmdb" / "unique_vectors" / "unique_vectors.npy"
DEFAULT_LIGAND_SMILES = ROOT / "data" / "conglude_results" / "bindclip_mols_lmdb" / "unique_vectors" / "unique_smiles.txt"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "coli screening library cosine similarities"


def normalize_rows(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    array /= norms
    return array


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Screen protein embeddings against unique BindCLIP ligand vectors.",
    )
    parser.add_argument("--protein-embeddings", type=Path, default=DEFAULT_PROTEIN_EMBEDDINGS)
    parser.add_argument("--protein-names", type=Path, default=DEFAULT_PROTEIN_NAMES)
    parser.add_argument("--ligand-vectors", type=Path, default=DEFAULT_LIGAND_VECTORS)
    parser.add_argument("--ligand-smiles", type=Path, default=DEFAULT_LIGAND_SMILES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-name", default="ecoli")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--no-top-k", action="store_true")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.no_top_k:
        args.top_k = None

    protein_path = args.protein_embeddings.expanduser().resolve()
    protein_names_path = args.protein_names.expanduser().resolve()
    ligand_path = args.ligand_vectors.expanduser().resolve()
    ligand_smiles_path = args.ligand_smiles.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_prefix = args.output_prefix or args.dataset_name

    output_matrix = output_dir / f"{output_prefix}_protein_ligand_similarities_float16.npy"
    output_names = output_dir / "protein_names.txt"
    output_ligand_smiles = output_dir / "ligand_smiles.txt"
    output_hits = output_dir / "top_hits.tsv" if args.top_k is not None else None
    output_metadata = output_dir / "metadata.json"

    if not args.overwrite:
        existing = [output_matrix, output_metadata]
        if output_hits is not None:
            existing.append(output_hits)
        existing = [path for path in existing if path.exists()]
        if existing:
            raise SystemExit(
                "Output exists. Use --overwrite to replace:\n" + "\n".join(str(path) for path in existing)
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_matrix.exists():
        output_matrix.unlink()

    proteins = np.load(protein_path).astype(np.float32, copy=True)
    names = protein_names_path.read_text(encoding="utf-8").splitlines()
    if proteins.ndim != 2 or proteins.shape[1] != 256:
        raise SystemExit(f"Expected protein embeddings (N, 256), got {proteins.shape}")
    if proteins.shape[0] != len(names):
        raise SystemExit(f"Protein rows {proteins.shape[0]} != names {len(names)}")

    ligands = np.load(ligand_path, mmap_mode="r")
    if ligands.ndim != 2 or ligands.shape[1] != 256:
        raise SystemExit(f"Expected ligand vectors (M, 256), got {ligands.shape}")

    smiles = ligand_smiles_path.read_text(encoding="utf-8").splitlines()
    if len(smiles) != ligands.shape[0]:
        raise SystemExit(f"Ligand vectors {ligands.shape[0]} != SMILES {len(smiles)}")

    if args.top_k is not None and (args.top_k < 1 or args.top_k > ligands.shape[0]):
        raise SystemExit("--top-k must be between 1 and the number of ligands")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    device = torch.device(args.device)
    started = time.monotonic()
    proteins = normalize_rows(proteins)
    protein_tensor = torch.from_numpy(proteins).to(device)

    ligand_tensor = torch.from_numpy(np.asarray(ligands, dtype=np.float32)).to(device)
    ligand_tensor = torch.nn.functional.normalize(ligand_tensor, dim=1)

    total_proteins, total_ligands = proteins.shape[0], ligands.shape[0]
    matrix = np.lib.format.open_memmap(
        output_matrix,
        mode="w+",
        dtype=np.float16,
        shape=(total_proteins, total_ligands),
    )

    top_indices = None
    top_scores = None
    if args.top_k is not None:
        top_indices = np.empty((total_proteins, args.top_k), dtype=np.int32)
        top_scores = np.empty((total_proteins, args.top_k), dtype=np.float32)

    print(f"Proteins: {total_proteins:,}")
    print(f"Unique ligands: {total_ligands:,}")
    print(f"Output matrix: {output_matrix} ({matrix.nbytes / 1e9:.2f} GB)")

    with torch.no_grad():
        for start in range(0, total_proteins, args.block_size):
            stop = min(start + args.block_size, total_proteins)
            similarities = protein_tensor[start:stop] @ ligand_tensor.T
            matrix[start:stop] = similarities.to(torch.float16).cpu().numpy()
            if args.top_k is not None:
                scores, indices = torch.topk(similarities, k=args.top_k, dim=1)
                top_scores[start:stop] = scores.cpu().numpy()
                top_indices[start:stop] = indices.cpu().numpy()
            matrix.flush()
            print(
                f"processed proteins {stop:,}/{total_proteins:,} "
                f"({time.monotonic() - started:.1f}s)",
                flush=True,
            )

    del matrix
    output_names.write_text("\n".join(names) + "\n", encoding="utf-8")
    output_ligand_smiles.write_text("\n".join(smiles) + "\n", encoding="utf-8")

    if output_hits is not None:
        with output_hits.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["protein_index", "protein_id", "ligand_index", "cosine", "smiles"])
            for protein_index in range(total_proteins):
                for rank in range(args.top_k):
                    ligand_index = int(top_indices[protein_index, rank])
                    writer.writerow(
                        [
                            protein_index,
                            names[protein_index],
                            ligand_index,
                            f"{top_scores[protein_index, rank]:.8f}",
                            smiles[ligand_index],
                        ]
                    )

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": args.dataset_name,
        "output_prefix": output_prefix,
        "protein_embeddings": str(protein_path),
        "protein_names": str(protein_names_path),
        "ligand_vectors": str(ligand_path),
        "ligand_smiles": str(ligand_smiles_path),
        "protein_count": total_proteins,
        "ligand_count": total_ligands,
        "embedding_dim": 256,
        "matrix_dtype": "float16",
        "matrix_file": str(output_matrix),
        "matrix_shape": [total_proteins, total_ligands],
        "top_k": args.top_k,
        "device": args.device,
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    output_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print("\nSCREENING COMPLETE")
    for key, value in metadata.items():
        print(f"{key}: {value}")
    print(f"\nSaved under: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
