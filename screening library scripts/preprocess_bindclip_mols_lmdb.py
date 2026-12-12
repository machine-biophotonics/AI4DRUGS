#!/usr/bin/env python3
"""Preprocess the BindCLIP/DrugCLIP LMDB ligand library for ConGLUDe.

The script reads ``mols.lmdb``, extracts SMILES, validates and canonicalizes
them with RDKit, removes duplicate molecules, and writes a ConGLUDe-ready
dataset under ``data/conglude_datasets/bindclip_mols_lmdb``.

Outputs:
    info/smiles.txt                 unique canonical isomeric SMILES
    info/metadata.tsv               one row per unique molecule
    info/duplicates.tsv             duplicate-to-first-occurrence mapping
    info/invalid_smiles.tsv         missing/invalid SMILES
    info/preprocess_stats.json      counts and stereo statistics

Usage:
    python "screening library scripts/preprocess_bindclip_mols_lmdb.py"
    python "screening library scripts/preprocess_bindclip_mols_lmdb.py" --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

import lmdb
from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "screening library 2.0" / "mols.lmdb"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "conglude_datasets" / "bindclip_mols_lmdb"


def clean_field(value: object) -> str:
    if isinstance(value, (list, tuple)):
        value = ";".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()


def prepare_outputs(output_dir: Path, overwrite: bool) -> tuple[Path, Path, Path, Path, Path]:
    info_dir = output_dir / "info"
    info_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "smiles": info_dir / "smiles.txt",
        "metadata": info_dir / "metadata.tsv",
        "duplicates": info_dir / "duplicates.tsv",
        "invalid": info_dir / "invalid_smiles.tsv",
        "stats": info_dir / "preprocess_stats.json",
    }

    if not overwrite:
        existing = [path for path in paths.values() if path.exists()]
        if existing:
            raise SystemExit(
                "Output already exists. Use --overwrite to replace:\n"
                + "\n".join(str(path) for path in existing)
            )

    temporary = {}
    for name, path in paths.items():
        temporary[name] = path.with_name(path.name + ".tmp")
        if temporary[name].exists():
            temporary[name].unlink()

    return (
        temporary["smiles"],
        temporary["metadata"],
        temporary["duplicates"],
        temporary["invalid"],
        temporary["stats"],
    )


def replace_outputs(output_dir: Path, temporary_paths: tuple[Path, ...]) -> None:
    info_dir = output_dir / "info"
    names = [
        "smiles.txt",
        "metadata.tsv",
        "duplicates.tsv",
        "invalid_smiles.tsv",
        "preprocess_stats.json",
    ]
    for temporary, name in zip(temporary_paths, names):
        os.replace(temporary, info_dir / name)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess BindCLIP mols.lmdb into a deduplicated ConGLUDe dataset.",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input mols.lmdb.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output dataset directory.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs.")
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N records.")
    parser.add_argument("--progress-every", type=int, default=250_000, help="Progress interval.")
    args = parser.parse_args()

    lmdb_path = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not lmdb_path.is_file():
        raise SystemExit(f"LMDB not found: {lmdb_path}")

    temp_smiles, temp_metadata, temp_duplicates, temp_invalid, temp_stats = prepare_outputs(
        output_dir, args.overwrite
    )

    env = lmdb.open(
        str(lmdb_path),
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=256,
    )

    started = time.monotonic()
    total_records = 0
    missing_records = 0
    missing_smiles = 0
    invalid_smiles = 0
    valid_records = 0
    duplicate_records = 0

    exact_smiles = set()
    canonical_to_first_index: dict[str, int] = {}

    no_chiral_centers = 0
    molecules_with_chiral_centers = 0
    all_centers_assigned = 0
    any_unassigned_centers = 0
    mixed_assigned_unassigned = 0
    total_chiral_centers = 0
    assigned_chiral_centers = 0
    unassigned_chiral_centers = 0

    with env.begin() as txn:
        total_available = txn.stat()["entries"]
        max_records = total_available if args.limit is None else min(args.limit, total_available)

        with (
            temp_smiles.open("w", encoding="utf-8") as smiles_handle,
            temp_metadata.open("w", encoding="utf-8", newline="") as metadata_handle,
            temp_duplicates.open("w", encoding="utf-8", newline="") as duplicates_handle,
            temp_invalid.open("w", encoding="utf-8", newline="") as invalid_handle,
        ):
            metadata_writer = csv.writer(metadata_handle, delimiter="\t", lineterminator="\n")
            duplicates_writer = csv.writer(duplicates_handle, delimiter="\t", lineterminator="\n")
            invalid_writer = csv.writer(invalid_handle, delimiter="\t", lineterminator="\n")

            metadata_writer.writerow(
                ["lmdb_index", "original_smiles", "canonical_smiles", "IDs", "subset"]
            )
            duplicates_writer.writerow(
                ["lmdb_index", "duplicate_of_lmdb_index", "canonical_smiles"]
            )
            invalid_writer.writerow(["lmdb_index", "original_smiles", "reason"])

            for index in range(max_records):
                total_records += 1
                raw = txn.get(str(index).encode("ascii"))
                if raw is None:
                    missing_records += 1
                    invalid_writer.writerow([index, "", "missing_lmdb_record"])
                    continue

                record = pickle.loads(raw)
                original_smiles = record.get("smi")
                if not original_smiles:
                    missing_smiles += 1
                    invalid_writer.writerow([index, "", "missing_smiles"])
                    continue

                original_smiles = str(original_smiles).strip()
                exact_smiles.add(original_smiles)

                mol = Chem.MolFromSmiles(original_smiles)
                if mol is None:
                    invalid_smiles += 1
                    invalid_writer.writerow([index, clean_field(original_smiles), "rdkit_parse_failed"])
                    continue

                valid_records += 1
                canonical_smiles = Chem.MolToSmiles(
                    mol,
                    canonical=True,
                    isomericSmiles=True,
                )

                centers = Chem.FindMolChiralCenters(
                    mol,
                    includeUnassigned=True,
                    includeCIP=True,
                )
                total_chiral_centers += len(centers)
                if not centers:
                    no_chiral_centers += 1
                else:
                    molecules_with_chiral_centers += 1
                    assigned = sum(1 for _, label in centers if label != "?")
                    unassigned = len(centers) - assigned
                    assigned_chiral_centers += assigned
                    unassigned_chiral_centers += unassigned
                    if unassigned:
                        any_unassigned_centers += 1
                        if assigned:
                            mixed_assigned_unassigned += 1
                    else:
                        all_centers_assigned += 1

                first_index = canonical_to_first_index.get(canonical_smiles)
                if first_index is not None:
                    duplicate_records += 1
                    duplicates_writer.writerow([index, first_index, canonical_smiles])
                    continue

                canonical_to_first_index[canonical_smiles] = index
                smiles_handle.write(canonical_smiles + "\n")
                metadata_writer.writerow(
                    [
                        index,
                        clean_field(original_smiles),
                        canonical_smiles,
                        clean_field(record.get("IDs", "")),
                        clean_field(record.get("subset", "")),
                    ]
                )

                if total_records % args.progress_every == 0:
                    elapsed = time.monotonic() - started
                    print(
                        f"processed={total_records:,} "
                        f"unique={len(canonical_to_first_index):,} "
                        f"duplicates={duplicate_records:,} "
                        f"invalid={invalid_smiles:,} "
                        f"elapsed={elapsed:.1f}s",
                        flush=True,
                    )

    env.close()

    elapsed = time.monotonic() - started
    stats = {
        "input_lmdb": str(lmdb_path),
        "output_dir": str(output_dir),
        "rdkit_version": rdBase.rdkitVersion,
        "total_records_processed": total_records,
        "lmdb_entries_available": total_available,
        "missing_lmdb_records": missing_records,
        "missing_smiles": missing_smiles,
        "invalid_smiles": invalid_smiles,
        "valid_records": valid_records,
        "unique_original_smiles": len(exact_smiles),
        "unique_canonical_isomeric_smiles": len(canonical_to_first_index),
        "duplicate_records_by_canonical": duplicate_records,
        "molecules_with_no_chiral_centers": no_chiral_centers,
        "molecules_with_chiral_centers": molecules_with_chiral_centers,
        "molecules_all_centers_assigned": all_centers_assigned,
        "molecules_with_any_unassigned_center": any_unassigned_centers,
        "molecules_with_mixed_assigned_and_unassigned": mixed_assigned_unassigned,
        "total_chiral_centers": total_chiral_centers,
        "assigned_chiral_centers": assigned_chiral_centers,
        "unassigned_chiral_centers": unassigned_chiral_centers,
        "pct_molecules_with_unassigned_of_stereo_molecules": (
            round(100.0 * any_unassigned_centers / molecules_with_chiral_centers, 4)
            if molecules_with_chiral_centers
            else 0.0
        ),
        "pct_unassigned_centers_of_all_centers": (
            round(100.0 * unassigned_chiral_centers / total_chiral_centers, 4)
            if total_chiral_centers
            else 0.0
        ),
        "elapsed_seconds": round(elapsed, 1),
    }

    temp_stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    replace_outputs(output_dir, (temp_smiles, temp_metadata, temp_duplicates, temp_invalid, temp_stats))

    print("\nPREPROCESS COMPLETE")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"\nConGLUDe input: {output_dir / 'info' / 'smiles.txt'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
