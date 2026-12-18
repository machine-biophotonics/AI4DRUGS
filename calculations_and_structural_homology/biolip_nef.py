#!/usr/bin/env python3
"""Build a combined BioLiP ligand ranking cache and compute exact NEF.

For every BioLiP protein, the screening-library compounds are merged with the
known BioLiP ligands. Known ligands already present in the screening library
use the screening-matrix cosine; known ligands absent from the library are
inserted using their BioLiP interaction cosine. Ligands are deduplicated by
canonical SMILES and ranked by cosine descending. The build step saves the
combined known-ligand ranks and a compact cache used for fast NEF calculation
at any percentage.

Exact NEF at a top fraction p:
    k_i = ceil(p * N_i)
    NEF_i = hits_i / min(A_i, k_i)
    EF_i = (hits_i / k_i) / (A_i / N_i)

where N_i is the combined list size, A_i is the number of known BioLiP ligands,
and hits_i is the number of known ligands with combined rank <= k_i.

Usage:
    python calculations_and_structural_homology/biolip_nef.py build --percent 1
    python calculations_and_structural_homology/biolip_nef.py nef --percent 0.0001
    python calculations_and_structural_homology/biolip_nef.py nef --percent 1 0.1 0.0001
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "biolip_protein_ligand_similarities_float16.npy"
DEFAULT_PROTEIN_NAMES = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "protein_names.txt"
DEFAULT_LIGAND_SMILES = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "ligand_smiles.txt"
DEFAULT_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_final.tsv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis"
DEFAULT_EVAL_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "eval_no_training_ligands"
DEFAULT_LB_TRAIN_DIR = ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "LB_train_val"
DEFAULT_SB_TRAIN_DIR = ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "SB_train_val"
DEFAULT_TRAIN_PDB_DIR = ROOT / "conglude" / "data" / "pdb_files"
DEFAULT_LIGAND_TSV = ROOT / "data" / "biolip" / "ligands" / "ligand.tsv.gz"
CACHE_FILENAME = "biolip_nef_cache.h5"
KNOWN_RANKS_FILENAME = "biolip_known_ligands_combined_ranked.tsv.gz"
EVAL_CACHE_FILENAME = "biolip_eval_nef_cache.h5"
EVAL_KNOWN_RANKS_FILENAME = "biolip_eval_known_ligands_combined_ranked.tsv.gz"
EVAL_PROTEIN_FILENAME = "biolip_eval_proteins.tsv"
EVAL_LIBRARY_SMILES_FILENAME = "biolip_eval_library_smiles.txt"
EVAL_LIBRARY_INDEX_FILENAME = "biolip_eval_library_index.tsv"
TRAINING_LIGANDS_FILENAME = "biolip_training_ligands_canonical_smiles.txt.gz"
EVAL_MANIFEST_FILENAME = "biolip_eval_set_manifest.json"


@dataclass
class NEFCache:
    protein_ids: list[str]
    library_count: int
    inserted_count: np.ndarray
    n_total: np.ndarray
    active_count: np.ndarray
    active_offsets: np.ndarray
    active_ranks: np.ndarray
    active_scores: np.ndarray
    active_in_library: np.ndarray
    active_library_index: np.ndarray
    active_ligand_ids: list[str]
    active_smiles: list[str]
    metadata: dict


def _decode(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def parse_percent(value: object) -> Decimal:
    text = str(value).strip()
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        percent = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid percentage: {value!r}") from exc
    if percent <= 0 or percent > 100:
        raise ValueError(f"Percentage must be > 0 and <= 100: {value!r}")
    return percent


def percent_label(percent: Decimal) -> str:
    text = format(percent.normalize(), "f")
    return f"{text.replace('.', 'p')}pct"


def top_k_for_percent(n_total: int, percent: Decimal) -> int:
    fraction = percent / Decimal(100)
    raw = (fraction * Decimal(int(n_total))).to_integral_value(rounding=ROUND_CEILING)
    if raw < 1:
        return 1
    if raw > n_total:
        return int(n_total)
    return int(raw)


def read_protein_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_ligand_smiles(path: Path) -> list[str]:
    return [line.rstrip("\n") for line in path.open(encoding="utf-8")]


def read_truth(path: Path, protein_index: dict[str, int]) -> tuple[dict[str, dict[str, dict]], dict]:
    by_protein: dict[str, dict[str, dict]] = defaultdict(dict)
    stats = {
        "truth_rows": 0,
        "skipped_protein_rows": 0,
        "skipped_blank_cosine_rows": 0,
        "used_rows": 0,
        "unique_protein_smiles_pairs": 0,
    }
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"protein_id", "ligand_id", "canonical_smiles", "cosine"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected truth columns: {reader.fieldnames}")
        for row in reader:
            stats["truth_rows"] += 1
            protein_id = row["protein_id"]
            if protein_id not in protein_index:
                stats["skipped_protein_rows"] += 1
                continue
            cosine_text = row["cosine"].strip()
            if not cosine_text:
                stats["skipped_blank_cosine_rows"] += 1
                continue
            smiles = row["canonical_smiles"].strip()
            if not smiles:
                continue
            stats["used_rows"] += 1
            cosine = float(cosine_text)
            entry = by_protein[protein_id].get(smiles)
            if entry is None:
                entry = {"cosine": cosine, "ligand_ids": set()}
                by_protein[protein_id][smiles] = entry
            entry["ligand_ids"].add(row["ligand_id"])
    stats["unique_protein_smiles_pairs"] = sum(len(value) for value in by_protein.values())
    return by_protein, stats


def _write_known_ranks(
    path: Path,
    records: list[tuple[int, str, int, float, bool, int, str, str, int, int]],
) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "protein_index",
                "protein_id",
                "combined_rank",
                "combined_cosine",
                "in_library",
                "library_index",
                "ligand_ids",
                "canonical_smiles",
                "n_total",
                "n_actives",
            ]
        )
        for protein_index, protein_id, rank, cosine, in_library, library_index, ligand_ids, smiles, n_total, active_count in records:
            writer.writerow(
                [
                    protein_index,
                    protein_id,
                    int(rank),
                    f"{cosine:.8g}",
                    int(in_library),
                    int(library_index),
                    ligand_ids,
                    smiles,
                    n_total,
                    active_count,
                ]
            )


def _canonicalize_smiles_set(raw_smiles: set[str], label: str) -> tuple[set[str], int]:
    canonical: set[str] = set()
    invalid = 0
    for smiles in raw_smiles:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            invalid += 1
            continue
        canonical.add(Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True))
    print(f"{label}: raw={len(raw_smiles)} canonical={len(canonical)} invalid={invalid}", flush=True)
    return canonical, invalid


def _load_lb_training_ligands(
    lb_dir: Path,
    split: str = "train",
    include_inactives: bool = True,
) -> tuple[set[str], dict]:
    info_dir = lb_dir / "info"
    split_ids = set(read_protein_ids(info_dir / f"{split}_protein_ids.txt"))
    target_to_pdb = json.loads((info_dir / "target2pdb.json").read_text(encoding="utf-8"))
    train_targets = sorted({target for target, values in target_to_pdb.items() if set(values) & split_ids})
    raw_smiles: set[str] = set()
    files_read = 0
    for index, target in enumerate(train_targets, 1):
        target_dir = lb_dir / "raw" / "smiles_files" / target
        names = ["actives.txt"]
        if include_inactives:
            names.append("inactives.txt")
        for name in names:
            path = target_dir / name
            if not path.is_file():
                continue
            files_read += 1
            with path.open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    smiles = line.strip()
                    if smiles:
                        raw_smiles.add(smiles)
        if index % 200 == 0 or index == len(train_targets):
            print(f"LB training ligands: targets {index}/{len(train_targets)} raw_smiles={len(raw_smiles)}", flush=True)
    canonical, invalid = _canonicalize_smiles_set(raw_smiles, "LB training ligands")
    stats = {
        "split": split,
        "targets": len(train_targets),
        "files_read": files_read,
        "include_inactives": bool(include_inactives),
        "raw_smiles": len(raw_smiles),
        "canonical_smiles": len(canonical),
        "invalid_smiles": invalid,
    }
    return canonical, stats


def _scan_pdb_het_codes(path: Path) -> set[str]:
    codes: set[str] = set()
    try:
        with path.open(encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if line.startswith("HETATM"):
                    code = line[17:20].strip()
                    if code and code not in {"HOH", "DOD"}:
                        codes.add(code)
    except OSError:
        return codes
    return codes


def _load_ccd_smiles(path: Path) -> dict[str, str]:
    ccd_to_smiles: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        smiles_index = header.index("SMILES") if "SMILES" in header else 4
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) <= smiles_index:
                continue
            ccd = parts[0].strip()
            if not ccd:
                continue
            for candidate in parts[smiles_index].split(";"):
                candidate = candidate.strip()
                if not candidate:
                    continue
                mol = Chem.MolFromSmiles(candidate)
                if mol is None:
                    continue
                ccd_to_smiles[ccd] = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                break
    return ccd_to_smiles


def _load_sb_training_ligands(
    sb_dir: Path,
    pdb_dir: Path,
    ligand_tsv: Path,
    split: str = "train",
    workers: int | None = None,
) -> tuple[set[str], dict]:
    split_ids = read_protein_ids(sb_dir / "info" / f"{split}_protein_ids.txt")
    paths = [pdb_dir / f"{protein_id}.pdb" for protein_id in split_ids]
    paths = [path for path in paths if path.is_file()]
    workers = workers or min(16, os.cpu_count() or 4)
    codes: set[str] = set()
    scans_done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_scan_pdb_het_codes, path) for path in paths]
        for future in as_completed(futures):
            codes.update(future.result())
            scans_done += 1
            if scans_done % 2000 == 0 or scans_done == len(paths):
                print(f"SB ligand scan: PDBs {scans_done}/{len(paths)} het_codes={len(codes)}", flush=True)
    ccd_to_smiles = _load_ccd_smiles(ligand_tsv)
    canonical = {ccd_to_smiles[code] for code in codes if code in ccd_to_smiles}
    missing_codes = sorted(code for code in codes if code not in ccd_to_smiles)
    print(
        f"SB training ligands: PDBs={len(paths)} het_codes={len(codes)} "
        f"mapped={len(canonical)} missing_ccd_codes={len(missing_codes)}",
        flush=True,
    )
    stats = {
        "split": split,
        "pdb_files": len(paths),
        "het_codes": len(codes),
        "canonical_smiles": len(canonical),
        "missing_ccd_code_count": len(missing_codes),
        "missing_ccd_codes": missing_codes[:200],
    }
    return canonical, stats


def _load_training_protein_ids(
    lb_dir: Path,
    sb_dir: Path,
    truth_path: Path,
    split: str = "train",
) -> set[str]:
    lb_info = lb_dir / "info"
    lb_split_ids = set(read_protein_ids(lb_info / f"{split}_protein_ids.txt"))
    target_to_pdb = json.loads((lb_info / "target2pdb.json").read_text(encoding="utf-8"))
    lb_targets = {target for target, values in target_to_pdb.items() if set(values) & lb_split_ids}
    training_ids: set[str] = set()
    for target in lb_targets:
        training_ids.add(target if target.startswith("AF-") else f"AF-{target}")
    for value in lb_split_ids:
        if value.startswith("AF-"):
            training_ids.add(value)
    sb_split_ids = {value.upper() for value in read_protein_ids(sb_dir / "info" / f"{split}_protein_ids.txt")}
    with truth_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row["pdb_id"].upper() in sb_split_ids:
                training_ids.add(row["protein_id"])
    print(f"training proteins ({split}): {len(training_ids)} IDs", flush=True)
    return training_ids


def build_evaluation_set(
    matrix_path: Path,
    protein_names_path: Path,
    ligand_smiles_path: Path,
    truth_path: Path,
    output_dir: Path,
    lb_dir: Path = DEFAULT_LB_TRAIN_DIR,
    sb_dir: Path = DEFAULT_SB_TRAIN_DIR,
    pdb_dir: Path = DEFAULT_TRAIN_PDB_DIR,
    ligand_tsv: Path = DEFAULT_LIGAND_TSV,
    split: str = "train",
    include_inactives: bool = True,
    block_rows: int = 32,
    rebuild: bool = False,
    workers: int | None = None,
) -> tuple[NEFCache, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / EVAL_CACHE_FILENAME
    known_ranks_path = output_dir / EVAL_KNOWN_RANKS_FILENAME
    manifest_path = output_dir / EVAL_MANIFEST_FILENAME
    if cache_path.exists() and manifest_path.exists() and not rebuild:
        print(f"Using existing evaluation cache: {cache_path}", flush=True)
        return load_cache(cache_path), json.loads(manifest_path.read_text(encoding="utf-8"))

    lb_ligands, lb_stats = _load_lb_training_ligands(lb_dir, split=split, include_inactives=include_inactives)
    sb_ligands, sb_stats = _load_sb_training_ligands(sb_dir, pdb_dir, ligand_tsv, split=split, workers=workers)
    training_ligands = lb_ligands | sb_ligands
    training_proteins = _load_training_protein_ids(lb_dir, sb_dir, truth_path, split=split)
    print(f"unique training ligand SMILES: {len(training_ligands)}", flush=True)

    all_protein_ids = read_protein_ids(protein_names_path)
    all_ligand_smiles = read_ligand_smiles(ligand_smiles_path)
    if len(all_protein_ids) != len(set(all_protein_ids)):
        raise ValueError("Duplicate protein IDs in protein names file")
    if len(all_ligand_smiles) != len(set(all_ligand_smiles)):
        raise ValueError("Duplicate ligand SMILES in ligand smiles file")

    matrix = np.load(matrix_path, mmap_mode="r")
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {matrix.shape}")
    if matrix.shape != (len(all_protein_ids), len(all_ligand_smiles)):
        raise ValueError(
            f"Matrix shape {matrix.shape} does not match proteins={len(all_protein_ids)} "
            f"ligands={len(all_ligand_smiles)}"
        )

    selected_protein_ids = [protein_id for protein_id in all_protein_ids if protein_id not in training_proteins]
    excluded_protein_ids = [protein_id for protein_id in all_protein_ids if protein_id in training_proteins]
    selected_rows = np.array([i for i, protein_id in enumerate(all_protein_ids) if protein_id not in training_proteins], dtype=np.int64)
    row_to_output = {int(original_row): output_index for output_index, original_row in enumerate(selected_rows)}
    n_selected = len(selected_protein_ids)
    n_library_original = len(all_ligand_smiles)

    ligand_keep_mask = np.array([smiles not in training_ligands for smiles in all_ligand_smiles], dtype=bool)
    kept_ligand_smiles = [smiles for smiles, keep in zip(all_ligand_smiles, ligand_keep_mask) if keep]
    keep_columns = np.flatnonzero(ligand_keep_mask)
    removed_ligand_count = int(n_library_original - len(kept_ligand_smiles))
    print(
        f"evaluation proteins={n_selected} excluded_training_proteins={len(excluded_protein_ids)} "
        f"library_kept={len(kept_ligand_smiles)} library_removed={removed_ligand_count}",
        flush=True,
    )
    if n_selected == 0:
        raise RuntimeError("No evaluation proteins left after excluding training proteins")
    if not kept_ligand_smiles:
        raise RuntimeError("No screening-library compounds left after removing training ligands")

    with gzip.open(output_dir / TRAINING_LIGANDS_FILENAME, "wt", encoding="utf-8") as handle:
        for smiles in sorted(training_ligands):
            handle.write(smiles + "\n")

    with (output_dir / EVAL_LIBRARY_SMILES_FILENAME).open("w", encoding="utf-8") as handle:
        for smiles in kept_ligand_smiles:
            handle.write(smiles + "\n")

    with (output_dir / EVAL_LIBRARY_INDEX_FILENAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["original_library_index", "evaluation_library_index", "smiles"])
        evaluation_index = 0
        for original_index, smiles in enumerate(all_ligand_smiles):
            if ligand_keep_mask[original_index]:
                writer.writerow([original_index, evaluation_index, smiles])
                evaluation_index += 1

    protein_index_all = {protein_id: i for i, protein_id in enumerate(all_protein_ids)}
    ligand_index_eval = {smiles: j for j, smiles in enumerate(kept_ligand_smiles)}
    truth_by_protein, truth_stats = read_truth(truth_path, protein_index_all)

    inserted_counts = np.zeros(n_selected, dtype=np.int32)
    n_totals = np.zeros(n_selected, dtype=np.int32)
    active_counts = np.zeros(n_selected, dtype=np.int32)
    offsets = np.zeros(n_selected + 1, dtype=np.int64)
    active_ranks_list: list[int] = []
    active_scores_list: list[float] = []
    active_in_library_list: list[int] = []
    active_library_index_list: list[int] = []
    active_ligand_ids_list: list[str] = []
    active_smiles_list: list[str] = []
    known_rank_records: list[tuple[int, str, int, float, bool, int, str, str, int, int]] = []
    n_library_eval = len(kept_ligand_smiles)

    started = time.monotonic()
    for start in range(0, len(all_protein_ids), block_rows):
        end = min(start + block_rows, len(all_protein_ids))
        block = np.asarray(matrix[start:end, :])
        for local_row, original_row in enumerate(range(start, end)):
            output_index = row_to_output.get(original_row)
            if output_index is None:
                continue
            protein_id = all_protein_ids[original_row]
            protein_entries = {
                smiles: entry
                for smiles, entry in truth_by_protein.get(protein_id, {}).items()
                if smiles not in training_ligands
            }
            if not protein_entries:
                inserted_counts[output_index] = 0
                n_totals[output_index] = n_library_eval
                active_counts[output_index] = 0
                offsets[output_index + 1] = offsets[output_index]
                continue
            smiles_list = list(protein_entries.keys())
            missing_smiles = sorted(smiles for smiles in smiles_list if smiles not in ligand_index_eval)
            missing_position = {smiles: j for j, smiles in enumerate(missing_smiles)}
            inserted_scores = np.asarray(
                [protein_entries[smiles]["cosine"] for smiles in missing_smiles],
                dtype=np.float32,
            )
            row = np.asarray(block[local_row, keep_columns], dtype=np.float32)
            active_records: list[tuple[int, float, bool, int, str, str]] = []
            for smiles in smiles_list:
                entry = protein_entries[smiles]
                if smiles in ligand_index_eval:
                    library_index = ligand_index_eval[smiles]
                    score = float(row[library_index])
                    above = int(np.count_nonzero(row > score))
                    if inserted_scores.size:
                        above += int(np.count_nonzero(inserted_scores > score))
                    tied_before = int(np.count_nonzero(row[:library_index] == score))
                    rank = 1 + above + tied_before
                    in_library = True
                else:
                    library_index = -1
                    score = float(entry["cosine"])
                    insertion_index = missing_position[smiles]
                    above = int(np.count_nonzero(row > score))
                    if inserted_scores.size:
                        above += int(np.count_nonzero(inserted_scores > score))
                    tied_before = int(np.count_nonzero(row == score))
                    if insertion_index:
                        tied_before += int(np.count_nonzero(inserted_scores[:insertion_index] == score))
                    rank = 1 + above + tied_before
                    in_library = False
                ligand_ids = ";".join(sorted(entry["ligand_ids"]))
                active_records.append((int(rank), score, in_library, int(library_index), ligand_ids, smiles))
            active_records.sort(key=lambda value: value[0])
            inserted_count = len(missing_smiles)
            n_total = n_library_eval + inserted_count
            active_count = len(active_records)
            inserted_counts[output_index] = inserted_count
            n_totals[output_index] = n_total
            active_counts[output_index] = active_count
            offsets[output_index + 1] = offsets[output_index] + active_count
            for rank, score, in_library, library_index, ligand_ids, smiles in active_records:
                active_ranks_list.append(rank)
                active_scores_list.append(score)
                active_in_library_list.append(1 if in_library else 0)
                active_library_index_list.append(library_index)
                active_ligand_ids_list.append(ligand_ids)
                active_smiles_list.append(smiles)
                known_rank_records.append(
                    (
                        output_index,
                        protein_id,
                        rank,
                        score,
                        in_library,
                        library_index,
                        ligand_ids,
                        smiles,
                        n_total,
                        active_count,
                    )
                )
        if (start // block_rows) % 20 == 0 or end == len(all_protein_ids):
            print(
                f"eval cache processed original proteins {end}/{len(all_protein_ids)} "
                f"selected={max(0, len(selected_protein_ids))} active_pairs={offsets[-1]} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    active_ranks = np.asarray(active_ranks_list, dtype=np.int32)
    active_scores = np.asarray(active_scores_list, dtype=np.float32)
    active_in_library = np.asarray(active_in_library_list, dtype=np.uint8)
    active_library_index = np.asarray(active_library_index_list, dtype=np.int32)
    metadata = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_set": "biolip_no_training_proteins_or_ligands",
        "split": split,
        "include_inactives": bool(include_inactives),
        "matrix_path": str(matrix_path.resolve()),
        "protein_names_path": str(protein_names_path.resolve()),
        "ligand_smiles_path": str(ligand_smiles_path.resolve()),
        "truth_path": str(truth_path.resolve()),
        "training_protein_count": len(training_proteins),
        "excluded_training_proteins": len(excluded_protein_ids),
        "protein_count": n_selected,
        "library_count": n_library_eval,
        "original_library_count": n_library_original,
        "removed_training_ligand_columns": removed_ligand_count,
        "training_ligand_count": len(training_ligands),
        "known_pairs": int(active_ranks.size),
        "inserted_pairs": int(np.count_nonzero(active_library_index < 0)),
        "already_in_library_pairs": int(np.count_nonzero(active_library_index >= 0)),
        "cutoff_rule": "ceil(percent_fraction * n_total), clamped to [1, n_total]",
        "nef_formula": "hits / min(active_count, top_k)",
        "ef_formula": "(hits / top_k) / (active_count / n_total)",
        "tie_break": "cosine descending; ties by source (library first), then ligand index/insertion order",
        "library_cosine": "float16 matrix cosine for compounds retained in the evaluation library",
        "inserted_cosine": "BioLiP interaction cosine for retained known ligands absent from the evaluation library",
        "truth_stats": truth_stats,
    }
    tmp_cache_path = cache_path.with_suffix(cache_path.suffix + ".partial")
    if tmp_cache_path.exists():
        tmp_cache_path.unlink()
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(tmp_cache_path, "w", libver="latest") as handle:
        handle.create_dataset("protein_ids", data=np.asarray(selected_protein_ids, dtype=object), dtype=string_dtype)
        handle.create_dataset("inserted_count", data=inserted_counts)
        handle.create_dataset("n_total", data=n_totals)
        handle.create_dataset("active_count", data=active_counts)
        handle.create_dataset("active_offsets", data=offsets)
        handle.create_dataset("active_ranks", data=active_ranks)
        handle.create_dataset("active_scores", data=active_scores)
        handle.create_dataset("active_in_library", data=active_in_library)
        handle.create_dataset("active_library_index", data=active_library_index)
        handle.create_dataset("active_ligand_ids", data=np.asarray(active_ligand_ids_list, dtype=object), dtype=string_dtype)
        handle.create_dataset("active_smiles", data=np.asarray(active_smiles_list, dtype=object), dtype=string_dtype)
        handle.attrs["library_count"] = int(n_library_eval)
        handle.attrs["metadata_json"] = json.dumps(metadata)
    tmp_cache_path.replace(cache_path)
    _write_known_ranks(known_ranks_path, known_rank_records)

    with (output_dir / EVAL_PROTEIN_FILENAME).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["protein_id", "included", "reason"])
        excluded_set = set(excluded_protein_ids)
        for protein_id in all_protein_ids:
            if protein_id in excluded_set:
                writer.writerow([protein_id, 0, "training_protein"])
            else:
                writer.writerow([protein_id, 1, "evaluation"])

    manifest = {
        "evaluation_set": "biolip_no_training_proteins_or_ligands",
        "split": split,
        "include_inactives": bool(include_inactives),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_protein_count": len(all_protein_ids),
        "evaluation_protein_count": n_selected,
        "excluded_training_protein_count": len(excluded_protein_ids),
        "original_library_count": n_library_original,
        "evaluation_library_count": n_library_eval,
        "removed_training_ligand_columns": removed_ligand_count,
        "training_ligand_count": len(training_ligands),
        "lb_training_ligand_stats": lb_stats,
        "sb_training_ligand_stats": sb_stats,
        "known_evaluation_pairs": int(active_ranks.size),
        "inserted_evaluation_pairs": int(np.count_nonzero(active_library_index < 0)),
        "proteins_with_evaluation_positives": int(np.count_nonzero(active_counts > 0)),
        "library_smiles_file": str((output_dir / EVAL_LIBRARY_SMILES_FILENAME).resolve()),
        "library_index_file": str((output_dir / EVAL_LIBRARY_INDEX_FILENAME).resolve()),
        "protein_file": str((output_dir / EVAL_PROTEIN_FILENAME).resolve()),
        "cache_file": str(cache_path.resolve()),
        "metadata": metadata,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved evaluation cache: {cache_path}", flush=True)
    print(f"saved evaluation manifest: {manifest_path}", flush=True)
    cache = NEFCache(
        protein_ids=selected_protein_ids,
        library_count=int(n_library_eval),
        inserted_count=inserted_counts,
        n_total=n_totals,
        active_count=active_counts,
        active_offsets=offsets,
        active_ranks=active_ranks,
        active_scores=active_scores,
        active_in_library=active_in_library,
        active_library_index=active_library_index,
        active_ligand_ids=active_ligand_ids_list,
        active_smiles=active_smiles_list,
        metadata=metadata,
    )
    return cache, manifest


def build_cache(
    matrix_path: Path,
    protein_names_path: Path,
    ligand_smiles_path: Path,
    truth_path: Path,
    output_dir: Path,
    block_rows: int = 32,
    rebuild: bool = False,
) -> tuple[NEFCache, dict]:
    if block_rows < 1:
        raise ValueError("block_rows must be >= 1")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / CACHE_FILENAME
    known_ranks_path = output_dir / KNOWN_RANKS_FILENAME

    if cache_path.exists() and not rebuild:
        print(f"Using existing cache: {cache_path}", flush=True)
        return load_cache(cache_path), {"built": False}

    protein_ids = read_protein_ids(protein_names_path)
    ligand_smiles = read_ligand_smiles(ligand_smiles_path)
    if len(protein_ids) != len(set(protein_ids)):
        raise ValueError("Duplicate protein IDs in protein names file")
    if len(ligand_smiles) != len(set(ligand_smiles)):
        raise ValueError("Duplicate ligand SMILES in ligand smiles file")

    matrix = np.load(matrix_path, mmap_mode="r")
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {matrix.shape}")
    n_proteins, n_library = matrix.shape
    if n_proteins != len(protein_ids):
        raise ValueError(f"Protein count mismatch: matrix={n_proteins}, names={len(protein_ids)}")
    if n_library != len(ligand_smiles):
        raise ValueError(f"Ligand count mismatch: matrix={n_library}, smiles={len(ligand_smiles)}")

    protein_index = {protein_id: i for i, protein_id in enumerate(protein_ids)}
    ligand_index = {smiles: j for j, smiles in enumerate(ligand_smiles)}
    truth_by_protein, truth_stats = read_truth(truth_path, protein_index)
    print(
        "truth: "
        f"rows={truth_stats['truth_rows']} "
        f"used={truth_stats['used_rows']} "
        f"unique_pairs={truth_stats['unique_protein_smiles_pairs']} "
        f"skipped_protein={truth_stats['skipped_protein_rows']} "
        f"skipped_blank={truth_stats['skipped_blank_cosine_rows']}",
        flush=True,
    )

    inserted_counts = np.zeros(n_proteins, dtype=np.int32)
    n_totals = np.zeros(n_proteins, dtype=np.int32)
    active_counts = np.zeros(n_proteins, dtype=np.int32)
    offsets = np.zeros(n_proteins + 1, dtype=np.int64)
    active_ranks_list: list[int] = []
    active_scores_list: list[float] = []
    active_in_library_list: list[int] = []
    active_library_index_list: list[int] = []
    active_ligand_ids_list: list[str] = []
    active_smiles_list: list[str] = []
    known_rank_records: list[tuple[int, str, int, float, bool, int, str, str, int, int]] = []

    started = time.monotonic()
    for start in range(0, n_proteins, block_rows):
        end = min(start + block_rows, n_proteins)
        block = np.asarray(matrix[start:end, :])
        for local_row, protein_index_value in enumerate(range(start, end)):
            protein_id = protein_ids[protein_index_value]
            protein_entries = truth_by_protein.get(protein_id, {})
            if not protein_entries:
                active_counts[protein_index_value] = 0
                n_totals[protein_index_value] = n_library
                offsets[protein_index_value + 1] = offsets[protein_index_value]
                continue

            smiles_list = list(protein_entries.keys())
            missing_smiles = sorted(smiles for smiles in smiles_list if smiles not in ligand_index)
            missing_position = {smiles: j for j, smiles in enumerate(missing_smiles)}
            inserted_scores = np.asarray(
                [protein_entries[smiles]["cosine"] for smiles in missing_smiles],
                dtype=np.float32,
            )
            row = np.asarray(block[local_row, :], dtype=np.float32)

            active_records: list[tuple[int, float, bool, int, str, str]] = []
            for smiles in smiles_list:
                entry = protein_entries[smiles]
                if smiles in ligand_index:
                    library_index = ligand_index[smiles]
                    score = float(row[library_index])
                    above = int(np.count_nonzero(row > score))
                    if inserted_scores.size:
                        above += int(np.count_nonzero(inserted_scores > score))
                    tied_before = int(np.count_nonzero(row[:library_index] == score))
                    rank = 1 + above + tied_before
                    in_library = True
                else:
                    library_index = -1
                    score = float(entry["cosine"])
                    insertion_index = missing_position[smiles]
                    above = int(np.count_nonzero(row > score))
                    if inserted_scores.size:
                        above += int(np.count_nonzero(inserted_scores > score))
                    tied_before = int(np.count_nonzero(row == score))
                    if insertion_index:
                        tied_before += int(np.count_nonzero(inserted_scores[:insertion_index] == score))
                    rank = 1 + above + tied_before
                    in_library = False
                ligand_ids = ";".join(sorted(entry["ligand_ids"]))
                active_records.append((int(rank), score, in_library, int(library_index), ligand_ids, smiles))

            active_records.sort(key=lambda value: value[0])
            inserted_count = len(missing_smiles)
            n_total = n_library + inserted_count
            active_count = len(active_records)
            inserted_counts[protein_index_value] = inserted_count
            n_totals[protein_index_value] = n_total
            active_counts[protein_index_value] = active_count
            offsets[protein_index_value + 1] = offsets[protein_index_value] + active_count
            for rank, score, in_library, library_index, ligand_ids, smiles in active_records:
                active_ranks_list.append(rank)
                active_scores_list.append(score)
                active_in_library_list.append(1 if in_library else 0)
                active_library_index_list.append(library_index)
                active_ligand_ids_list.append(ligand_ids)
                active_smiles_list.append(smiles)
                known_rank_records.append(
                    (
                        protein_index_value,
                        protein_id,
                        rank,
                        score,
                        in_library,
                        library_index,
                        ligand_ids,
                        smiles,
                        n_total,
                        active_count,
                    )
                )

        if (start // block_rows) % 20 == 0 or end == n_proteins:
            print(
                f"processed proteins {end}/{n_proteins} "
                f"active_pairs={offsets[end]} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    active_ranks = np.asarray(active_ranks_list, dtype=np.int32)
    active_scores = np.asarray(active_scores_list, dtype=np.float32)
    active_in_library = np.asarray(active_in_library_list, dtype=np.uint8)
    active_library_index = np.asarray(active_library_index_list, dtype=np.int32)
    metadata = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matrix_path": str(matrix_path.resolve()),
        "protein_names_path": str(protein_names_path.resolve()),
        "ligand_smiles_path": str(ligand_smiles_path.resolve()),
        "truth_path": str(truth_path.resolve()),
        "protein_count": int(n_proteins),
        "library_count": int(n_library),
        "known_pairs": int(active_ranks.size),
        "inserted_pairs": int(np.count_nonzero(active_library_index < 0)),
        "already_in_library_pairs": int(np.count_nonzero(active_library_index >= 0)),
        "cutoff_rule": "ceil(percent_fraction * n_total), clamped to [1, n_total]",
        "nef_formula": "hits / min(active_count, top_k)",
        "ef_formula": "(hits / top_k) / (active_count / n_total)",
        "tie_break": "cosine descending; ties by source (library first), then ligand index/insertion order",
        "library_cosine": "float16 matrix cosine for compounds already in screening library",
        "inserted_cosine": "BioLiP interaction cosine for ligands absent from screening library",
        "truth_stats": truth_stats,
    }

    tmp_cache_path = cache_path.with_suffix(cache_path.suffix + ".partial")
    if tmp_cache_path.exists():
        tmp_cache_path.unlink()
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(tmp_cache_path, "w", libver="latest") as handle:
        handle.create_dataset("protein_ids", data=np.asarray(protein_ids, dtype=object), dtype=string_dtype)
        handle.create_dataset("inserted_count", data=inserted_counts)
        handle.create_dataset("n_total", data=n_totals)
        handle.create_dataset("active_count", data=active_counts)
        handle.create_dataset("active_offsets", data=offsets)
        handle.create_dataset("active_ranks", data=active_ranks)
        handle.create_dataset("active_scores", data=active_scores)
        handle.create_dataset("active_in_library", data=active_in_library)
        handle.create_dataset("active_library_index", data=active_library_index)
        handle.create_dataset("active_ligand_ids", data=np.asarray(active_ligand_ids_list, dtype=object), dtype=string_dtype)
        handle.create_dataset("active_smiles", data=np.asarray(active_smiles_list, dtype=object), dtype=string_dtype)
        handle.attrs["library_count"] = int(n_library)
        handle.attrs["metadata_json"] = json.dumps(metadata)
    tmp_cache_path.replace(cache_path)
    _write_known_ranks(known_ranks_path, known_rank_records)
    print(f"saved cache: {cache_path}", flush=True)
    print(f"saved known ranks: {known_ranks_path}", flush=True)
    cache = NEFCache(
        protein_ids=protein_ids,
        library_count=int(n_library),
        inserted_count=inserted_counts,
        n_total=n_totals,
        active_count=active_counts,
        active_offsets=offsets,
        active_ranks=active_ranks,
        active_scores=active_scores,
        active_in_library=active_in_library,
        active_library_index=active_library_index,
        active_ligand_ids=active_ligand_ids_list,
        active_smiles=active_smiles_list,
        metadata=metadata,
    )
    return cache, {"built": True, **metadata}


def load_cache(path: Path) -> NEFCache:
    with h5py.File(path, "r") as handle:
        metadata = json.loads(_decode(handle.attrs["metadata_json"]))
        protein_ids = [_decode(value) for value in handle["protein_ids"][:]]
        active_ligand_ids = [_decode(value) for value in handle["active_ligand_ids"][:]]
        active_smiles = [_decode(value) for value in handle["active_smiles"][:]]
        return NEFCache(
            protein_ids=protein_ids,
            library_count=int(handle.attrs["library_count"]),
            inserted_count=np.asarray(handle["inserted_count"][:]),
            n_total=np.asarray(handle["n_total"][:]),
            active_count=np.asarray(handle["active_count"][:]),
            active_offsets=np.asarray(handle["active_offsets"][:]),
            active_ranks=np.asarray(handle["active_ranks"][:]),
            active_scores=np.asarray(handle["active_scores"][:]),
            active_in_library=np.asarray(handle["active_in_library"][:]),
            active_library_index=np.asarray(handle["active_library_index"][:]),
            active_ligand_ids=active_ligand_ids,
            active_smiles=active_smiles,
            metadata=metadata,
        )


def compute_nef(cache: NEFCache, percent: Decimal) -> dict:
    if percent <= 0 or percent > 100:
        raise ValueError(f"Percentage must be > 0 and <= 100: {percent}")
    n_proteins = len(cache.protein_ids)
    top_k = np.empty(n_proteins, dtype=np.int64)
    hits = np.empty(n_proteins, dtype=np.int64)
    for i in range(n_proteins):
        k = top_k_for_percent(int(cache.n_total[i]), percent)
        top_k[i] = k
        start = int(cache.active_offsets[i])
        end = int(cache.active_offsets[i + 1])
        hits[i] = int(np.searchsorted(cache.active_ranks[start:end], k, side="right"))
    active_count = cache.active_count.astype(np.int64, copy=False)
    max_possible_hits = np.minimum(active_count, top_k)
    nef = np.full(n_proteins, np.nan, dtype=np.float64)
    ef = np.full(n_proteins, np.nan, dtype=np.float64)
    recall = np.full(n_proteins, np.nan, dtype=np.float64)
    valid = (active_count > 0) & (max_possible_hits > 0)
    nef[valid] = hits[valid] / max_possible_hits[valid]
    ef[valid] = (hits[valid] / top_k[valid]) / (active_count[valid] / cache.n_total[valid])
    recall[valid] = hits[valid] / active_count[valid]
    max_ef = np.full(n_proteins, np.nan, dtype=np.float64)
    max_ef[valid] = np.minimum(cache.n_total[valid] / active_count[valid], cache.n_total[valid] / top_k[valid])
    best_rank = np.full(n_proteins, np.nan, dtype=np.float64)
    median_rank = np.full(n_proteins, np.nan, dtype=np.float64)
    for i in range(n_proteins):
        start = int(cache.active_offsets[i])
        end = int(cache.active_offsets[i + 1])
        if end > start:
            ranks = cache.active_ranks[start:end]
            best_rank[i] = float(ranks[0])
            median_rank[i] = float(np.median(ranks))
    valid_indices = np.flatnonzero(valid)
    total_n = int(np.sum(cache.n_total[valid], dtype=np.int64))
    total_active = int(np.sum(active_count[valid], dtype=np.int64))
    total_top_k = int(np.sum(top_k[valid], dtype=np.int64))
    total_hits = int(np.sum(hits[valid], dtype=np.int64))
    total_max_hits = int(np.sum(max_possible_hits[valid], dtype=np.int64))
    expected_hits = float(np.sum((top_k[valid] * active_count[valid]) / cache.n_total[valid]))
    summary = {
        "percent": float(percent),
        "fraction": float(percent / Decimal(100)),
        "cutoff_rule": cache.metadata.get("cutoff_rule"),
        "nef_formula": cache.metadata.get("nef_formula"),
        "ef_formula": cache.metadata.get("ef_formula"),
        "protein_count": int(n_proteins),
        "valid_protein_count": int(valid_indices.size),
        "proteins_with_hits": int(np.sum(hits[valid] > 0)),
        "fraction_proteins_with_hits": float(np.mean(hits[valid] > 0)) if valid_indices.size else None,
        "total_library_compounds": int(cache.library_count),
        "total_ranked_entries": total_n,
        "total_inserted_known_ligands": int(np.sum(cache.inserted_count[valid], dtype=np.int64)),
        "total_known_ligands": total_active,
        "total_top_k_slots": total_top_k,
        "total_hits": total_hits,
        "total_max_possible_hits": total_max_hits,
        "pooled_nef": float(total_hits / total_max_hits) if total_max_hits else None,
        "pooled_ef": float((total_hits / total_top_k) / (total_active / total_n)) if total_top_k and total_active else None,
        "random_expected_hits": expected_hits,
        "observed_over_expected_hits": float(total_hits / expected_hits) if expected_hits else None,
        "macro_mean_nef": float(np.nanmean(nef[valid])) if valid_indices.size else None,
        "macro_median_nef": float(np.nanmedian(nef[valid])) if valid_indices.size else None,
        "macro_mean_ef": float(np.nanmean(ef[valid])) if valid_indices.size else None,
        "macro_median_ef": float(np.nanmedian(ef[valid])) if valid_indices.size else None,
        "global_best_active_rank": float(np.nanmin(best_rank[valid])) if valid_indices.size else None,
        "global_median_active_rank": float(np.nanmedian(median_rank[valid])) if valid_indices.size else None,
        "active_rank_quantiles": {
            str(q): float(np.quantile(cache.active_ranks, q))
            for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1)
        },
    }
    return {
        "percent": percent,
        "top_k": top_k,
        "hits": hits,
        "max_possible_hits": max_possible_hits,
        "nef": nef,
        "ef": ef,
        "recall": recall,
        "max_ef": max_ef,
        "best_rank": best_rank,
        "median_rank": median_rank,
        "summary": summary,
    }


def write_nef_outputs(cache: NEFCache, result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    label = percent_label(result["percent"])
    per_protein_path = output_dir / f"nef_{label}_per_protein.tsv"
    summary_path = output_dir / f"nef_{label}_summary.json"
    with per_protein_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "protein_index",
                "protein_id",
                "library_count",
                "inserted_count",
                "n_total",
                "n_actives",
                "top_k",
                "hits",
                "max_possible_hits",
                "nef",
                "ef",
                "recall",
                "max_ef",
                "best_active_rank",
                "median_active_rank",
            ]
        )
        for i, protein_id in enumerate(cache.protein_ids):
            writer.writerow(
                [
                    i,
                    protein_id,
                    cache.library_count,
                    int(cache.inserted_count[i]),
                    int(cache.n_total[i]),
                    int(cache.active_count[i]),
                    int(result["top_k"][i]),
                    int(result["hits"][i]),
                    int(result["max_possible_hits"][i]),
                    "" if math.isnan(result["nef"][i]) else f"{result['nef'][i]:.8g}",
                    "" if math.isnan(result["ef"][i]) else f"{result['ef'][i]:.8g}",
                    "" if math.isnan(result["recall"][i]) else f"{result['recall'][i]:.8g}",
                    "" if math.isnan(result["max_ef"][i]) else f"{result['max_ef'][i]:.8g}",
                    "" if math.isnan(result["best_rank"][i]) else f"{result['best_rank'][i]:.8g}",
                    "" if math.isnan(result["median_rank"][i]) else f"{result['median_rank'][i]:.8g}",
                ]
            )
    summary_path.write_text(json.dumps(result["summary"], indent=2), encoding="utf-8")
    return per_protein_path, summary_path


def _print_summary(summary: dict, per_protein_path: Path, summary_path: Path) -> None:
    print(
        json.dumps(
            {
                "percent": summary["percent"],
                "proteins": summary["protein_count"],
                "known_ligands": summary["total_known_ligands"],
                "top_k_slots": summary["total_top_k_slots"],
                "hits": summary["total_hits"],
                "pooled_nef": summary["pooled_nef"],
                "pooled_ef": summary["pooled_ef"],
                "macro_mean_nef": summary["macro_mean_nef"],
                "macro_median_nef": summary["macro_median_nef"],
                "per_protein": str(per_protein_path),
                "summary": str(summary_path),
            },
            indent=2,
        ),
        flush=True,
    )


def cmd_eval_build(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    cache, manifest = build_evaluation_set(
        matrix_path=args.matrix.expanduser().resolve(),
        protein_names_path=args.protein_names.expanduser().resolve(),
        ligand_smiles_path=args.ligand_smiles.expanduser().resolve(),
        truth_path=args.truth.expanduser().resolve(),
        output_dir=output_dir,
        lb_dir=args.lb_dir.expanduser().resolve(),
        sb_dir=args.sb_dir.expanduser().resolve(),
        pdb_dir=args.pdb_dir.expanduser().resolve(),
        ligand_tsv=args.ligand_tsv.expanduser().resolve(),
        split=args.split,
        include_inactives=not args.active_only,
        block_rows=args.block_rows,
        rebuild=args.rebuild,
        workers=args.workers,
    )
    cache_path = output_dir / EVAL_CACHE_FILENAME
    print(f"cache: {cache_path}", flush=True)
    for value in args.percent:
        percent = parse_percent(value)
        result = compute_nef(cache, percent)
        per_protein_path, summary_path = write_nef_outputs(cache, result, output_dir)
        _print_summary(result["summary"], per_protein_path, summary_path)
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    cache, _ = build_cache(
        matrix_path=args.matrix.expanduser().resolve(),
        protein_names_path=args.protein_names.expanduser().resolve(),
        ligand_smiles_path=args.ligand_smiles.expanduser().resolve(),
        truth_path=args.truth.expanduser().resolve(),
        output_dir=output_dir,
        block_rows=args.block_rows,
        rebuild=args.rebuild,
    )
    cache_path = output_dir / CACHE_FILENAME
    print(f"cache: {cache_path}", flush=True)
    for value in args.percent:
        percent = parse_percent(value)
        result = compute_nef(cache, percent)
        per_protein_path, summary_path = write_nef_outputs(cache, result, output_dir)
        _print_summary(result["summary"], per_protein_path, summary_path)
    return 0


def cmd_nef(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    cache_path = args.cache.expanduser().resolve()
    cache = load_cache(cache_path)
    for value in args.percent:
        percent = parse_percent(value)
        result = compute_nef(cache, percent)
        per_protein_path, summary_path = write_nef_outputs(cache, result, output_dir)
        _print_summary(result["summary"], per_protein_path, summary_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="Combine, deduplicate, rank, and save the BioLiP cache")
    build.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    build.add_argument("--protein-names", type=Path, default=DEFAULT_PROTEIN_NAMES)
    build.add_argument("--ligand-smiles", type=Path, default=DEFAULT_LIGAND_SMILES)
    build.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    build.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    build.add_argument("--block-rows", type=int, default=32)
    build.add_argument("--percent", nargs="+", default=["1"], help="Top percentage to evaluate after building, e.g. 1")
    build.add_argument("--rebuild", action="store_true")
    build.set_defaults(func=cmd_build)
    eval_build = subparsers.add_parser(
        "eval-build",
        help="Build a clean BioLiP evaluation cache excluding training proteins and training ligands",
    )
    eval_build.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    eval_build.add_argument("--protein-names", type=Path, default=DEFAULT_PROTEIN_NAMES)
    eval_build.add_argument("--ligand-smiles", type=Path, default=DEFAULT_LIGAND_SMILES)
    eval_build.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    eval_build.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_OUTPUT_DIR)
    eval_build.add_argument("--lb-dir", type=Path, default=DEFAULT_LB_TRAIN_DIR)
    eval_build.add_argument("--sb-dir", type=Path, default=DEFAULT_SB_TRAIN_DIR)
    eval_build.add_argument("--pdb-dir", type=Path, default=DEFAULT_TRAIN_PDB_DIR)
    eval_build.add_argument("--ligand-tsv", type=Path, default=DEFAULT_LIGAND_TSV)
    eval_build.add_argument("--split", choices=["train", "train_val"], default="train")
    eval_build.add_argument("--active-only", action="store_true", help="Exclude LB actives but not LB inactives")
    eval_build.add_argument("--workers", type=int, default=None)
    eval_build.add_argument("--block-rows", type=int, default=32)
    eval_build.add_argument("--percent", nargs="+", default=["1"], help="Top percentage to evaluate after building, e.g. 1")
    eval_build.add_argument("--rebuild", action="store_true")
    eval_build.set_defaults(func=cmd_eval_build)
    nef = subparsers.add_parser("nef", help="Load the saved cache and calculate NEF at one or more percentages")
    nef.add_argument("--cache", type=Path, default=DEFAULT_OUTPUT_DIR / CACHE_FILENAME)
    nef.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    nef.add_argument("--percent", nargs="+", required=True, help="Top percentage(s) to evaluate, e.g. 1 0.1 0.0001")
    nef.set_defaults(func=cmd_nef)
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
