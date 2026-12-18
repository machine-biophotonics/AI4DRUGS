#!/usr/bin/env python3
"""Evaluate training-overlap BioLiP proteins against the clean ligand library."""

from __future__ import annotations

import csv
import gzip
import json
import time
from bisect import bisect_right
from pathlib import Path

import numpy as np

import biolip_nef as bn

EVAL_DIR = bn.DEFAULT_EVAL_OUTPUT_DIR
ECOLI_TRUTH = bn.ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"


def load_training_labels(path: Path) -> set[str]:
    training: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("reason") == "training_protein":
                training.add(row["protein_id"])
    return training


def load_ecoli_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("protein_id"):
                ids.add(row["protein_id"])
    return ids


def load_training_ligands(path: Path) -> set[str]:
    ligands: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.rstrip("\n")
            if smiles:
                ligands.add(smiles)
    return ligands


def load_rank_lists(cache_path: Path) -> tuple[list[str], list[list[int]]]:
    cache = bn.load_cache(cache_path)
    protein_ids: list[str] = []
    rank_lists: list[list[int]] = []
    for i, protein_id in enumerate(cache.protein_ids):
        if int(cache.active_count[i]) <= 0:
            continue
        start = int(cache.active_offsets[i])
        end = int(cache.active_offsets[i + 1])
        protein_ids.append(protein_id)
        rank_lists.append(sorted(int(rank) for rank in cache.active_ranks[start:end]))
    return protein_ids, rank_lists


def load_training_rank_lists(
    truth: dict[str, dict[str, dict]],
    training_ids: set[str],
    training_ligands: set[str],
    protein_ids: list[str],
    eval_library_index_path: Path,
    matrix_path: Path,
) -> tuple[dict[str, list[int]], list[str]]:
    protein_index = {protein_id: i for i, protein_id in enumerate(protein_ids)}
    filtered_truth: dict[str, dict[str, float]] = {}
    for protein_id in training_ids:
        entries = truth.get(protein_id)
        if not entries:
            continue
        remaining = {smiles: float(entry["cosine"]) for smiles, entry in entries.items() if smiles not in training_ligands}
        if remaining:
            filtered_truth[protein_id] = remaining
    remaining_smiles = set()
    for entries in filtered_truth.values():
        remaining_smiles.update(entries)

    keep_columns: list[int] = []
    eval_smiles_index: dict[str, int] = {}
    with eval_library_index_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for original_index, eval_index, smiles in reader:
            keep_columns.append(int(original_index))
            if smiles in remaining_smiles:
                eval_smiles_index[smiles] = int(eval_index)
    keep_columns_array = np.asarray(keep_columns, dtype=np.int64)

    matrix = np.load(matrix_path, mmap_mode="r")
    valid_rows = sorted(
        (protein_index[protein_id], protein_id)
        for protein_id in filtered_truth
        if protein_id in protein_index
    )
    rank_lists: dict[str, list[int]] = {}
    started = time.monotonic()
    for done, (original_row, protein_id) in enumerate(valid_rows, 1):
        raw_row = np.asarray(matrix[original_row], dtype=np.float16)
        row = np.asarray(raw_row[keep_columns_array], dtype=np.float32)
        entries = filtered_truth[protein_id]
        smiles_list = list(entries)
        missing_smiles = sorted(smiles for smiles in smiles_list if smiles not in eval_smiles_index)
        missing_position = {smiles: j for j, smiles in enumerate(missing_smiles)}
        inserted_scores = np.asarray([entries[smiles] for smiles in missing_smiles], dtype=np.float32)
        ranks: list[int] = []
        for smiles in smiles_list:
            if smiles in eval_smiles_index:
                library_index = eval_smiles_index[smiles]
                score = float(row[library_index])
                above = int(np.count_nonzero(row > score))
                if inserted_scores.size:
                    above += int(np.count_nonzero(inserted_scores > score))
                tied_before = int(np.count_nonzero(row[:library_index] == score))
                rank = 1 + above + tied_before
            else:
                score = float(entries[smiles])
                insertion_index = missing_position[smiles]
                above = int(np.count_nonzero(row > score))
                if inserted_scores.size:
                    above += int(np.count_nonzero(inserted_scores > score))
                tied_before = int(np.count_nonzero(row == score))
                if insertion_index:
                    tied_before += int(np.count_nonzero(inserted_scores[:insertion_index] == score))
                rank = 1 + above + tied_before
            ranks.append(int(rank))
        rank_lists[protein_id] = sorted(ranks)
        if done % 250 == 0 or done == len(valid_rows):
            print(f"training matrix rows {done}/{len(valid_rows)} elapsed={time.monotonic() - started:.1f}s", flush=True)
    return rank_lists, [protein_id for _, protein_id in valid_rows]


def metrics(rank_lists: list[list[int]], top_k: int) -> tuple[int, float, float, float, float, float, float, float]:
    n_proteins = len(rank_lists)
    active_counts = np.fromiter((len(ranks) for ranks in rank_lists), dtype=np.int64, count=n_proteins)
    hits = np.fromiter((bisect_right(ranks, top_k) for ranks in rank_lists), dtype=np.int64, count=n_proteins)
    total_hits = int(hits.sum())
    total_max_hits = int(np.minimum(active_counts, top_k).sum())
    nef = hits / np.minimum(active_counts, top_k)
    macro_mean_nef = float(nef.mean())
    mean_actives = float(active_counts.mean())
    return (
        n_proteins,
        total_hits / n_proteins,
        total_hits / total_max_hits,
        100.0 * float(np.mean(hits == 1)),
        100.0 * float(np.mean(hits == 0)),
        macro_mean_nef,
        mean_actives,
        macro_mean_nef * mean_actives,
    )


def find_top_k(rank_lists: list[list[int]]) -> int:
    if not rank_lists:
        raise RuntimeError("No proteins with remaining known ligands")
    low = 1
    high = max(ranks[-1] for ranks in rank_lists)
    while low < high:
        middle = (low + high) // 2
        _, _, _, _, _, _, _, criterion = metrics(rank_lists, middle)
        if criterion >= 1.0:
            high = middle
        else:
            low = middle + 1
    return low


def print_table(title: str, library_count: int, rows: list[tuple[str, int, int, list[list[int]]]]) -> None:
    print(f"\n{title}")
    print(
        f"{'Group':<30} {'Total':>8} {'Valid':>8} {'Top-k':>8} {'% library':>10} "
        f"{'Mean NEF':>9} {'Mean A':>8} {'MeanNEF*MeanA':>14} "
        f"{'Mean hits':>10} {'Pooled NEF':>11} {'Exactly 1':>10}"
    )
    for group_name, total_count, _valid_count, rank_lists in rows:
        top_k = find_top_k(rank_lists)
        n_valid, mean_hits, pooled_nef, exactly_one_pct, _zero_pct, macro_mean_nef, mean_actives, criterion = metrics(rank_lists, top_k)
        print(
            f"{group_name:<30} {total_count:8d} {n_valid:8d} {top_k:8d} "
            f"{100.0 * top_k / library_count:9.5f}% {macro_mean_nef:9.4f} {mean_actives:8.3f} "
            f"{criterion:14.4f} {mean_hits:10.4f} {pooled_nef:11.4f} {exactly_one_pct:9.1f}%"
        )


def main() -> int:
    all_protein_ids = bn.read_protein_ids(bn.DEFAULT_PROTEIN_NAMES)
    training_ids = load_training_labels(EVAL_DIR / bn.EVAL_PROTEIN_FILENAME)
    ecoli_ids = load_ecoli_ids(ECOLI_TRUTH)
    training_ligands = load_training_ligands(EVAL_DIR / bn.TRAINING_LIGANDS_FILENAME)
    protein_index = {protein_id: i for i, protein_id in enumerate(all_protein_ids)}
    truth, _ = bn.read_truth(bn.DEFAULT_TRUTH, protein_index)

    heldout_ids, heldout_ranks = load_rank_lists(EVAL_DIR / bn.EVAL_CACHE_FILENAME)
    training_ranks, training_valid_ids = load_training_rank_lists(
        truth=truth,
        training_ids=training_ids,
        training_ligands=training_ligands,
        protein_ids=all_protein_ids,
        eval_library_index_path=EVAL_DIR / bn.EVAL_LIBRARY_INDEX_FILENAME,
        matrix_path=bn.DEFAULT_MATRIX,
    )

    combined = dict(zip(heldout_ids, heldout_ranks))
    combined.update(training_ranks)
    combined_ids = list(combined)
    all_ranks = [combined[pid] for pid in combined_ids]

    training_total = sum(1 for pid in all_protein_ids if pid in training_ids)
    heldout_total = sum(1 for pid in all_protein_ids if pid not in training_ids)
    ecoli_training_total = sum(1 for pid in all_protein_ids if pid in training_ids and pid in ecoli_ids)
    ecoli_heldout_total = sum(1 for pid in all_protein_ids if pid not in training_ids and pid in ecoli_ids)
    ecoli_all_total = sum(1 for pid in all_protein_ids if pid in ecoli_ids)
    manifest = json.loads((EVAL_DIR / bn.EVAL_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    library_count = int(manifest["evaluation_library_count"])

    print_table(
        "Clean evaluation set: held-out proteins",
        library_count,
        [
            ("Held-out BioLiP", heldout_total, len(heldout_ranks), heldout_ranks),
            ("E. coli held-out", ecoli_heldout_total, sum(1 for pid in heldout_ids if pid in ecoli_ids), [ranks for pid, ranks in zip(heldout_ids, heldout_ranks) if pid in ecoli_ids]),
        ],
    )
    print_table(
        "Training proteins evaluated against the same clean library",
        library_count,
        [
            ("Training-overlap BioLiP", training_total, len(training_ranks), [training_ranks[pid] for pid in training_valid_ids]),
            ("E. coli training", ecoli_training_total, sum(1 for pid in training_valid_ids if pid in ecoli_ids), [training_ranks[pid] for pid in training_valid_ids if pid in ecoli_ids]),
        ],
    )
    print_table(
        "All proteins evaluated against the clean library",
        library_count,
        [
            ("All BioLiP", len(all_protein_ids), len(all_ranks), all_ranks),
            ("E. coli all", ecoli_all_total, sum(1 for pid in combined_ids if pid in ecoli_ids), [ranks for pid, ranks in zip(combined_ids, all_ranks) if pid in ecoli_ids]),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
