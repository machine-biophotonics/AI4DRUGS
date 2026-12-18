#!/usr/bin/env python3
"""Expand the E. coli evaluation set with non-training ChEMBL binding actives.

Fetches E. coli single-protein ChEMBL binding activities, removes training
proteins and training ligands, maps ChEMBL ligands onto the cleaned 2,273,532
ligand library, embeds new ligands with the existing ConGLUDe ligand encoder,
and computes exact NEF cutoff k values for the existing held-out BioLiP set,
the ChEMBL-only set, and their union.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
CONGLUDE_DIR = ROOT / "conglude"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
DEFAULT_MATRIX = ROOT / "data" / "coli screening library cosine similarities" / "ecoli_protein_ligand_similarities_float16.npy"
DEFAULT_MATRIX_NAMES = ROOT / "data" / "coli screening library cosine similarities" / "protein_names.txt"
DEFAULT_MATRIX_METADATA = ROOT / "data" / "coli screening library cosine similarities" / "metadata.json"
DEFAULT_ECOLI_PROTEIN_EMBEDDINGS = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_embeddings.npy"
DEFAULT_ECOLI_PROTEIN_NAMES = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_names.txt"
DEFAULT_EVAL_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "eval_no_training_ligands"
DEFAULT_ECOLI_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"
DEFAULT_BIOLIP_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_final.tsv"
DEFAULT_LB_DIR = ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "LB_train_val"
DEFAULT_SB_DIR = ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "SB_train_val"
CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
ALLOWED_TYPES = {"IC50", "XC50", "EC50", "AC50", "Ki", "Kd", "Potency", "ED50"}
PCHEMBL_TYPES = ["IC50", "Ki", "Kd", "EC50", "XC50", "AC50", "Potency", "ED50"]


def strip_af(protein_id: str) -> str:
    return protein_id[3:] if protein_id.startswith("AF-") else protein_id


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, object]], fieldnames: list[str] | None = None) -> None:
    if not rows and fieldnames is None:
        return
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def canonicalize_smiles(raw_smiles: str) -> str | None:
    smiles = (raw_smiles or "").strip()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(fragments) > 5:
        return None
    organic = [fragment for fragment in fragments if any(atom.GetSymbol() == "C" for atom in fragment.GetAtoms())]
    if not organic:
        return None
    organic_mol = max(organic, key=lambda fragment: fragment.GetNumHeavyAtoms())
    if organic_mol.GetNumHeavyAtoms() < 4:
        return None
    return Chem.MolToSmiles(organic_mol, canonical=True, isomericSmiles=True)


def load_training_ligands(path: Path) -> set[str]:
    output: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.rstrip("\n")
            if smiles:
                output.add(smiles)
    return output


def load_training_proteins(
    eval_proteins_path: Path,
    lb_dir: Path,
    sb_dir: Path,
    biolip_truth_path: Path,
) -> set[str]:
    training: set[str] = set()
    with eval_proteins_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("reason") == "training_protein":
                training.add(strip_af(row["protein_id"]))
    lb_info = lb_dir / "info"
    lb_ids = set(read_lines(lb_info / "train_protein_ids.txt"))
    target_to_pdb = json.loads((lb_info / "target2pdb.json").read_text(encoding="utf-8"))
    for target, values in target_to_pdb.items():
        if set(values) & lb_ids:
            training.add(strip_af(target))
    for value in lb_ids:
        if value.startswith("AF-"):
            training.add(strip_af(value))
    sb_ids = {value.upper() for value in read_lines(sb_dir / "info" / "train_protein_ids.txt")}
    with biolip_truth_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("pdb_id", "").upper() in sb_ids:
                training.add(strip_af(row.get("protein_id", "")))
    return training


def load_existing_biolip_positives(
    truth_path: Path,
    training_ligands: set[str],
    training_proteins: set[str],
) -> dict[str, dict[str, float]]:
    positives: dict[str, dict[str, float]] = defaultdict(dict)
    with truth_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            protein_id = strip_af(row.get("protein_id", "").strip())
            if not protein_id or protein_id in training_proteins:
                continue
            smiles = row.get("canonical_smiles", "").strip()
            cosine_text = row.get("cosine", "").strip()
            if not smiles or not cosine_text or smiles in training_ligands:
                continue
            if smiles not in positives[protein_id]:
                positives[protein_id][smiles] = float(cosine_text)
    return {protein_id: entries for protein_id, entries in positives.items() if entries}


def get_json(session: requests.Session, endpoint: str, params: dict, retries: int = 3) -> dict:
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(f"{CHEMBL_BASE}/{endpoint}", params=params, timeout=120)
            if response.status_code != 200:
                raise RuntimeError(f"ChEMBL HTTP {response.status_code}: {response.text[:200]}")
            return response.json()
        except Exception as exc:
            last_error = exc
            if attempt + 1 < retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"ChEMBL query failed for {endpoint}: {last_error}")


def fetch_paginated(
    session: requests.Session,
    endpoint: str,
    params: dict,
    result_key: str,
    limit: int = 1000,
) -> list[dict]:
    rows: list[dict] = []
    offset = 0
    total: int | None = None
    while True:
        payload = get_json(session, endpoint, {**params, "limit": limit, "offset": offset})
        meta = payload["page_meta"]
        total = int(meta["total_count"])
        batch = payload.get(result_key, [])
        rows.extend(batch)
        offset += len(batch)
        if not batch or offset >= total:
            break
    print(f"{endpoint}: fetched {len(rows):,} / {total:,}", flush=True)
    return rows


def fetch_chembl(
    session: requests.Session,
    matrix_ids: set[str],
    training_proteins: set[str],
    training_ligands: set[str],
    min_pchembl: float,
    min_confidence: int,
) -> tuple[dict[str, dict[str, dict[str, object]]], dict[str, object]]:
    targets = fetch_paginated(
        session,
        "target.json",
        {"organism__icontains": "Escherichia coli", "target_type": "SINGLE PROTEIN"},
        "targets",
    )
    target_to_accessions: dict[str, list[str]] = {}
    for target in targets:
        accessions = [
            component.get("accession")
            for component in (target.get("target_components") or [])
            if component.get("accession")
        ]
        if accessions:
            target_to_accessions[target["target_chembl_id"]] = accessions
    target_chembl_ids = sorted(target_to_accessions)
    print(f"E. coli ChEMBL single-protein targets: {len(target_chembl_ids)}", flush=True)

    assays = fetch_paginated(
        session,
        "assay.json",
        {
            "target_chembl_id__in": ",".join(target_chembl_ids),
            "only": "assay_chembl_id,assay_type,confidence_score",
        },
        "assays",
    )
    assay_confidence = {
        assay["assay_chembl_id"]: assay.get("confidence_score")
        for assay in assays
        if assay.get("assay_chembl_id")
    }

    activities = fetch_paginated(
        session,
        "activity.json",
        {
            "target_chembl_id__in": ",".join(target_chembl_ids),
            "assay_type": "B",
            "pchembl_value__gte": min_pchembl,
            "only": (
                "activity_id,assay_chembl_id,molecule_chembl_id,target_chembl_id,"
                "canonical_smiles,pchembl_value,standard_type,standard_relation,"
                "standard_units,standard_value,data_validity_comment,potential_duplicate,"
                "assay_variant_mutation"
            ),
        },
        "activities",
    )

    stats = {
        "chembl_targets": len(target_chembl_ids),
        "chembl_assays": len(assays),
        "chembl_activities_fetched": len(activities),
        "chembl_activity_rows_selected": 0,
        "chembl_protein_training_excluded": 0,
        "chembl_protein_matrix_missing": 0,
        "chembl_ligand_training_excluded": 0,
        "chembl_ligand_invalid_or_duplicate": 0,
    }
    pair_records: dict[tuple[str, str], dict[str, object]] = {}
    training_excluded_proteins: set[str] = set()
    missing_matrix_proteins: set[str] = set()
    invalid_ligands = 0
    training_ligand_excluded = 0
    selected_rows = 0
    for row in activities:
        selected_rows += 1
        if row.get("standard_type") not in ALLOWED_TYPES:
            continue
        if row.get("standard_relation") != "=" or row.get("standard_units") != "nM":
            continue
        if row.get("data_validity_comment") not in (None, "", "Manually validated"):
            continue
        if row.get("potential_duplicate") in (1, True, "1", "True"):
            continue
        if row.get("assay_variant_mutation"):
            continue
        try:
            pchembl = float(row["pchembl_value"])
            standard_value = float(row["standard_value"])
        except (TypeError, ValueError):
            continue
        if pchembl < min_pchembl or standard_value <= 0:
            continue
        confidence = assay_confidence.get(row.get("assay_chembl_id", ""))
        if confidence is None or int(confidence) < min_confidence:
            continue
        canonical = canonicalize_smiles(row.get("canonical_smiles", ""))
        if canonical is None:
            invalid_ligands += 1
            continue
        if canonical in training_ligands:
            training_ligand_excluded += 1
            continue
        target_id = row.get("target_chembl_id", "")
        for accession in target_to_accessions.get(target_id, []):
            if accession in training_proteins:
                training_excluded_proteins.add(accession)
                continue
            if accession not in matrix_ids:
                missing_matrix_proteins.add(accession)
                continue
            key = (accession, canonical)
            record = pair_records.get(key)
            if record is None:
                record = {
                    "protein_id": accession,
                    "canonical_smiles": canonical,
                    "pchembl_max": pchembl,
                    "confidence_max": int(confidence),
                    "target_chembl_ids": {target_id},
                    "molecule_chembl_ids": {row.get("molecule_chembl_id", "")},
                    "n_activity_rows": 0,
                }
                pair_records[key] = record
            record["pchembl_max"] = max(float(record["pchembl_max"]), pchembl)
            record["confidence_max"] = max(int(record["confidence_max"]), int(confidence))
            record["target_chembl_ids"].add(target_id)
            if row.get("molecule_chembl_id"):
                record["molecule_chembl_ids"].add(row["molecule_chembl_id"])
            record["n_activity_rows"] = int(record["n_activity_rows"]) + 1

    stats["chembl_activity_rows_selected"] = selected_rows
    stats["chembl_protein_training_excluded"] = len(training_excluded_proteins)
    stats["chembl_protein_matrix_missing"] = len(missing_matrix_proteins)
    stats["chembl_ligand_training_excluded"] = training_ligand_excluded
    stats["chembl_ligand_invalid_or_duplicate"] = invalid_ligands
    stats["chembl_pairs_after_training_filter"] = len(pair_records)

    by_protein: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for (accession, canonical), record in pair_records.items():
        by_protein[accession][canonical] = record
    print(
        f"ChEMBL filtered pairs={len(pair_records):,}, proteins={len(by_protein):,}, "
        f"training_proteins_excluded={len(training_excluded_proteins):,}, "
        f"matrix_missing={len(missing_matrix_proteins):,}, "
        f"training_ligands_excluded={training_ligand_excluded:,}",
        flush=True,
    )
    return dict(by_protein), stats


def load_cleaned_library_index(
    path: Path,
    needed_smiles: set[str],
) -> tuple[np.ndarray, dict[str, int], int]:
    keep_columns: list[int] = []
    matches: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for original_index, cleaned_index, smiles in reader:
            keep_columns.append(int(original_index))
            if smiles in needed_smiles:
                matches[smiles] = int(cleaned_index)
    return np.asarray(keep_columns, dtype=np.int64), matches, len(keep_columns)


def embed_ligands(smiles_list: list[str], output_dir: Path) -> np.ndarray:
    if not smiles_list:
        return np.zeros((0, 512), dtype=np.float32)
    work_dir = CONGLUDE_DIR / "data" / "datasets" / f"chembl_expansion_embed_{os.getpid()}"
    results_dir = Path(tempfile.mkdtemp(prefix="chembl_expansion_embed_results_"))
    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        (work_dir / "info").mkdir(parents=True)
        smiles_path = work_dir / "info" / "smiles.txt"
        smiles_path.write_text("\n".join(smiles_list) + "\n", encoding="utf-8")
        command = [
            sys.executable,
            "-u",
            "embed_ligands.py",
            "--dataset_dir",
            str(work_dir.relative_to(CONGLUDE_DIR)),
            "--smiles_path",
            str(smiles_path),
            "--results_dir",
            str(results_dir),
            "--batch_size",
            "512",
            "--num_workers",
            "8",
            "--device",
            "cuda:0",
            "--overwrite",
        ]
        print("Embedding new ChEMBL ligands with ConGLUDe...", flush=True)
        completed = subprocess.run(command, cwd=CONGLUDE_DIR)
        if completed.returncode != 0:
            raise RuntimeError(f"Ligand embedding failed with exit code {completed.returncode}")
        embeddings = np.load(results_dir / "embeddings" / "ligand_embeddings.npy").astype(np.float32, copy=True)
        if embeddings.shape[0] != len(smiles_list):
            raise RuntimeError(
                f"Ligand embedding rows {embeddings.shape[0]} != requested {len(smiles_list)}"
            )
        return embeddings
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        shutil.rmtree(results_dir, ignore_errors=True)


def normalize_rows(array: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def active_ranks_for_protein(
    row_clean: np.ndarray,
    entries: dict[str, dict[str, object]],
    library_index: dict[str, int],
    fallback_key: str,
) -> tuple[list[int], int, int]:
    row = np.asarray(row_clean, dtype=np.float32)
    smiles_list = list(entries.keys())
    missing = sorted(smiles for smiles in smiles_list if smiles not in library_index)
    missing_position = {smiles: index for index, smiles in enumerate(missing)}
    inserted_scores = np.asarray(
        [float(entries[smiles][fallback_key]) for smiles in missing],
        dtype=np.float32,
    )
    ranks: list[int] = []
    in_library = 0
    for smiles in smiles_list:
        if smiles in library_index:
            library_index_value = library_index[smiles]
            score = float(row[library_index_value])
            above = int(np.count_nonzero(row > score))
            if inserted_scores.size:
                above += int(np.count_nonzero(inserted_scores > score))
            tied_before = int(np.count_nonzero(row[:library_index_value] == score))
            rank = 1 + above + tied_before
            in_library += 1
        else:
            score = float(entries[smiles][fallback_key])
            insertion_index = missing_position[smiles]
            above = int(np.count_nonzero(row > score))
            if inserted_scores.size:
                above += int(np.count_nonzero(inserted_scores > score))
            tied_before = int(np.count_nonzero(row == score))
            if insertion_index:
                tied_before += int(np.count_nonzero(inserted_scores[:insertion_index] == score))
            rank = 1 + above + tied_before
        ranks.append(int(rank))
    ranks.sort()
    return ranks, in_library, len(missing)


def group_metrics(rank_lists: list[list[int]], top_k: int) -> dict[str, float]:
    n_proteins = len(rank_lists)
    active_counts = np.fromiter((len(ranks) for ranks in rank_lists), dtype=np.int64, count=n_proteins)
    hits = np.fromiter(
        (int(np.searchsorted(ranks, top_k, side="right")) for ranks in rank_lists),
        dtype=np.int64,
        count=n_proteins,
    )
    max_hits = np.minimum(active_counts, top_k)
    nef = hits / max_hits
    return {
        "mean_nef": float(nef.mean()),
        "pooled_nef": float(hits.sum() / max_hits.sum()),
        "mean_hits": float(hits.mean()),
        "exact_one_fraction": float((hits == 1).mean()),
        "total_hits": int(hits.sum()),
    }


def find_k_nef_k(rank_lists: list[list[int]]) -> int:
    low = 1
    high = max(max(ranks) for ranks in rank_lists)
    while low < high:
        middle = (low + high) // 2
        mean_nef = group_metrics(rank_lists, middle)["mean_nef"]
        if mean_nef * middle >= 1.0:
            high = middle
        else:
            low = middle + 1
    return low


def find_k_one_hit(rank_lists: list[list[int]]) -> int:
    low = 1
    high = max(max(ranks) for ranks in rank_lists)
    while low < high:
        middle = (low + high) // 2
        if group_metrics(rank_lists, middle)["mean_hits"] >= 1.0:
            high = middle
        else:
            low = middle + 1
    return low


def summarize_group(name: str, rank_lists: list[list[int]], library_count: int) -> dict[str, object]:
    k_nef_k = find_k_nef_k(rank_lists)
    k_one_hit = find_k_one_hit(rank_lists)
    metrics = group_metrics(rank_lists, k_nef_k)
    return {
        "group": name,
        "valid_proteins": len(rank_lists),
        "total_active_pairs": sum(len(ranks) for ranks in rank_lists),
        "mean_active_ligands": float(np.mean([len(ranks) for ranks in rank_lists])),
        "k_nef_k": k_nef_k,
        "k_nef_k_pct_library": 100.0 * k_nef_k / library_count,
        "mean_nef_at_k_nef_k": metrics["mean_nef"],
        "pooled_nef_at_k_nef_k": metrics["pooled_nef"],
        "mean_hits_at_k_nef_k": metrics["mean_hits"],
        "exact_one_fraction_at_k_nef_k": metrics["exact_one_fraction"],
        "k_one_hit": k_one_hit,
        "k_one_hit_pct_library": 100.0 * k_one_hit / library_count,
    }


def ensure_embedding_tables(
    chembl_proteins: dict[str, dict[str, dict[str, object]]],
    existing_positives: dict[str, dict[str, float]],
    training_ligands: set[str],
    training_proteins: set[str],
    cleaned_index_path: Path,
) -> tuple[dict[str, int], dict[str, int], dict[str, dict[str, dict[str, object]]], dict[str, object]]:
    needed_smiles: set[str] = set()
    for entries in chembl_proteins.values():
        needed_smiles.update(entries)
    for entries in existing_positives.values():
        needed_smiles.update(entries)
    keep_columns, library_index, library_count = load_cleaned_library_index(cleaned_index_path, needed_smiles)

    chembl_library_matches = sum(1 for entries in chembl_proteins.values() for smiles in entries if smiles in library_index)
    new_ligands = sorted(
        {
            smiles
            for entries in chembl_proteins.values()
            for smiles in entries
            if smiles not in library_index and smiles not in training_ligands
        }
    )
    new_ligand_scores: dict[str, dict[str, dict[str, object]]] = {}
    embedding_stats = {
        "cleaned_library_columns": int(library_count),
        "chembl_pair_library_matches": chembl_library_matches,
        "chembl_unique_ligands_to_embed": len(new_ligands),
        "chembl_unique_ligands_embedded": len(new_ligands),
    }
    if new_ligands:
        embeddings = embed_ligands(new_ligands, DEFAULT_OUTPUT_DIR)
        protein_embeddings = np.load(DEFAULT_ECOLI_PROTEIN_EMBEDDINGS).astype(np.float32, copy=True)
        protein_names = read_lines(DEFAULT_ECOLI_PROTEIN_NAMES)
        protein_index = {name: index for index, name in enumerate(protein_names)}
        missing_names = [name for name in chembl_proteins if name not in protein_index]
        if missing_names:
            raise RuntimeError(f"Missing E. coli protein embeddings for {missing_names[:5]}")
        protein_rows = [protein_index[name] for name in chembl_proteins]
        p_matrix = normalize_rows(protein_embeddings[protein_rows])
        l_matrix = normalize_rows(embeddings[:, :256].astype(np.float32, copy=True))
        score_matrix = p_matrix @ l_matrix.T
        new_ligand_position = {smiles: index for index, smiles in enumerate(new_ligands)}
        for row_index, protein_id in enumerate(chembl_proteins):
            per_protein: dict[str, dict[str, object]] = {}
            for smiles, record in chembl_proteins[protein_id].items():
                if smiles in library_index:
                    per_protein[smiles] = record
                else:
                    updated = dict(record)
                    updated["chembl_cosine"] = float(score_matrix[row_index, new_ligand_position[smiles]])
                    per_protein[smiles] = updated
            new_ligand_scores[protein_id] = per_protein
    else:
        new_ligand_scores = chembl_proteins
    return library_index, keep_columns, new_ligand_scores, embedding_stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--min-pchembl", type=float, default=5.0)
    parser.add_argument("--min-confidence", type=int, default=8)
    args = parser.parse_args(argv)
    started = time.monotonic()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    matrix = np.load(DEFAULT_MATRIX, mmap_mode="r")
    metadata = json.loads(DEFAULT_MATRIX_METADATA.read_text(encoding="utf-8"))
    matrix_names = read_lines(DEFAULT_MATRIX_NAMES)
    if matrix.shape != (len(matrix_names), int(metadata["ligand_count"])):
        raise ValueError(f"Unexpected E. coli matrix shape {matrix.shape}")
    matrix_ids = set(matrix_names)

    training_ligands = load_training_ligands(
        DEFAULT_EVAL_DIR / "biolip_training_ligands_canonical_smiles.txt.gz"
    )
    training_proteins = load_training_proteins(
        DEFAULT_EVAL_DIR / "biolip_eval_proteins.tsv",
        DEFAULT_LB_DIR,
        DEFAULT_SB_DIR,
        DEFAULT_BIOLIP_TRUTH,
    )
    existing_positives = load_existing_biolip_positives(
        DEFAULT_ECOLI_TRUTH,
        training_ligands,
        training_proteins,
    )
    print(
        f"Existing non-training E. coli BioLiP positives: proteins={len(existing_positives):,}, "
        f"pairs={sum(len(v) for v in existing_positives.values()):,}, "
        f"training_proteins={len(training_proteins):,}, training_ligands={len(training_ligands):,}",
        flush=True,
    )

    session = requests.Session()
    chembl_proteins, chembl_stats = fetch_chembl(
        session,
        matrix_ids,
        training_proteins,
        training_ligands,
        args.min_pchembl,
        args.min_confidence,
    )
    status = get_json(session, "status.json", {})
    chembl_stats["chembl_release"] = status.get("chembl_db_version")
    chembl_stats["chembl_release_date"] = status.get("chembl_release_date")
    chembl_stats["min_pchembl"] = args.min_pchembl
    chembl_stats["min_confidence"] = args.min_confidence

    needed_smiles = {smiles for entries in chembl_proteins.values() for smiles in entries}
    for entries in existing_positives.values():
        needed_smiles.update(entries)
    library_index, keep_columns, chembl_proteins_scored, embedding_stats = ensure_embedding_tables(
        chembl_proteins,
        existing_positives,
        training_ligands,
        training_proteins,
        DEFAULT_EVAL_DIR / "biolip_eval_library_index.tsv",
    )
    library_count = int(embedding_stats["cleaned_library_columns"])

    baseline_entries: dict[str, dict[str, dict[str, object]]] = {
        protein_id: {smiles: {"fallback_cosine": cosine} for smiles, cosine in entries.items()}
        for protein_id, entries in existing_positives.items()
    }
    chembl_entries: dict[str, dict[str, dict[str, object]]] = {}
    for protein_id, entries in chembl_proteins_scored.items():
        chembl_entries[protein_id] = {}
        for smiles, record in entries.items():
            chembl_entries[protein_id][smiles] = {"fallback_cosine": record.get("chembl_cosine")}
    union_entries: dict[str, dict[str, dict[str, object]]] = {}
    for protein_id, entries in baseline_entries.items():
        union_entries.setdefault(protein_id, {}).update(entries)
    for protein_id, entries in chembl_entries.items():
        union_entries.setdefault(protein_id, {})
        for smiles, record in entries.items():
            if smiles not in union_entries[protein_id]:
                union_entries[protein_id][smiles] = record

    rank_groups: dict[str, dict[str, list[int]]] = {
        "existing_heldout_biolip": {},
        "chembl_only": {},
        "expanded_union": {},
    }
    group_in_library = defaultdict(int)
    group_inserted = defaultdict(int)
    all_proteins = sorted(set(baseline_entries) | set(chembl_entries) | set(union_entries))
    protein_to_matrix_index = {protein_id: index for index, protein_id in enumerate(matrix_names)}
    for protein_index, protein_id in enumerate(all_proteins):
        raw_row = np.asarray(matrix[protein_to_matrix_index[protein_id]], dtype=np.float16)
        row_clean = raw_row[keep_columns]
        if protein_id in baseline_entries:
            ranks, in_lib, inserted = active_ranks_for_protein(
                row_clean, baseline_entries[protein_id], library_index, "fallback_cosine"
            )
            rank_groups["existing_heldout_biolip"][protein_id] = ranks
            group_in_library["existing_heldout_biolip"] += in_lib
            group_inserted["existing_heldout_biolip"] += inserted
        if protein_id in chembl_entries:
            ranks, in_lib, inserted = active_ranks_for_protein(
                row_clean, chembl_entries[protein_id], library_index, "fallback_cosine"
            )
            rank_groups["chembl_only"][protein_id] = ranks
            group_in_library["chembl_only"] += in_lib
            group_inserted["chembl_only"] += inserted
        if protein_id in union_entries:
            ranks, in_lib, inserted = active_ranks_for_protein(
                row_clean, union_entries[protein_id], library_index, "fallback_cosine"
            )
            rank_groups["expanded_union"][protein_id] = ranks
            group_in_library["expanded_union"] += in_lib
            group_inserted["expanded_union"] += inserted
        if protein_index % 50 == 0 or protein_index + 1 == len(all_proteins):
            print(
                f"processed evaluation proteins {protein_index + 1}/{len(all_proteins)} "
                f"elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )

    summary_rows: list[dict[str, object]] = []
    for group_name in ("existing_heldout_biolip", "chembl_only", "expanded_union"):
        rank_lists = [
            rank_groups[group_name][protein_id]
            for protein_id in sorted(rank_groups[group_name])
        ]
        if not rank_lists:
            print(f"{group_name}: no valid proteins", flush=True)
            continue
        row = summarize_group(group_name, rank_lists, library_count)
        row["in_library_active_pairs"] = group_in_library[group_name]
        row["inserted_active_pairs"] = group_inserted[group_name]
        summary_rows.append(row)
        print(
            f"{group_name}: proteins={row['valid_proteins']:,}, actives={row['total_active_pairs']:,}, "
            f"k_nef_k={row['k_nef_k']:,}, k_one_hit={row['k_one_hit']:,}",
            flush=True,
        )

    pair_records: list[dict[str, object]] = []
    for protein_id, entries in chembl_proteins_scored.items():
        for smiles, record in entries.items():
            pair_records.append(
                {
                    "protein_id": protein_id,
                    "canonical_smiles": smiles,
                    "in_cleaned_library": int(smiles in library_index),
                    "chembl_cosine": record.get("chembl_cosine", ""),
                    "pchembl_max": record.get("pchembl_max", ""),
                    "confidence_max": record.get("confidence_max", ""),
                    "target_chembl_ids": ";".join(sorted(record.get("target_chembl_ids", []))),
                    "molecule_chembl_ids": ";".join(sorted(record.get("molecule_chembl_ids", []))),
                    "n_activity_rows": record.get("n_activity_rows", 0),
                }
            )
    pair_records.sort(key=lambda row: (str(row["protein_id"]), str(row["canonical_smiles"])))
    write_tsv(output_dir / "chembl_expansion_pairs.tsv", pair_records)
    write_tsv(output_dir / "chembl_expansion_k_summary.tsv", summary_rows)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "chembl": chembl_stats,
        "embedding": embedding_stats,
        "matrix_proteins": len(matrix_names),
        "cleaned_library_ligands": library_count,
        "existing_biolip_proteins": len(existing_positives),
        "existing_biolip_pairs": sum(len(entries) for entries in existing_positives.values()),
        "chembl_evaluable_proteins": len(chembl_proteins_scored),
        "chembl_evaluable_pairs": len(pair_records),
        "group_in_library_active_pairs": dict(group_in_library),
        "group_inserted_active_pairs": dict(group_inserted),
    }
    (output_dir / "chembl_expansion_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"saved pairs: {output_dir / 'chembl_expansion_pairs.tsv'}", flush=True)
    print(f"saved k summary: {output_dir / 'chembl_expansion_k_summary.tsv'}", flush=True)
    print(f"saved manifest: {output_dir / 'chembl_expansion_manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
