#!/usr/bin/env python3
"""Foldseek structural homology of BioLiP proteins versus the ConGLUDe training set.

Runs the full pipeline with resumable checkpoints:

1. Build a Foldseek target database from the ConGLUDe training structures,
   trimming low-pLDDT AlphaFold copies for Foldseek only.
2. Search trimmed BioLiP AlphaFold structures in query chunks against that database.
3. Combine the top Foldseek hits and compute per-protein maximum global homology.
4. Join homology to NEF and MRR at absolute top-10 and 1% cutoffs.
5. Save binned/stratified NEF-and-MRR-versus-homology statistics, correlation
   and threshold tests, plus an optional same-structure control test.

Completed training databases and search chunks are skipped on rerun. A stalled
chunk leaves its temporary files in place and is retried on the next run.

Usage:
    python calculations_and_structural_homology/biolip_structural_homology.py --control
    python calculations_and_structural_homology/biolip_structural_homology.py --stage prepare
    python calculations_and_structural_homology/biolip_structural_homology.py --stage search
    python calculations_and_structural_homology/biolip_structural_homology.py --stage analyze
    python calculations_and_structural_homology/biolip_structural_homology.py --check-protein AF-P0A805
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
from decimal import Decimal, ROUND_CEILING
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FOLDSEEK = Path("/home/student/.local/bin/foldseek")
DEFAULT_OUTPUT_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "structural_homology"
DEFAULT_NEF_CACHE = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "biolip_nef_cache.h5"
DEFAULT_SCREEN_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities"
DEFAULT_QUERY_DIR = ROOT / "conglude" / "data" / "alphafold_biolip"
DEFAULT_PDB_DIR = ROOT / "conglude" / "data" / "pdb_files"
DEFAULT_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_final.tsv"
TRAIN_ID_FILES = [
    ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "SB_train_val" / "info" / "train_protein_ids.txt",
    ROOT / "conglude" / "data" / "datasets" / "train_val_datasets" / "LB_train_val" / "info" / "train_protein_ids.txt",
]
FORMAT_FIELDS = "query,target,alntmscore,qtmscore,ttmscore,lddt,prob,evalue,fident,alnlen,qcov,tcov"
PRIMARY_METRICS = ("alntmscore", "qtmscore", "ttmscore", "prob", "lddt")
PRIMARY_METRIC = "qtmscore"
BIN_EDGES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.000001]
HOMOLOGY_STRATA = [
    ("very_low", 0.0, 0.2),
    ("low", 0.2, 0.4),
    ("mid", 0.4, 0.6),
    ("high", 0.6, 0.8),
    ("very_high", 0.8, 1.000001),
]
NEF_TOP_K = 10
NEF_PERCENT = Decimal("1")
DEFAULT_ALIGNMENT_TYPE = 1
DEFAULT_PLDDT_THRESHOLD = 50.0


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _foldseek_path(value: Path | None) -> Path:
    if value is not None and value.is_file():
        return value
    found = shutil.which("foldseek")
    if found:
        return Path(found)
    raise SystemExit("Foldseek not found. Install it at /home/student/.local/bin/foldseek or pass --foldseek.")


def _foldseek_version(foldseek: Path) -> str:
    result = subprocess.run([str(foldseek), "version"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]
        raise RuntimeError(f"Command failed ({completed.returncode}): {' '.join(command)}\n" + "\n".join(tail))


def _trim_pdb_copy(source: Path, destination: Path, threshold: float) -> tuple[int, int, bool]:
    if destination.is_file() and destination.stat().st_size > 0:
        return 0, 0, False
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    total_atoms = 0
    kept_atoms = 0
    with source.open("r", encoding="utf-8", errors="replace") as input_handle, temporary.open("w", encoding="utf-8") as output_handle:
        for line in input_handle:
            if line.startswith("ATOM  "):
                total_atoms += 1
                try:
                    confidence = float(line[60:66])
                except (ValueError, IndexError):
                    confidence = threshold
                if confidence >= threshold:
                    kept_atoms += 1
                    output_handle.write(line)
            elif line.startswith("HETATM"):
                output_handle.write(line)
            else:
                output_handle.write(line)
    fallback = False
    if total_atoms > 0 and kept_atoms == 0:
        shutil.copyfile(source, temporary)
        fallback = True
    temporary.replace(destination)
    return total_atoms, kept_atoms, fallback


def _ensure_training_db(
    work_dir: Path,
    foldseek: Path,
    pdb_dir: Path,
    threads: int,
    plddt_threshold: float,
) -> dict:
    training_dir = work_dir / "training_db"
    marker = training_dir / "training_db.done"
    if marker.exists() and (training_dir / "target.dbtype").exists():
        manifest = _read_json(marker)
        if abs(float(manifest.get("plddt_threshold", -1.0)) - float(plddt_threshold)) < 1e-9:
            return manifest
    if training_dir.exists():
        shutil.rmtree(training_dir)
    training_dir.mkdir(parents=True)

    train_ids: set[str] = set()
    for path in TRAIN_ID_FILES:
        train_ids.update(_read_ids(path))
    ids_sorted = sorted(train_ids)
    links_dir = work_dir / "training_links"
    if links_dir.exists():
        shutil.rmtree(links_dir)
    links_dir.mkdir(parents=True)
    trimmed_af_dir = work_dir / "trimmed_structures" / "training_af"
    trimmed_af_dir.mkdir(parents=True, exist_ok=True)
    present = []
    missing = []
    trimmed_af = 0
    trim_fallbacks = 0
    for protein_id in ids_sorted:
        source = pdb_dir / f"{protein_id}.pdb"
        if not source.is_file():
            missing.append(protein_id)
            continue
        prepared = source
        if protein_id.startswith("AF-"):
            prepared = trimmed_af_dir / f"{protein_id}.pdb"
            _, _, fallback = _trim_pdb_copy(source, prepared, plddt_threshold)
            trimmed_af += 1
            trim_fallbacks += int(fallback)
        os.symlink(prepared, links_dir / f"{protein_id}.pdb")
        present.append(protein_id)
    print(
        f"training IDs={len(ids_sorted)} present={len(present)} missing={len(missing)} "
        f"AF_trimmed={trimmed_af} AF_fallbacks={trim_fallbacks}",
        flush=True,
    )
    if not present:
        raise RuntimeError("No training structures found")

    target_prefix = training_dir / "target"
    _run_logged(
        [str(foldseek), "createdb", str(links_dir), str(target_prefix), "--threads", str(threads)],
        work_dir / "logs" / "createdb_training.log",
    )
    manifest = {
        "training_ids": len(ids_sorted),
        "training_structures_present": len(present),
        "training_structures_missing": len(missing),
        "missing_ids": missing,
        "plddt_threshold": float(plddt_threshold),
        "trimmed_af_targets": trimmed_af,
        "trim_fallbacks": trim_fallbacks,
        "target_prefix": str(target_prefix),
        "foldseek_version": _foldseek_version(foldseek),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved training Foldseek DB: {target_prefix}", flush=True)
    return manifest


def _run_control(
    output_dir: Path,
    foldseek: Path,
    pdb_dir: Path,
    threads: int,
    evalue: float,
    alignment_type: int,
) -> dict:
    work_dir = output_dir / "foldseek_work"
    control_dir = work_dir / "control"
    result_path = control_dir / "control_result.json"
    if result_path.exists():
        previous = _read_json(result_path)
        if previous.get("passed") and int(previous.get("alignment_type", -1)) == int(alignment_type):
            print(f"control already passed: {previous.get('query')} -> {previous.get('target')}", flush=True)
            return previous
    if control_dir.exists():
        shutil.rmtree(control_dir)
    control_dir.mkdir(parents=True)
    target_links = control_dir / "target_links"
    query_links = control_dir / "query_links"
    tmp_dir = control_dir / "tmp"
    target_links.mkdir()
    query_links.mkdir()
    tmp_dir.mkdir()
    train_ids = set()
    for path in TRAIN_ID_FILES:
        train_ids.update(_read_ids(path))
    control_id = None
    source = None
    for protein_id in sorted(train_ids):
        if protein_id.startswith("AF-"):
            continue
        candidate = pdb_dir / f"{protein_id}.pdb"
        if candidate.is_file():
            control_id = protein_id
            source = candidate
            break
    if control_id is None or source is None:
        raise RuntimeError("No experimental training structure available for control")
    os.symlink(source, target_links / f"{control_id}.pdb")
    os.symlink(source, query_links / f"{control_id}.pdb")
    target_prefix = control_dir / "target"
    _run_logged(
        [str(foldseek), "createdb", str(target_links), str(target_prefix), "--threads", str(threads)],
        work_dir / "logs" / "control_createdb.log",
    )
    hits_path = control_dir / "control_hits.tsv"
    _run_logged(
        [
            str(foldseek),
            "easy-search",
            str(query_links),
            str(target_prefix),
            str(hits_path),
            str(tmp_dir),
            "--threads",
            str(threads),
            "--format-mode",
            "4",
            "--format-output",
            FORMAT_FIELDS,
            "-e",
            str(evalue),
            "--max-seqs",
            "20",
            "--alignment-type",
            str(alignment_type),
        ],
        work_dir / "logs" / "control_search.log",
    )
    control_rows = []
    with hits_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            query = row.get("query", "")
            target = row.get("target", "")
            query_base = query.rsplit("_", 1)[0]
            target_base = target.rsplit("_", 1)[0]
            if query_base != control_id or target_base != control_id:
                continue
            scores = {}
            for key in ("alntmscore", "qtmscore", "ttmscore", "lddt", "prob"):
                try:
                    scores[key] = float(row.get(key, ""))
                except ValueError:
                    scores[key] = None
            control_rows.append({"query": query, "target": target, **scores, "evalue_field": row.get("evalue", "")})
    best = max(
        control_rows,
        key=lambda item: max((item.get("alntmscore") or 0.0), (item.get("qtmscore") or 0.0), (item.get("ttmscore") or 0.0)),
        default=None,
    )
    best_score = None
    if best is not None:
        best_score = max(
            value for value in (
                best.get("alntmscore"),
                best.get("qtmscore"),
                best.get("ttmscore"),
            ) if value is not None
        )
    passed = bool(best is not None and best_score is not None and best_score >= 0.99)
    result = {
        "passed": passed,
        "control_structure": control_id,
        "source": str(source),
        "alignment_type": int(alignment_type),
        "evalue": float(evalue),
        "same_structure_best_score": best_score,
        "threshold": 0.99,
        "self_rows": len(control_rows),
        "best_row": best,
    }
    _write_json(result_path, result)
    print(
        f"control {'PASSED' if passed else 'FAILED'}: {control_id} same-structure score={best_score}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Same-structure Foldseek control failed: {result}")
    return result


def _query_chunks(query_ids: list[str], chunk_size: int) -> list[list[str]]:
    return [query_ids[i : i + chunk_size] for i in range(0, len(query_ids), chunk_size)]


def _chunk_paths(output_dir: Path, chunk_index: int) -> tuple[Path, Path, Path, Path]:
    work_dir = output_dir / "foldseek_work"
    links_dir = work_dir / "query_links" / f"chunk_{chunk_index:04d}"
    result_path = work_dir / "chunk_results" / f"chunk_{chunk_index:04d}.tsv"
    done_path = work_dir / "chunk_results" / f"chunk_{chunk_index:04d}.done"
    tmp_dir = work_dir / "tmp" / f"chunk_{chunk_index:04d}"
    return links_dir, result_path, done_path, tmp_dir


def _ensure_query_links(
    links_dir: Path,
    query_ids: list[str],
    query_dir: Path,
    trimmed_query_dir: Path,
    plddt_threshold: float,
) -> None:
    if links_dir.exists():
        existing = sorted(path.name for path in links_dir.glob("*.pdb"))
        expected = sorted(f"{protein_id}.pdb" for protein_id in query_ids)
        if existing == expected:
            return
        shutil.rmtree(links_dir)
    links_dir.mkdir(parents=True)
    trimmed_query_dir.mkdir(parents=True, exist_ok=True)
    for protein_id in query_ids:
        source = query_dir / f"{protein_id}.pdb"
        if not source.is_file():
            raise FileNotFoundError(f"Missing AlphaFold structure: {source}")
        trimmed = trimmed_query_dir / f"{protein_id}.pdb"
        _trim_pdb_copy(source, trimmed, plddt_threshold)
        os.symlink(trimmed, links_dir / f"{protein_id}.pdb")


def _search_chunks(
    output_dir: Path,
    foldseek: Path,
    query_ids: list[str],
    query_dir: Path,
    trimmed_query_dir: Path,
    chunk_size: int,
    threads: int,
    evalue: float,
    max_seqs: int,
    plddt_threshold: float,
    alignment_type: int,
) -> None:
    work_dir = output_dir / "foldseek_work"
    target_prefix = work_dir / "training_db" / "target"
    chunks = _query_chunks(query_ids, chunk_size)
    print(
        f"search chunks={len(chunks)} chunk_size={chunk_size} alignment_type={alignment_type} "
        f"max_seqs={max_seqs} plddt_threshold={plddt_threshold}",
        flush=True,
    )
    started = time.monotonic()
    for index, chunk in enumerate(chunks):
        links_dir, result_path, done_path, tmp_dir = _chunk_paths(output_dir, index)
        if done_path.exists() and result_path.is_file():
            print(f"chunk {index + 1}/{len(chunks)} already done", flush=True)
            continue
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_result = result_path.with_suffix(".tsv.partial")
        if tmp_result.exists():
            tmp_result.unlink()
        _ensure_query_links(links_dir, chunk, query_dir, trimmed_query_dir, plddt_threshold)
        print(f"chunk {index + 1}/{len(chunks)} queries={len(chunk)}", flush=True)
        _run_logged(
            [
                str(foldseek),
                "easy-search",
                str(links_dir),
                str(target_prefix),
                str(tmp_result),
                str(tmp_dir),
                "--threads",
                str(threads),
                "--format-mode",
                "4",
                "--format-output",
                FORMAT_FIELDS,
                "-e",
                str(evalue),
                "--max-seqs",
                str(max_seqs),
                "--alignment-type",
                str(alignment_type),
            ],
            work_dir / "logs" / f"chunk_{index:04d}.log",
        )
        tmp_result.replace(result_path)
        done_path.write_text("done\n", encoding="utf-8")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        print(
            f"chunk {index + 1}/{len(chunks)} done elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )


def _combine_hits(output_dir: Path, query_ids: list[str], chunk_size: int) -> Path:
    work_dir = output_dir / "foldseek_work"
    chunks = _query_chunks(query_ids, chunk_size)
    combined_path = output_dir / "foldseek_hits.tsv.gz"
    marker = work_dir / "hits_combined.done"
    if marker.exists() and combined_path.is_file():
        return combined_path
    temporary = combined_path.with_suffix(".gz.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as destination:
        header_written = False
        for index in range(len(chunks)):
            _, result_path, done_path, _ = _chunk_paths(output_dir, index)
            if not done_path.exists() or not result_path.is_file():
                raise RuntimeError(f"Missing completed chunk {index:04d}: {result_path}")
            with result_path.open(encoding="utf-8") as source:
                header = source.readline()
                if not header:
                    continue
                if not header_written:
                    destination.write(header)
                    header_written = True
                shutil.copyfileobj(source, destination)
    temporary.replace(combined_path)
    marker.write_text("done\n", encoding="utf-8")
    print(f"saved combined hits: {combined_path}", flush=True)
    return combined_path


def _parse_hits(combined_path: Path, protein_ids: set[str]) -> dict[str, dict]:
    maxima = {
        protein_id: {
            "n_hits": 0,
            "max_alntmscore": 0.0,
            "max_qtmscore": 0.0,
            "max_ttmscore": 0.0,
            "max_lddt": 0.0,
            "max_prob": 0.0,
            "best_target": "",
            "best_target_pdb": "",
            "best_evalue_or_type1_tm": math.nan,
            "best_fident": math.nan,
            "best_qcov": math.nan,
            "best_tcov": math.nan,
            "best_metric_value": -1.0,
        }
        for protein_id in protein_ids
    }
    unknown_queries = 0
    total_rows = 0
    with gzip.open(combined_path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "query" not in reader.fieldnames:
            raise ValueError(f"Unexpected Foldseek output header: {reader.fieldnames}")
        for row in reader:
            total_rows += 1
            raw_query = row["query"]
            query_id = raw_query if raw_query in maxima else raw_query.rsplit("_", 1)[0]
            if query_id not in maxima:
                unknown_queries += 1
                continue
            target = row["target"]
            target_pdb = target.rsplit("_", 1)[0] if "_" in target else target

            def value(name: str) -> float:
                text = row.get(name, "")
                return float(text) if text not in ("", "NA", "nan") else 0.0

            alntmscore = value("alntmscore")
            qtmscore = value("qtmscore")
            ttmscore = value("ttmscore")
            lddt = value("lddt")
            prob = value("prob")
            entry = maxima[query_id]
            entry["n_hits"] += 1
            entry["max_alntmscore"] = max(entry["max_alntmscore"], alntmscore)
            entry["max_qtmscore"] = max(entry["max_qtmscore"], qtmscore)
            entry["max_ttmscore"] = max(entry["max_ttmscore"], ttmscore)
            entry["max_lddt"] = max(entry["max_lddt"], lddt)
            entry["max_prob"] = max(entry["max_prob"], prob)
            if qtmscore > entry["best_metric_value"]:
                entry["best_metric_value"] = qtmscore
                entry["best_target"] = target
                entry["best_target_pdb"] = target_pdb
                entry["best_evalue_or_type1_tm"] = value("evalue")
                entry["best_fident"] = value("fident")
                entry["best_qcov"] = value("qcov")
                entry["best_tcov"] = value("tcov")
    print(f"parsed hits rows={total_rows} unknown_queries={unknown_queries}", flush=True)
    return maxima


def check_protein_homology(
    protein_id: str,
    structure_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    foldseek_path: Path = DEFAULT_FOLDSEEK,
    query_dir: Path = DEFAULT_QUERY_DIR,
    plddt_threshold: float = DEFAULT_PLDDT_THRESHOLD,
    evalue: float = 10.0,
    max_seqs: int = 100,
    alignment_type: int = DEFAULT_ALIGNMENT_TYPE,
    threads: int = 1,
) -> dict:
    output_dir = output_dir.expanduser().resolve()
    query_dir = query_dir.expanduser().resolve()
    target_prefix = output_dir / "foldseek_work" / "training_db" / "target"
    if not (target_prefix.parent / (target_prefix.name + ".dbtype")).is_file():
        raise FileNotFoundError(
            f"Training Foldseek database not found at {target_prefix}. "
            "Run the homology pipeline with --stage prepare first."
        )

    if structure_path is None:
        candidate_ids = [protein_id]
        if not protein_id.startswith("AF-"):
            candidate_ids.append(f"AF-{protein_id}")
        structures = [query_dir / f"{candidate_id}.pdb" for candidate_id in candidate_ids]
        structure_path = next((path for path in structures if path.is_file()), structures[0])
    else:
        structure_path = structure_path.expanduser().resolve()
    if not structure_path.is_file():
        raise FileNotFoundError(f"Structure not found: {structure_path}")

    foldseek = _foldseek_path(foldseek_path)
    with tempfile.TemporaryDirectory(prefix="biolip_homology_check_") as temporary_name:
        temporary = Path(temporary_name)
        query_links = temporary / "queries"
        query_links.mkdir()
        prepared = temporary / f"{protein_id}.pdb"
        if protein_id.startswith("AF-"):
            _trim_pdb_copy(structure_path, prepared, plddt_threshold)
        else:
            shutil.copyfile(structure_path, prepared)
        os.symlink(prepared, query_links / f"{protein_id}.pdb")
        result_path = temporary / "hits.tsv"
        foldseek_tmp = temporary / "foldseek_tmp"
        foldseek_tmp.mkdir()
        command = [
            str(foldseek),
            "easy-search",
            str(query_links),
            str(target_prefix),
            str(result_path),
            str(foldseek_tmp),
            "--threads",
            str(threads),
            "--format-mode",
            "4",
            "--format-output",
            FORMAT_FIELDS,
            "-e",
            str(evalue),
            "--max-seqs",
            str(max_seqs),
            "--alignment-type",
            str(alignment_type),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(
                f"Foldseek failed ({completed.returncode}): {' '.join(command)}\n"
                f"{completed.stderr[-2000:]}"
            )
        hits: list[dict] = []
        if result_path.is_file():
            with result_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if not row.get("target"):
                        continue
                    def number(name: str) -> float:
                        text = row.get(name, "")
                        try:
                            return float(text)
                        except (TypeError, ValueError):
                            return 0.0
                    target = row["target"]
                    hits.append(
                        {
                            "target": target,
                            "target_pdb": target.rsplit("_", 1)[0] if "_" in target else target,
                            "alntmscore": number("alntmscore"),
                            "qtmscore": number("qtmscore"),
                            "ttmscore": number("ttmscore"),
                            "lddt": number("lddt"),
                            "prob": number("prob"),
                            "evalue": number("evalue"),
                            "fident": number("fident"),
                            "alnlen": number("alnlen"),
                            "qcov": number("qcov"),
                            "tcov": number("tcov"),
                        }
                    )
    hits.sort(key=lambda hit: hit["qtmscore"], reverse=True)
    best = hits[0] if hits else None
    return {
        "protein_id": protein_id,
        "structure_path": structure_path,
        "training_db": target_prefix,
        "n_hits": len(hits),
        "max_alntmscore": max((hit["alntmscore"] for hit in hits), default=0.0),
        "max_qtmscore": max((hit["qtmscore"] for hit in hits), default=0.0),
        "max_ttmscore": max((hit["ttmscore"] for hit in hits), default=0.0),
        "max_lddt": max((hit["lddt"] for hit in hits), default=0.0),
        "max_prob": max((hit["prob"] for hit in hits), default=0.0),
        "best": best,
        "hits": hits,
    }


def print_protein_homology(result: dict) -> None:
    print(f"Protein: {result['protein_id']}")
    print(f"Structure: {result['structure_path']}")
    print(f"Training DB: {result['training_db']}")
    print(f"Foldseek hits: {result['n_hits']}")
    print(f"max_alntmscore: {result['max_alntmscore']:.4f}")
    print(f"max_qtmscore: {result['max_qtmscore']:.4f}")
    print(f"max_ttmscore: {result['max_ttmscore']:.4f}")
    print(f"max_lddt: {result['max_lddt']:.4f}")
    print(f"max_prob: {result['max_prob']:.4f}")
    best = result["best"]
    if best is not None:
        print(
            f"best_target: {best['target']} "
            f"(pdb={best['target_pdb']}, alntmscore={best['alntmscore']:.4f}, "
            f"qtmscore={best['qtmscore']:.4f}, ttmscore={best['ttmscore']:.4f}, "
            f"lddt={best['lddt']:.4f}, prob={best['prob']:.4f}, "
            f"evalue={best['evalue']:.4g}, fident={best['fident']:.4f}, "
            f"qcov={best['qcov']:.4f}, tcov={best['tcov']:.4f})"
        )
    for rank, hit in enumerate(result["hits"][:10], 1):
        print(
            f"hit {rank}: {hit['target']} alntm={hit['alntmscore']:.4f} "
            f"qtm={hit['qtmscore']:.4f} ttm={hit['ttmscore']:.4f} "
            f"lddt={hit['lddt']:.4f} prob={hit['prob']:.4f}"
        )


def _load_nef_cache(path: Path) -> dict:
    with h5py.File(path, "r") as handle:
        def decode(value: object) -> str:
            return value.decode("utf-8") if isinstance(value, bytes) else str(value)

        return {
            "protein_ids": [decode(value) for value in handle["protein_ids"][:]],
            "n_total": np.asarray(handle["n_total"][:]),
            "active_count": np.asarray(handle["active_count"][:]),
            "active_offsets": np.asarray(handle["active_offsets"][:]),
            "active_ranks": np.asarray(handle["active_ranks"][:]),
        }


def _compute_nef_arrays(cache: dict, top_k_values: np.ndarray) -> dict[str, np.ndarray]:
    n_total = cache["n_total"].astype(np.int64, copy=False)
    active_count = cache["active_count"].astype(np.int64, copy=False)
    offsets = cache["active_offsets"]
    ranks = cache["active_ranks"]
    top_k = np.minimum(top_k_values.astype(np.int64), n_total)
    hits = np.empty(len(n_total), dtype=np.int64)
    for i in range(len(n_total)):
        start = int(offsets[i])
        end = int(offsets[i + 1])
        hits[i] = np.searchsorted(ranks[start:end], top_k[i], side="right")
    max_possible = np.minimum(active_count, top_k)
    nef = np.full(len(n_total), np.nan, dtype=np.float64)
    ef = np.full(len(n_total), np.nan, dtype=np.float64)
    valid = (active_count > 0) & (max_possible > 0)
    nef[valid] = hits[valid] / max_possible[valid]
    ef[valid] = (hits[valid] / top_k[valid]) / (active_count[valid] / n_total[valid])
    return {
        "top_k": top_k,
        "hits": hits,
        "max_possible_hits": max_possible,
        "nef": nef,
        "ef": ef,
    }


def _top_k_for_percent(n_total: np.ndarray, percent: Decimal) -> np.ndarray:
    fraction = percent / Decimal(100)
    result = np.empty(len(n_total), dtype=np.int64)
    for i, value in enumerate(n_total):
        raw = int((fraction * Decimal(int(value))).to_integral_value(rounding=ROUND_CEILING))
        result[i] = min(max(raw, 1), int(value))
    return result


def _map_training_overlap(truth_path: Path, pdb_dir: Path) -> tuple[set[str], set[str], dict[str, set[str]]]:
    train_ids: set[str] = set()
    for path in TRAIN_ID_FILES:
        train_ids.update(protein_id.upper() for protein_id in _read_ids(path))
    pdb_by_protein: dict[str, set[str]] = defaultdict(set)
    with truth_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            pdb_by_protein[row["protein_id"]].add(row["pdb_id"].upper())
    overlap = {protein_id for protein_id, pdbs in pdb_by_protein.items() if pdbs & train_ids}
    return train_ids, overlap, pdb_by_protein


def _fit_linear(x: np.ndarray, y: np.ndarray) -> dict:
    if len(x) < 3 or np.ptp(x) == 0:
        return {"slope": None, "intercept": None, "r2": None, "p_value": None}
    result = stats.linregress(x, y)
    return {
        "slope": float(result.slope),
        "intercept": float(result.intercept),
        "r2": float(result.rvalue ** 2),
        "p_value": float(result.pvalue),
    }


def _candidate_thresholds(x: np.ndarray) -> np.ndarray:
    values = np.quantile(x, np.linspace(0.05, 0.95, 37))
    values = np.unique(np.concatenate([values, np.arange(0.1, 1.0, 0.1)]))
    return values[(values > x.min()) & (values < x.max())]


def _fit_step(x: np.ndarray, y: np.ndarray) -> dict:
    thresholds = _candidate_thresholds(x)
    if len(thresholds) == 0:
        return {"threshold": None, "mean_below": None, "mean_above": None, "delta": None, "r2": None}
    best = None
    for threshold in thresholds:
        above = x >= threshold
        if above.sum() < 5 or (~above).sum() < 5:
            continue
        mean_below = float(y[~above].mean())
        mean_above = float(y[above].mean())
        pred = np.where(above, mean_above, mean_below)
        sse = float(np.sum((y - pred) ** 2))
        if best is None or sse < best[0]:
            r2 = 1.0 - sse / float(np.sum((y - y.mean()) ** 2))
            best = (sse, threshold, mean_below, mean_above, mean_above - mean_below, r2)
    if best is None:
        return {"threshold": None, "mean_below": None, "mean_above": None, "delta": None, "r2": None}
    _, threshold, mean_below, mean_above, delta, r2 = best
    return {
        "threshold": float(threshold),
        "mean_below": mean_below,
        "mean_above": mean_above,
        "delta": delta,
        "r2": float(r2),
    }


def _fit_hinge(x: np.ndarray, y: np.ndarray) -> dict:
    thresholds = _candidate_thresholds(x)
    if len(thresholds) == 0:
        return {"threshold": None, "r2": None, "slopes": None}
    design_base = np.column_stack([np.ones(len(x)), x])
    best = None
    for threshold in thresholds:
        design = np.column_stack([design_base, np.maximum(0.0, x - threshold)])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        pred = design @ beta
        sse = float(np.sum((y - pred) ** 2))
        if best is None or sse < best[0]:
            r2 = 1.0 - sse / float(np.sum((y - y.mean()) ** 2))
            best = (sse, threshold, beta, r2)
    if best is None:
        return {"threshold": None, "r2": None, "slopes": None}
    _, threshold, beta, r2 = best
    return {
        "threshold": float(threshold),
        "r2": float(r2),
        "slopes": {"below": float(beta[1]), "above": float(beta[1] + beta[2])},
    }


def _bin_analysis(
    x: np.ndarray,
    y: np.ndarray,
    hits: np.ndarray,
    max_possible: np.ndarray,
    metric: str,
    cutoff_label: str,
    group: str,
) -> list[dict]:
    rows = []
    bin_index = np.digitize(x, BIN_EDGES, right=False) - 1
    for index in range(len(BIN_EDGES) - 1):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "group": group,
                "metric": metric,
                "cutoff": cutoff_label,
                "bin_low": BIN_EDGES[index],
                "bin_high": BIN_EDGES[index + 1],
                "n": count,
                "mean_nef": float(np.mean(y[mask])),
                "median_nef": float(np.median(y[mask])),
                "pooled_nef": float(np.sum(hits[mask]) / np.sum(max_possible[mask]))
                if np.sum(max_possible[mask]) > 0
                else None,
                "hit_rate": float(np.mean(y[mask] > 0)),
            }
        )
    return rows


def _metric_analysis(
    x: np.ndarray,
    y: np.ndarray,
    hits: np.ndarray,
    max_possible: np.ndarray,
    metric: str,
    cutoff_label: str,
    group: str,
) -> tuple[dict, list[dict]]:
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    hits = hits[finite]
    max_possible = max_possible[finite]
    if len(x) < 3:
        return {"n": int(len(x))}, []
    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y) if np.ptp(x) > 0 and np.ptp(y) > 0 else (np.nan, np.nan)
    analysis = {
        "n": int(len(x)),
        "spearman_rho": float(spearman.statistic) if np.isfinite(spearman.statistic) else None,
        "spearman_p": float(spearman.pvalue) if np.isfinite(spearman.pvalue) else None,
        "pearson_r": float(pearson[0]) if np.isfinite(pearson[0]) else None,
        "pearson_p": float(pearson[1]) if np.isfinite(pearson[1]) else None,
        "mean_nef": float(np.mean(y)),
        "median_nef": float(np.median(y)),
        "pooled_nef": float(np.sum(hits) / np.sum(max_possible)) if np.sum(max_possible) > 0 else None,
        "linear": _fit_linear(x, y),
        "step": _fit_step(x, y),
        "hinge": _fit_hinge(x, y),
    }
    return analysis, _bin_analysis(x, y, hits, max_possible, metric, cutoff_label, group)


def _mrr_analysis(
    x: np.ndarray,
    y: np.ndarray,
    metric: str,
    outcome: str,
    group: str,
) -> tuple[dict, list[dict]]:
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 3:
        return {"n": int(len(x))}, []
    spearman = stats.spearmanr(x, y)
    pearson = stats.pearsonr(x, y) if np.ptp(x) > 0 and np.ptp(y) > 0 else (np.nan, np.nan)
    analysis = {
        "n": int(len(x)),
        "spearman_rho": float(spearman.statistic) if np.isfinite(spearman.statistic) else None,
        "spearman_p": float(spearman.pvalue) if np.isfinite(spearman.pvalue) else None,
        "pearson_r": float(pearson[0]) if np.isfinite(pearson[0]) else None,
        "pearson_p": float(pearson[1]) if np.isfinite(pearson[1]) else None,
        "mean_mrr": float(np.mean(y)),
        "median_mrr": float(np.median(y)),
        "linear": _fit_linear(x, y),
        "step": _fit_step(x, y),
        "hinge": _fit_hinge(x, y),
    }
    bins = []
    bin_index = np.digitize(x, BIN_EDGES, right=False) - 1
    for index in range(len(BIN_EDGES) - 1):
        mask = bin_index == index
        count = int(mask.sum())
        if count == 0:
            continue
        bins.append(
            {
                "group": group,
                "metric": metric,
                "outcome": outcome,
                "bin_low": BIN_EDGES[index],
                "bin_high": BIN_EDGES[index + 1],
                "n": count,
                "mean_mrr": float(np.mean(y[mask])),
                "median_mrr": float(np.median(y[mask])),
            }
        )
    return analysis, bins


def _bootstrap_mean_ci(values: np.ndarray, seed: int = 42, resamples: int = 500) -> tuple[float | None, float | None]:
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(resamples, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _homology_strata(
    x: np.ndarray,
    nef_top10: np.ndarray,
    hits_top10: np.ndarray,
    max_possible_top10: np.ndarray,
    nef_pct1: np.ndarray,
    hits_pct1: np.ndarray,
    max_possible_pct1: np.ndarray,
    mrr_full: np.ndarray,
    mrr_top10: np.ndarray,
    active_count: np.ndarray,
    train_overlap: np.ndarray,
    group: str,
) -> list[dict]:
    rows = []
    for label, low, high in HOMOLOGY_STRATA:
        mask = (x >= low) & (x < high)
        count = int(mask.sum())
        if count == 0:
            continue
        ci_low, ci_high = _bootstrap_mean_ci(nef_top10[mask])
        rows.append(
            {
                "group": group,
                "stratum": label,
                "homology_low": low,
                "homology_high": high,
                "n": count,
                "mean_nef_top10": float(np.mean(nef_top10[mask])),
                "mean_nef_top10_ci_low": ci_low,
                "mean_nef_top10_ci_high": ci_high,
                "median_nef_top10": float(np.median(nef_top10[mask])),
                "pooled_nef_top10": float(np.sum(hits_top10[mask]) / np.sum(max_possible_top10[mask]))
                if np.sum(max_possible_top10[mask]) > 0
                else None,
                "hit_rate_top10": float(np.mean(nef_top10[mask] > 0)),
                "mean_nef_pct1": float(np.mean(nef_pct1[mask])),
                "median_nef_pct1": float(np.median(nef_pct1[mask])),
                "pooled_nef_pct1": float(np.sum(hits_pct1[mask]) / np.sum(max_possible_pct1[mask]))
                if np.sum(max_possible_pct1[mask]) > 0
                else None,
                "hit_rate_pct1": float(np.mean(nef_pct1[mask] > 0)),
                "mean_mrr_full": float(np.mean(mrr_full[mask])),
                "median_mrr_full": float(np.median(mrr_full[mask])),
                "mean_mrr_top10": float(np.mean(mrr_top10[mask])),
                "median_mrr_top10": float(np.median(mrr_top10[mask])),
                "mean_known_ligands": float(np.mean(active_count[mask])),
                "train_overlap_fraction": float(np.mean(train_overlap[mask])),
            }
        )
    return rows


def _save_plot(rows: list[dict], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    metrics = sorted({row["metric"] for row in rows})
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for axis, metric in zip(axes[0], metrics):
        subsets = [row for row in rows if row["metric"] == metric and row["cutoff"] == "top10"]
        for group in ("all", "heldout"):
            points = [row for row in subsets if row["group"] == group]
            if not points:
                continue
            x = [(row["bin_low"] + row["bin_high"]) / 2 for row in points]
            y = [row["mean_nef"] for row in points]
            axis.plot(x, y, marker="o", label=group)
        axis.set_title(f"{metric} vs NEF@top10")
        axis.set_xlabel(metric)
        axis.set_ylabel("mean NEF")
        axis.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _analyze(
    output_dir: Path,
    screen_dir: Path,
    nef_cache_path: Path,
    truth_path: Path,
) -> None:
    work_dir = output_dir / "foldseek_work"
    analysis_marker = work_dir / "analysis.done"
    if analysis_marker.exists() and (output_dir / "biolip_homology_vs_nef_summary.json").exists():
        print("analysis already done", flush=True)
        return
    query_path = screen_dir / "protein_names.txt"
    query_ids = _read_ids(query_path)
    query_set = set(query_ids)
    combined_path = output_dir / "foldseek_hits.tsv.gz"
    hits_by_protein = _parse_hits(combined_path, query_set)
    _, train_overlap, _ = _map_training_overlap(truth_path, DEFAULT_PDB_DIR)
    cache = _load_nef_cache(nef_cache_path)
    cache_ids = cache["protein_ids"]
    if set(cache_ids) != query_set:
        raise ValueError("NEF cache protein IDs do not match screening protein IDs")
    cache_index = {protein_id: i for i, protein_id in enumerate(cache_ids)}

    top10 = _compute_nef_arrays(cache, np.full(len(cache_ids), NEF_TOP_K, dtype=np.int64))
    top1pct_k = _top_k_for_percent(cache["n_total"], NEF_PERCENT)
    top1pct = _compute_nef_arrays(cache, top1pct_k)
    cutoff_arrays = {"top10": top10, "pct1": top1pct}
    first_rank = np.zeros(len(cache_ids), dtype=np.int64)
    for i in range(len(cache_ids)):
        if int(cache["active_count"][i]) > 0:
            start = int(cache["active_offsets"][i])
            end = int(cache["active_offsets"][i + 1])
            if end > start:
                first_rank[i] = int(cache["active_ranks"][start])
    mrr_full = np.where(first_rank > 0, 1.0 / np.maximum(first_rank, 1), np.nan)
    mrr_top10 = np.where((first_rank > 0) & (first_rank <= 10), 1.0 / np.maximum(first_rank, 1), 0.0)

    per_protein_path = output_dir / "biolip_training_homology_per_protein.tsv"
    with per_protein_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            [
                "protein_index",
                "protein_id",
                "train_overlap",
                "n_total",
                "n_actives",
                "max_alntmscore",
                "max_qtmscore",
                "max_ttmscore",
                "max_lddt",
                "max_prob",
                "best_target",
                "best_target_pdb",
                "best_evalue_or_type1_tm",
                "best_fident",
                "best_qcov",
                "best_tcov",
                "nef_top10",
                "ef_top10",
                "hits_top10",
                "top_k_top10",
                "max_possible_top10",
                "nef_pct1",
                "ef_pct1",
                "hits_pct1",
                "top_k_pct1",
                "max_possible_pct1",
                "mrr_full",
                "mrr_top10",
            ]
        )
        for protein_id in query_ids:
            index = cache_index[protein_id]
            homology = hits_by_protein[protein_id]
            writer.writerow(
                [
                    index,
                    protein_id,
                    int(protein_id in train_overlap),
                    int(cache["n_total"][index]),
                    int(cache["active_count"][index]),
                    f"{homology['max_alntmscore']:.8g}",
                    f"{homology['max_qtmscore']:.8g}",
                    f"{homology['max_ttmscore']:.8g}",
                    f"{homology['max_lddt']:.8g}",
                    f"{homology['max_prob']:.8g}",
                    homology["best_target"],
                    homology["best_target_pdb"],
                    "" if math.isnan(homology["best_evalue_or_type1_tm"]) else f"{homology['best_evalue_or_type1_tm']:.8g}",
                    "" if math.isnan(homology["best_fident"]) else f"{homology['best_fident']:.8g}",
                    "" if math.isnan(homology["best_qcov"]) else f"{homology['best_qcov']:.8g}",
                    "" if math.isnan(homology["best_tcov"]) else f"{homology['best_tcov']:.8g}",
                    f"{top10['nef'][index]:.8g}",
                    f"{top10['ef'][index]:.8g}",
                    int(top10["hits"][index]),
                    int(top10["top_k"][index]),
                    int(top10["max_possible_hits"][index]),
                    f"{top1pct['nef'][index]:.8g}",
                    f"{top1pct['ef'][index]:.8g}",
                    int(top1pct["hits"][index]),
                    int(top1pct["top_k"][index]),
                    int(top1pct["max_possible_hits"][index]),
                    f"{mrr_full[index]:.8g}",
                    f"{mrr_top10[index]:.8g}",
                ]
            )
    print(f"saved per-protein homology: {per_protein_path}", flush=True)

    groups = {
        "all": np.ones(len(query_ids), dtype=bool),
        "heldout": np.array([protein_id not in train_overlap for protein_id in query_ids], dtype=bool),
        "training_overlap": np.array([protein_id in train_overlap for protein_id in query_ids], dtype=bool),
    }
    x_values = {
        "alntmscore": np.array([hits_by_protein[protein_id]["max_alntmscore"] for protein_id in query_ids]),
        "qtmscore": np.array([hits_by_protein[protein_id]["max_qtmscore"] for protein_id in query_ids]),
        "ttmscore": np.array([hits_by_protein[protein_id]["max_ttmscore"] for protein_id in query_ids]),
        "lddt": np.array([hits_by_protein[protein_id]["max_lddt"] for protein_id in query_ids]),
        "prob": np.array([hits_by_protein[protein_id]["max_prob"] for protein_id in query_ids]),
    }
    q_cache_indices = [cache_index[pid] for pid in query_ids]
    bin_rows: list[dict] = []
    analyses: dict[str, dict] = {}
    for group_name, group_mask in groups.items():
        analyses[group_name] = {}
        for metric in PRIMARY_METRICS:
            analyses[group_name][metric] = {}
            for cutoff_label, cutoff_data in cutoff_arrays.items():
                nef = cutoff_data["nef"][q_cache_indices]
                hits = cutoff_data["hits"][q_cache_indices]
                max_possible = cutoff_data["max_possible_hits"][q_cache_indices]
                analysis, bins = _metric_analysis(
                    x_values[metric][group_mask],
                    nef[group_mask],
                    hits[group_mask],
                    max_possible[group_mask],
                    metric,
                    cutoff_label,
                    group_name,
                )
                analyses[group_name][metric][cutoff_label] = analysis
                bin_rows.extend(bins)

    bins_path = output_dir / "biolip_homology_vs_nef_bins.tsv"
    with bins_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "group",
            "metric",
            "cutoff",
            "bin_low",
            "bin_high",
            "n",
            "mean_nef",
            "median_nef",
            "pooled_nef",
            "hit_rate",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(bin_rows)

    mrr_values = {
        "mrr_full": np.array([mrr_full[index] for index in q_cache_indices]),
        "mrr_top10": np.array([mrr_top10[index] for index in q_cache_indices]),
    }
    mrr_analyses: dict[str, dict] = {}
    mrr_bin_rows: list[dict] = []
    for group_name, group_mask in groups.items():
        mrr_analyses[group_name] = {}
        for metric in PRIMARY_METRICS:
            mrr_analyses[group_name][metric] = {}
            for outcome, values in mrr_values.items():
                analysis, bins = _mrr_analysis(
                    x_values[metric][group_mask],
                    values[group_mask],
                    metric,
                    outcome,
                    group_name,
                )
                mrr_analyses[group_name][metric][outcome] = analysis
                mrr_bin_rows.extend(bins)
    mrr_bins_path = output_dir / "biolip_homology_vs_mrr_bins.tsv"
    with mrr_bins_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = ["group", "metric", "outcome", "bin_low", "bin_high", "n", "mean_mrr", "median_mrr"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(mrr_bin_rows)

    strata_rows: list[dict] = []
    overlap_query = np.array([protein_id in train_overlap for protein_id in query_ids], dtype=bool)
    primary_x = x_values[PRIMARY_METRIC]
    top10_nef = top10["nef"][q_cache_indices]
    top10_hits = top10["hits"][q_cache_indices]
    top10_max = top10["max_possible_hits"][q_cache_indices]
    pct1_nef = top1pct["nef"][q_cache_indices]
    pct1_hits = top1pct["hits"][q_cache_indices]
    pct1_max = top1pct["max_possible_hits"][q_cache_indices]
    active_query = np.array([int(cache["active_count"][index]) for index in q_cache_indices])
    for group_name, group_mask in groups.items():
        strata_rows.extend(
            _homology_strata(
                primary_x[group_mask],
                top10_nef[group_mask],
                top10_hits[group_mask],
                top10_max[group_mask],
                pct1_nef[group_mask],
                pct1_hits[group_mask],
                pct1_max[group_mask],
                mrr_values["mrr_full"][group_mask],
                mrr_values["mrr_top10"][group_mask],
                active_query[group_mask],
                overlap_query[group_mask],
                group_name,
            )
        )
    strata_path = output_dir / "biolip_homology_strata_qtmscore.tsv"
    if strata_rows:
        with strata_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(strata_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            writer.writerows(strata_rows)

    run_config_path = work_dir / "run_config.json"
    control_path = work_dir / "control" / "control_result.json"
    training_manifest_path = work_dir / "training_db" / "training_db.done"
    summary = {
        "query_proteins": len(query_ids),
        "training_overlap_proteins": int(sum(pid in train_overlap for pid in query_ids)),
        "heldout_proteins": int(sum(pid not in train_overlap for pid in query_ids)),
        "primary_homology_metric": PRIMARY_METRIC,
        "nef_cutoffs": {
            "top10": f"absolute top-{NEF_TOP_K} compounds per protein",
            "pct1": f"{NEF_PERCENT}% of combined list per protein",
        },
        "mrr_outcomes": {
            "mrr_full": "reciprocal rank of the first known ligand",
            "mrr_top10": "reciprocal rank if first known ligand is within top 10, else 0",
        },
        "homology_metrics": list(PRIMARY_METRICS),
        "run_config": _read_json(run_config_path) if run_config_path.exists() else None,
        "training_db": _read_json(training_manifest_path) if training_manifest_path.exists() else None,
        "control": _read_json(control_path) if control_path.exists() else None,
        "analyses": analyses,
        "mrr_analyses": mrr_analyses,
        "warning": "Structural homology is global Foldseek similarity, not binding-pocket similarity or binding affinity.",
    }
    summary_path = output_dir / "biolip_homology_vs_nef_summary.json"
    _write_json(summary_path, summary)
    _save_plot(bin_rows, output_dir / "homology_vs_nef_top10.png")
    analysis_marker.write_text("done\n", encoding="utf-8")
    print(f"saved summary: {summary_path}", flush=True)
    print(f"saved bins: {bins_path}", flush=True)
    print(f"saved MRR bins: {mrr_bins_path}", flush=True)
    print(f"saved strata: {strata_path}", flush=True)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nef-cache", type=Path, default=DEFAULT_NEF_CACHE)
    parser.add_argument("--screen-dir", type=Path, default=DEFAULT_SCREEN_DIR)
    parser.add_argument("--query-dir", type=Path, default=DEFAULT_QUERY_DIR)
    parser.add_argument("--pdb-dir", type=Path, default=DEFAULT_PDB_DIR)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--foldseek", type=Path, default=DEFAULT_FOLDSEEK)
    parser.add_argument("--chunk-size", type=int, default=250)
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--evalue", type=float, default=10.0)
    parser.add_argument("--max-seqs", type=int, default=100)
    parser.add_argument("--alignment-type", type=int, default=DEFAULT_ALIGNMENT_TYPE)
    parser.add_argument("--plddt-threshold", type=float, default=DEFAULT_PLDDT_THRESHOLD)
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--stage", choices=["all", "prepare", "search", "analyze"], default="all")
    parser.add_argument("--check-protein", metavar="PROTEIN_ID", help="Check structural homology for one protein without saving outputs")
    parser.add_argument("--structure", type=Path, default=None, help="Optional structure path for --check-protein")
    args = parser.parse_args(argv)

    if args.check_protein:
        result = check_protein_homology(
            protein_id=args.check_protein,
            structure_path=args.structure,
            output_dir=args.output_dir,
            foldseek_path=args.foldseek,
            query_dir=args.query_dir,
            plddt_threshold=args.plddt_threshold,
            evalue=args.evalue,
            max_seqs=args.max_seqs,
            alignment_type=args.alignment_type,
            threads=args.threads,
        )
        print_protein_homology(result)
        return 0

    foldseek = _foldseek_path(args.foldseek)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output_dir / "foldseek_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    query_ids = _read_ids(args.screen_dir / "protein_names.txt")
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("Duplicate protein IDs in screening protein list")
    trimmed_query_dir = work_dir / "trimmed_structures" / "queries"
    run_config = {
        "foldseek_version": _foldseek_version(foldseek),
        "alignment_type": int(args.alignment_type),
        "alignment_method": "TMalign global" if int(args.alignment_type) == 1 else "3Di+AA local default",
        "plddt_threshold": float(args.plddt_threshold),
        "trim_alpha_fold_only_for_foldseek": True,
        "evalue": float(args.evalue),
        "max_seqs": int(args.max_seqs),
        "chunk_size": int(args.chunk_size),
        "threads": int(args.threads),
        "nef_primary_cutoff": "absolute top-10",
        "nef_secondary_cutoff": "1%",
        "primary_homology_metric": PRIMARY_METRIC,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _write_json(work_dir / "run_config.json", run_config)

    if args.stage in ("all", "prepare", "search"):
        print(f"Foldseek version: {run_config['foldseek_version']}", flush=True)
        _ensure_training_db(
            work_dir,
            foldseek,
            args.pdb_dir,
            args.threads,
            args.plddt_threshold,
        )
        if args.control and args.stage in ("all", "prepare"):
            _run_control(
                output_dir,
                foldseek,
                args.pdb_dir,
                args.threads,
                args.evalue,
                args.alignment_type,
            )
    if args.stage in ("all", "search"):
        if args.control and args.stage == "search":
            _run_control(
                output_dir,
                foldseek,
                args.pdb_dir,
                args.threads,
                args.evalue,
                args.alignment_type,
            )
        _search_chunks(
            output_dir,
            foldseek,
            query_ids,
            args.query_dir,
            trimmed_query_dir,
            args.chunk_size,
            args.threads,
            args.evalue,
            args.max_seqs,
            args.plddt_threshold,
            args.alignment_type,
        )
        _combine_hits(output_dir, query_ids, args.chunk_size)
    if args.stage in ("all", "analyze"):
        if not (output_dir / "foldseek_hits.tsv.gz").is_file():
            _combine_hits(output_dir, query_ids, args.chunk_size)
        _analyze(output_dir, args.screen_dir, args.nef_cache, args.truth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
