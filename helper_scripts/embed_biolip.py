#!/usr/bin/env python3
"""Embed full BioLiP proteins and ligands with ConGLUDe and score true pairs.

Pipeline:
1. Read BioLiP and ligand summary tables.
2. Apply six ligand rules: valid RDKit, largest organic fragment, no
   DNA/RNA/peptide, no invalid additives, >=4 heavy atoms, <=5 components.
3. Download latest AlphaFold structures for the remaining UniProt proteins.
4. Embed proteins and ligands with ConGLUDe.
5. Compute cosine similarity for every true BioLiP protein-ligand pair.

The ligand summary is downloaded automatically if missing. Ligands are
represented by SMILES for ConGLUDe; separate ligand PDB files are not needed
for this embedding workflow.

Usage:
    python helper_scripts/embed_biolip.py --dry-run
    python helper_scripts/embed_biolip.py
    python helper_scripts/embed_biolip.py --limit-proteins 100
    python helper_scripts/embed_biolip.py --skip-af-download
    python helper_scripts/embed_biolip.py --skip-protein-embed
    python helper_scripts/embed_biolip.py --skip-ligand-embed
    python helper_scripts/embed_biolip.py --skip-cosine
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
CONGLUDE_DIR = ROOT / "conglude"
DEFAULT_DATA_DIR = ROOT / "data" / "biolip"
DEFAULT_WORK_DIR = CONGLUDE_DIR / "data" / "datasets" / "biolip_embedding"
DEFAULT_AF_DIR = CONGLUDE_DIR / "data" / "alphafold_biolip"
DEFAULT_RESULTS_DIR = CONGLUDE_DIR / "data" / "results" / "biolip_embedding"
ECOLI_UNIPROTS = ROOT / "data" / "conglude_results" / "escherichia-coli" / "embeddings" / "protein_names.txt"
NVME_PYTHON = Path.home() / ".venvs" / "conglude" / "bin" / "python"
BIOLIP_URL = "https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz"
LIGAND_URL = "https://zhanggroup.org/BioLiP/data/ligand.tsv.gz"
ALPHAFOLD_BASE = "https://alphafold.ebi.ac.uk/files"
ALPHAFOLD_API = "https://alphafold.ebi.ac.uk/api/prediction"
SIFTS_API = "https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb_id}"
USER_AGENT = "AI4DRUGS-BioLiP-ConGLUDe-Embedder/1.0"
POLYMER_IDS = {"dna", "rna", "peptide"}


def download_file(url: str, target: Path, timeout: int = 120, retries: int = 3) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        delay = 2**attempt
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=timeout) as response, temporary.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
            if temporary.stat().st_size == 0:
                raise RuntimeError("downloaded file is empty")
            os.replace(temporary, target)
            return
        except HTTPError as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if exc.code in (404, 410):
                break
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = max(10.0, float(retry_after))
                except (TypeError, ValueError):
                    delay = 10.0 * (attempt + 1)
        except (URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
        if attempt + 1 < retries:
            time.sleep(delay)
    if isinstance(last_error, HTTPError):
        raise last_error
    raise RuntimeError(str(last_error) if last_error else "download failed")


def ensure_biolip_files(data_dir: Path, dry_run: bool) -> tuple[Path, Path]:
    annotation = data_dir / "annotations" / "BioLiP.txt.gz"
    ligand_summary = data_dir / "ligands" / "ligand.tsv.gz"
    if not annotation.is_file():
        if dry_run:
            raise SystemExit(f"Missing BioLiP annotation: {annotation}")
        print(f"Downloading {BIOLIP_URL}")
        download_file(BIOLIP_URL, annotation)
    if not ligand_summary.is_file():
        if dry_run:
            raise SystemExit(f"Missing ligand summary: {ligand_summary}")
        print(f"Downloading {LIGAND_URL}")
        download_file(LIGAND_URL, ligand_summary)
    return annotation, ligand_summary


def read_invalid_ligands() -> set[str]:
    invalid: set[str] = set()
    for path in (
        CONGLUDE_DIR / "data" / "datasets" / "common" / "moad" / "processed" / "invalid_ligands.txt",
        CONGLUDE_DIR / "data" / "datasets" / "common" / "ferla" / "processed" / "invalid_ligands.txt",
    ):
        if path.is_file():
            invalid.update(line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    invalid.update({"UNK", "UNL", "UNX"})
    return invalid


def choose_organic_fragment(mol: Chem.Mol) -> Chem.Mol | None:
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    organic = [fragment for fragment in fragments if any(atom.GetSymbol() == "C" for atom in fragment.GetAtoms())]
    if not organic:
        return None
    return max(organic, key=lambda fragment: fragment.GetNumHeavyAtoms())


def filter_ligand_smiles(
    ligand_id: str,
    raw_smiles: str,
    invalid_ids: set[str],
) -> tuple[str | None, str, str]:
    if ligand_id.lower() in POLYMER_IDS:
        return None, "polymer", ""
    if ligand_id in invalid_ids:
        return None, "invalid_additive", ""

    candidates = [value.strip() for value in raw_smiles.split(";") if value.strip()]
    if not candidates:
        return None, "no_smiles", ""

    last_reason = "invalid_smiles"
    for candidate in candidates:
        mol = Chem.MolFromSmiles(candidate)
        if mol is None:
            continue
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            continue
        components = Chem.GetMolFrags(mol)
        if len(components) > 5:
            last_reason = "too_many_residues"
            continue
        try:
            organic = choose_organic_fragment(mol)
        except Exception:
            last_reason = "fragment_error"
            continue
        if organic is None:
            last_reason = "inorganic"
            continue
        heavy_atoms = organic.GetNumHeavyAtoms()
        if heavy_atoms < 4:
            last_reason = "too_few_heavy_atoms"
            continue
        canonical = Chem.MolToSmiles(organic, canonical=True, isomericSmiles=True)
        return canonical, "pass", candidate

    return None, last_reason, ""


def load_ligand_summary(path: Path) -> dict[str, str]:
    summary: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader)
        try:
            id_index = header.index("#CCD")
            smiles_index = header.index("SMILES")
        except ValueError as exc:
            raise SystemExit(f"Unexpected ligand summary header: {header}") from exc
        for row in reader:
            if len(row) <= max(id_index, smiles_index):
                continue
            summary[row[id_index].strip()] = row[smiles_index].strip()
    return summary


def load_biolip_interactions(
    annotation_path: Path,
    ligand_summary: dict[str, str],
    invalid_ids: set[str],
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    ligand_audit: dict[str, dict[str, str]] = {}
    true_rows: list[dict[str, str]] = []

    with gzip.open(annotation_path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 18:
                continue
            pdb_id = parts[0].strip().lower()
            receptor_chain = parts[1].strip()
            ligand_id = parts[4].strip()
            uniprot_id = parts[17].strip()
            if not uniprot_id:
                continue

            if ligand_id not in ligand_audit:
                raw_smiles = ligand_summary.get(ligand_id)
                if raw_smiles is None:
                    ligand_audit[ligand_id] = {
                        "ligand_id": ligand_id,
                        "status": "fail",
                        "reason": "not_in_ligand_summary",
                        "canonical_smiles": "",
                        "source_smiles": "",
                        "heavy_atoms": "",
                    }
                else:
                    canonical, reason, source = filter_ligand_smiles(ligand_id, raw_smiles, invalid_ids)
                    if canonical is None:
                        ligand_audit[ligand_id] = {
                            "ligand_id": ligand_id,
                            "status": "fail",
                            "reason": reason,
                            "canonical_smiles": "",
                            "source_smiles": source,
                            "heavy_atoms": "",
                        }
                    else:
                        mol = Chem.MolFromSmiles(canonical)
                        ligand_audit[ligand_id] = {
                            "ligand_id": ligand_id,
                            "status": "pass",
                            "reason": "pass",
                            "canonical_smiles": canonical,
                            "source_smiles": source,
                            "heavy_atoms": str(mol.GetNumHeavyAtoms() if mol else ""),
                        }

            audit = ligand_audit[ligand_id]
            if audit["status"] != "pass":
                continue

            row = {
                "pdb_id": pdb_id,
                "receptor_chain": receptor_chain,
                "uniprot_id": uniprot_id,
                "protein_id": f"AF-{uniprot_id}",
                "ligand_id": ligand_id,
                "canonical_smiles": audit["canonical_smiles"],
            }
            true_rows.append(row)

    return true_rows, ligand_audit


def unique_proteins(true_rows: list[dict[str, str]]) -> list[str]:
    return sorted({row["protein_id"] for row in true_rows})


def download_alphafold(protein_id: str, af_dir: Path, timeout: int, retries: int) -> tuple[str, str, str]:
    uniprot = protein_id.removeprefix("AF-")
    target = af_dir / f"{protein_id}.pdb"
    if target.is_file() and target.stat().st_size > 0:
        return protein_id, "skipped", ""

    urls = [
        f"{ALPHAFOLD_BASE}/{protein_id}-F1-model_v6.pdb",
    ]
    errors: list[str] = []
    for url in urls:
        try:
            download_file(url, target, timeout=timeout, retries=retries)
            return protein_id, "downloaded", ""
        except HTTPError as exc:
            errors.append(f"{url}: HTTP {exc.code}")
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    try:
        request = Request(f"{ALPHAFOLD_API}/{uniprot}", headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=timeout) as response:
            predictions = json.load(response)
        for prediction in predictions:
            url = prediction.get("pdbUrl")
            if not url:
                continue
            try:
                download_file(url, target, timeout=timeout, retries=retries)
                return protein_id, "downloaded", ""
            except Exception as exc:
                errors.append(f"{url}: {exc}")
    except Exception as exc:
        errors.append(f"AlphaFold API: {exc}")

    return protein_id, "failed", "; ".join(errors)


def download_alphafold_structures(
    protein_ids: list[str],
    af_dir: Path,
    workers: int,
    timeout: int,
    retries: int,
    failures_path: Path,
) -> dict[str, int]:
    af_dir.mkdir(parents=True, exist_ok=True)
    counts = {"requested": len(protein_ids), "downloaded": 0, "skipped": 0, "failed": 0}
    failures: list[tuple[str, str, str]] = []
    print(f"Downloading {len(protein_ids):,} AlphaFold structures with {workers} workers")
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(download_alphafold, protein_id, af_dir, timeout, retries)
            for protein_id in protein_ids
        ]
        for future in as_completed(futures):
            protein_id, status, error = future.result()
            counts[status] = counts.get(status, 0) + 1
            if status == "failed":
                failures.append((protein_id, status, error))
            completed += 1
            if completed % 100 == 0 or completed == len(protein_ids):
                print(
                    f"  AlphaFold {completed:,}/{len(protein_ids):,} "
                    f"downloaded={counts['downloaded']:,} "
                    f"skipped={counts['skipped']:,} "
                    f"failed={counts['failed']:,}",
                    flush=True,
                )

    with failures_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["protein_id", "status", "error"])
        writer.writerows(failures)
    return counts


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_text_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_text_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def run_conlgude_embedding(
    python: Path,
    work_dir: Path,
    af_dir: Path,
    results_dir: Path,
    overwrite: bool,
    embed_workers: int,
    batch_size: int,
    device: str,
    skip_protein: bool,
    skip_ligand: bool,
    shard_size: int,
    protein_workers: int,
) -> None:
    work_rel = work_dir.relative_to(CONGLUDE_DIR)
    af_rel = af_dir.relative_to(CONGLUDE_DIR)
    protein_output = results_dir / "embeddings" / "protein_embeddings.npy"
    protein_names_path = results_dir / "embeddings" / "protein_names.txt"
    ligand_output = results_dir / "embeddings" / "ligand_embeddings.npy"
    ligand_index_path = work_dir / "processed" / "ligand_embeddings" / "index2smiles.json"

    expected_proteins = read_text_lines(work_dir / "info" / "protein_ids.txt")
    expected_ligands = read_text_lines(work_dir / "info" / "smiles.txt")

    protein_stale = True
    if protein_output.is_file() and protein_names_path.is_file():
        existing_names = read_text_lines(protein_names_path)
        existing_set = set(existing_names)
        expected_set = set(expected_proteins)
        coverage = len(existing_set & expected_set) / max(len(expected_set), 1)
        protein_stale = coverage < 0.95 or not existing_set.issubset(expected_set)
    ligand_stale = True
    if ligand_output.is_file() and ligand_index_path.is_file():
        existing_index = json.loads(ligand_index_path.read_text(encoding="utf-8"))
        ligand_stale = set(existing_index.values()) != set(expected_ligands)

    if not skip_protein and (overwrite or protein_stale or not protein_output.is_file()):
        shard_root = work_dir / "shards"
        shard_results_root = results_dir / "shards"
        chunks = [
            expected_proteins[start : start + shard_size]
            for start in range(0, len(expected_proteins), shard_size)
        ]
        print(f"Running protein embedding in {len(chunks)} shards of up to {shard_size} proteins")
        for index, chunk in enumerate(chunks):
            shard_data = shard_root / f"shard_{index:04d}"
            shard_results = shard_results_root / f"shard_{index:04d}"
            write_text_lines(shard_data / "info" / "protein_ids.txt", chunk)
            shard_names_path = shard_results / "embeddings" / "protein_names.txt"
            shard_emb_path = shard_results / "embeddings" / "protein_embeddings.npy"
            shard_complete = (
                shard_names_path.is_file()
                and shard_emb_path.is_file()
                and set(read_text_lines(shard_names_path)) == set(chunk)
            )
            if shard_complete and not overwrite:
                print(f"[shard {index + 1}/{len(chunks)}] existing, skipping")
                continue

            command = [
                str(python),
                "-u",
                "embed_proteins.py",
                "--dataset_dir",
                str(shard_data.relative_to(CONGLUDE_DIR)),
                "--pdb_dir",
                str(af_rel),
                "--results_dir",
                str(shard_results),
                "--batch_size",
                str(batch_size),
                "--num_workers",
                str(protein_workers),
                "--device",
                device,
                "--overwrite",
            ]
            print(f"[shard {index + 1}/{len(chunks)}] {len(chunk):,} proteins")
            print("Running:", " ".join(command), flush=True)
            subprocess.run(command, cwd=CONGLUDE_DIR, check=True)

        merged_names: list[str] = []
        merged_proteins: list[np.ndarray] = []
        merged_pocket_names: list[str] = []
        merged_pockets: list[np.ndarray] = []
        for index in range(len(chunks)):
            shard_results = shard_results_root / f"shard_{index:04d}" / "embeddings"
            names_path = shard_results / "protein_names.txt"
            embeddings_path = shard_results / "protein_embeddings.npy"
            if not names_path.is_file() or not embeddings_path.is_file():
                raise SystemExit(f"Missing shard output: {shard_results}")
            names = read_text_lines(names_path)
            embeddings = np.load(embeddings_path).astype(np.float32, copy=False)
            if embeddings.shape[0] != len(names):
                raise SystemExit(f"Shard {index} protein count mismatch")
            merged_names.extend(names)
            merged_proteins.append(embeddings)

            pocket_names_path = shard_results / "pocket_names.txt"
            pocket_emb_path = shard_results / "pocket_embeddings.npy"
            if pocket_names_path.is_file() and pocket_emb_path.is_file():
                merged_pocket_names.extend(read_text_lines(pocket_names_path))
                merged_pockets.append(np.load(pocket_emb_path).astype(np.float32, copy=False))

        if len(set(merged_names)) != len(merged_names):
            raise SystemExit("Duplicate protein names across shards")
        output_embeddings = results_dir / "embeddings"
        output_embeddings.mkdir(parents=True, exist_ok=True)
        write_text_lines(output_embeddings / "protein_names.txt", merged_names)
        np.save(output_embeddings / "protein_embeddings.npy", np.concatenate(merged_proteins, axis=0))
        if merged_pocket_names:
            write_text_lines(output_embeddings / "pocket_names.txt", merged_pocket_names)
            np.save(output_embeddings / "pocket_embeddings.npy", np.concatenate(merged_pockets, axis=0))
        print(f"Merged protein embeddings for {len(merged_names):,} proteins")
    elif not skip_protein:
        print(f"Using existing protein embeddings: {protein_output}")

    if not skip_ligand and (overwrite or ligand_stale or not ligand_output.is_file()):
        if overwrite or ligand_stale:
            ligand_index_path.unlink(missing_ok=True)
        command = [
            str(python),
            "-u",
            "embed_ligands.py",
            "--dataset_dir",
            str(work_rel),
            "--smiles_path",
            str(work_dir / "info" / "smiles.txt"),
            "--results_dir",
            str(results_dir),
            "--batch_size",
            str(batch_size),
            "--num_workers",
            str(embed_workers),
            "--device",
            device,
        ]
        if overwrite or ligand_stale:
            command.append("--overwrite")
        print("Running:", " ".join(command))
        subprocess.run(command, cwd=CONGLUDE_DIR, check=True)
    elif not skip_ligand:
        print(f"Using existing ligand embeddings: {ligand_output}")


def compute_true_pair_cosines(
    true_rows: list[dict[str, str]],
    results_dir: Path,
    work_dir: Path,
    output_path: Path,
) -> dict[str, int]:
    protein_emb_path = results_dir / "embeddings" / "protein_embeddings.npy"
    protein_names_path = results_dir / "embeddings" / "protein_names.txt"
    ligand_emb_path = results_dir / "embeddings" / "ligand_embeddings.npy"
    index_path = work_dir / "processed" / "ligand_embeddings" / "index2smiles.json"

    proteins = np.load(protein_emb_path).astype(np.float32, copy=True)
    protein_names = protein_names_path.read_text(encoding="utf-8").splitlines()
    ligands = np.load(ligand_emb_path).astype(np.float32, copy=True)
    ligand_index = json.loads(index_path.read_text(encoding="utf-8"))

    if proteins.ndim != 2 or proteins.shape[1] != 256:
        raise SystemExit(f"Expected protein embeddings (N, 256), got {proteins.shape}")
    if ligands.ndim != 2 or ligands.shape[1] != 512:
        raise SystemExit(f"Expected ligand embeddings (N, 512), got {ligands.shape}")
    if proteins.shape[0] != len(protein_names):
        raise SystemExit("Protein embedding/name count mismatch")

    protein_to_index = {name: index for index, name in enumerate(protein_names)}
    smiles_to_index = {smiles: int(index) for index, smiles in ligand_index.items()}

    proteins /= np.maximum(np.linalg.norm(proteins, axis=1, keepdims=True), 1e-12)
    ligands = ligands[:, :256]
    ligands /= np.maximum(np.linalg.norm(ligands, axis=1, keepdims=True), 1e-12)

    output_rows: list[dict[str, str]] = []
    missing = 0
    for row in true_rows:
        protein_index = protein_to_index.get(row["protein_id"])
        ligand_index_value = smiles_to_index.get(row["canonical_smiles"])
        if protein_index is None or ligand_index_value is None:
            cosine = ""
            missing += 1
        else:
            cosine = f"{float(np.dot(proteins[protein_index], ligands[ligand_index_value])):.8f}"
        output_rows.append({**row, "cosine": cosine})

    write_tsv(
        output_path,
        [
            "pdb_id",
            "receptor_chain",
            "uniprot_id",
            "protein_id",
            "ligand_id",
            "canonical_smiles",
            "cosine",
        ],
        output_rows,
    )
    return {"interactions": len(output_rows), "missing_embeddings": missing}


def filter_species_output(
    input_path: Path,
    output_path: Path,
    uniprots: set[str],
) -> dict[str, int]:
    rows: list[dict[str, str]] = []
    with input_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fieldnames = reader.fieldnames or []
        for row in reader:
            if row["uniprot_id"] in uniprots:
                rows.append(row)
    write_tsv(output_path, fieldnames, rows)
    return {
        "interactions": len(rows),
        "proteins": len({row["protein_id"] for row in rows}),
        "ligands": len({row["ligand_id"] for row in rows}),
        "scored": sum(bool(row["cosine"]) for row in rows),
    }


def parse_residue_numbers(text: str) -> set[int]:
    return {int(value) for value in re.findall(r"\d+", text)}


def load_binding_sites(annotation_path: Path) -> dict[tuple[str, str, str], str]:
    binding_sites: dict[tuple[str, str, str], str] = {}
    with gzip.open(annotation_path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            key = (parts[0].strip().lower(), parts[1].strip(), parts[4].strip())
            binding_sites.setdefault(key, parts[7].strip())
    return binding_sites


def fetch_sifts_mapping(
    pdb_id: str,
    cache_dir: Path,
    timeout: int,
    retries: int,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{pdb_id.lower()}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = SIFTS_API.format(pdb_id=pdb_id.lower())
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = Request(url, headers={"User-Agent": "AI4DRUGS-BioLiP-SIFTS/1.0"})
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
            cache_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            return payload
        except Exception as exc:
            last_error = exc
            if isinstance(exc, HTTPError) and exc.code in (404, 410):
                break
            time.sleep(2**attempt)
    print(f"SIFTS failed for {pdb_id}: {last_error}", file=sys.stderr)
    return {}


def choose_single_accession(
    multi_ids: list[str],
    pdb_id: str,
    receptor_chain: str,
    binding_site: str,
    mapping: dict,
) -> str | None:
    residue_numbers = parse_residue_numbers(binding_site)
    if not residue_numbers:
        return None

    uniprot = mapping.get(pdb_id.lower(), {}).get("UniProt", {})
    candidates: list[str] = []
    for accession in multi_ids:
        entry = uniprot.get(accession)
        if not entry:
            continue
        for segment in entry.get("mappings", []):
            if segment.get("chain_id") != receptor_chain and segment.get("struct_asym_id") != receptor_chain:
                continue
            start = (segment.get("start") or {}).get("residue_number")
            end = (segment.get("end") or {}).get("residue_number")
            if start is None:
                start = (segment.get("start") or {}).get("author_residue_number")
            if end is None:
                end = (segment.get("end") or {}).get("author_residue_number")
            try:
                start = int(start)
                end = int(end)
            except (TypeError, ValueError):
                continue
            if any(start <= residue_number <= end for residue_number in residue_numbers):
                candidates.append(accession)
                break

    if len(candidates) == 1:
        return candidates[0]
    return None


def append_embeddings(global_results: Path, new_results: Path) -> dict[str, int]:
    global_emb_dir = global_results / "embeddings"
    new_emb_dir = new_results / "embeddings"
    global_names_path = global_emb_dir / "protein_names.txt"
    global_emb_path = global_emb_dir / "protein_embeddings.npy"
    new_names_path = new_emb_dir / "protein_names.txt"
    new_emb_path = new_emb_dir / "protein_embeddings.npy"

    global_names = read_text_lines(global_names_path)
    existing = set(global_names)
    new_names = [name for name in read_text_lines(new_names_path) if name not in existing]
    if not new_names:
        return {"added": 0}

    global_embeddings = np.load(global_emb_path).astype(np.float32, copy=False)
    new_embeddings = np.load(new_emb_path).astype(np.float32, copy=False)
    new_name_to_index = {name: index for index, name in enumerate(read_text_lines(new_names_path))}
    new_indices = [new_name_to_index[name] for name in new_names]
    merged = np.concatenate([global_embeddings, new_embeddings[new_indices]], axis=0)
    write_text_lines(global_names_path, global_names + new_names)
    np.save(global_emb_path, merged)

    global_pocket_names = read_text_lines(global_emb_dir / "pocket_names.txt")
    new_pocket_names = read_text_lines(new_emb_dir / "pocket_names.txt")
    if new_pocket_names:
        global_pocket_emb_path = global_emb_dir / "pocket_embeddings.npy"
        new_pocket_emb_path = new_emb_dir / "pocket_embeddings.npy"
        if global_pocket_emb_path.is_file() and new_pocket_emb_path.is_file():
            global_pocket_emb = np.load(global_pocket_emb_path).astype(np.float32, copy=False)
            new_pocket_emb = np.load(new_pocket_emb_path).astype(np.float32, copy=False)
            merged_pocket = np.concatenate([global_pocket_emb, new_pocket_emb], axis=0)
            write_text_lines(global_emb_dir / "pocket_names.txt", global_pocket_names + new_pocket_names)
            np.save(global_pocket_emb_path, merged_pocket)

    return {"added": len(new_names)}


def run_second_pass(args: argparse.Namespace) -> int:
    data_dir = args.data_dir.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    af_dir = args.af_dir.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    python = args.python.expanduser()
    work_info = work_dir / "info"
    second_root = work_dir / "second_pass"
    second_root.mkdir(parents=True, exist_ok=True)
    cache_dir = second_root / "sifts_cache"

    annotation_path, _ = ensure_biolip_files(data_dir, False)
    interaction_path = work_info / "true_interactions.tsv"
    ligand_audit_path = work_info / "ligand_filter_audit.tsv"
    protein_names_path = results_dir / "embeddings" / "protein_names.txt"
    if not interaction_path.is_file() or not ligand_audit_path.is_file() or not protein_names_path.is_file():
        raise SystemExit("First-pass outputs are incomplete; run the first pass first")

    with ligand_audit_path.open(encoding="utf-8", newline="") as handle:
        ligand_audit = list(csv.DictReader(handle, delimiter="\t"))
    passing_ligands = {row["ligand_id"] for row in ligand_audit if row["status"] == "pass"}
    binding_sites = load_binding_sites(annotation_path)

    with interaction_path.open(encoding="utf-8", newline="") as handle:
        base_rows = list(csv.DictReader(handle, delimiter="\t"))

    unresolved: list[dict[str, str]] = []
    multi_pdbs: set[str] = set()
    for row in base_rows:
        uniprot = row["uniprot_id"]
        if "," in uniprot or ";" in uniprot:
            multi_pdbs.add(row["pdb_id"].lower())

    # Build SIFTS mappings concurrently before resolving rows.
    sifts_mappings: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.sifts_workers) as executor:
        futures = {
            executor.submit(fetch_sifts_mapping, pdb_id, cache_dir, args.timeout, args.retries): pdb_id
            for pdb_id in sorted(multi_pdbs)
        }
        for future in as_completed(futures):
            pdb_id = futures[future]
            sifts_mappings[pdb_id] = future.result()

    final_rows = []
    resolved_count = 0
    skipped_count = 0
    for row in base_rows:
        uniprot = row["uniprot_id"]
        if "," not in uniprot and ";" not in uniprot:
            final_rows.append(row)
            continue
        pdb_id = row["pdb_id"].lower()
        multi_ids = [value for value in uniprot.replace(";", ",").split(",") if value]
        binding_site = binding_sites.get((pdb_id, row["receptor_chain"], row["ligand_id"]), "")
        if not binding_site:
            unresolved.append({**row, "reason": "no_binding_site"})
            skipped_count += 1
            continue
        accession = choose_single_accession(
            multi_ids,
            pdb_id,
            row["receptor_chain"],
            binding_site,
            sifts_mappings.get(pdb_id, {}),
        )
        if accession is None:
            unresolved.append({**row, "reason": "no_single_sifts_segment"})
            skipped_count += 1
            continue
        final_rows.append(
            {
                **row,
                "uniprot_id": accession,
                "protein_id": f"AF-{accession}",
            }
        )
        resolved_count += 1

    write_tsv(
        second_root / "unresolved_interactions.tsv",
        list(unresolved[0].keys()) if unresolved else ["pdb_id", "receptor_chain", "uniprot_id", "protein_id", "ligand_id", "canonical_smiles", "reason"],
        unresolved,
    )
    final_interaction_path = second_root / "true_interactions_final.tsv"
    write_tsv(
        final_interaction_path,
        ["pdb_id", "receptor_chain", "uniprot_id", "protein_id", "ligand_id", "canonical_smiles"],
        final_rows,
    )

    retry_ids = []
    failures_path = work_info / "alphafold_download_failures.tsv"
    if failures_path.is_file():
        with failures_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if "429" in row.get("error", "") and "," not in row["protein_id"] and ";" not in row["protein_id"]:
                    retry_ids.append(row["protein_id"])
    retry_ids = sorted(set(retry_ids))
    retry_counts = {}
    if retry_ids:
        print(f"Retrying {len(retry_ids):,} HTTP 429 proteins with {args.retry_workers} workers")
        retry_counts = download_alphafold_structures(
            retry_ids,
            af_dir,
            args.retry_workers,
            args.timeout,
            args.retries,
            second_root / "retry_429_failures.tsv",
        )
        print(f"429 retry: {retry_counts}")

    global_names = set(read_text_lines(results_dir / "embeddings" / "protein_names.txt"))
    final_proteins = sorted({row["protein_id"] for row in final_rows})
    new_proteins = [protein_id for protein_id in final_proteins if protein_id not in global_names]
    if new_proteins:
        download_alphafold_structures(
            new_proteins,
            af_dir,
            args.retry_workers,
            args.timeout,
            args.retries,
            second_root / "new_protein_failures.tsv",
        )

    present_new = [protein_id for protein_id in new_proteins if (af_dir / f"{protein_id}.pdb").is_file()]
    if present_new:
        second_work = second_root / "embedding"
        second_results = results_dir / "second_pass"
        write_text_lines(second_work / "info" / "protein_ids.txt", present_new)
        write_text_lines(second_work / "info" / "smiles.txt", read_text_lines(work_info / "smiles.txt"))
        run_conlgude_embedding(
            python,
            second_work,
            af_dir,
            second_results,
            False,
            args.embed_workers,
            args.batch_size,
            args.device,
            False,
            True,
            args.shard_size,
            args.protein_workers,
        )
        append_counts = append_embeddings(results_dir, second_results)
        print(f"Appended second-pass proteins: {append_counts}")

    final_cos_path = work_info / "true_interaction_cosines_final.tsv"
    cosine_counts = compute_true_pair_cosines(final_rows, results_dir, work_dir, final_cos_path)
    species_counts = {}
    if args.species or args.species_uniprots:
        if args.species == "ecoli":
            species_path = ECOLI_UNIPROTS
            label = "ecoli"
        else:
            species_path = args.species_uniprots.expanduser().resolve() if args.species_uniprots else None
            label = species_path.stem if species_path else "species"
        if species_path and species_path.is_file():
            species_counts = filter_species_output(
                final_cos_path,
                work_info / f"true_interaction_cosines_{label}_final.tsv",
                set(read_text_lines(species_path)),
            )

    report = {
        "first_pass_rows": len(base_rows),
        "final_rows": len(final_rows),
        "multi_resolved": resolved_count,
        "multi_skipped": skipped_count,
        "retry_429": retry_counts,
        "new_proteins": len(new_proteins),
        "new_proteins_embedded": len(present_new),
        "cosine_scoring": cosine_counts,
        "species": species_counts,
    }
    (second_root / "second_pass_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embed full BioLiP proteins and ligands with ConGLUDe and score true interactions.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--af-dir", type=Path, default=DEFAULT_AF_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--python", type=Path, default=NVME_PYTHON)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--embed-workers", type=int, default=8)
    parser.add_argument("--protein-workers", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=500)
    parser.add_argument("--sifts-workers", type=int, default=4)
    parser.add_argument("--retry-workers", type=int, default=2)
    parser.add_argument("--second-pass", action="store_true", help="Resolve multi-UniProt rows, retry 429s, and merge final scores.")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit-proteins", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-af-download", action="store_true")
    parser.add_argument("--skip-protein-embed", action="store_true")
    parser.add_argument("--skip-ligand-embed", action="store_true")
    parser.add_argument("--skip-cosine", action="store_true")
    parser.add_argument("--species", choices=["ecoli"], default=None, help="Write a built-in species subset.")
    parser.add_argument("--species-uniprots", type=Path, default=None, help="UniProt list for a custom species subset.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    work_dir = args.work_dir.expanduser().resolve()
    af_dir = args.af_dir.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    python = args.python.expanduser()

    if not python.is_file():
        raise SystemExit(f"Python interpreter not found: {python}")
    if CONGLUDE_DIR not in work_dir.parents:
        raise SystemExit(f"work-dir must be inside {CONGLUDE_DIR}: {work_dir}")
    if CONGLUDE_DIR not in af_dir.parents:
        raise SystemExit(f"af-dir must be inside {CONGLUDE_DIR}: {af_dir}")
    if args.shard_size < 1:
        raise SystemExit("--shard-size must be positive")
    if args.protein_workers < 1:
        raise SystemExit("--protein-workers must be positive")
    if args.sifts_workers < 1 or args.retry_workers < 1:
        raise SystemExit("--sifts-workers and --retry-workers must be positive")

    if args.second_pass:
        return run_second_pass(args)

    annotation_path, ligand_summary_path = ensure_biolip_files(data_dir, args.dry_run)
    invalid_ids = read_invalid_ligands()
    print(f"Loading ligand summary: {ligand_summary_path}")
    ligand_summary = load_ligand_summary(ligand_summary_path)

    print(f"Loading BioLiP interactions: {annotation_path}")
    true_rows, ligand_audit = load_biolip_interactions(annotation_path, ligand_summary, invalid_ids)

    if args.limit_proteins:
        allowed = set(unique_proteins(true_rows)[: args.limit_proteins])
        true_rows = [row for row in true_rows if row["protein_id"] in allowed]

    proteins = unique_proteins(true_rows)
    passing_ligands = sorted(
        {row["ligand_id"] for row in true_rows if ligand_audit[row["ligand_id"]]["status"] == "pass"}
    )
    canonical_smiles = sorted({ligand_audit[ligand_id]["canonical_smiles"] for ligand_id in passing_ligands})

    print(f"True interaction rows: {len(true_rows):,}")
    print(f"Unique proteins: {len(proteins):,}")
    print(f"Passing ligand IDs: {len(passing_ligands):,}")
    print(f"Unique canonical SMILES: {len(canonical_smiles):,}")
    reasons = Counter(row["reason"] for row in ligand_audit.values())
    print(
        "Ligand filter: "
        f"pass={reasons.get('pass', 0):,}, "
        f"fail={sum(value for key, value in reasons.items() if key != 'pass'):,}"
    )
    print(f"Ligand filter reasons: {dict(sorted(reasons.items()))}")

    if args.dry_run:
        return 0

    work_info = work_dir / "info"
    work_info.mkdir(parents=True, exist_ok=True)
    af_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = [ligand_audit[key] for key in sorted(ligand_audit)]
    write_tsv(
        work_info / "ligand_filter_audit.tsv",
        ["ligand_id", "status", "reason", "canonical_smiles", "source_smiles", "heavy_atoms"],
        audit_rows,
    )
    write_tsv(
        work_info / "true_interactions.tsv",
        ["pdb_id", "receptor_chain", "uniprot_id", "protein_id", "ligand_id", "canonical_smiles"],
        true_rows,
    )

    af_counts: dict[str, int] = {}
    if not args.skip_af_download:
        af_counts = download_alphafold_structures(
            proteins,
            af_dir,
            args.workers,
            args.timeout,
            args.retries,
            work_info / "alphafold_download_failures.tsv",
        )
        print(f"AlphaFold download counts: {af_counts}")

    present_proteins = [protein_id for protein_id in proteins if (af_dir / f"{protein_id}.pdb").is_file()]
    missing_proteins = sorted(set(proteins) - set(present_proteins))
    (work_info / "protein_ids.txt").write_text("\n".join(present_proteins) + "\n", encoding="utf-8")
    (work_info / "smiles.txt").write_text("\n".join(canonical_smiles) + "\n", encoding="utf-8")
    with (work_info / "ligand_id_to_smiles.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["ligand_id", "canonical_smiles"])
        for ligand_id in passing_ligands:
            writer.writerow([ligand_id, ligand_audit[ligand_id]["canonical_smiles"]])
    if missing_proteins:
        (work_info / "missing_alphafold_proteins.txt").write_text(
            "\n".join(missing_proteins) + "\n", encoding="utf-8"
        )

    run_conlgude_embedding(
        python,
        work_dir,
        af_dir,
        results_dir,
        args.overwrite,
        args.embed_workers,
        args.batch_size,
        args.device,
        args.skip_protein_embed,
        args.skip_ligand_embed,
        args.shard_size,
        args.protein_workers,
    )

    cosine_counts: dict[str, int] = {}
    if not args.skip_cosine:
        cosine_counts = compute_true_pair_cosines(
            true_rows,
            results_dir,
            work_dir,
            work_info / "true_interaction_cosines.tsv",
        )
        print(f"Cosine scoring: {cosine_counts}")

    species_counts: dict[str, int] = {}
    if args.species or args.species_uniprots:
        if args.skip_cosine:
            raise SystemExit("--species filtering requires cosine output")
        if args.species and args.species_uniprots:
            raise SystemExit("Use either --species or --species-uniprots, not both")
        if args.species == "ecoli":
            species_path = ECOLI_UNIPROTS
            species_label = "ecoli"
        else:
            if args.species_uniprots is None:
                raise SystemExit("--species-uniprots is required for a custom species")
            species_path = args.species_uniprots.expanduser().resolve()
            species_label = species_path.stem
        if not species_path.is_file():
            raise SystemExit(f"Species UniProt list not found: {species_path}")
        species_counts = filter_species_output(
            work_info / "true_interaction_cosines.tsv",
            work_info / f"true_interaction_cosines_{species_label}.tsv",
            set(read_text_lines(species_path)),
        )
        print(f"Species subset {species_label}: {species_counts}")

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": "BioLiP full annotation",
        "data_dir": str(data_dir),
        "work_dir": str(work_dir),
        "af_dir": str(af_dir),
        "results_dir": str(results_dir),
        "true_interaction_rows": len(true_rows),
        "unique_proteins": len(proteins),
        "passing_ligand_ids": len(passing_ligands),
        "unique_canonical_smiles": len(canonical_smiles),
        "missing_proteins": len(missing_proteins),
        "alphafold_download": af_counts,
        "cosine_scoring": cosine_counts,
        "species_filter": species_counts,
        "rules": [
            "valid RDKit molecule and largest organic fragment",
            "exclude dna/rna/peptide",
            "exclude invalid additives and inorganic ligands",
            ">=4 heavy atoms",
            "<=5 components",
            "deduplicate by canonical isomeric SMILES",
        ],
    }
    (work_info / "embed_biolip_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
