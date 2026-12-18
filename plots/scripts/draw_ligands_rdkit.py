#!/usr/bin/env python3
"""Draw the known Frr ligand and five low-scoring non-ligands as separate PNGs."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "plots" / "plots"
TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"
MATRIX = ROOT / "data" / "coli screening library cosine similarities" / "ecoli_protein_ligand_similarities_float16.npy"
MATRIX_NAMES = ROOT / "data" / "coli screening library cosine similarities" / "protein_names.txt"
EVAL_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "eval_no_training_ligands"
EVAL_LIBRARY_INDEX = EVAL_DIR / "biolip_eval_library_index.tsv"
EVAL_LIBRARY_SMILES = EVAL_DIR / "biolip_eval_library_smiles.txt"
PROTEIN_ID = "P24228"


def draw_molecule(smiles: str, output_path: Path, legend: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(1000, 700)
    options = drawer.drawOptions()
    options.fixedBondLength = 38
    options.bondLineWidth = 2.2
    options.minFontSize = 18
    options.maxFontSize = 22
    options.padding = 0.10
    options.addStereoAnnotation = True
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, legend=legend)
    drawer.FinishDrawing()
    output_path.write_bytes(drawer.GetDrawingText())
    return True


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    active_smiles = ""
    active_ligand_id = "35P"
    active_cosine = None
    with TRUTH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("protein_id") == "AF-P24228" and row.get("ligand_id") == active_ligand_id:
                active_smiles = row["canonical_smiles"].strip()
                active_cosine = float(row["cosine"])
                break
    if active_cosine is None:
        raise RuntimeError("Could not find the known Frr ligand in the BioLiP truth table")

    protein_names = [line.strip() for line in MATRIX_NAMES.read_text(encoding="utf-8").splitlines() if line.strip()]
    protein_row = protein_names.index(PROTEIN_ID)
    keep_columns: list[int] = []
    with EVAL_LIBRARY_INDEX.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for original_index, _cleaned_index, _smiles in reader:
            keep_columns.append(int(original_index))
    keep_columns_array = np.asarray(keep_columns, dtype=np.int64)
    matrix = np.load(MATRIX, mmap_mode="r")
    raw_row = np.asarray(matrix[protein_row], dtype=np.float16)
    cleaned_scores = np.asarray(raw_row[keep_columns_array], dtype=np.float32)

    low_indices = np.flatnonzero(cleaned_scores <= np.quantile(cleaned_scores, 0.01))
    candidate_indices: list[int] = []
    step = max(1, len(low_indices) // 200)
    for position in range(0, len(low_indices), step):
        candidate_indices.append(int(low_indices[position]))
        if len(candidate_indices) >= 200:
            break

    selected: list[tuple[int, str, float]] = []
    selected_smiles: set[str] = set()
    wanted_positions = set(candidate_indices)
    with EVAL_LIBRARY_SMILES.open(encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            if line_index not in wanted_positions:
                continue
            smiles = line.rstrip("\n")
            if not smiles or smiles in selected_smiles or smiles == active_smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            heavy_atoms = mol.GetNumHeavyAtoms()
            if heavy_atoms < 12 or heavy_atoms > 35:
                continue
            if len(Chem.GetMolFrags(mol)) > 1:
                continue
            selected.append((line_index, smiles, float(cleaned_scores[line_index])))
            selected_smiles.add(smiles)
            if len(selected) == 5:
                break
    if len(selected) < 5:
        raise RuntimeError(f"Found only {len(selected)} suitable non-ligand candidates")

    manifest_rows: list[dict[str, object]] = []
    active_path = OUTPUT_DIR / "ligand_01_interacting_35P.png"
    draw_molecule(
        active_smiles,
        active_path,
        f"Known BioLiP DacB ligand 35P (cosine = {active_cosine:.3f})",
    )
    manifest_rows.append(
        {
            "file": active_path.name,
            "class": "interacting_known_BioLiP_ligand",
            "label": "35P",
            "smiles": active_smiles,
            "cleaned_library_index": "",
            "dacB_cosine": active_cosine,
        }
    )

    for rank, (cleaned_index, smiles, cosine) in enumerate(selected, 1):
        path = OUTPUT_DIR / f"ligand_{rank + 1:02d}_noninteracting.png"
        draw_molecule(
            smiles,
            path,
            f"Non-interacting library compound {rank} (cosine = {cosine:.3f})",
        )
        manifest_rows.append(
            {
                "file": path.name,
                "class": "noninteracting_low_cosine_library_compound",
                "label": f"noninteracting_{rank}",
                "smiles": smiles,
                "cleaned_library_index": cleaned_index,
                "dacB_cosine": cosine,
            }
        )

    manifest_path = OUTPUT_DIR / "ligand_manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"wrote {len(manifest_rows)} ligand PNGs to {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
