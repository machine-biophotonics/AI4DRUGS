#!/usr/bin/env python3
"""Render E. coli DacB and its best, median, and lowest qTM structural matches as PNG cards."""

from __future__ import annotations

import csv
import gzip
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/media/student/Data_HDD_12-TB/AI4DRUGS")
QUERY_PDB = ROOT / "conglude" / "data" / "alphafold_biolip" / "AF-P24228.pdb"
PDB_DIR = ROOT / "conglude" / "data" / "pdb_files"
FOLDSEEK_HITS = (
    ROOT
    / "data"
    / "biolip"
    / "screening_library_cosine_similarities"
    / "structural_homology"
    / "foldseek_hits.tsv.gz"
)
OUT_DIR = ROOT / "plots" / "plots" / "homology_proteins"
RAW_DIR = Path("/tmp/opencode/ecoli_homology_vmd")
SCENE_DIR = RAW_DIR / "scenes"
VMD = shutil.which("vmd") or "/usr/local/bin/vmd"
XVFB_RUN = shutil.which("xvfb-run") or "/usr/bin/xvfb-run"
TACHYON = "/usr/local/lib/vmd/tachyon_LINUXAMD64"
RAW_WIDTH = 1600
RAW_HEIGHT = 1600
DEFAULT_ZOOM = 0.60

QUERY_ID = "AF-P24228"
TARGET_SPECS = [
    {
        "key": "best",
        "role": "best",
        "target": "3ZVW",
        "badge": "BEST MATCH",
        "short_name": "Penicillin-binding protein",
        "rank_label": "best qTM match",
        "accent": "#178f80",
        "color": (0.082, 0.604, 0.549),
    },
    {
        "key": "mid",
        "role": "mid",
        "target": "4S2I",
        "badge": "MID MATCH",
        "short_name": "CTX-M-15 β-lactamase",
        "rank_label": "median qTM match",
        "accent": "#d97706",
        "color": (0.951, 0.525, 0.055),
    },
    {
        "key": "least",
        "role": "least",
        "target": "6GE7",
        "badge": "LEAST MATCH",
        "short_name": "Fatty-acid-binding protein",
        "rank_label": "lowest qTM match",
        "accent": "#b45366",
        "color": (0.780, 0.340, 0.420),
    },
]

QUERY_ACCENT = "#315b8a"


def query_residue_count(path: Path) -> int:
    residues: set[tuple[str, str, str]] = set()
    with path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.startswith("ATOM"):
                residues.add((line[21], line[22:26], line[26]))
    return len(residues)


def load_foldseek_hits() -> tuple[dict[str, dict], dict[str, int], int]:
    rows: list[dict] = []
    with gzip.open(FOLDSEEK_HITS, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["query"] == QUERY_ID:
                rows.append(row)
    rows.sort(key=lambda row: float(row["qtmscore"]), reverse=True)
    by_target = {row["target"]: row for row in rows}
    ranks = {row["target"]: index + 1 for index, row in enumerate(rows)}
    return by_target, ranks, len(rows)


def build_specs() -> tuple[list[dict], list[dict]]:
    by_target, ranks, total_hits = load_foldseek_hits()
    residue_count = query_residue_count(QUERY_PDB)
    specs: list[dict] = [
        {
            "key": "query",
            "role": "query",
            "file_name": "01_ecoli_query_DacB_AF-P24228.png",
            "png_path": QUERY_PDB,
            "scene_path": SCENE_DIR / "query.dat",
            "raw_path": RAW_DIR / "query.png",
            "badge": "E. COLI QUERY",
            "title": "DacB (P24228)",
            "subtitle": "D-alanyl-D-alanine carboxypeptidase · E. coli K-12",
            "accent": QUERY_ACCENT,
            "mode": "plddt",
            "zoom": 0.48,
            "metrics": [
                ("ORGANISM", "E. coli K-12"),
                ("RESIDUES", str(residue_count)),
                ("MODEL", "AlphaFold2"),
            ],
            "metric_value_size": 17.0,
            "footer": (
                "AlphaFold2 model · colored by pLDDT confidence: "
                "dark blue >90 · cyan >70 · yellow >50 · orange ≤50"
            ),
            "manifest": {
                "role": "query",
                "protein_id": QUERY_ID,
                "structure_id": QUERY_ID,
                "description": "E. coli DacB query",
                "qtm": "",
                "ttm": "",
                "alntmscore": "",
                "sequence_identity": "",
                "aligned_residues": "",
                "query_coverage": "",
                "target_coverage": "",
                "hit_rank": "",
                "total_hits": "",
            },
        }
    ]
    manifest_rows: list[dict] = []

    for target_spec in TARGET_SPECS:
        target = target_spec["target"]
        hit = by_target[target]
        qtm = float(hit["qtmscore"])
        ttm = float(hit["ttmscore"])
        alntm = float(hit["alntmscore"])
        fident = float(hit["fident"])
        alnlen = int(float(hit["alnlen"]))
        qcov = float(hit["qcov"])
        tcov = float(hit["tcov"])
        rank = ranks[target]
        png_path = PDB_DIR / f"{target}.pdb"
        specs.append(
            {
                "key": target_spec["key"],
                "role": target_spec["role"],
                "file_name": (
                    f"{'02' if target_spec['key'] == 'best' else '03' if target_spec['key'] == 'mid' else '04'}"
                    f"_{target_spec['key']}_match_{target}_qTM{qtm:.3f}.png"
                ),
                "png_path": png_path,
                "scene_path": SCENE_DIR / f"{target_spec['key']}.dat",
                "raw_path": RAW_DIR / f"{target_spec['key']}.png",
                "badge": target_spec["badge"],
                "title": f"PDB {target}",
                "subtitle": (
                    f"{target_spec['short_name']} · {target_spec['rank_label']} "
                    f"(rank {rank}/{total_hits})"
                ),
                "accent": target_spec["accent"],
                "mode": "solid",
                "zoom": DEFAULT_ZOOM,
                "color": target_spec["color"],
                "metrics": [
                    ("qTM", f"{qtm:.3f}"),
                    ("tTM", f"{ttm:.3f}"),
                    ("SEQUENCE ID", f"{fident * 100:.1f}%"),
                ],
                "metric_value_size": 21.0,
                "footer": (
                    f"Foldseek TMalign global · {alnlen} aligned residues · "
                    f"query coverage {qcov * 100:.1f}% · target coverage {tcov * 100:.1f}%"
                ),
                "manifest": {
                    "role": target_spec["role"],
                    "protein_id": QUERY_ID,
                    "structure_id": target,
                    "description": target_spec["short_name"],
                    "qtm": f"{qtm:.6f}",
                    "ttm": f"{ttm:.6f}",
                    "alntmscore": f"{alntm:.6f}",
                    "sequence_identity": f"{fident:.6f}",
                    "aligned_residues": str(alnlen),
                    "query_coverage": f"{qcov:.6f}",
                    "target_coverage": f"{tcov:.6f}",
                    "hit_rank": str(rank),
                    "total_hits": str(total_hits),
                },
            }
        )
    for spec in specs:
        row = {"file": spec["file_name"]}
        row.update(spec["manifest"])
        manifest_rows.append(row)
    return specs, manifest_rows


def write_vmd_script(specs: list[dict], script_path: Path) -> None:
    lines: list[str] = []
    for spec in specs:
        lines.append(f"mol new {{{spec['png_path']}}} type pdb")
        lines.append("mol delrep 0 top")
        if spec["mode"] == "plddt":
            plddt_colors = [
                (20, (0.060, 0.360, 0.860), "chain A and protein and beta > 90"),
                (21, (0.350, 0.780, 0.960), "chain A and protein and beta > 70 and beta <= 90"),
                (22, (1.000, 0.850, 0.150), "chain A and protein and beta > 50 and beta <= 70"),
                (23, (1.000, 0.480, 0.250), "chain A and protein and beta <= 50"),
            ]
            for color_id, rgb, selection in plddt_colors:
                lines.append(
                    f"color change rgb {color_id} {rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f}"
                )
                lines.append("mol representation NewCartoon 0.30 10 4.1 0")
                lines.append("mol material AOChalky")
                lines.append(f"mol color ColorID {color_id}")
                lines.append(f"mol selection {{{selection}}}")
                lines.append("mol addrep top")
        else:
            r, g, b = spec["color"]
            lines.append(f"color change rgb 30 {r:.4f} {g:.4f} {b:.4f}")
            lines.append("mol representation NewCartoon 0.30 10 4.1 0")
            lines.append("mol material AOChalky")
            lines.append("mol color ColorID 30")
            lines.append("mol selection {chain A and protein}")
            lines.append("mol addrep top")
        lines.extend(
            [
                "axes location off",
                "display projection Orthographic",
                "display depthcue off",
                "color Display Background white",
                f"render Tachyon {{{spec['scene_path']}}}",
                "mol delete all",
            ]
        )
    lines.append("quit")
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_with_vmd(specs: list[dict]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    script_path = RAW_DIR / "render_homology_batch.tcl"
    write_vmd_script(specs, script_path)
    result = subprocess.run(
        [XVFB_RUN, "-a", VMD, "-dispdev", "text", "-e", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"VMD rendering failed:\n{result.stdout}\n{result.stderr}")
    for spec in specs:
        if not spec["scene_path"].is_file():
            raise RuntimeError(f"missing VMD scene: {spec['scene_path']}")
        scene_text = spec["scene_path"].read_text(encoding="utf-8")
        scene_text = re.sub(
            r"Resolution \d+ \d+",
            f"Resolution {RAW_WIDTH} {RAW_HEIGHT}",
            scene_text,
            count=1,
        )
        scene_text = re.sub(r"Zoom [0-9.]+", f"Zoom {spec.get('zoom', DEFAULT_ZOOM)}", scene_text, count=1)
        patched_scene = SCENE_DIR / f"{spec['key']}_render.dat"
        patched_scene.write_text(scene_text, encoding="utf-8")
        tga_path = RAW_DIR / f"{spec['key']}.tga"
        render_result = subprocess.run(
            [
                TACHYON,
                "-aasamples",
                "16",
                "-fullshade",
                "-res",
                str(RAW_WIDTH),
                str(RAW_HEIGHT),
                "-format",
                "TGA",
                "-o",
                str(tga_path),
                str(patched_scene),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if render_result.returncode != 0:
            raise RuntimeError(
                f"Tachyon rendering failed for {spec['key']}:\n"
                f"{render_result.stdout}\n{render_result.stderr}"
            )
        Image.open(tga_path).convert("RGB").save(spec["raw_path"])


def save_simple_diagram(spec: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    image = Image.open(spec["raw_path"]).convert("RGB")
    pixels = np.asarray(image)
    foreground = np.any(pixels < 248, axis=2)
    y_coords, x_coords = np.where(foreground)
    if len(x_coords) > 0:
        padding = 55
        left = max(int(x_coords.min()) - padding, 0)
        top = max(int(y_coords.min()) - padding, 0)
        right = min(int(x_coords.max()) + padding + 1, image.width)
        bottom = min(int(y_coords.max()) + padding + 1, image.height)
        image = image.crop((left, top, right, bottom))
    canvas_width, canvas_height = 1600, 1200
    margin = 80
    max_width = canvas_width - 2 * margin
    max_height = canvas_height - 2 * margin
    scale = min(max_width / image.width, max_height / image.height)
    resample = getattr(Image, "Resampling", Image).LANCZOS
    resized = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        resample,
    )
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    canvas.paste(
        resized,
        ((canvas_width - resized.width) // 2, (canvas_height - resized.height) // 2),
    )
    canvas.save(OUT_DIR / spec["file_name"])


def main() -> int:
    specs, manifest_rows = build_specs()
    render_with_vmd(specs)
    for spec in specs:
        save_simple_diagram(spec)
    manifest_path = OUT_DIR / "homology_protein_manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)
    for spec in specs:
        print(f"saved {OUT_DIR / spec['file_name']}")
    print(f"saved {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
