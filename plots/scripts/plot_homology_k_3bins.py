#!/usr/bin/env python3
"""Plot NEF cutoff k across three qTM structural-homology tertiles."""

from __future__ import annotations

import csv
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "calculations_and_structural_homology"))
import biolip_nef as bn

EVAL_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "eval_no_training_ligands"
CACHE_PATH = EVAL_DIR / "biolip_eval_nef_cache.h5"
HOMOLOGY_PATH = (
    ROOT
    / "data"
    / "biolip"
    / "screening_library_cosine_similarities"
    / "structural_homology"
    / "biolip_training_homology_per_protein.tsv"
)
ECOLI_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"
TER_BOUNDS = (0.57463333, 0.8657)
OUTPUT_DIR = ROOT / "plots" / "plots"
OUTPUT_PNG = OUTPUT_DIR / "homology_k_3bins.png"
OUTPUT_TSV = OUTPUT_DIR / "homology_k_3bins.tsv"


def find_k(rank_lists: list[list[int]]) -> tuple[int, float, float]:
    low = 1
    high = max(max(ranks) for ranks in rank_lists)
    active_counts = np.fromiter((len(ranks) for ranks in rank_lists), dtype=np.int64, count=len(rank_lists))
    while low < high:
        middle = (low + high) // 2
        hits = np.fromiter(
            (int(np.searchsorted(ranks, middle, side="right")) for ranks in rank_lists),
            dtype=np.int64,
            count=len(rank_lists),
        )
        nef = hits / np.minimum(active_counts, middle)
        if float(nef.mean()) * middle >= 1.0:
            high = middle
        else:
            low = middle + 1
    hits = np.fromiter(
        (int(np.searchsorted(ranks, low, side="right")) for ranks in rank_lists),
        dtype=np.int64,
        count=len(rank_lists),
    )
    nef = hits / np.minimum(active_counts, low)
    return low, float(nef.mean()), float(hits.mean())


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = bn.load_cache(CACHE_PATH)
    rank_lists_by_protein: dict[str, list[int]] = {}
    for i, protein_id in enumerate(cache.protein_ids):
        if int(cache.active_count[i]) <= 0:
            continue
        start = int(cache.active_offsets[i])
        end = int(cache.active_offsets[i + 1])
        rank_lists_by_protein[protein_id] = sorted(int(rank) for rank in cache.active_ranks[start:end])

    homology: dict[str, float] = {}
    with HOMOLOGY_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            try:
                homology[row["protein_id"]] = float(row["max_qtmscore"])
            except (KeyError, TypeError, ValueError):
                homology[row["protein_id"]] = 0.0

    ecoli_ids: set[str] = set()
    with ECOLI_TRUTH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row.get("protein_id"):
                ecoli_ids.add(row["protein_id"])

    bin_defs = [
        ("Low\nqTM < 0.575", -np.inf, TER_BOUNDS[0]),
        ("Medium\nqTM 0.575–0.866", TER_BOUNDS[0], TER_BOUNDS[1]),
        ("High\nqTM > 0.866", TER_BOUNDS[1], np.inf),
    ]
    series = [
        ("Held-out BioLiP", "#4c78a8", list(rank_lists_by_protein)),
        ("E. coli held-out", "#f58518", [pid for pid in rank_lists_by_protein if pid in ecoli_ids]),
    ]

    records: list[dict[str, object]] = []
    for group_name, color, protein_ids in series:
        for bin_name, low, high in bin_defs:
            selected = [
                pid
                for pid in protein_ids
                if low <= homology.get(pid, 0.0) < high
            ]
            rank_lists = [rank_lists_by_protein[pid] for pid in selected]
            k, mean_nef, mean_hits = find_k(rank_lists)
            records.append(
                {
                    "group": group_name,
                    "color": color,
                    "bin": bin_name,
                    "n_proteins": len(selected),
                    "k": k,
                    "mean_nef": mean_nef,
                    "mean_hits": mean_hits,
                }
            )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    x = np.arange(len(bin_defs))
    width = 0.36
    for series_index, (group_name, color, _ids) in enumerate(series):
        group_records = [r for r in records if r["group"] == group_name]
        positions = x + (series_index - 0.5) * width
        values = [int(r["k"]) for r in group_records]
        ax.bar(
            positions,
            values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            label=f"{group_name} (n={sum(int(r['n_proteins']) for r in group_records):,})",
        )
        for position, record in zip(positions, group_records):
            ax.text(
                position,
                int(record["k"]) + 0.7,
                f"k={record['k']}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=color,
            )
            ax.text(
                position,
                max(int(record["k"]) * 0.5, 1.0),
                f"n={int(record['n_proteins']):,}",
                ha="center",
                va="center",
                fontsize=9,
                color="white",
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _, _ in bin_defs], fontsize=10)
    ax.set_ylabel("Cutoff k for mean NEF(k) × k = 1", fontsize=11)
    ax.set_xlabel("Training-set structural homology (max qTM tertile)", fontsize=11)
    ax.set_title("NEF cutoff k across structural-homology tertiles", fontsize=13)
    ax.set_ylim(0, max(int(r["k"]) for r in records) * 1.22)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=9, frameon=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=220)
    plt.close(fig)

    with OUTPUT_TSV.open("w", encoding="utf-8", newline="") as handle:
        fields = ["group", "bin", "n_proteins", "k", "mean_nef", "mean_hits"]
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "group": record["group"],
                    "bin": str(record["bin"]).replace("\n", " "),
                    "n_proteins": record["n_proteins"],
                    "k": record["k"],
                    "mean_nef": record["mean_nef"],
                    "mean_hits": record["mean_hits"],
                }
            )
    print(f"saved plot: {OUTPUT_PNG}")
    print(f"saved summary: {OUTPUT_TSV}")
    for record in records:
        print(record["group"], record["bin"].replace("\n", " "), record["n_proteins"], record["k"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
