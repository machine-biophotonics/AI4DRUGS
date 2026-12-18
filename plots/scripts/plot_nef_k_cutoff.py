#!/usr/bin/env python3
"""Plot the clean BioLiP NEF cutoff k for held-out BioLiP and E. coli held-out."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "calculations_and_structural_homology"))
import biolip_nef as bn

EVAL_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "eval_no_training_ligands"
CACHE_PATH = EVAL_DIR / "biolip_eval_nef_cache.h5"
ECOLI_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"
OUTPUT_DIR = ROOT / "plots" / "plots"
OUTPUT_PNG = OUTPUT_DIR / "nef_k_cutoff_heldout_ecoli.png"
OUTPUT_SD_PNG = OUTPUT_DIR / "nef_k_cutoff_heldout_ecoli_sd.png"
OUTPUT_TSV = OUTPUT_DIR / "nef_k_cutoff_heldout_ecoli.tsv"


def rank_lists_for_group(cache: bn.NEFCache, allowed_ids: set[str] | None = None) -> list[list[int]]:
    output: list[list[int]] = []
    for i, protein_id in enumerate(cache.protein_ids):
        if allowed_ids is not None and protein_id not in allowed_ids:
            continue
        if int(cache.active_count[i]) <= 0:
            continue
        start = int(cache.active_offsets[i])
        end = int(cache.active_offsets[i + 1])
        output.append(sorted(int(rank) for rank in cache.active_ranks[start:end]))
    return output


def group_curve(rank_lists: list[list[int]], k_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_proteins = len(rank_lists)
    active_counts = np.fromiter((len(ranks) for ranks in rank_lists), dtype=np.int64, count=n_proteins)
    mean_nefs = np.empty(len(k_values), dtype=np.float64)
    mean_hits = np.empty(len(k_values), dtype=np.float64)
    f_values = np.empty(len(k_values), dtype=np.float64)
    std_nefs = np.empty(len(k_values), dtype=np.float64)
    for index, k in enumerate(k_values):
        k_int = int(k)
        hits = np.fromiter(
            (int(np.searchsorted(ranks, k_int, side="right")) for ranks in rank_lists),
            dtype=np.int64,
            count=n_proteins,
        )
        nef = hits / np.minimum(active_counts, k_int)
        mean_nefs[index] = float(nef.mean())
        mean_hits[index] = float(hits.mean())
        f_values[index] = mean_nefs[index] * k_int
        std_nefs[index] = float(nef.std(ddof=1))
    return mean_nefs, mean_hits, f_values, std_nefs


def find_cutoff_k(rank_lists: list[list[int]]) -> int:
    low = 1
    high = max(max(ranks) for ranks in rank_lists)
    while low < high:
        middle = (low + high) // 2
        n_proteins = len(rank_lists)
        active_counts = np.fromiter((len(ranks) for ranks in rank_lists), dtype=np.int64, count=n_proteins)
        hits = np.fromiter(
            (int(np.searchsorted(ranks, middle, side="right")) for ranks in rank_lists),
            dtype=np.int64,
            count=n_proteins,
        )
        nef = hits / np.minimum(active_counts, middle)
        if float(nef.mean()) * middle >= 1.0:
            high = middle
        else:
            low = middle + 1
    return low


def individual_nef_curves(rank_lists: list[list[int]], k_values: np.ndarray) -> np.ndarray:
    k_array = np.asarray(k_values, dtype=np.float64)
    curves = np.empty((len(rank_lists), len(k_array)), dtype=np.float32)
    for index, ranks in enumerate(rank_lists):
        rank_array = np.asarray(ranks, dtype=np.int64)
        hits = np.searchsorted(rank_array, k_array, side="right")
        curves[index] = hits / np.minimum(len(ranks), k_array)
    return curves


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = bn.load_cache(CACHE_PATH)
    ecoli_ids: set[str] = set()
    with ECOLI_TRUTH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            protein_id = row.get("protein_id", "").strip()
            if protein_id:
                ecoli_ids.add(protein_id)

    groups: list[tuple[str, list[list[int]], str]] = [
        ("Held-out BioLiP", rank_lists_for_group(cache), "#4c78a8"),
        (
            "E. coli held-out",
            rank_lists_for_group(cache, ecoli_ids),
            "#f58518",
        ),
    ]

    zoom_ks = np.arange(1, 101, dtype=np.int64)
    max_rank = max(max(ranks) for _, rank_lists, _ in groups for ranks in rank_lists)
    nef_ks = np.unique(np.rint(np.geomspace(1, max_rank, 360)).astype(np.int64))

    group_data: list[dict] = []
    for name, rank_lists, color in groups:
        k_cutoff = find_cutoff_k(rank_lists)
        mean_nefs_zoom, mean_hits_zoom, f_values_zoom, std_nefs_zoom = group_curve(rank_lists, zoom_ks)
        mean_nefs_full, mean_hits_full, f_values_full, std_nefs_full = group_curve(rank_lists, nef_ks)
        at_k = group_curve(rank_lists, np.array([k_cutoff]))
        group_data.append(
            {
                "name": name,
                "rank_lists": rank_lists,
                "color": color,
                "k": k_cutoff,
                "mean_nef_at_k": float(at_k[0][0]),
                "mean_hits_at_k": float(at_k[1][0]),
                "f_at_k": float(at_k[2][0]),
                "nef_std_at_k": float(at_k[3][0]),
                "zoom_ks": zoom_ks,
                "zoom_nef": mean_nefs_zoom,
                "zoom_f": f_values_zoom,
                "nef_ks": nef_ks,
                "full_nef": mean_nefs_full,
                "full_f": f_values_full,
                "full_nef_std": std_nefs_full,
            }
        )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10.0, 6.0))

    for item in group_data:
        ax.plot(
            item["nef_ks"],
            item["full_nef"],
            color=item["color"],
            linewidth=2.4,
            label=f"{item['name']} (n={len(item['rank_lists']):,}, k={item['k']}, NEF={item['mean_nef_at_k']:.4f})",
        )
        ax.axvline(item["k"], color=item["color"], linestyle=":", linewidth=1.1, alpha=0.8)
        ax.scatter(
            [item["k"]],
            [item["mean_nef_at_k"]],
            color=item["color"],
            s=65,
            zorder=5,
            edgecolor="white",
            linewidth=1.0,
        )

    ax.set_xscale("log")
    ax.set_xlim(1, 1_000_000)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Top-k cutoff per protein (log scale)", fontsize=11)
    ax.set_ylabel("Mean NEF(k)", fontsize=11)
    ax.set_title("Clean BioLiP evaluation", fontsize=13)
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=220)
    plt.close(fig)

    fig_sd, axes_sd = plt.subplots(1, 2, figsize=(14.0, 6.0), sharey=True)
    for ax_sd, item in zip(axes_sd, group_data):
        mean_values = np.asarray(item["full_nef"], dtype=float)
        std_values = np.asarray(item["full_nef_std"], dtype=float)
        lower = np.clip(mean_values - std_values, 0.0, 1.0)
        upper = np.clip(mean_values + std_values, 0.0, 1.0)
        ax_sd.fill_between(
            item["nef_ks"],
            lower,
            upper,
            color=item["color"],
            alpha=0.18,
            linewidth=0,
            zorder=1,
        )
        individual_curves = individual_nef_curves(item["rank_lists"], item["nef_ks"])
        segments = np.empty((individual_curves.shape[0], individual_curves.shape[1], 2), dtype=np.float32)
        segments[:, :, 0] = np.asarray(item["nef_ks"], dtype=np.float32)
        segments[:, :, 1] = individual_curves
        line_alpha = 0.055 if individual_curves.shape[0] > 1000 else 0.12
        ax_sd.add_collection(
            LineCollection(
                segments,
                colors=item["color"],
                linewidths=0.35,
                alpha=line_alpha,
                zorder=2,
                rasterized=True,
            )
        )
        ax_sd.plot(
            item["nef_ks"],
            mean_values,
            color=item["color"],
            linewidth=2.4,
            zorder=4,
        )
        ax_sd.axvline(item["k"], color=item["color"], linestyle=":", linewidth=1.1, alpha=0.8, zorder=3)
        ax_sd.scatter(
            [item["k"]],
            [item["mean_nef_at_k"]],
            color=item["color"],
            s=65,
            zorder=6,
            edgecolor="white",
            linewidth=1.0,
        )
        handles = [
            Line2D(
                [0],
                [0],
                color=item["color"],
                linewidth=2.4,
                label=f"Mean NEF (n={len(item['rank_lists']):,}, k={item['k']}, NEF={item['mean_nef_at_k']:.4f})",
            ),
            Patch(facecolor=item["color"], edgecolor="none", alpha=0.18, label="±1 SD"),
            Line2D(
                [0],
                [0],
                color=item["color"],
                linewidth=0.6,
                alpha=0.35,
                label=f"Individual proteins (n={len(item['rank_lists']):,})",
            ),
        ]
        ax_sd.set_xscale("log")
        ax_sd.set_xlim(1, 1_000_000)
        ax_sd.set_ylim(0, 1.0)
        ax_sd.set_xlabel("Top-k cutoff per protein (log scale)", fontsize=11)
        ax_sd.set_title(f"{item['name']} (n={len(item['rank_lists']):,})", fontsize=12)
        ax_sd.grid(True, which="major", alpha=0.25)
        ax_sd.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=True)
    axes_sd[0].set_ylabel("NEF(k) — mean ± SD with individual proteins", fontsize=11)
    fig_sd.suptitle("Clean BioLiP evaluation — NEF(k) mean ± standard deviation", fontsize=13)
    fig_sd.tight_layout()
    fig_sd.savefig(OUTPUT_SD_PNG, dpi=220)
    plt.close(fig_sd)

    summary_rows = [
        {
            "group": item["name"],
            "valid_proteins": len(item["rank_lists"]),
            "k_nef_k": item["k"],
            "mean_nef_at_k": item["mean_nef_at_k"],
            "std_nef_at_k": item["nef_std_at_k"],
            "mean_nef_times_k_at_k": item["f_at_k"],
            "mean_hits_at_k": item["mean_hits_at_k"],
        }
        for item in group_data
    ]
    with OUTPUT_TSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"saved plot: {OUTPUT_PNG}")
    print(f"saved SD plot: {OUTPUT_SD_PNG}")
    print(f"saved summary: {OUTPUT_TSV}")
    for row in summary_rows:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
