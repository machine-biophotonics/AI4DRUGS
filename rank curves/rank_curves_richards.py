#!/usr/bin/env python3
"""Rank-cosine curves and per-protein Richards fits for all E. coli proteins.

Uses the 4,370-row E. coli screening matrix and the 2,273,532-ligand cleaned
BioLiP screening library. BioLiP E. coli positives remaining after training
ligand removal are used as active labels; positives absent from the cleaned
library are inserted with their BioLiP cosine, matching the BioLiP NEF cache.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import pearsonr, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = ROOT / "data" / "coli screening library cosine similarities" / "ecoli_protein_ligand_similarities_float16.npy"
DEFAULT_MATRIX_METADATA = ROOT / "data" / "coli screening library cosine similarities" / "metadata.json"
DEFAULT_MATRIX_NAMES = ROOT / "data" / "coli screening library cosine similarities" / "protein_names.txt"
DEFAULT_EVAL_DIR = ROOT / "data" / "biolip" / "screening_library_cosine_similarities" / "nef_analysis" / "eval_no_training_ligands"
DEFAULT_ECOLI_TRUTH = ROOT / "conglude" / "data" / "datasets" / "biolip_embedding" / "info" / "true_interaction_cosines_ecoli_final.tsv"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_PNG = "rank_curves_all_ecoli.png"
OUTPUT_TSV = "richards_fits.tsv"
OUTPUT_SUMMARY = "hypothesis_summary.tsv"
FIT_LOW_BOUND = np.array([-1.0, 1e-4, np.log(1e-3), 0.0, np.log(0.02)])
FIT_HIGH_BOUND_BASE = np.array([0.99, 1.0, np.log(100.0), np.inf, np.log(20.0)])


def _strip_af(protein_id: str) -> str:
    return protein_id[3:] if protein_id.startswith("AF-") else protein_id


def load_training_ligands(path: Path) -> set[str]:
    ligands: set[str] = set()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.rstrip("\n")
            if smiles:
                ligands.add(smiles)
    return ligands


def load_active_truth(path: Path, training_ligands: set[str], matrix_ids: set[str]) -> tuple[dict[str, dict[str, float]], int]:
    truth: dict[str, dict[str, float]] = defaultdict(dict)
    skipped_training = 0
    with path.open(encoding="utf-8", newline="") as handle:
        registry = csv.DictReader(handle, delimiter="\t")
        for row in registry:
            protein_id = _strip_af(row.get("protein_id", "").strip())
            if protein_id not in matrix_ids:
                continue
            smiles = row.get("canonical_smiles", "").strip()
            cosine_text = row.get("cosine", "").strip()
            if not smiles or not cosine_text:
                continue
            if smiles in training_ligands:
                skipped_training += 1
                continue
            if smiles not in truth[protein_id]:
                truth[protein_id][smiles] = float(cosine_text)
    return dict(truth), skipped_training


def load_cleaned_library(path: Path, active_smiles: set[str]) -> tuple[np.ndarray, dict[str, int], int]:
    keep_columns: list[int] = []
    eval_index: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader)
        for original_index, cleaned_index, smiles in reader:
            keep_columns.append(int(original_index))
            if smiles in active_smiles:
                eval_index[smiles] = int(cleaned_index)
    return np.asarray(keep_columns, dtype=np.int64), eval_index, len(keep_columns)


def load_groups(path: Path) -> dict[str, str]:
    groups: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            protein_id = _strip_af(row["protein_id"])
            groups[protein_id] = "training" if row.get("reason") == "training_protein" else "heldout"
    return groups


def float16_key_lookup() -> np.ndarray:
    keys = np.arange(65536, dtype=np.uint16)
    negative = (keys & np.uint16(0x8000)) != 0
    inverse_bits = np.where(negative, keys ^ np.uint16(0x8000), np.bitwise_not(keys)).astype(np.uint16)
    return inverse_bits.view(np.float16).astype(np.float32)


def rank_curve_values(row_clean: np.ndarray, rank_grid: np.ndarray, key_lookup: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(row_clean).view(np.uint16)
    negative = (bits & np.uint16(0x8000)) != 0
    keys = np.where(negative, np.bitwise_not(bits), bits ^ np.uint16(0x8000)).astype(np.uint16)
    counts = np.bincount(keys.ravel(), minlength=65536)
    cumulative = np.cumsum(counts[::-1])
    positions = np.searchsorted(cumulative, rank_grid, side="left")
    grid_keys = (65535 - positions).astype(np.uint16)
    return key_lookup[grid_keys]


def richards_decreasing(
    x: np.ndarray,
    low: float,
    high_fraction: float,
    log_b: float,
    x0: float,
    log_nu: float,
) -> np.ndarray:
    high = low + high_fraction * (1.0 - low)
    rate = np.exp(log_b)
    shape = np.exp(log_nu)
    exponent = np.clip(rate * (x - x0), -50.0, 50.0)
    denominator = 1.0 + shape * np.exp(exponent)
    return low + (high - low) * np.power(denominator, -1.0 / shape)


def fit_richards(x: np.ndarray, y: np.ndarray, max_x: float) -> tuple[dict[str, float], bool, float, float]:
    y = np.asarray(y, dtype=np.float64)
    y_first = float(y[0])
    y_last = float(y[-1])
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    low0 = max(-0.999, min(y_last, y_min) - 0.02)
    high0 = min(0.999, max(y_first, y_max) + 0.02)
    if high0 <= low0 + 0.02:
        high0 = min(0.999, low0 + 0.1)
    fraction0 = max(1e-3, min(0.999, (high0 - low0) / (1.0 - low0)))
    midpoint = 0.5 * (low0 + high0)
    cross = int(np.argmin(np.abs(y - midpoint)))
    x00 = float(np.clip(x[cross], 0.01, max(0.02, max_x - 0.01)))
    initial = np.array([low0, fraction0, 0.0, x00, 0.0], dtype=np.float64)
    lower = FIT_LOW_BOUND.copy()
    upper = FIT_HIGH_BOUND_BASE.copy()
    upper[3] = max(max_x, 0.02)
    initial = np.clip(initial, lower + 1e-8, upper - 1e-8)

    def residual(params: np.ndarray) -> np.ndarray:
        return richards_decreasing(x, *params) - y

    try:
        result = least_squares(
            residual,
            initial,
            bounds=(lower, upper),
            x_scale="jac",
            loss="soft_l1",
            f_scale=0.05,
            max_nfev=1200,
        )
        params = result.x
        fitted = richards_decreasing(x, *params)
        if not np.all(np.isfinite(params)) or not np.all(np.isfinite(fitted)):
            raise ValueError("non-finite fit")
        residual_sum = float(np.sum((y - fitted) ** 2))
        total_sum = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - residual_sum / total_sum if total_sum > 0 else float("nan")
        rmse = float(np.sqrt(np.mean((y - fitted) ** 2)))
        low = float(params[0])
        high = float(low + params[1] * (1.0 - low))
        values = {
            "low": low,
            "high": high,
            "B": float(np.exp(params[2])),
            "x0_log10_rank": float(params[3]),
            "nu": float(np.exp(params[4])),
            "r2": float(r2),
            "rmse": rmse,
        }
        return values, bool(result.success), float(r2), rmse
    except Exception:
        return {
            "low": float("nan"),
            "high": float("nan"),
            "B": float("nan"),
            "x0_log10_rank": float("nan"),
            "nu": float("nan"),
            "r2": float("nan"),
            "rmse": float("nan"),
        }, False, float("nan"), float("nan")


def active_rank_metrics(
    row_clean: np.ndarray,
    entries: dict[str, float],
    eval_index: dict[str, int],
) -> tuple[list[int], int, dict[str, float]]:
    row = np.asarray(row_clean, dtype=np.float32)
    smiles_list = list(entries.keys())
    missing = sorted(smiles for smiles in smiles_list if smiles not in eval_index)
    missing_position = {smiles: index for index, smiles in enumerate(missing)}
    inserted_scores = np.asarray([entries[smiles] for smiles in missing], dtype=np.float32)
    ranks: list[int] = []
    for smiles in smiles_list:
        if smiles in eval_index:
            library_index = eval_index[smiles]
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
    ranks.sort()
    n_total = len(row) + len(missing)
    active_count = len(ranks)
    best_rank = ranks[0]
    best_fraction = best_rank / n_total
    top_k_values = [10, 100, 1000]
    metrics: dict[str, float] = {
        "active_count": float(active_count),
        "n_total_combined": float(n_total),
        "inserted_active_count": float(len(missing)),
        "best_rank": float(best_rank),
        "best_rank_fraction": float(best_fraction),
        "recovery_score": float(-np.log10(max(best_fraction, 1e-300))),
        "mrr_full": float(1.0 / best_rank),
        "median_active_rank_fraction": float(np.median(ranks) / n_total),
        "active_rank_q1_fraction": float(np.quantile(ranks, 0.25) / n_total),
        "active_rank_q3_fraction": float(np.quantile(ranks, 0.75) / n_total),
    }
    for top_k in top_k_values:
        hits = sum(1 for rank in ranks if rank <= top_k)
        metrics[f"recall_top{top_k}"] = float(hits / active_count)
        metrics[f"nef_top{top_k}"] = float(hits / min(active_count, top_k))
    for percent in (1.0, 5.0):
        cutoff = max(1, int(math.ceil(percent * n_total / 100.0)))
        hits = sum(1 for rank in ranks if rank <= cutoff)
        metrics[f"recall_pct{percent:g}"] = float(hits / active_count)
        metrics[f"nef_pct{percent:g}"] = float(hits / min(active_count, cutoff))
    return ranks, active_count, metrics


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> tuple[float, float, int]:
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(control)
    x, y, control = x[mask], y[mask], control[mask]
    if len(x) < 4:
        return float("nan"), float("nan"), len(x)
    rx = rankdata(x)
    ry = rankdata(y)
    rc = rankdata(control)
    design = np.column_stack([np.ones_like(rc), rc])
    bx = np.linalg.lstsq(design, rx, rcond=None)[0]
    by = np.linalg.lstsq(design, ry, rcond=None)[0]
    ex = rx - design @ bx
    ey = ry - design @ by
    rho, p_value = pearsonr(ex, ey)
    return float(rho), float(p_value), len(x)


def summarize_tests(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    labeled = [row for row in rows if row["active_count"] > 0 and np.isfinite(row["fit_B"])]
    output: list[dict[str, object]] = []
    for group_name, subset in (
        ("heldout", [row for row in labeled if row["group"] == "heldout"]),
        ("training", [row for row in labeled if row["group"] == "training"]),
        ("all_labeled", labeled),
    ):
        if len(subset) < 3:
            continue
        b_values = np.asarray([row["fit_B"] for row in subset], dtype=float)
        recovery = np.asarray([row["recovery_score"] for row in subset], dtype=float)
        rho, p_value = spearmanr(b_values, recovery)
        partial_rho, partial_p, n_partial = partial_spearman(
            b_values,
            recovery,
            np.log10(np.maximum(1.0, np.asarray([row["active_count"] for row in subset], dtype=float))),
        )
        output.append(
            {
                "group": group_name,
                "n": len(subset),
                "spearman_rho_B_vs_recovery": float(rho),
                "spearman_p": float(p_value),
                "partial_spearman_rho_controlling_log_active_count": partial_rho,
                "partial_spearman_p": partial_p,
                "n_partial": n_partial,
                "mean_B": float(np.mean(b_values)),
                "median_B": float(np.median(b_values)),
                "mean_recovery_score": float(np.mean(recovery)),
                "median_recovery_score": float(np.median(recovery)),
            }
        )
    return output


def make_plot(
    rank_grid: np.ndarray,
    curves: np.ndarray,
    aggregate_params: dict[str, float],
    rows: list[dict[str, object]],
    output_path: Path,
    summary_rows: list[dict[str, object]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    rank = np.asarray(rank_grid, dtype=float)
    x_grid = np.log10(rank)
    fig, (ax_curve, ax_scatter) = plt.subplots(1, 2, figsize=(15, 6.2))

    segments = np.stack([np.tile(rank, (curves.shape[0], 1)), curves.astype(float)], axis=2)
    collection = LineCollection(
        segments,
        colors="#6f6f6f",
        linewidths=0.25,
        alpha=0.035,
        rasterized=True,
    )
    ax_curve.add_collection(collection)
    q05, q25, q50, q75, q95 = np.quantile(curves, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    ax_curve.fill_between(rank, q05, q95, color="#4c78a8", alpha=0.15, label="5–95% across proteins")
    ax_curve.fill_between(rank, q25, q75, color="#4c78a8", alpha=0.30, label="25–75% across proteins")
    ax_curve.plot(rank, q50, color="#1f4e79", linewidth=2.0, label="Median curve")
    if np.isfinite(aggregate_params.get("B", np.nan)):
        fit_params = aggregate_params["fit_params"]
        ax_curve.plot(
            rank,
            richards_decreasing(x_grid, *fit_params),
            color="#d62728",
            linewidth=2.0,
            linestyle="--",
            label="Median-curve Richards fit",
        )
    ax_curve.set_xscale("log")
    ax_curve.set_xlim(1, float(rank.max()))
    ax_curve.set_ylim(-1.0, 1.0)
    ax_curve.set_xlabel("Rank (log scale)")
    ax_curve.set_ylabel("Cosine similarity")
    ax_curve.set_title(f"E. coli rank–cosine curves\n{len(curves):,} proteins, {int(rank.max()):,} cleaned ligands")
    ax_curve.grid(alpha=0.2)
    ax_curve.legend(loc="lower left", fontsize=8)

    labeled = [row for row in rows if row["active_count"] > 0 and np.isfinite(row["fit_B"])]
    for group_name, color, label in (("heldout", "#1f77b4", "held-out BioLiP"), ("training", "#ff7f0e", "training-overlap")):
        subset = [row for row in labeled if row["group"] == group_name]
        if not subset:
            continue
        ax_scatter.scatter(
            [row["fit_B"] for row in subset],
            [row["recovery_score"] for row in subset],
            s=20,
            alpha=0.65,
            color=color,
            label=f"{label} (n={len(subset)})",
        )
    all_b = np.asarray([row["fit_B"] for row in labeled], dtype=float)
    all_y = np.asarray([row["recovery_score"] for row in labeled], dtype=float)
    if len(all_b) >= 2:
        coef = np.polyfit(all_b, all_y, 1)
        line_x = np.linspace(float(all_b.min()), float(all_b.max()), 100)
        ax_scatter.plot(line_x, coef[0] * line_x + coef[1], color="black", linewidth=1.2, label="Linear trend")
    ax_scatter.set_xlabel("Richards steepness B (higher = steeper)")
    ax_scatter.set_ylabel(r"Recovery score $-\log_{10}(\mathrm{best\ rank}/N)$ (higher = better)")
    ax_scatter.set_title("Richards B vs BioLiP active recovery")
    ax_scatter.grid(alpha=0.2)
    if labeled:
        ax_scatter.legend(loc="best", fontsize=8)
    text_lines = []
    for item in summary_rows:
        text_lines.append(
            f"{item['group']}: n={item['n']}, rho={item['spearman_rho_B_vs_recovery']:.3f}, "
            f"p={item['spearman_p']:.3g}"
        )
    ax_scatter.text(
        0.02,
        0.98,
        "\n".join(text_lines),
        transform=ax_scatter.transAxes,
        fontsize=8,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--matrix-metadata", type=Path, default=DEFAULT_MATRIX_METADATA)
    parser.add_argument("--matrix-names", type=Path, default=DEFAULT_MATRIX_NAMES)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--ecoli-truth", type=Path, default=DEFAULT_ECOLI_TRUTH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-grid", type=int, default=512)
    parser.add_argument("--limit-proteins", type=int, default=None)
    args = parser.parse_args(argv)

    started = time.monotonic()
    matrix_path = args.matrix.expanduser().resolve()
    metadata = json.loads(args.matrix_metadata.expanduser().resolve().read_text(encoding="utf-8"))
    matrix = np.load(matrix_path, mmap_mode="r")
    protein_ids = [
        _strip_af(line.strip())
        for line in args.matrix_names.expanduser().resolve().read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got {matrix.shape}")
    if matrix.shape[0] != len(protein_ids):
        raise ValueError("Matrix row count does not match protein names")
    if int(metadata.get("protein_count", matrix.shape[0])) != matrix.shape[0]:
        raise ValueError("Matrix metadata protein_count mismatch")
    if int(metadata.get("ligand_count", matrix.shape[1])) != matrix.shape[1]:
        raise ValueError("Matrix metadata ligand_count mismatch")
    if len(protein_ids) != len(set(protein_ids)):
        raise ValueError("Duplicate matrix protein IDs")

    matrix_ids = set(protein_ids)
    training_ligands = load_training_ligands(args.eval_dir / "biolip_training_ligands_canonical_smiles.txt.gz")
    truth_by_protein, skipped_training = load_active_truth(args.ecoli_truth, training_ligands, matrix_ids)
    active_smiles = {smiles for entries in truth_by_protein.values() for smiles in entries}
    groups = load_groups(args.eval_dir / "biolip_eval_proteins.tsv")
    keep_columns, active_eval_index, n_clean = load_cleaned_library(
        args.eval_dir / "biolip_eval_library_index.tsv",
        active_smiles,
    )
    if n_clean != 2_273_532:
        print(f"warning: cleaned library has {n_clean:,} columns", flush=True)

    n_proteins = len(protein_ids)
    selected_indices = list(range(n_proteins))
    if args.limit_proteins is not None:
        selected_indices = selected_indices[: int(args.limit_proteins)]

    rank_grid = np.unique(
        np.rint(np.geomspace(1.0, float(n_clean), int(args.n_grid))).astype(np.int64)
    )
    rank_grid = np.clip(rank_grid, 1, n_clean)
    x_grid = np.log10(rank_grid.astype(np.float64))
    key_lookup = float16_key_lookup()
    curves = np.zeros((len(selected_indices), len(rank_grid)), dtype=np.float32)
    rows: list[dict[str, object]] = []

    active_proteins = sum(1 for protein_id in protein_ids if protein_id in truth_by_protein)
    print(
        f"matrix={matrix.shape}, cleaned_ligands={n_clean:,}, proteins={n_proteins}, "
        f"selected={len(selected_indices)}, active_label_proteins={active_proteins}, "
        f"truth_rows_skipped_training={skipped_training}, active_library_matches={len(active_eval_index)}",
        flush=True,
    )

    successful_fits = 0
    for local_index, matrix_index in enumerate(selected_indices):
        protein_id = protein_ids[matrix_index]
        raw_row = np.asarray(matrix[matrix_index], dtype=np.float16)
        row_clean = np.asarray(raw_row[keep_columns], dtype=np.float16)
        curve = rank_curve_values(row_clean, rank_grid, key_lookup)
        curves[local_index] = curve
        fit, converged, fit_r2, fit_rmse = fit_richards(x_grid, curve, float(x_grid[-1]))
        if np.isfinite(fit["B"]):
            successful_fits += 1
        record: dict[str, object] = {
            "protein_id": protein_id,
            "group": groups.get(protein_id, "unlabeled"),
            **{f"fit_{key}": value for key, value in fit.items()},
            "fit_converged": bool(converged),
        }
        if protein_id in truth_by_protein:
            ranks, active_count, active_metrics = active_rank_metrics(
                row_clean,
                truth_by_protein[protein_id],
                active_eval_index,
            )
            record.update(active_metrics)
            record["active_ranks"] = ",".join(str(rank) for rank in ranks)
        else:
            record.update(
                {
                    "active_count": 0.0,
                    "n_total_combined": float(n_clean),
                    "inserted_active_count": 0.0,
                    "best_rank": float("nan"),
                    "best_rank_fraction": float("nan"),
                    "recovery_score": float("nan"),
                    "mrr_full": float("nan"),
                    "median_active_rank_fraction": float("nan"),
                    "active_rank_q1_fraction": float("nan"),
                    "active_rank_q3_fraction": float("nan"),
                }
            )
            for key in ("recall_top10", "recall_top100", "recall_top1000", "nef_top10", "nef_top100", "nef_top1000", "recall_pct1", "recall_pct5", "nef_pct1", "nef_pct5"):
                record[key] = float("nan")
            record["active_ranks"] = ""
        rows.append(record)
        if (local_index + 1) % 100 == 0 or local_index + 1 == len(selected_indices):
            print(
                f"processed {local_index + 1}/{len(selected_indices)} proteins "
                f"elapsed={time.monotonic() - started:.1f}s successful_fits={successful_fits}",
                flush=True,
            )

    median_curve = np.median(curves, axis=0)
    aggregate_fit, aggregate_converged, aggregate_r2, aggregate_rmse = fit_richards(
        x_grid, median_curve, float(x_grid[-1])
    )
    aggregate_fit["fit_params"] = np.array(
        [
            aggregate_fit["low"],
            (aggregate_fit["high"] - aggregate_fit["low"]) / (1.0 - aggregate_fit["low"]),
            np.log(aggregate_fit["B"]),
            aggregate_fit["x0_log10_rank"],
            np.log(aggregate_fit["nu"]),
        ],
        dtype=np.float64,
    ) if np.isfinite(aggregate_fit["B"]) else np.array([np.nan] * 5)
    summary_rows = summarize_tests(rows)

    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_png = args.output_dir / OUTPUT_PNG
    output_tsv = args.output_dir / OUTPUT_TSV
    output_summary = args.output_dir / OUTPUT_SUMMARY

    fieldnames = [
        "protein_id",
        "group",
        "fit_low",
        "fit_high",
        "fit_B",
        "fit_x0_log10_rank",
        "fit_nu",
        "fit_r2",
        "fit_rmse",
        "fit_converged",
        "active_count",
        "n_total_combined",
        "inserted_active_count",
        "best_rank",
        "best_rank_fraction",
        "recovery_score",
        "mrr_full",
        "median_active_rank_fraction",
        "active_rank_q1_fraction",
        "active_rank_q3_fraction",
        "recall_top10",
        "recall_top100",
        "recall_top1000",
        "nef_top10",
        "nef_top100",
        "nef_top1000",
        "recall_pct1",
        "recall_pct5",
        "nef_pct1",
        "nef_pct5",
        "active_ranks",
    ]
    with output_tsv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})
    with output_summary.open("w", encoding="utf-8", newline="") as handle:
        if summary_rows:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()), delimiter="\t")
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)
    make_plot(rank_grid, curves, aggregate_fit, rows, output_png, summary_rows)

    print(f"saved plot: {output_png}", flush=True)
    print(f"saved fits: {output_tsv}", flush=True)
    print(f"saved summary: {output_summary}", flush=True)
    print(
        f"median-curve Richards fit: B={aggregate_fit['B']:.4f}, nu={aggregate_fit['nu']:.4f}, "
        f"low={aggregate_fit['low']:.4f}, high={aggregate_fit['high']:.4f}, "
        f"x0_log10_rank={aggregate_fit['x0_log10_rank']:.4f}, r2={aggregate_r2:.4f}, rmse={aggregate_rmse:.4f}",
        flush=True,
    )
    for item in summary_rows:
        print(
            f"{item['group']}: n={item['n']} rho(B, recovery)={item['spearman_rho_B_vs_recovery']:.4f} "
            f"p={item['spearman_p']:.4g} partial_rho={item['partial_spearman_rho_controlling_log_active_count']:.4f} "
            f"partial_p={item['partial_spearman_p']:.4g}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
