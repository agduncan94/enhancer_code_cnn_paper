#!/usr/bin/env python3
"""
3_plot_tf_modisco_results.py

Generates a clean, minimalist 4-column vector summary table of 2iL TF-MoDISco CWMs
paired with their best JASPAR motif matches, TOMTOM q-values, and seqlet counts.

Requirements:
    pip install numpy pandas matplotlib logomaker h5py
"""

import argparse
import os
import h5py
import logomaker
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd


# ====================================================================================================================
# Helper functions: Motif parsing, trimming & orientation alignment
# ====================================================================================================================

def trim_cwm(cwm, threshold=0.08, pad=1):
    """
    Trims outer positions where the sum of absolute contributions is below
    `threshold` * max_pos_importance, keeping `pad` flanking bases on each side.
    cwm shape: (L, 4) with columns ['A', 'C', 'G', 'T'].
    """
    importance = np.abs(cwm).sum(axis=1)
    max_imp = importance.max()
    if max_imp == 0:
        return cwm
    active = np.where(importance >= threshold * max_imp)[0]
    if len(active) == 0:
        return cwm
    start = max(0, active[0] - pad)
    end = min(len(cwm), active[-1] + 1 + pad)
    return cwm[start:end]


def pwm_to_ic_matrix(ppm):
    """
    Converts a probability matrix (L, 4) into an information-content (bits) matrix
    suitable for standard DNA sequence logos.
    """
    ppm = np.asarray(ppm, dtype=np.float64)
    ppm = ppm / np.clip(ppm.sum(axis=1, keepdims=True), 1e-12, None)
    entropy = -np.sum(ppm * np.log2(np.clip(ppm, 1e-12, 1.0)), axis=1, keepdims=True)
    ic = np.maximum(0.0, 2.0 - entropy)
    return ppm * ic


def reverse_complement_matrix(mat):
    """Reverse-complements an (L, 4) ['A', 'C', 'G', 'T'] matrix."""
    return mat[::-1, ::-1]

def best_strand_orientation(cwm, jaspar_ic):
    """
    Determines whether the forward or reverse-complement JASPAR motif better
    matches the trimmed CWM, returning (best_corr, oriented_jaspar_ic, is_rc).
    """
    cwm_pos = np.maximum(0.0, cwm)
    best_corr = -np.inf
    best_mat = jaspar_ic
    best_rc = False

    for is_rc, candidate in [(False, jaspar_ic), (True, reverse_complement_matrix(jaspar_ic))]:
        len_c, len_j = len(cwm_pos), len(candidate)
        min_overlap = min(len_c, len_j, 5)

        for shift in range(-(len_j - min_overlap), len_c - min_overlap + 1):
            c_start = max(0, shift)
            j_start = max(0, -shift)
            ov = min(len_c - c_start, len_j - j_start)
            if ov < min_overlap:
                continue

            v1 = cwm_pos[c_start : c_start + ov].ravel()
            v2 = candidate[j_start : j_start + ov].ravel()
            if np.std(v1) == 0 or np.std(v2) == 0:
                continue
            corr = float(np.corrcoef(v1, v2)[0, 1])
            if corr > best_corr:
                best_corr = corr
                best_rc = is_rc
                best_mat = candidate

    return best_corr, best_mat, best_rc

def parse_meme_file(meme_path):
    """Parses a JASPAR .meme file into {motif_id: (motif_name, ppm_array)}."""
    motifs = {}
    with open(meme_path, "r") as f:
        lines = [line.strip() for line in f]

    i = 0
    while i < len(lines):
        if lines[i].startswith("MOTIF "):
            parts = lines[i].split()
            motif_id = parts[1]
            motif_name = parts[2] if len(parts) > 2 else motif_id
            i += 1
            while i < len(lines) and not lines[i].startswith("letter-probability matrix:"):
                i += 1
            i += 1
            rows = []
            while i < len(lines) and lines[i] and not lines[i].startswith(("MOTIF ", "URL")):
                vals = [float(x) for x in lines[i].split()[:4]]
                if len(vals) == 4:
                    rows.append(vals)
                i += 1
            if rows:
                motifs[motif_id] = (motif_name, np.array(rows, dtype=np.float64))
        else:
            i += 1
    return motifs


def load_modisco_cwm(h5_path, pattern_group="pos_patterns", pattern_name="pattern_0"):
    """
    Loads a CWM (L, 4) and seqlet count from a modisco-lite `.h5` results file.
    """
    with h5py.File(h5_path, "r") as f:
        grp = f[pattern_group][pattern_name]
        cwm = np.array(grp["contrib_scores"][:], dtype=np.float64)
        n_seqlets = int(grp["seqlets"]["n_seqlets"][()]) if "seqlets" in grp else None
    return cwm, n_seqlets

# ====================================================================================================================
# Main Table Figure Builder
# ====================================================================================================================

def plot_modisco_table(
    entries,
    output_svg,
    output_png=None,
    trim_threshold=0.08,
):
    """
    Renders a minimalist 4-column publication table of TF-MoDISco CWMs vs.
    centered JASPAR motifs.
    """
    n_rows = len(entries)
    row_height = 0.92
    header_height = 0.45
    fig_height = header_height + n_rows * row_height
    fig_width = 9.0

    # Pre-process rows to find max motif widths for consistent, centered scaling
    prepared_rows = []
    for item in entries:
        cwm_trimmed = trim_cwm(item["cwm"], threshold=trim_threshold, pad=1)
        jaspar_ic = pwm_to_ic_matrix(item["jaspar_ppm"])
        _, jaspar_oriented, is_rc = best_strand_orientation(cwm_trimmed, jaspar_ic)
        prepared_rows.append((item, cwm_trimmed, jaspar_oriented, is_rc))

    max_cwm_len = max(len(r[1]) for r in prepared_rows)
    max_jaspar_len = max(len(r[2]) for r in prepared_rows)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 11,
    })

    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(
        nrows=n_rows + 1,
        ncols=4,
        figure=fig,
        height_ratios=[header_height] + [row_height] * n_rows,
        width_ratios=[2.85, 1.95, 1.45, 2.85],
        hspace=0.18,
        wspace=0.12,
        left=0.06,
        right=0.98,
        top=0.94,
        bottom=0.03,
    )

    headers = ["TF-MoDISco CWM", "Best JASPAR Match", "Stats", "JASPAR Motif"]
    header_axes = []
    for col_idx, title in enumerate(headers):
        ax_h = fig.add_subplot(gs[0, col_idx])
        ax_h.patch.set_alpha(0.0)
        ax_h.text(
            0.5,
            0.45,
            title,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#111827",
            transform=ax_h.transAxes,
        )
        ax_h.axis("off")
        header_axes.append(ax_h)

    header_bottom = header_axes[0].get_position().y0
    fig.add_artist(
        plt.Line2D(
            [0.06, 0.98],
            [header_bottom, header_bottom],
            transform=fig.transFigure,
            color="#374151",
            linewidth=1.1,
        )
    )

    for row_idx, (item, cwm_trimmed, jaspar_oriented, is_rc) in enumerate(prepared_rows, start=1):
        # --- Column 0: Centered TF-MoDISco CWM Logo ---
        ax_cwm = fig.add_subplot(gs[row_idx, 0])
        cwm_df = pd.DataFrame(cwm_trimmed, columns=["A", "C", "G", "T"])
        logomaker.Logo(
            cwm_df,
            ax=ax_cwm,
            color_scheme="classic",
            vpad=0.02,
            width=0.92,
        )
        cwm_center = (len(cwm_trimmed) - 1) / 2.0
        half_cwm_span = max_cwm_len / 2.0
        ax_cwm.set_xlim(cwm_center - half_cwm_span, cwm_center + half_cwm_span)
        ax_cwm.axhline(0, color="#9CA3AF", linewidth=0.6)
        ax_cwm.set_xticks([])
        ax_cwm.set_yticks([])
        for spine in ax_cwm.spines.values():
            spine.set_visible(False)

        # --- Column 1: Best JASPAR Match Name & ID ---
        ax_name = fig.add_subplot(gs[row_idx, 1])
        rc_tag = " (RC)" if is_rc else ""
        tf_label = f"{item['match_name']}{rc_tag}"
        jaspar_id = item.get("jaspar_id", "")
        full_label = f"{tf_label}\n({jaspar_id})" if jaspar_id else tf_label
        ax_name.text(
            0.5,
            0.5,
            full_label,
            ha="center",
            va="center",
            fontsize=10.8,
            fontweight="bold",
            color="#111827",
            transform=ax_name.transAxes,
        )
        ax_name.axis("off")

        # --- Column 2: q-value & Seqlet Count ---
        ax_stat = fig.add_subplot(gs[row_idx, 2])
        q_str = f"q = {item['q_value']:.1e}"
        if item.get("n_seqlets") is not None:
            stat_text = f"{q_str}\nn = {item['n_seqlets']:,}"
        else:
            stat_text = q_str
        ax_stat.text(
            0.5,
            0.5,
            stat_text,
            ha="center",
            va="center",
            fontsize=10.2,
            color="#374151",
            transform=ax_stat.transAxes,
        )
        ax_stat.axis("off")

        # --- Column 3: Centered JASPAR Motif Logo ---
        ax_jaspar = fig.add_subplot(gs[row_idx, 3])
        jaspar_df = pd.DataFrame(jaspar_oriented, columns=["A", "C", "G", "T"])
        logomaker.Logo(
            jaspar_df,
            ax=ax_jaspar,
            color_scheme="classic",
            vpad=0.02,
            width=0.92,
        )
        jaspar_center = (len(jaspar_oriented) - 1) / 2.0
        half_jaspar_span = max_jaspar_len / 2.0
        ax_jaspar.set_xlim(jaspar_center - half_jaspar_span, jaspar_center + half_jaspar_span)
        ax_jaspar.set_ylim(0, 2.05)
        ax_jaspar.set_xticks([])
        ax_jaspar.set_yticks([])
        for spine in ax_jaspar.spines.values():
            spine.set_visible(False)

        if row_idx < n_rows:
            line_y = ax_cwm.get_position().y0 - 0.008
            fig.add_artist(
                plt.Line2D(
                    [0.06, 0.98],
                    [line_y, line_y],
                    transform=fig.transFigure,
                    color="#E5E7EB",
                    linewidth=0.9,
                )
            )
    os.makedirs(os.path.dirname(os.path.abspath(output_svg)), exist_ok=True)
    fig.savefig(output_svg, format="svg", dpi=300, bbox_inches="tight")
    if output_png:
        fig.savefig(output_png, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved TF-MoDISco summary figure to: {output_svg}")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot a summary table of curated 2iL TF-MoDISco CWMs and JASPAR matches."
    )
    parser.add_argument(
        "--h5",
        default="./output/2iL_modisco_results/modisco_results_2iL_seqlets_50000.h5",
        help="Path to TF-MoDISco .h5 results file.",
    )
    parser.add_argument(
        "--jaspar-meme",
        default="../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt",
        help="Path to JASPAR MEME motif file.",
    )
    parser.add_argument(
        "--output-folder",
        default="./output/figures",
        help="Directory to save summary table SVG and PNG.",
    )
    return parser.parse_args()


# ====================================================================================================================
# Call on main to generate the figure with curated 2iL patterns
# ====================================================================================================================

if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.jaspar_meme) or not os.path.exists(args.h5):
        raise FileNotFoundError(
            f"Missing required input(s): h5={args.h5}, jaspar_meme={args.jaspar_meme}"
        )

    jaspar_db = parse_meme_file(args.jaspar_meme)

    # Curated 2iL patterns sorted by ascending TOMTOM q-value
    # selected_patterns = [
    #     # (pattern_group, pattern_name, jaspar_id, q_value)
    #     ("pos_patterns", "pattern_0", "MA0106.3", 1.87e-08),   # TP53
    #     ("pos_patterns", "pattern_1", "MA0039.4", 4.16e-03),   # KLF4
    #     ("pos_patterns", "pattern_2", "MA0141.3", 5.84e-03),   # ESRRB
    #     ("pos_patterns", "pattern_3", "MA0142.1", 1.42e-03),   # Pou5f1::Sox2
    #     ("pos_patterns", "pattern_4", "MA0095.3", 1.04e-02),   # YY1
    #     ("pos_patterns", "pattern_8", "MA0591.1", 4.14e-06),   # Bach1::Mafk
    #     ("pos_patterns", "pattern_12", "MA0620.3", 1.08e-04),  # MITF
    # ]

    selected_patterns = [
        # (pattern_group, pattern_name, jaspar_id, q_value)
        ("pos_patterns", "pattern_0",  "MA0106.3", 2.24e-08),  # TP53 (n=4,586)
        ("pos_patterns", "pattern_1",  "MA0039.4", 1.87e-02),  # KLF9 (n=1,491; KLF4 MA0039.4 is q=1.87e-02)
        ("pos_patterns", "pattern_2",  "MA0141.3", 2.18e-03),  # ESRRB (n=1,382)
        ("pos_patterns", "pattern_3",  "MA0095.3", 8.16e-03),  # Yy1 (n=1,128)
        ("pos_patterns", "pattern_5",  "MA0142.1", 1.34e-06),  # Pou5f1::Sox2 (n=693; pattern_4 is n=943, q=6.23e-04)
        ("pos_patterns", "pattern_9",  "MA0150.2", 1.49e-05),  # Nfe2l2 (n=374; tied w/ Bach1::Mafk MA0591.1)
        ("pos_patterns", "pattern_10", "MA0620.3", 1.09e-03),  # MITF (n=242)
    ]
    table_entries = []
    for p_grp, p_name, j_id, q_val in selected_patterns:
        cwm, n_seq = load_modisco_cwm(args.h5, p_grp, p_name)
        j_name, j_ppm = jaspar_db[j_id]
        table_entries.append({
            "cwm": cwm,
            "jaspar_ppm": j_ppm,
            "match_name": j_name,
            "jaspar_id": j_id,
            "q_value": q_val,
            "n_seqlets": n_seq,
        })

    plot_modisco_table(
        table_entries,
        output_svg=os.path.join(args.output_folder, "tf_modisco_summary_table_2il.svg"),
        output_png=os.path.join(args.output_folder, "tf_modisco_summary_table_2il.png"),
    )
