# ####################################################################################################################
# 7_visualize_peaks_shap.py
#
# Visualizes per-nucleotide SHAP contribution logos for individual STARR-seq peaks,
# with optional highlighted motif spans and zoomed-in range plots.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import sys

from Bio import SeqIO
import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

plt.rcParams["font.size"] *= 3
plt.rcParams["figure.constrained_layout.use"] = True

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Visualize SHAP contribution logos for a specific STARR-seq peak."
    )
    parser.add_argument("shap_folder", help="Folder containing <cond>_onehot.npz and <cond>_shap_scores.npz.")
    parser.add_argument("peak_name", help="Sequence_ID of the peak to visualize.")
    parser.add_argument(
        "--cond",
        default="2iL",
        choices=["2iL", "SL"],
        help="Condition prefix to visualize (default: 2iL).",
    )
    parser.add_argument(
        "--fasta",
        default=None,
        help="Optional peaks FASTA file (use when <cond>_peak_sequences.tsv is not in shap_folder, e.g. TF-MoDISco output).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Directory to save output logos (defaults to shap_folder).",
    )
    parser.add_argument(
        "--highlight",
        action="append",
        default=[],
        metavar="START:END:LABEL",
        help="Highlight region and label (e.g., --highlight 385:402:Tp53). Repeatable.",
    )
    parser.add_argument(
        "--range",
        dest="ranges",
        action="append",
        default=[],
        metavar="START:END",
        help="Zoomed-in position range to plot separately (e.g., --range 382:405). Repeatable.",
    )
    parser.add_argument(
        "--no-annotations",
        action="store_true",
        help="Disable highlight boxes and motif labels.",
    )
    return parser.parse_args()


def parse_highlights(highlight_specs):
    """Parse ['start:end:label', ...] into (ranges_list, labels_list)."""
    ranges = []
    labels = []
    for spec in highlight_specs:
        parts = spec.split(":", 2)
        if len(parts) < 2:
            raise ValueError(f"Invalid --highlight '{spec}'. Expected START:END[:LABEL].")
        start, end = int(parts[0]), int(parts[1])
        label = parts[2] if len(parts) == 3 else ""
        ranges.append((start, end))
        labels.append(label)
    return ranges, labels


def parse_ranges(range_specs):
    """Parse ['start:end', ...] into [(start, end), ...]."""
    ranges = []
    for spec in range_specs:
        parts = spec.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --range '{spec}'. Expected START:END.")
        ranges.append((int(parts[0]), int(parts[1])))
    return ranges


def save_logo_figure(fig, output_prefix):
    """Save logo figure as SVG and PNG and close it."""
    svg_path = f"{output_prefix}.svg"
    png_path = f"{output_prefix}.png"
    fig.savefig(svg_path, format="svg", dpi=300, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SHAP logo to {svg_path}")


def add_highlight_annotations(fig, ax, spans_and_labels, x_offset=0, edgecolor=None, linewidth=0):
    """Draw highlight boxes and stagger overlapping motif labels into vertical point-offset tiers."""
    if not spans_and_labels:
        return

    items = sorted(spans_and_labels, key=lambda item: 0.5 * (item[0] + item[1]))
    placed = []
    for start, end, motif_name in items:
        ax.axvspan(
            start - x_offset,
            end - x_offset,
            facecolor="lightgrey",
            alpha=0.3,
            label=motif_name,
            edgecolor=edgecolor,
            linewidth=linewidth,
        )
        if motif_name:
            center_x = 0.5 * (start + end) - x_offset
            txt = ax.text(
                center_x,
                1.02,
                motif_name,
                color="black",
                fontsize=30,
                fontweight="bold",
                ha="center",
                va="bottom",
                transform=ax.get_xaxis_transform(),
            )
            placed.append((center_x, motif_name, txt))

    if len(placed) <= 1:
        return

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tier_right_edges = []
    pad_px = 12.0
    step_pt = 38.0  # > 30pt font height so tiers never overlap vertically

    for center_x, motif_name, txt in placed:
        bbox = txt.get_window_extent(renderer=renderer)
        assigned_tier = None
        for tier_idx, right_edge in enumerate(tier_right_edges):
            if bbox.x0 >= right_edge + pad_px:
                assigned_tier = tier_idx
                tier_right_edges[tier_idx] = bbox.x1
                break
        if assigned_tier is None:
            assigned_tier = len(tier_right_edges)
            tier_right_edges.append(bbox.x1)

        if assigned_tier > 0:
            txt.remove()
            ax.annotate(
                motif_name,
                xy=(center_x, 1.0),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, 6 + assigned_tier * step_pt),
                textcoords="offset points",
                color="black",
                fontsize=30,
                fontweight="bold",
                ha="center",
                va="bottom",
                arrowprops=dict(arrowstyle="-", color="#4B5563", lw=1.2, shrinkA=0, shrinkB=0),
                annotation_clip=False,
            )


def plot_importance_logo(
    ohe_seq,
    shap_scores,
    output_prefix,
    restrict_range=None,
    highlight_range=None,
    motif_names=None,
    show_annotations=True,
):
    """Plot full-sequence SHAP logo and optional zoomed-in range logos."""
    cwm = ohe_seq * shap_scores
    counts_df = pd.DataFrame(cwm, columns=["A", "C", "G", "T"])

    # 1. Full-sequence logo
    fig, ax = plt.subplots(figsize=(40, 4))
    logo = logomaker.Logo(counts_df, ax=ax)
    logo.style_spines(visible=False)
    logo.style_spines(spines=["left"], visible=True)
    ax.set_ylabel("SHAP Score")
    ax.set_xlabel("Sequence Position")

    if show_annotations and highlight_range:
        spans = [
            (start, end, motif_name)
            for (start, end), motif_name in zip(highlight_range, motif_names)
        ]
        add_highlight_annotations(fig, ax, spans, edgecolor="black", linewidth=2)

    save_logo_figure(fig, output_prefix)

    # 2. Optional zoomed-in range logos
    if restrict_range:
        for start, end in restrict_range:
            partial_cwm = cwm[start:end, :]
            fig_z, ax_z = plt.subplots(figsize=(10, 4))
            partial_counts_df = pd.DataFrame(partial_cwm, columns=["A", "C", "G", "T"])
            logo_z = logomaker.Logo(partial_counts_df, ax=ax_z)
            logo_z.style_spines(visible=False)
            ax_z.set_xticks([])
            ax_z.set_yticks([])

            if show_annotations and highlight_range:
                in_range = [
                    (h_start, h_end, motif_name)
                    for (h_start, h_end), motif_name in zip(highlight_range, motif_names)
                    if h_start >= start and h_end <= end
                ]
                add_highlight_annotations(fig_z, ax_z, in_range, x_offset=start)

            save_logo_figure(fig_z, f"{output_prefix}_{start}_{end}")


# ====================================================================================================================
# Main code
# ====================================================================================================================


def find_peak_index(shap_folder, cond, peak_name, fasta_path=None):
    """Find the 0-based index of peak_name from <cond>_peak_sequences.tsv or a FASTA file."""
    peaks_tsv = os.path.join(shap_folder, f"{cond}_peak_sequences.tsv")
    if fasta_path is None and os.path.exists(peaks_tsv):
        peak_df = pd.read_csv(peaks_tsv, sep="\t")
        matches = peak_df.index[peak_df["Sequence_ID"] == peak_name]
        if len(matches) == 0:
            raise KeyError(f"No sequence found for {peak_name} in {peaks_tsv}")
        return int(matches[0])

    if fasta_path is None:
        raise FileNotFoundError(
            f"Neither {peaks_tsv} exists nor --fasta was provided to map {peak_name} to an index."
        )

    for idx, record in enumerate(SeqIO.parse(fasta_path, "fasta")):
        if record.id.split("::")[0] == peak_name:
            return idx
    raise KeyError(f"No sequence found for {peak_name} in {fasta_path}")


def main():
    args = parse_args()

    out_dir = os.path.join(args.out_dir or args.shap_folder, args.peak_name)
    os.makedirs(out_dir, exist_ok=True)

    ohe_file = os.path.join(args.shap_folder, f"{args.cond}_onehot.npz")
    shap_file = os.path.join(args.shap_folder, f"{args.cond}_shap_scores.npz")

    try:
        idx = find_peak_index(args.shap_folder, args.cond, args.peak_name, args.fasta)
    except (FileNotFoundError, KeyError) as exc:
        print(exc)
        sys.exit(1)

    # (N, 4, L) -> (L, 4) for the selected peak
    seq_ohe = np.load(ohe_file)["arr_0"][idx].T
    seq_shap = np.load(shap_file)["arr_0"][idx].T

    # Mean-center SHAP scores across the 4 nucleotides at each position
    seq_shap = seq_shap - np.mean(seq_shap, axis=-1, keepdims=True)

    highlight_ranges, motif_names = parse_highlights(args.highlight)
    restricted_ranges = parse_ranges(args.ranges)

    output_prefix = os.path.join(out_dir, f"{args.cond}_shap_logos_{args.peak_name}")
    plot_importance_logo(
        seq_ohe,
        seq_shap,
        output_prefix=output_prefix,
        restrict_range=restricted_ranges or None,
        highlight_range=highlight_ranges or None,
        motif_names=motif_names or None,
        show_annotations=not args.no_annotations,
    )


if __name__ == "__main__":
    main()
