"""Summarize orientation classes and sharp (putative direct TF-TF) motif interactions.

Supports both:
  1. Automatic sharpness classification (default): a Distance-Dependent orientation is called
     Sharp if at most `--max-sharp-bins` distance bins reach >= `--sharp-frac` * |peak|.
  2. Manual Java Treeview list: pass `--sharp-list <file>` containing one `motif_pair` ID per line.

Inputs:
    output/data/motif_per_residue_normalized.tsv
    output/data/motif_interaction_summary_table_3_types.tsv
Outputs (in --output-folder):
    per_orientation_sharp_calls.tsv
    orientation_class_summary.tsv
    class_3_1_0_synergistic.tsv
    class_2_2_0_sharp.tsv
"""

import argparse
import os

import numpy as np
import pandas as pd


JOIN_COLS = [
    "motif_a_id",
    "motif_b_id",
    "motif_a_name",
    "motif_b_name",
    "motif_a_orientation",
    "motif_b_orientation",
]
PAIR_COLS = ["motif_a_id", "motif_b_id", "motif_a_name", "motif_b_name"]
INTERACTION_CLASSES = ["Additive", "Distance-Dependent", "Distance-Independent"]


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Summarize motif orientation classes and sharp cooperativity profiles."
    )
    parser.add_argument(
        "--norm-tsv",
        default="./output/data/motif_per_residue_normalized.tsv",
        help="Path to motif_per_residue_normalized.tsv.",
    )
    parser.add_argument(
        "--summary-tsv",
        default="./output/data/motif_interaction_summary_table_3_types.tsv",
        help="Path to motif_interaction_summary_table_3_types.tsv.",
    )
    parser.add_argument(
        "--output-folder",
        default="./output/data/orientation_summary/",
        help="Directory to write summary TSVs.",
    )
    parser.add_argument(
        "--sharp-list",
        default=None,
        help="Optional Java Treeview-exported file with one motif_pair ID per line (overrides automatic sharpness).",
    )
    parser.add_argument(
        "--sharp-frac",
        type=float,
        default=0.5,
        help="Fraction of |peak| defining peak width for automatic sharpness (default: 0.5).",
    )
    parser.add_argument(
        "--max-sharp-bins",
        type=int,
        default=3,
        help="Maximum distance bins >= sharp_frac * |peak| for a Sharp call (default: 3).",
    )
    parser.add_argument(
        "--min-abs-peak",
        type=float,
        default=0.15,
        help="Minimum |log2(real/control)| peak magnitude for a Sharp call (default: 0.15).",
    )
    return parser.parse_args()


def make_motif_pair_id(df):
    """Build the canonical motif_pair string used by the old Java Treeview export."""
    return (
        df["motif_a_id"].astype(str)
        + "_"
        + df["motif_b_id"].astype(str)
        + "_"
        + df["motif_a_name"].astype(str)
        + "_"
        + df["motif_b_name"].astype(str)
        + "_"
        + df["motif_a_orientation"].astype(str)
        + "_"
        + df["motif_b_orientation"].astype(str)
    )


def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    norm_df = pd.read_csv(args.norm_tsv, sep="\t").drop_duplicates(subset=JOIN_COLS)
    summary_df = pd.read_csv(args.summary_tsv, sep="\t").drop_duplicates(subset=JOIN_COLS)

    dist_cols = [c for c in norm_df.columns if c.endswith("bp")]
    dist_bp = np.array([int(c[:-2]) for c in dist_cols])

    merged = pd.merge(norm_df[JOIN_COLS + dist_cols], summary_df, on=JOIN_COLS, how="inner")
    merged["motif_pair"] = make_motif_pair_id(merged)

    # Log2 cooperativity matrix with exact signed peak (fixing the old abs().max()*sign(.max()) bug)
    raw_vals = merged[dist_cols].to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        log2_mat = np.log2(raw_vals)

    abs_mat = np.where(np.isfinite(log2_mat), np.abs(log2_mat), -np.inf)
    peak_idx = np.argmax(abs_mat, axis=1)
    row_idx = np.arange(len(merged))
    signed_peak = log2_mat[row_idx, peak_idx]
    peak_dist = dist_bp[peak_idx]

    thresh = args.sharp_frac * np.abs(signed_peak)[:, None]
    n_bins_above = np.sum(np.isfinite(log2_mat) & (np.abs(log2_mat) >= thresh), axis=1)

    merged["signed_abs_max_coop"] = signed_peak
    merged["peak_distance_bp"] = peak_dist
    merged["n_bins_above_half_max"] = n_bins_above

    if args.sharp_list:
        sharp_ids = set(pd.read_csv(args.sharp_list, sep="\t", header=None)[0].astype(str).str.strip())
        merged["is_sharp"] = merged["motif_pair"].isin(sharp_ids)
        mode_str = f"manual list ({args.sharp_list}, {len(sharp_ids)} IDs)"
    else:
        merged["is_sharp"] = (
            (merged["Interaction_Type"] == "Distance-Dependent")
            & (merged["n_bins_above_half_max"] <= args.max_sharp_bins)
            & (merged["signed_abs_max_coop"].abs() >= args.min_abs_peak)
        )
        mode_str = (
            f"automatic (<= {args.max_sharp_bins} bins >= {args.sharp_frac:.2f} * |peak|, "
            f"|peak| >= {args.min_abs_peak:.2f})"
        )

    merged["is_sharp_pos"] = merged["is_sharp"] & (merged["Directionality"] == "Positive")
    merged["is_sharp_neg"] = merged["is_sharp"] & (merged["Directionality"] == "Negative")

    # Per-orientation output
    per_ori_cols = JOIN_COLS + [
        "motif_pair",
        "Interaction_Type",
        "Directionality",
        "signed_abs_max_coop",
        "peak_distance_bp",
        "n_bins_above_half_max",
        "is_sharp",
    ]
    per_ori_out = os.path.join(args.output_folder, "per_orientation_sharp_calls.tsv")
    merged[per_ori_cols].to_csv(per_ori_out, sep="\t", index=False)

    # Save Distance-Dependent-only normalized matrix formatted for Cluster 3.0 / Java Treeview
    # (values are raw real/control ratios, so pass `-l` to Cluster 3.0 to log2-transform symmetrically)
    dd_rows = merged[merged["Interaction_Type"] == "Distance-Dependent"][["motif_pair"] + dist_cols]
    dd_out = os.path.join(os.path.dirname(os.path.abspath(args.norm_tsv)), "motif_per_residue_normalized_dd.tsv")
    dd_rows.to_csv(dd_out, sep="\t", index=False)
    print(f"[2_summarize_orientation_classes] Saved {len(dd_rows):,} Distance-Dependent profiles to {dd_out}")

    # Per-pair A_D_I class encoding (Additive, Distance-Dependent, Distance-Independent)
    type_counts = (
        merged.groupby(PAIR_COLS)["Interaction_Type"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=INTERACTION_CLASSES, fill_value=0)
        .reset_index()
    )
    type_counts["Class"] = (
        type_counts["Additive"].astype(str)
        + "_"
        + type_counts["Distance-Dependent"].astype(str)
        + "_"
        + type_counts["Distance-Independent"].astype(str)
    )
    type_counts["n_unique_types"] = (type_counts[INTERACTION_CLASSES] > 0).sum(axis=1)
    type_counts["orientation_biased"] = type_counts["n_unique_types"] >= 2

    sharp_agg = (
        merged.groupby(PAIR_COLS)
        .agg(
            n_orientations=("motif_pair", "size"),
            n_sharp=("is_sharp", "sum"),
            n_sharp_pos=("is_sharp_pos", "sum"),
            n_sharp_neg=("is_sharp_neg", "sum"),
            peak_idx_pair=("signed_abs_max_coop", lambda s: np.nanargmax(np.abs(s.to_numpy())) if np.isfinite(s.to_numpy()).any() else 0),
        )
        .reset_index()
    )

    # Pull strongest orientation's signed peak & distance per pair
    pair_best = (
        merged.assign(_abs_peak=merged["signed_abs_max_coop"].abs())
        .sort_values("_abs_peak", ascending=False, na_position="last")
        .drop_duplicates(subset=PAIR_COLS)[
            PAIR_COLS + ["signed_abs_max_coop", "peak_distance_bp", "motif_a_orientation", "motif_b_orientation"]
        ]
        .rename(
            columns={
                "signed_abs_max_coop": "peak_signed_abs_max",
                "peak_distance_bp": "best_peak_distance_bp",
                "motif_a_orientation": "best_ori_a",
                "motif_b_orientation": "best_ori_b",
            }
        )
    )

    pair_summary = (
        type_counts.merge(sharp_agg.drop(columns=["peak_idx_pair"]), on=PAIR_COLS, how="inner")
        .merge(pair_best, on=PAIR_COLS, how="inner")
        .sort_values("peak_signed_abs_max", key=lambda s: s.abs(), ascending=False, na_position="last")
        .reset_index(drop=True)
    )

    summary_out = os.path.join(args.output_folder, "orientation_class_summary.tsv")
    pair_summary.to_csv(summary_out, sep="\t", index=False)

    # Subset 1: POU5F1::SOX2-like (3 Additive, 1 Distance-Dependent & Sharp Positive)
    class_310_syn = pair_summary[
        (pair_summary["Class"] == "3_1_0") & (pair_summary["n_sharp_pos"] == 1)
    ].sort_values("peak_signed_abs_max", ascending=False)
    out_310 = os.path.join(args.output_folder, "class_3_1_0_synergistic.tsv")
    class_310_syn.to_csv(out_310, sep="\t", index=False)

    # Subset 2: Two-orientation sharp (e.g., palindromic like NFE2L2-NEUROG1)
    class_220_sharp = pair_summary[
        (pair_summary["Class"] == "2_2_0") & (pair_summary["n_sharp"] >= 1)
    ].sort_values("peak_signed_abs_max", key=lambda s: s.abs(), ascending=False)
    out_220 = os.path.join(args.output_folder, "class_2_2_0_sharp.tsv")
    class_220_sharp.to_csv(out_220, sep="\t", index=False)

    n_pairs = len(pair_summary)
    n_biased = int(pair_summary["orientation_biased"].sum())
    n_sharp_pos_pairs = int((pair_summary["n_sharp_pos"] >= 1).sum())
    n_sharp_neg_pairs = int((pair_summary["n_sharp_neg"] >= 1).sum())

    print(f"[2_summarize_orientation_classes] Sharpness mode: {mode_str}")
    print(f"[2_summarize_orientation_classes] Total pairs: {n_pairs:,} | Orientation-biased: {n_biased:,} ({100.0 * n_biased / n_pairs:.1f}%)")
    print(f"[2_summarize_orientation_classes] Pairs with >=1 Sharp Positive: {n_sharp_pos_pairs:,} | >=1 Sharp Negative: {n_sharp_neg_pairs:,}")
    print(f"[2_summarize_orientation_classes] 3_1_0 synergistic (POU5F1::SOX2-like): {len(class_310_syn):,} | 2_2_0 sharp: {len(class_220_sharp):,}")
    print(f"[2_summarize_orientation_classes] Saved tables to {args.output_folder}")


if __name__ == "__main__":
    main()
