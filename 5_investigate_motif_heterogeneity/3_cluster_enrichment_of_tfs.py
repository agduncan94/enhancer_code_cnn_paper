# ####################################################################################################################
# 3_cluster_enrichment_of_tfs.py
#
# Perform Fisher's exact test to check for enrichment of TF ChIP-seq binding in one or more
# enhancer clusters compared to all other STARR-seq peaks.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pybedtools
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Test TF ChIP-seq enrichment across one or more cluster ID files."
    )
    parser.add_argument(
        "cluster_path",
        help="Path to a single cluster ID file or a directory of cluster ID files.",
    )
    parser.add_argument(
        "starr_seq_bed_file",
        help="Path to all STARR-seq peaks BED/narrowPeak file.",
    )
    parser.add_argument(
        "tf_bed_path",
        help="Path to a single TF ChIP-seq .bed file or a directory of .bed files.",
    )
    parser.add_argument(
        "output_folder",
        help="Directory to save enrichment results TSV(s).",
    )
    parser.add_argument(
        "--cluster-name",
        default=None,
        help="Optional cluster name when cluster_path is a single file (defaults to filename stem).",
    )
    return parser.parse_args()


def load_cluster_ids(cluster_list_path, all_starr_ids):
    """Load sequence IDs from a cluster file and intersect with STARR-seq peak IDs."""
    raw_ids = pd.read_csv(cluster_list_path, header=None)[0].astype(str)
    cleaned_ids = {seq_id.split("::")[0].strip() for seq_id in raw_ids}
    return cleaned_ids & all_starr_ids


def compute_tf_overlaps(starr_bed, tf_files):
    """Intersect STARR-seq peaks once per TF BED file and return {tf_name: set_of_peak_ids}."""
    overlaps = {}
    for tf_file in tf_files:
        tf_name = os.path.splitext(os.path.basename(tf_file))[0]
        tf_bed = pybedtools.BedTool(tf_file)
        overlaps[tf_name] = {feature.name for feature in starr_bed.intersect(tf_bed, u=True)}
    return overlaps


def test_cluster_against_tfs(cluster_name, cluster_ids, tf_overlaps, total_sequences):
    """Compute Fisher's exact test for one cluster against all TFs."""
    num_cluster = len(cluster_ids)
    num_other = total_sequences - num_cluster
    rows = []

    for tf_name, all_overlap_ids in tf_overlaps.items():
        num_overlap_cluster = len(all_overlap_ids & cluster_ids)
        num_overlap_other = len(all_overlap_ids - cluster_ids)

        contingency_table = [
            [num_overlap_cluster, num_cluster - num_overlap_cluster],
            [num_overlap_other, num_other - num_overlap_other],
        ]
        oddsratio, p_value = fisher_exact(contingency_table)

        rows.append(
            {
                "cluster_name": cluster_name,
                "tf": tf_name,
                "n_cluster": num_cluster,
                "n_cluster_overlap": num_overlap_cluster,
                "n_other": num_other,
                "n_other_overlap": num_overlap_other,
                "odds_ratio": float(oddsratio),
                "p_value": float(p_value),
            }
        )

    df = pd.DataFrame(rows)
    if len(df) > 1:
        _, df["fdr"], _, _ = multipletests(df["p_value"], method="fdr_bh")
    else:
        df["fdr"] = df["p_value"]
    return df.sort_values("p_value").reset_index(drop=True)


def plot_enrichment_heatmap(combined_df, output_folder):
    """Plot a log2(odds ratio) heatmap across clusters and ChIP-seq TFs with FDR stars."""
    if combined_df.empty:
        return

    vmax = 3.5
    plot_df = combined_df.copy()

    def safe_log2_or(or_val):
        if np.isinf(or_val):
            return vmax
        if or_val <= 0:
            return -vmax
        return float(np.log2(or_val))

    plot_df["log2_odds_ratio_plot"] = plot_df["odds_ratio"].apply(safe_log2_or)
    fdr_col = "fdr_global" if "fdr_global" in plot_df.columns else "fdr"

    or_mat = plot_df.pivot(index="cluster_name", columns="tf", values="log2_odds_ratio_plot")
    fdr_mat = plot_df.pivot(index="cluster_name", columns="tf", values=fdr_col)

    cluster_sizes = plot_df.drop_duplicates("cluster_name").set_index("cluster_name")["n_cluster"]
    y_labels = [f"{cid} (n={int(cluster_sizes[cid]):,})" for cid in or_mat.index]

    plot_vals = or_mat.fillna(0.0).to_numpy()

    plt.rcParams.update({"font.size": 10})
    fig_h = max(4.0, 0.5 * len(or_mat.index) + 2.0)
    fig_w = max(8.5, 0.45 * len(or_mat.columns) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(plot_vals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(len(or_mat.index)):
        for j in range(len(or_mat.columns)):
            fdr = fdr_mat.iloc[i, j]
            if pd.isna(fdr):
                continue
            star = "***" if fdr <= 1e-3 else "**" if fdr <= 1e-2 else "*" if fdr <= 0.05 else ""
            if star:
                txt_color = "white" if abs(plot_vals[i, j]) > 1.8 else "black"
                ax.text(j, i, star, ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")

    ax.set_xticks(np.arange(len(or_mat.columns)))
    ax.set_xticklabels(or_mat.columns, rotation=90)
    ax.set_yticks(np.arange(len(or_mat.index)))
    ax.set_yticklabels(y_labels)
    ax.set_title("ChIP-seq TF Enrichment by Cluster (* FDR ≤ 0.05, ** ≤ 0.01, *** ≤ 0.001)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("log2(Odds Ratio)")

    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, "cluster_tf_enrichment_heatmap.png"), dpi=300)
    fig.savefig(os.path.join(output_folder, "cluster_tf_enrichment_heatmap.svg"), format="svg", dpi=300)
    plt.close(fig)


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    starr_bed = pybedtools.BedTool(args.starr_seq_bed_file)
    all_starr_ids = {feature.name for feature in starr_bed}
    total_sequences = len(all_starr_ids)
    print(f"Total number of sequences in the STARR-seq dataset: {total_sequences}")

    if os.path.isdir(args.tf_bed_path):
        tf_files = [
            os.path.join(args.tf_bed_path, f)
            for f in sorted(os.listdir(args.tf_bed_path))
            if f.endswith(".bed")
        ]
    else:
        tf_files = [args.tf_bed_path]

    print(f"Computing STARR-seq overlaps for {len(tf_files)} TF BED file(s)...")
    tf_overlaps = compute_tf_overlaps(starr_bed, tf_files)

    if os.path.isdir(args.cluster_path):
        cluster_files = [
            (
                os.path.splitext(f)[0],
                os.path.join(args.cluster_path, f),
            )
            for f in sorted(os.listdir(args.cluster_path))
            if not f.startswith(".") and os.path.isfile(os.path.join(args.cluster_path, f))
        ]
    else:
        c_name = args.cluster_name or os.path.splitext(os.path.basename(args.cluster_path))[0]
        cluster_files = [(c_name, args.cluster_path)]

    all_results = []
    for cluster_name, cluster_file in cluster_files:
        cluster_ids = load_cluster_ids(cluster_file, all_starr_ids)
        print(f"Testing cluster '{cluster_name}' (n = {len(cluster_ids)})...")

        df = test_cluster_against_tfs(cluster_name, cluster_ids, tf_overlaps, total_sequences)
        per_cluster_tsv = os.path.join(args.output_folder, f"{cluster_name}_tf_enrichment.tsv")
        df.to_csv(per_cluster_tsv, sep="\t", index=False)
        all_results.append(df)

    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)
        if len(all_results) > 1:
            _, combined_df["fdr_global"], _, _ = multipletests(combined_df["p_value"], method="fdr_bh")
            combined_out = os.path.join(args.output_folder, "all_clusters_tf_enrichment.tsv")
            combined_df.to_csv(combined_out, sep="\t", index=False)
            print(f"Saved combined enrichment table to {combined_out}")
        else:
            print(all_results[0].to_string(index=False))

        plot_enrichment_heatmap(combined_df, args.output_folder)


if __name__ == "__main__":
    main()
