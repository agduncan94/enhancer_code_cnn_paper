# ####################################################################################################################
# 3_compare_motif_occurrence_and_effect.py
#
# Compare motif occurrence log odds with motif effect sizes from STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from adjustText import adjust_text
import matplotlib.patheffects as path_effects

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

plt.rcParams.update({"font.size": 14})
plt.rcParams["figure.constrained_layout.use"] = True

GROUP_COLORS = {
    "Neutral": "tab:grey",
    "Activator": "tab:red",
    "Repressor": "tab:cyan",
}

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def load_motif_names(motif_db_path):
    """Parse motif IDs and names from a motif FASTA header file."""
    records = []
    with open(motif_db_path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                parts = line[1:].split(maxsplit=1)
                motif_id = parts[0]
                motif_name = parts[1] if len(parts) > 1 else None
                records.append({"id": motif_id, "name": motif_name})
    return pd.DataFrame(records)


def prepare_starr_df(path, motif_names_and_ids):
    """Read a STARR-seq motif table and add motif names and plotting fields."""
    df = pd.read_csv(path, sep="\t")
    df.rename(columns={"motif_id": "id"}, inplace=True)
    df = pd.merge(df, motif_names_and_ids, on="id", how="inner")
    df["neg_log10_p_value"] = -np.log10(df["FDR_p_value"] + 1e-300)
    df["color"] = np.where(
        df["FDR_p_value"] < 0.05,
        np.where(df["log_odds"] > 0, "red", "blue"),
        "grey",
    )
    return df


def plot_2il_vs_sl_log_odds(starr_seq_df, figure_folder):
    """Plot 2iL log odds against SL log odds and annotate strong outliers."""
    fig, ax = plt.subplots()
    ax.scatter(starr_seq_df["log_odds_x"], starr_seq_df["log_odds_y"], s=5)
    ax.axhline(0, color="darkgray", linestyle="--")
    ax.axvline(0, color="darkgray", linestyle="--")
    ax.set_title("2iL Log Odds vs. SL Log Odds")
    ax.set_xlabel("2iL Log Odds")
    ax.set_ylabel("SL Log Odds")

    texts = []
    for _, row in starr_seq_df.iterrows():
        if abs(row["log_odds_x"]) > 2 or abs(row["log_odds_y"]) > 2:
            texts.append(
                ax.annotate(
                    row["name"],
                    (row["log_odds_x"], row["log_odds_y"]),
                    fontsize=12,
                    ha="right",
                )
            )

    if texts:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="->", color="black"))

    save_figure(fig, figure_folder, "peaks_2il_vs_sl_log_odds")
def save_figure(fig, figure_folder, output_prefix):
    """Save a figure as both PNG and 300-DPI SVG and close it."""
    fig.savefig(f"{figure_folder}/{output_prefix}.png", bbox_inches="tight", dpi=300)
    fig.savefig(
        f"{figure_folder}/{output_prefix}.svg",
        format="svg",
        bbox_inches="tight",
        dpi=300,
    )
    plt.close(fig)


def plot_log_odds_vs_effect_size(
    combined_df,
    condition,
    figure_folder,
    output_prefix,
    annotate=True,
    highlight_names=None,
):
    """Plot motif enrichment (log odds) against GIA effect size (Cohen's d)."""
    type_col = f"type_{condition}"
    cd_col = f"motif_cd_{condition}"
    name_col = "name_x" if "name_x" in combined_df.columns else "name"

    with plt.rc_context({"figure.constrained_layout.use": False}):
        fig, ax = plt.subplots(figsize=(7.2, 5.8))
        fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.15)

        # Plot Neutral underneath (zorder=1), Repressors and Activators on top (zorder=3)
        layers = [
            ("Neutral", "gainsboro", "Neutral", 1, 0.65),
            ("Repressor", "tab:cyan", "Repressors", 3, 0.95),
            ("Activator", "tab:red", "Activators", 3, 0.95),
        ]
        for group_key, color, legend_label, z, alpha in layers:
            sub = combined_df[combined_df[type_col] == group_key]
            ax.scatter(
                sub["log_odds"],
                sub[cd_col],
                c=color,
                s=24,
                label=legend_label,
                edgecolors="black",
                linewidths=0.6,
                alpha=alpha,
                zorder=z,
            )

        ax.axhline(0, color="darkgrey", linestyle="--", zorder=0)
        ax.axvline(0, color="darkgrey", linestyle="--", zorder=0)

        # Pad x and y limits so top-right outliers (TP53/TP73) have room above and right
        xmin, xmax = combined_df["log_odds"].min(), combined_df["log_odds"].max()
        ymin, ymax = combined_df[cd_col].min(), combined_df[cd_col].max()
        ax.set_xlim(xmin - 0.35, xmax + 0.65)
        ax.set_ylim(ymin - 0.35, ymax + 0.85)

        if annotate:
            if highlight_names is None:
                highlight_names = [
                    "TP53",
                    "TP63",
                    "TP73",
                    "POU2F1::SOX2",
                    "Pou5f1::Sox2",
                    "Nfe2l2",
                    "Bach1::Mafk",
                    "KLF4",
                    "ESRRB",
                    "NFIX",
                    "NFIC",
                    "NFIA",
                    "REST",
                ]

            label_df = (
                combined_df[
                    combined_df[name_col].isin(highlight_names)
                    & (combined_df[type_col] != "Neutral")
                ]
                .assign(_abs_cd=lambda d: d[cd_col].abs())
                .sort_values("_abs_cd", ascending=False)
                .drop_duplicates(subset=[name_col])
            )

            # Give extra bottom headroom so repressor labels can stagger vertically
            ax.set_ylim(ymin - 0.60, ymax + 0.85)

            # Draw a crisp outer ring around the specific highlighted points
            ax.scatter(
                label_df["log_odds"],
                label_df[cd_col],
                s=65,
                facecolors="none",
                edgecolors="black",
                linewidths=1.3,
                zorder=4,
            )

            fig.canvas.draw()
            texts = []
            for _, row in label_df.iterrows():
                txt_color = "#8B0000" if row[type_col] == "Activator" else "#005F73"
                txt = ax.text(
                    row["log_odds"],
                    row[cd_col],
                    row[name_col],
                    fontsize=10.5,
                    fontweight="bold",
                    color=txt_color,
                    zorder=5,
                )
                txt.set_path_effects([
                    path_effects.Stroke(linewidth=2.8, foreground="white"),
                    path_effects.Normal(),
                ])
                texts.append(txt)

            if texts:
                adjust_text(
                    texts,
                    x=combined_df["log_odds"].tolist(),
                    y=combined_df[cd_col].tolist(),
                    ax=ax,
                    arrowprops=dict(
                        arrowstyle="-",
                        color="#333333",
                        lw=0.9,
                        shrinkA=0,
                        shrinkB=4,
                    ),
                    expand_points=(1.8, 2.1),
                    expand_text=(1.35, 1.6),
                )

        ax.set_title(f"STARR-seq {condition.upper()} Enhancers", fontsize=15)
        ax.set_xlabel("Motif Enrichment (Log Odds)", fontsize=13)
        ax.set_ylabel("Motif Effect Size (Cohen's d)", fontsize=13)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=11)

        save_figure(fig, figure_folder, output_prefix)


def merge_and_export_condition(starr_df, effect_df, condition, output_folder):
    """Merge enrichment and effect-size tables for a condition and export to TSV."""
    combined_df = pd.merge(starr_df, effect_df, on="id", how="inner")
    combined_df.to_csv(
        f"{output_folder}/peaks_{condition}.motif_importance_and_log_odds.tsv",
        sep="\t",
        index=False,
    )
    return combined_df


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    starr_2il_path = sys.argv[1]
    starr_sl_path = sys.argv[2]
    motif_effect_size_path = sys.argv[3]
    output_folder = sys.argv[4]
    motif_db = sys.argv[5]

    figure_folder = f"{output_folder}/figures"
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(figure_folder, exist_ok=True)

    # Load motif metadata and STARR-seq enrichment tables
    motif_names_and_ids = load_motif_names(motif_db)
    starr_2il_df = prepare_starr_df(starr_2il_path, motif_names_and_ids)
    starr_sl_df = prepare_starr_df(starr_sl_path, motif_names_and_ids)

    # Plot 2iL vs. SL log odds
    starr_seq_df = pd.merge(starr_2il_df, starr_sl_df, on="name", how="inner")
    plot_2il_vs_sl_log_odds(starr_seq_df, figure_folder)

    # Load GIA effect sizes
    starr_seq_effect_df = pd.read_csv(motif_effect_size_path, sep="\t")
    starr_seq_effect_df.rename(columns={"motif_id": "id"}, inplace=True)

    # Merge, plot, and save 2iL results
    starr_seq_2il_combined_df = merge_and_export_condition(
        starr_2il_df, starr_seq_effect_df, "2il", output_folder
    )
    plot_log_odds_vs_effect_size(
        starr_seq_2il_combined_df,
        condition="2il",
        figure_folder=figure_folder,
        output_prefix="peaks_2il_log_odds_vs_effect_size",
        annotate=True,
    )

    # Merge, plot, and save SL results
    starr_seq_sl_combined_df = merge_and_export_condition(
        starr_sl_df, starr_seq_effect_df, "sl", output_folder
    )
    plot_log_odds_vs_effect_size(
        starr_seq_sl_combined_df,
        condition="sl",
        figure_folder=figure_folder,
        output_prefix="starr_seq_log_odds_vs_effect_size_sl",
        annotate=False,
    )

    # Print summary counts
    print("2iL STARR-seq:")
    print(starr_seq_2il_combined_df["type_2il"].value_counts())
    print("\nSL STARR-seq:")
    print(starr_seq_sl_combined_df["type_sl"].value_counts())


if __name__ == "__main__":
    main()