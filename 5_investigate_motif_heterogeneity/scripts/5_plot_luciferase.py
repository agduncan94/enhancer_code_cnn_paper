# ####################################################################################################################
# 5_plot_luciferase.py
#
# Normalizes luciferase assay replicates to pPOU5F1, runs t-tests with Bonferroni correction,
# and plots a barplot with individual replicate points and significance annotations.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind
from statannotations.Annotator import Annotator
from statsmodels.stats.multitest import multipletests

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


DISPLAY_LABELS = {
    "pPOU5F1": "pPOU5F1\n(Promoter)",
    "TP53_0": "Background\n(0× TP53)",
    "TP53_1": "Background\n(+1× TP53)",
    "SRR111": "SRR111\n(+ Control)",
}


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Plot relative luciferase activity with Bonferroni-corrected t-test annotations."
    )
    parser.add_argument(
        "luciferase_file",
        nargs="?",
        default="data/luciferase_data.tsv",
        help="Path to luciferase TSV file (default: data/luciferase_data.tsv).",
    )
    parser.add_argument(
        "output_folder",
        nargs="?",
        default="./output/luciferase/",
        help="Directory to save figure and stats TSV (default: ./output/luciferase/).",
    )
    parser.add_argument(
        "--control-col",
        default="pPOU5F1",
        help="Control column name to normalize each replicate against (default: pPOU5F1).",
    )
    return parser.parse_args()


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    luciferase_data = pd.read_csv(args.luciferase_file, sep="\t")
    control_col = args.control_col

    # Normalize each replicate row by the control condition
    luciferase_norm = luciferase_data.copy()
    for col in luciferase_data.columns:
        if col != "Replicate":
            luciferase_norm[col] = luciferase_data[col] / luciferase_data[control_col]

    luciferase_long = luciferase_norm.melt(
        id_vars="Replicate", var_name="Sequence", value_name="Activity"
    )

    # Pairwise comparisons: all sequences vs. control, plus TP53_0 vs. TP53_1
    pairs = [
        (control_col, col)
        for col in luciferase_norm.columns
        if col not in (control_col, "Replicate")
    ]
    if "TP53_0" in luciferase_norm.columns and "TP53_1" in luciferase_norm.columns:
        pairs.append(("TP53_0", "TP53_1"))

    ttest_results = []
    for group1, group2 in pairs:
        t_stat, p_value = ttest_ind(luciferase_norm[group1], luciferase_norm[group2])
        ttest_results.append(
            {
                "group1": group1,
                "group2": group2,
                "t_stat": float(t_stat),
                "p_value": float(p_value),
            }
        )

    results_df = pd.DataFrame(ttest_results)
    reject, pvals_corrected, _, _ = multipletests(results_df["p_value"], method="bonferroni")
    results_df["p_value_bonferroni"] = pvals_corrected
    results_df["significant"] = reject

    print("T-test results (Bonferroni-corrected):")
    for row in results_df.itertuples(index=False):
        print(
            f"Comparing {row.group1} vs {row.group2}: "
            f"t = {row.t_stat:.4f}, raw p = {row.p_value:.4e}, "
            f"Bonferroni p = {row.p_value_bonferroni:.4e}, Significant = {row.significant}"
        )

    stats_tsv = os.path.join(args.output_folder, "luciferase_ttest_results.tsv")
    results_df.to_csv(stats_tsv, sep="\t", index=False)

    sns.set_theme(style="ticks")
    plt.rcParams["figure.constrained_layout.use"] = True
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.barplot(
        data=luciferase_long,
        x="Sequence",
        y="Activity",
        hue="Sequence",
        palette="colorblind",
        errorbar="se",
        capsize=0.1,
        err_kws={"linewidth": 1.5},
        alpha=0.7,
        legend=False,
        ax=ax,
    )
    sns.stripplot(
        data=luciferase_long,
        x="Sequence",
        y="Activity",
        color=".2",
        size=6,
        jitter=False,
        ax=ax,
    )

    annotator = Annotator(ax, pairs, data=luciferase_long, x="Sequence", y="Activity")
    annotator.configure(
        test="t-test_ind",
        text_format="star",
        loc="inside",
        verbose=2,
        comparisons_correction="bonferroni",
    )
    annotator.apply_and_annotate()

    sns.despine(ax=ax)
    ax.set_ylabel("Relative Luciferase Activity to pPOU5F1\n(Firefly/Renilla)")
    ax.set_xlabel("Sequences")
    display_labels = [DISPLAY_LABELS.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()]
    ax.set_xticklabels(display_labels)

    fig.savefig(os.path.join(args.output_folder, "luciferase_activity_barplot.png"), dpi=300)
    fig.savefig(
        os.path.join(args.output_folder, "luciferase_activity_barplot.svg"),
        format="svg",
        dpi=300,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
