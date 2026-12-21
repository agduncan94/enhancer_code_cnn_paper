# #########################################################################################################################
# 7_quantify_perturbation_chip_pams.py
#
# Cluster-free quantification of DeepSTARR motif perturbations against:
#   1. ChIP-seq binding (Bound vs. Unbound among motif matches, with Mann-Whitney U + BH FDR and AUROC)
#   2. PAMS conservation (within-enhancer Top-k perturbed motifs vs. remaining motifs, paired Wilcoxon test)
#
# Uses uncentered PAMS z-scores and filters motif instances by PSSM relative score (default: >= 0.75).
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "figure.constrained_layout.use": True,
})

# Explicit aliases linking data/chip_data/*.bed basenames (uppercased) to JASPAR motif base names (uppercased).
CHIP_TO_MOTIF_ALIASES = {
    "OCT4": ["POU5F1::SOX2", "POU5F1", "POU2F1::SOX2"],
    "SOX2": ["SOX2", "POU5F1::SOX2"],
    "NMYC": ["MYCN"],
    "MAFK": ["MAFK", "BACH1::MAFK"],
    "TCFCP2L1": ["TFCP2L1", "TCFCP2L1"],
}

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Quantify DeepSTARR perturbations vs. ChIP-seq binding and PAMS conservation."
    )
    parser.add_argument(
        "output_dir",
        help="Base output directory from 5_investigate_motif_heterogeneity (e.g. ./output_ag_rc_full_val/).",
    )
    parser.add_argument(
        "--rel-threshold",
        type=float,
        default=0.75,
        help="Minimum PSSM relative score to count a motif match (default: 0.75).",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=20,
        help="Minimum number of bound and unbound enhancers required per TF (default: 20).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top perturbed motifs per enhancer for the paired PAMS test (default: 3).",
    )
    return parser.parse_args()


def bh_fdr(p_values):
    """Benjamini-Hochberg FDR correction preserving NaNs."""
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = p[valid]
    n = len(pv)
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    ranked = np.clip(ranked, 0.0, 1.0)
    qv = np.empty_like(pv)
    qv[order] = ranked
    q[valid] = qv
    return q


def compute_auroc(y_true, scores):
    """Compute AUROC via Mann-Whitney rank statistic (handles ties cleanly)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = stats.rankdata(s)
    u_stat = np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def split_motif_col(col):
    """Split 'NAME-MA0106.3' into ('NAME', 'MA0106.3')."""
    m = re.match(r"^(.*)-(MA\d+\.\d+)$", col)
    if m:
        return m.group(1), m.group(2)
    return col, col


def save_figure(fig, fig_dir, stem):
    """Save figure as PNG and SVG and close it."""
    png_dir = os.path.join(fig_dir, "png")
    svg_dir = os.path.join(fig_dir, "svg")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(svg_dir, exist_ok=True)
    fig.savefig(os.path.join(png_dir, f"{stem}.png"), dpi=300)
    fig.savefig(os.path.join(svg_dir, f"{stem}.svg"), format="svg", dpi=300)
    plt.close(fig)


def load_aligned_matrices(output_dir):
    """Load perturbation, relative motif score, ChIP overlap, and uncentered PAMS aligned by sequence_id."""
    pert_path = os.path.join(output_dir, "perturbations", "fold_changes_2il_sub.tsv")
    rel_path = os.path.join(output_dir, "motif_matches", "motif_matches_relative.tsv")
    chip_path = os.path.join(output_dir, "overlap_with_chipseq", "starr_chipseq_overlap_table.tsv")
    pams_path = os.path.join(output_dir, "pams", "pams_results.tsv")

    pert_df = pd.read_csv(pert_path, sep="\t")
    pert_df["sequence_id"] = pert_df["sequence_id"].astype(str)
    pert_df = pert_df.set_index("sequence_id")

    rel_df = pd.read_csv(rel_path, sep="\t")
    rel_df["sequence_id"] = rel_df["sequence_id"].astype(str).str.split("::").str[0]
    rel_df = rel_df.set_index("sequence_id")

    chip_df = pd.read_csv(chip_path, sep="\t")
    chip_df["sequence_id"] = chip_df["sequence_id"].astype(str)
    chip_df = chip_df.set_index("sequence_id")

    pams_df = pd.read_csv(pams_path, sep="\t")
    pams_df.rename(columns={pams_df.columns[0]: "sequence_id"}, inplace=True)
    pams_df["sequence_id"] = pams_df["sequence_id"].astype(str).str.replace(".fa", "", regex=False)
    pams_df = pams_df.set_index("sequence_id")
    pams_df.columns = [c.replace("_", "-") for c in pams_df.columns]

    shared_ids = (
        pert_df.index.intersection(rel_df.index)
        .intersection(chip_df.index)
        .intersection(pams_df.index)
    )
    pert_df = pert_df.loc[shared_ids]
    rel_df = rel_df.loc[shared_ids]
    chip_df = chip_df.loc[shared_ids]
    pams_df = pams_df.loc[shared_ids]

    motif_cols = [c for c in pert_df.columns if c in pams_df.columns]
    id_to_col = {}
    for col in motif_cols:
        _, mid = split_motif_col(col)
        if mid in rel_df.columns:
            id_to_col[mid] = col

    rel_aligned = rel_df[list(id_to_col.keys())].rename(columns=id_to_col)
    shared_motifs = list(id_to_col.values())

    print(
        f"[7_quantify] Aligned {len(shared_ids):,} enhancers x {len(shared_motifs)} motifs "
        f"| ChIP TFs: {len(chip_df.columns)}"
    )
    return pert_df[shared_motifs], rel_aligned[shared_motifs], chip_df, pams_df[shared_motifs]


def find_chip_motif_pairs(chip_cols, motif_cols):
    """Match ChIP-seq TF column names to corresponding JASPAR motif columns."""
    motif_by_base = {}
    for col in motif_cols:
        base, _ = split_motif_col(col)
        motif_by_base.setdefault(base.upper(), []).append(col)

    pairs = []
    for chip_tf in chip_cols:
        key = chip_tf.upper()
        candidates = list(CHIP_TO_MOTIF_ALIASES.get(key, [key]))
        if key not in candidates:
            candidates.insert(0, key)

        seen = set()
        for cand in candidates:
            for col in motif_by_base.get(cand, []):
                if col not in seen:
                    seen.add(col)
                    pairs.append((chip_tf, col))
    return pairs


def evaluate_chip_pairs(pairs, pert_df, rel_df, chip_df, rel_threshold, min_group_size):
    """Compare DeepSTARR perturbation importance between ChIP-bound and unbound motif matches."""
    rows = []
    for chip_tf, motif_col in pairs:
        mask = rel_df[motif_col] >= rel_threshold
        if mask.sum() == 0:
            continue

        y = chip_df.loc[mask, chip_tf].values.astype(int)
        importance = -pert_df.loc[mask, motif_col].values.astype(float)
        rel_scores = rel_df.loc[mask, motif_col].values.astype(float)

        n_bound = int(np.sum(y == 1))
        n_unbound = int(np.sum(y == 0))
        if n_bound < min_group_size or n_unbound < min_group_size:
            continue

        imp_b, imp_u = importance[y == 1], importance[y == 0]
        _, p_pert = stats.mannwhitneyu(imp_b, imp_u, alternative="two-sided")

        rows.append({
            "chip_tf": chip_tf,
            "motif": motif_col,
            "rel_threshold": rel_threshold,
            "n_total": int(mask.sum()),
            "n_bound": n_bound,
            "n_unbound": n_unbound,
            "median_imp_bound": float(np.median(imp_b)),
            "median_imp_unbound": float(np.median(imp_u)),
            "delta_imp": float(np.median(imp_b) - np.median(imp_u)),
            "p_val_pert": float(p_pert),
            "auroc_pert": compute_auroc(y, importance),
            "auroc_rel_score": compute_auroc(y, rel_scores),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df["fdr_pert"] = bh_fdr(df["p_val_pert"].values)
        df = df.sort_values("auroc_pert", ascending=False).reset_index(drop=True)
    return df


def analyze_pams_topk(pert_df, rel_df, pams_df, rel_threshold, top_k):
    """Within each enhancer, compare median PAMS z-score of the top-k perturbed motifs vs. remaining motifs."""
    imp_mat = -pert_df.values.astype(float)
    rel_mat = rel_df.values.astype(float)
    pams_mat = pams_df.values.astype(float)

    top_medians = []
    rest_medians = []
    for i in range(imp_mat.shape[0]):
        valid = (rel_mat[i] >= rel_threshold) & np.isfinite(pams_mat[i]) & np.isfinite(imp_mat[i])
        if int(np.sum(valid)) < top_k + 2:
            continue
        vi = imp_mat[i, valid]
        vp = pams_mat[i, valid]
        order = np.argsort(vi)[::-1]
        top_medians.append(float(np.median(vp[order[:top_k]])))
        rest_medians.append(float(np.median(vp[order[top_k:]])))

    if not top_medians:
        return {}, None

    top_arr = np.asarray(top_medians)
    rest_arr = np.asarray(rest_medians)
    diff = top_arr - rest_arr
    p_wilcox = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
    paired_stats = {
        "rel_threshold": rel_threshold,
        "top_k": top_k,
        "n_enhancers": len(top_arr),
        "median_pams_topk": float(np.median(top_arr)),
        "median_pams_rest": float(np.median(rest_arr)),
        "median_delta": float(np.median(diff)),
        "wilcoxon_p": p_wilcox,
    }
    return paired_stats, (rest_arr, top_arr)


# ====================================================================================================================
# Plotting
# ====================================================================================================================


def plot_pert_bound_vs_unbound(chip_summary, pert_df, rel_df, chip_df, fig_dir, rel_threshold):
    """2-box plot per TF: DeepSTARR perturbation importance for ChIP Unbound vs. Bound."""
    if chip_summary.empty:
        return

    records = []
    panel_meta = []
    for row in chip_summary.itertuples():
        mask = rel_df[row.motif] >= rel_threshold
        if mask.sum() == 0:
            continue
        imp = -pert_df.loc[mask, row.motif].values.astype(float)
        y = chip_df.loc[mask, row.chip_tf].values.astype(int)
        base_name, _ = split_motif_col(row.motif)
        label = f"{row.chip_tf} ({base_name})"
        panel_meta.append((label, row.fdr_pert, row.auroc_pert))
        for val, bound in zip(imp, y):
            records.append({
                "pair": label,
                "status": "Bound" if bound == 1 else "Unbound",
                "importance": val,
            })

    if not records:
        return

    plot_df = pd.DataFrame(records)
    n_panels = len(panel_meta)
    ncols = min(4, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.8 * nrows), squeeze=False)

    for idx, (ax, (label, fdr, auroc)) in enumerate(zip(axes.ravel(), panel_meta)):
        sub = plot_df[plot_df["pair"] == label]
        sns.boxplot(
            data=sub,
            x="status",
            y="importance",
            order=["Unbound", "Bound"],
            hue="status",
            hue_order=["Unbound", "Bound"],
            palette=["#bdbdbd", "#d62728"],
            showfliers=False,
            legend=False,
            ax=ax,
        )
        ax.axhline(0, color="grey", linestyle="--", linewidth=0.8)
        ax.set_title(f"{label}\nFDR={fdr:.2g} | AUROC={auroc:.2f}", fontsize=11)
        ax.set_xlabel("")
        ax.set_ylabel("Importance (-Δactivity)" if idx % ncols == 0 else "")

    for ax in axes.ravel()[n_panels:]:
        ax.axis("off")

    fig.suptitle(
        f"DeepSTARR Perturbation: ChIP-seq Unbound vs. Bound (rel_score ≥ {rel_threshold})",
        fontsize=14,
    )
    save_figure(fig, fig_dir, "perturbation_bound_vs_unbound")


def plot_auroc_comparison(chip_summary, fig_dir):
    """Bar plot comparing AUROC of DeepSTARR perturbation vs. PSSM rel_score for predicting ChIP binding."""
    if chip_summary.empty:
        return

    plot_df = chip_summary.copy()
    plot_df["label"] = plot_df["chip_tf"] + "\n(" + plot_df["motif"].apply(lambda c: split_motif_col(c)[0]) + ")"
    melted = plot_df.melt(
        id_vars=["label"],
        value_vars=["auroc_pert", "auroc_rel_score"],
        var_name="Metric",
        value_name="AUROC",
    )
    melted["Metric"] = melted["Metric"].map({
        "auroc_pert": "Perturbation (-Δactivity)",
        "auroc_rel_score": "PSSM rel_score",
    })

    fig, ax = plt.subplots(figsize=(max(7.0, 0.9 * len(plot_df)), 5.0))
    sns.barplot(
        data=melted,
        x="label",
        y="AUROC",
        hue="Metric",
        palette=["#d62728", "#7f7f7f"],
        ax=ax,
    )
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, zorder=0)
    ax.set_ylim(0.35, min(1.0, melted["AUROC"].max() + 0.08))
    ax.set_xlabel("")
    ax.set_ylabel("AUROC (ChIP bound vs. unbound)")
    ax.set_title("Predicting ChIP-seq Binding Among Motif Matches")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, fig_dir, "chip_auroc_comparison")


def plot_pams_topk_vs_rest(paired_arrays, paired_stats, top_k, fig_dir):
    """2-box plot comparing within-enhancer median PAMS of Other motifs vs. Top-k perturbed motifs."""
    if paired_arrays is None or not paired_stats:
        return

    rest_arr, top_arr = paired_arrays
    rest_label = "Other motifs"
    top_label = f"Top-{top_k} perturbed"
    plot_df = pd.DataFrame({
        "group": [rest_label] * len(rest_arr) + [top_label] * len(top_arr),
        "pams": np.concatenate([rest_arr, top_arr]),
    })
    order = [rest_label, top_label]

    fig, ax = plt.subplots(figsize=(5.0, 5.0))
    sns.boxplot(
        data=plot_df,
        x="group",
        y="pams",
        order=order,
        hue="group",
        hue_order=order,
        palette=["#bdbdbd", "#d62728"],
        showfliers=False,
        legend=False,
        ax=ax,
    )
    ax.axhline(0, color="grey", linestyle="--", linewidth=0.9)
    ax.set_xlabel("")
    ax.set_ylabel("Median PAMS Z-score per enhancer")
    ax.set_title(
        f"Within-Enhancer Conservation\n"
        f"(n={paired_stats['n_enhancers']:,}, Δ={paired_stats['median_delta']:+.2f}, p={paired_stats['wilcoxon_p']:.1e})",
        fontsize=12.5,
    )
    save_figure(fig, fig_dir, "pams_topk_vs_rest")


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    out_dir = os.path.join(args.output_dir, "quantification")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    pert_df, rel_df, chip_df, pams_df = load_aligned_matrices(args.output_dir)
    pairs = find_chip_motif_pairs(list(chip_df.columns), list(pert_df.columns))
    print(f"[7_quantify] Matched {len(pairs)} ChIP-TF <-> motif pairs (rel_threshold={args.rel_threshold})")
    for chip_tf, motif_col in pairs:
        print(f"    {chip_tf:10s} <-> {motif_col}")

    # 1. ChIP-seq: Bound vs. Unbound + AUROC
    chip_summary = evaluate_chip_pairs(
        pairs, pert_df, rel_df, chip_df, args.rel_threshold, args.min_group_size
    )
    chip_out = os.path.join(out_dir, "chip_bound_vs_unbound.tsv")
    chip_summary.to_csv(chip_out, sep="\t", index=False)
    print(f"[7_quantify] Saved ChIP bound-vs-unbound ({len(chip_summary)} pairs) to {chip_out}")
    if not chip_summary.empty:
        print(
            f"[7_quantify] Median AUROC -> Perturbation: {chip_summary['auroc_pert'].median():.3f} | "
            f"PSSM rel_score: {chip_summary['auroc_rel_score'].median():.3f}"
        )

    # 2. PAMS: Within-enhancer Top-k perturbed vs. remaining motifs
    paired_stats, paired_arrays = analyze_pams_topk(
        pert_df, rel_df, pams_df, args.rel_threshold, args.top_k
    )
    if paired_stats:
        pams_out = os.path.join(out_dir, "pams_topk_vs_rest.tsv")
        pd.DataFrame([paired_stats]).to_csv(pams_out, sep="\t", index=False)
        print(
            f"[7_quantify] Within-enhancer top-{args.top_k} vs rest (n={paired_stats['n_enhancers']:,}): "
            f"median ΔPAMS={paired_stats['median_delta']:+.3f} (Wilcoxon p={paired_stats['wilcoxon_p']:.2e})"
        )

    # Figures
    plot_pert_bound_vs_unbound(chip_summary, pert_df, rel_df, chip_df, fig_dir, args.rel_threshold)
    plot_auroc_comparison(chip_summary, fig_dir)
    plot_pams_topk_vs_rest(paired_arrays, paired_stats, args.top_k, fig_dir)
    print(f"[7_quantify] Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
