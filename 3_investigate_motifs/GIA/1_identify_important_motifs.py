# ####################################################################################################################
# 1_identify_important_motifs.py
#
# Determines the effect size for each motif in a given motif database by inserting the motif consensus
# into background sequences and predicting their activity with a trained DeepSTARR model.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import random
from random import randint, randrange

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from scipy import stats
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

ALPHABET = "ACGT"

# Update font size by 1.25x
plt.rcParams.update({"font.size": 15})
plt.rcParams["figure.constrained_layout.use"] = True

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Identify important motifs via Global Importance Analysis (GIA)."
    )
    parser.add_argument("model_path_prefix", help="Prefix for Keras model (.json and .h5).")
    parser.add_argument(
        "num_sequences_per_motif",
        type=int,
        help="Number of random background sequences to generate per motif.",
    )
    parser.add_argument("output_folder", help="Directory to write results, FASTAs, and figures.")
    parser.add_argument("motif_db_path", help="Path to motif consensus TSV file.")
    parser.add_argument("--seq-len", type=int, default=700, help="Background sequence length (default: 700).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU device ID for CUDA_VISIBLE_DEVICES (set before importing TensorFlow).",
    )
    parser.add_argument(
        "--create-figures",
        action="store_true",
        help="Generate per-motif activity boxplots (disabled by default).",
    )
    return parser.parse_args()

def reverse_complement(dna):
    """Performs reverse complement on the given DNA sequence"""
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    return ''.join([complement[base] for base in dna[::-1]])

def one_hot_encode(seqs, standardize=None):
    """One-hot encodes all the sequences."""
    one_hot_data = []
    for seq in seqs:
        seq_length = len(seq)
        if standardize is not None:
            seq_length = int(standardize)
        one_hot_seq = np.zeros((seq_length, len(ALPHABET)))
        seq_length = min(seq_length, len(seq))

        for b in range(len(ALPHABET)):
            index = [j for j in range(seq_length) if seq[j] == ALPHABET[b]]
            one_hot_seq[index, b] = 1
        one_hot_data.append(one_hot_seq)
    return np.array(one_hot_data)


def predict_activity(seqs, keras_model):
    """Predict the values of the given sequences."""
    seqs_oh = one_hot_encode(seqs)
    X = np.nan_to_num(seqs_oh)
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
    Y_pred = keras_model.predict(X_reshaped)
    return [arr.ravel().tolist() for arr in Y_pred]


def create_background_sequences(keras_model, num_sequences, seq_len, background_sequence_path):
    """Create random background sequences, save to FASTA, and return (sequences, predicted_activity)."""
    letters = list(ALPHABET)
    fasta_lines = []
    sequences = []

    for x in range(1, num_sequences + 1):
        seq = "".join(letters[randrange(4)] for _ in range(seq_len))
        fasta_lines.append(f">backbone_{x}")
        fasta_lines.append(seq)
        sequences.append(seq)

    with open(background_sequence_path, "w") as f:
        for item in fasta_lines:
            f.write(f"{item}\n")

    return sequences, predict_activity(sequences, keras_model)


def create_sequences_with_motif(background_sequences, consensus, keras_model):
    """Create sequences with the motif consensus and scrambled motif inserted."""
    motif_sequences = []
    scrambled_motif_sequences = []

    for sequence in background_sequences:
        if randint(0, 1) == 1:
            sequence = reverse_complement(sequence)

        position = randint(0, len(sequence) - len(consensus))

        motif_sequences.append(
            insert_tfbs_into_sequence_at_pos(sequence, consensus, position)
        )
        scrambled_consensus = scramble_motif(consensus)
        scrambled_motif_sequences.append(
            insert_tfbs_into_sequence_at_pos(sequence, scrambled_consensus, position)
        )

    return predict_activity(motif_sequences, keras_model), predict_activity(
        scrambled_motif_sequences, keras_model
    )


def plot_motif_activity(
    motif_id,
    motif_name,
    Y_pred_motifs,
    Y_pred_scrambled,
    Y_pred_background,
    num_sequences,
    png_path,
    svg_path,
):
    """Plot the predicted activity for the three sets of sequences."""
    combined_pred_2il_col = np.array(
        [Y_pred_motifs[0], Y_pred_scrambled[0], Y_pred_background[0]]
    ).flatten()
    combined_pred_sl_col = np.array(
        [Y_pred_motifs[1], Y_pred_scrambled[1], Y_pred_background[1]]
    ).flatten()
    combined_type_col = np.array(
        [
            ["Motif"] * num_sequences,
            ["Scrambled\nControl"] * num_sequences,
            ["Background\nOnly"] * num_sequences,
        ]
    ).flatten()
    activity_df = pd.DataFrame(
        {
            "Y_pred_2il": combined_pred_2il_col,
            "Y_pred_sl": combined_pred_sl_col,
            "Type": combined_type_col,
        }
    )

    safe_name = motif_name.replace("::", "-")
    for condition in ("2il", "sl"):
        fig, ax = plt.subplots()
        sns.boxplot(x="Type", y=f"Y_pred_{condition}", data=activity_df, hue="Type", ax=ax)
        ax.set_title(motif_name)
        ax.set_xlabel("Type")
        ax.set_ylabel(f"Predicted enhancer\nactivity ({condition.upper()})")
        fig.savefig(os.path.join(png_path, f"{motif_id}_{safe_name}_{condition}.png"), format="png")
        fig.savefig(os.path.join(svg_path, f"{motif_id}_{safe_name}_{condition}.svg"), format="svg", dpi=300)
        plt.close(fig)
    
def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
    """Inserts a consensus sequence into a sequence at a given position"""
    return seq[0:pos] + consensus + seq[pos + len(consensus):len(seq)]

def scramble_motif(seq):
    """Scrambles the given motif consensus sequence"""
    shuffled_motif_list = list(seq)
    random.shuffle(shuffled_motif_list)
    return ''.join(shuffled_motif_list)

def cohen_d(x, y):
    """Computes the Cohen's D between two lists"""
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) ** 2 + (ny-1)*np.std(y, ddof=1) ** 2) / dof)

def calculate_effect_size(pred_sequence_activity, pred_background_activity, pos, num_motifs):
    """Compute Cohen's d and Bonferroni-adjusted Wilcoxon p-value for a condition index."""
    seq_vals = np.asarray(pred_sequence_activity[pos]).ravel()
    bg_vals = np.asarray(pred_background_activity[pos]).ravel()
    motif_vs_background_cd = cohen_d(seq_vals, bg_vals)

    if np.all(seq_vals - bg_vals == 0):
        pval = 1.0
    else:
        _, pval = stats.wilcoxon(seq_vals, bg_vals, alternative="two-sided")

    return motif_vs_background_cd, pval, pval * num_motifs

def plot_volcano_plot(
    result,
    condition,
    x_col,
    y_col,
    title,
    x_label,
    y_label,
    png_file,
    svg_file,
    labels=None,
    left_xlim=(-0.65, 2.65),
    right_xlim=(5.4, 8.6),
):
    """Plots a square broken-x-axis volcano plot with ringed highlight markers and class-colored labels."""
    ctrl_col = f"control_cd_{condition}"
    ctrl_pval_col = f"adj_p_val_control_vs_bg_{condition}"
    type_col = f"type_{condition}"

    plot_df = result.copy()
    plot_df["_y"] = -np.log10(np.clip(plot_df[y_col].astype(float), 1e-300, 1.0))
    plot_df["_x"] = plot_df[x_col].astype(float)

    ctrl_min = plot_df[ctrl_col].min()
    ctrl_max = plot_df[ctrl_col].max()

    repressors = plot_df[
        (plot_df["_x"] <= ctrl_min)
        & (plot_df[y_col] <= 0.01)
        & (plot_df[ctrl_pval_col] > 0.01)
    ]
    activators = plot_df[
        (plot_df["_x"] >= ctrl_max)
        & (plot_df[y_col] <= 0.01)
        & (plot_df[ctrl_pval_col] > 0.01)
    ]
    not_sig = plot_df.drop(index=repressors.index.union(activators.index))

    with plt.rc_context({"figure.constrained_layout.use": False}):
        width_ratios = [3.6, 1.15]
        # Square figure canvas with balanced margins so the combined axes form a square
        fig, (ax_left, ax_right) = plt.subplots(
            1,
            2,
            sharey=True,
            figsize=(6.5, 6.5),
            gridspec_kw={"width_ratios": width_ratios, "wspace": 0.06},
        )
        fig.subplots_adjust(left=0.16, right=0.96, top=0.89, bottom=0.14)

        for ax in (ax_left, ax_right):
            ax.scatter(
                not_sig["_x"],
                not_sig["_y"],
                s=22,
                label="Not significant",
                edgecolors="black",
                linewidths=0.6,
                color="gainsboro",
                alpha=0.70,
                zorder=1,
            )
            ax.scatter(
                repressors["_x"],
                repressors["_y"],
                s=26,
                label="Repressors",
                color="tab:cyan",
                edgecolors="black",
                linewidths=0.7,
                zorder=3,
            )
            ax.scatter(
                activators["_x"],
                activators["_y"],
                s=26,
                label="Activators",
                color="tab:red",
                edgecolors="black",
                linewidths=0.7,
                zorder=3,
            )
            ax.axhline(2, color="darkgrey", linestyle="--", zorder=0)
            ax.tick_params(axis="both", which="major", labelsize=13)

        ax_left.axvline(ctrl_min, color="darkgrey", linestyle="--", zorder=0)
        ax_left.axvline(ctrl_max, color="darkgrey", linestyle="--", zorder=0)

        ax_left.set_xlim(*left_xlim)
        ax_right.set_xlim(*right_xlim)
        ax_left.set_ylim(-2.5, plot_df["_y"].max() * 1.14)

        ax_left.xaxis.set_major_locator(MultipleLocator(1.0))
        ax_right.xaxis.set_major_locator(MultipleLocator(1.0))

        ax_left.spines["right"].set_visible(False)
        ax_right.spines["left"].set_visible(False)
        ax_left.yaxis.tick_left()
        ax_right.tick_params(axis="y", which="both", left=False, labelleft=False)

        # Equal-angle diagonal break ticks on inner spines
        for ax, side in [(ax_left, 1.0), (ax_right, 0.0)]:
            for y_pos in (0.0, 1.0):
                ax.plot(
                    [side],
                    [y_pos],
                    transform=ax.transAxes,
                    marker=(2, 0, -35),
                    markersize=10,
                    linestyle="none",
                    color="black",
                    markeredgewidth=1.2,
                    clip_on=False,
                    zorder=6,
                )

        if labels is not None:
            sub_labels = (
                plot_df[plot_df["name"].isin(labels) & (plot_df[type_col] != "Neutral")]
                .sort_values(by=["_y", "_x"], ascending=[False, False])
                .drop_duplicates(subset=["name"])
            )

            fig.canvas.draw()

            for ax, (xmin, xmax) in [(ax_left, left_xlim), (ax_right, right_xlim)]:
                panel_rows = sub_labels[
                    (sub_labels["_x"] >= xmin) & (sub_labels["_x"] <= xmax)
                ]
                if panel_rows.empty:
                    continue

                # Draw crisp outer ring around each highlighted motif
                ax.scatter(
                    panel_rows["_x"],
                    panel_rows["_y"],
                    s=65,
                    facecolors="none",
                    edgecolors="black",
                    linewidths=1.3,
                    zorder=4,
                )

                panel_points = plot_df[
                    (plot_df["_x"] >= xmin) & (plot_df["_x"] <= xmax)
                ]
                all_x = panel_points["_x"].tolist()
                all_y = panel_points["_y"].tolist()

                texts = []
                for _, row in panel_rows.iterrows():
                    txt_color = (
                        "#8B0000" if row[type_col] == "Activator" else "#005F73"
                    )
                    txt = ax.text(
                        row["_x"],
                        row["_y"],
                        row["name"],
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

                adjust_text(
                    texts,
                    x=all_x,
                    y=all_y,
                    ax=ax,
                    arrowprops=dict(
                        arrowstyle="-",
                        color="#333333",
                        lw=0.9,
                        shrinkA=0,
                        shrinkB=4,
                    ),
                    expand_points=(1.7, 1.9),
                    expand_text=(1.35, 1.6),
                )

        ax_left.set_ylabel(y_label, fontsize=15)
        ax_left.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=12)
        fig.suptitle(title, x=0.56, y=0.945, fontsize=18)
        fig.supxlabel(x_label, x=0.56, y=0.058, fontsize=15)

        fig.savefig(png_file, dpi=300)
        fig.savefig(svg_file, format="svg", dpi=300)
        plt.close(fig)

def plot_scatterplot(result, condition, x_col, y_col, title, x_label, y_label, png_file, svg_file):
    """Plots a scatterplot for the given result dataframe."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(x=result[x_col], y=result[y_col], s=20, label="Not significant", edgecolors="black", color="gainsboro")

    repressors = result[
        (result[x_col] <= result[f"control_cd_{condition}"].min())
        & (result[f"adj_p_val_motif_vs_bg_{condition}"] <= 0.01)
        & (result[f"adj_p_val_control_vs_bg_{condition}"] > 0.01)
    ]
    activators = result[
        (result[x_col] >= result[f"control_cd_{condition}"].max())
        & (result[f"adj_p_val_motif_vs_bg_{condition}"] <= 0.01)
        & (result[f"adj_p_val_control_vs_bg_{condition}"] > 0.01)
    ]

    ax.scatter(x=repressors[x_col], y=repressors[y_col], s=20, label="Repressors", color="tab:cyan", edgecolors="black")
    ax.scatter(x=activators[x_col], y=activators[y_col], s=20, label="Activators", color="tab:red", edgecolors="black")

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.axhline(0, color="darkgrey", linestyle="--")
    ax.axvline(0, color="darkgrey", linestyle="--")
    ax.legend()

    fig.savefig(png_file, dpi=300, bbox_inches="tight")
    fig.savefig(svg_file, format="svg", dpi=300, bbox_inches="tight")
    plt.close(fig)

# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    random.seed(args.seed)

    fasta_path = os.path.join(args.output_folder, "fastas")
    image_path = os.path.join(args.output_folder, "figures")
    png_path = os.path.join(image_path, "png")
    svg_path = os.path.join(image_path, "svg")
    for path in (args.output_folder, fasta_path, image_path, png_path, svg_path):
        os.makedirs(path, exist_ok=True)

    background_sequence_path = os.path.join(fasta_path, "background.sequence.fa")

    print("===================================================================")
    print("Identify Important Motifs")
    print(f"Model path prefix: {args.model_path_prefix}")
    print(f"Number of sequences per motif: {args.num_sequences_per_motif}")
    print(f"Output folder: {args.output_folder}")
    print(f"Motif database path: {args.motif_db_path}")
    print("===================================================================")

    output_file = os.path.join(args.output_folder, "motif_effect_size.tsv")

    if not os.path.exists(output_file):
        from keras.models import model_from_json

        print("Calculating motif effect sizes...")
        with open(f"{args.model_path_prefix}.json", "r") as json_file:
            keras_model = model_from_json(json_file.read())
        keras_model.load_weights(f"{args.model_path_prefix}.h5")

        background_sequences, pred_background_activity = create_background_sequences(
            keras_model,
            args.num_sequences_per_motif,
            args.seq_len,
            background_sequence_path,
        )

        motif_df = pd.read_csv(args.motif_db_path, sep="\t")
        num_motifs = len(motif_df)

        records = []
        pbar = tqdm(motif_df.itertuples(), total=num_motifs, desc="Processing motifs")
        for row in pbar:
            motif_id = row.motif_id
            motif_name = row.name
            consensus = row.consensus.upper()
            pbar.set_description(f"Processing motif: {motif_name} ({motif_id})")

            pred_sequence_activity, pred_sequence_scrambled_activity = create_sequences_with_motif(
                background_sequences, consensus, keras_model
            )

            if args.create_figures:
                plot_motif_activity(
                    motif_id,
                    motif_name,
                    pred_sequence_activity,
                    pred_sequence_scrambled_activity,
                    pred_background_activity,
                    args.num_sequences_per_motif,
                    png_path,
                    svg_path,
                )

            cd_2il, p_2il, adj_2il = calculate_effect_size(
                pred_sequence_activity, pred_background_activity, 0, num_motifs
            )
            ctrl_cd_2il, ctrl_p_2il, ctrl_adj_2il = calculate_effect_size(
                pred_sequence_scrambled_activity, pred_background_activity, 0, num_motifs
            )
            cd_sl, p_sl, adj_sl = calculate_effect_size(
                pred_sequence_activity, pred_background_activity, 1, num_motifs
            )
            ctrl_cd_sl, ctrl_p_sl, ctrl_adj_sl = calculate_effect_size(
                pred_sequence_scrambled_activity, pred_background_activity, 1, num_motifs
            )

            records.append(
                {
                    "motif_id": motif_id,
                    "motif_cd_2il": cd_2il,
                    "motif_cd_sl": cd_sl,
                    "control_cd_2il": ctrl_cd_2il,
                    "control_cd_sl": ctrl_cd_sl,
                    "p_val_motif_vs_bg_2il": p_2il,
                    "p_val_motif_vs_bg_sl": p_sl,
                    "adj_p_val_motif_vs_bg_2il": adj_2il,
                    "adj_p_val_motif_vs_bg_sl": adj_sl,
                    "p_val_control_vs_bg_2il": ctrl_p_2il,
                    "p_val_control_vs_bg_sl": ctrl_p_sl,
                    "adj_p_val_control_vs_bg_2il": ctrl_adj_2il,
                    "adj_p_val_control_vs_bg_sl": ctrl_adj_sl,
                }
            )

        motifs_cohen_d = pd.DataFrame(records)
        result = pd.merge(motif_df, motifs_cohen_d, how="inner", on="motif_id")

        for condition in ("2il", "sl"):
            result[f"type_{condition}"] = "Neutral"
            result.loc[
                (result[f"motif_cd_{condition}"] <= result[f"control_cd_{condition}"].min())
                & (result[f"adj_p_val_motif_vs_bg_{condition}"] <= 0.01)
                & (result[f"adj_p_val_control_vs_bg_{condition}"] > 0.01),
                f"type_{condition}",
            ] = "Repressor"
            result.loc[
                (result[f"motif_cd_{condition}"] >= result[f"control_cd_{condition}"].max())
                & (result[f"adj_p_val_motif_vs_bg_{condition}"] <= 0.01)
                & (result[f"adj_p_val_control_vs_bg_{condition}"] > 0.01),
                f"type_{condition}",
            ] = "Activator"
            important_motifs = result[result[f"type_{condition}"] != "Neutral"][
                ["motif_id", "name", "consensus"]
            ]
            important_motifs.to_csv(
                os.path.join(args.output_folder, f"important_motifs_{condition}.tsv"),
                sep="\t",
                index=False,
            )

        result.to_csv(output_file, sep="\t", index=False)
    else:
        print("Motif effect sizes already calculated. Loading from file...")
        result = pd.read_csv(output_file, sep="\t")

    highlight_motifs = [
        "TP53",
        "TP63",
        "TP73",
        "POU2F1::SOX2",
        "Pou5f1::Sox2",
        "SOX2",
        "NANOG",
        "KLF4",
        "ESRRB",
        "TCFCP2L1",
        "NFIX",
        "NFIC",
        "NFIA",
        "REST",
    ]

    for condition, title in (("2il", "STARR-seq 2iL Enhancers"), ("sl", "STARR-seq SL Enhancers")):
        plot_volcano_plot(
            result,
            condition,
            f"motif_cd_{condition}",
            f"adj_p_val_motif_vs_bg_{condition}",
            title,
            "Motif Effect Size (Cohen's d)",
            "-log10(adjusted p-value)",
            os.path.join(png_path, f"motif_deep_starr_volcano_plot_{condition}.png"),
            os.path.join(svg_path, f"motif_deep_starr_volcano_plot_{condition}.svg"),
            labels=highlight_motifs,
        )

    for condition, label in (("sl", "SL"), ("2il", "2iL")):
        plot_scatterplot(
            result,
            condition,
            f"motif_cd_{condition}",
            f"control_cd_{condition}",
            f"STARR-seq {label} Enhancers vs Control",
            f"Motif Effect Size ({label})",
            f"Motif Effect Size of Control ({label})",
            os.path.join(png_path, f"motif_deep_starr_scatter_plot_{condition}_vs_ctrl.png"),
            os.path.join(svg_path, f"motif_deep_starr_scatter_plot_{condition}_vs_ctrl.svg"),
        )

    print("===================================================================")
    print("Motif Effect Size Summary")
    print("===================================================================")
    print(f"Total number of motifs analyzed: {len(result)}")
    for condition, label in (("2il", "2iL"), ("sl", "SL")):
        print(f"Number of {label} Activators: {(result[f'type_{condition}'] == 'Activator').sum()}")
        print(f"Number of {label} Repressors: {(result[f'type_{condition}'] == 'Repressor').sum()}")

if __name__ == "__main__":
    main()