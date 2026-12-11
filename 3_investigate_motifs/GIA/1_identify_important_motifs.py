# ####################################################################################################################
# 1_identify_important_motifs.py
#
# Determines the effect size for each motif in a given motif database by inserting the motif consensus
# into background sequences and predicting their activity with a trained DeepSTARR model.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import matplotlib.colors as mcolors
from keras.models import model_from_json
from Bio import SeqIO
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from random import randrange, randint
import seaborn as sns
import os
from scipy import stats
import tensorflow as tf
import sys
from tqdm import tqdm
from adjustText import adjust_text
import matplotlib.patheffects as path_effects
from matplotlib.ticker import MultipleLocator

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
model_path_prefix = sys.argv[1]
num_sequences_per_motif = int(sys.argv[2])
output_folder = sys.argv[3]
motif_db_path = sys.argv[4]

# Create folders
fasta_path = output_folder + "fastas/"
image_path = output_folder + "figures/"
png_path = image_path + "png/"
svg_path = image_path + "svg/"
os.makedirs(output_folder, exist_ok=True)
os.makedirs(fasta_path, exist_ok=True)
os.makedirs(image_path, exist_ok=True)
os.makedirs(png_path, exist_ok=True)
os.makedirs(svg_path, exist_ok=True)

# Define common variables
alphabet = "ACGT"
background_sequence_path = fasta_path + "background.sequence.fa"
seq_len = 700
create_figures = False

# Set GPU ID
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

# Set seed
random.seed(42)

# Get start time
start_time = tf.timestamp()

# Update font size by 1.25x
plt.rcParams.update({'font.size': 15})
plt.rcParams['figure.constrained_layout.use'] = True

# Print header with parameters
print("===================================================================")
print("Identify Important Motifs")
print("Model path prefix: " + model_path_prefix)
print("Number of sequences per motif: " + str(num_sequences_per_motif))
print("Output folder: " + output_folder)
print("Motif database path: " + motif_db_path)
print("===================================================================")

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def reverse_complement(dna):
    """Performs reverse complement on the given DNA sequence"""
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    return ''.join([complement[base] for base in dna[::-1]])

def one_hot_encode(seqs, standardize=None):
    """One-hot encodes all the sequences"""
    one_hot_data = []
    for seq in seqs:
        seq_length = len(seq)
        if (standardize is not None):
            seq_length = int(standardize)
        one_hot_seq = np.zeros((seq_length, len(alphabet)))
        seq_length = min(seq_length, len(seq))

        for b in range(0, len(alphabet)):
            index = [j for j in range(0, seq_length) if seq[j] == alphabet[b]]
            one_hot_seq[index, b] = 1
        one_hot_data.append(one_hot_seq)
    one_hot_data = np.array(one_hot_data)
    return one_hot_data

def predict_activity(seqs, keras_model):
    """Predict the values of the given sequences"""
    seqs_oh = one_hot_encode(seqs)
    X = np.nan_to_num(seqs_oh)
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
    Y_pred = keras_model.predict(X_reshaped)
    flat_list = [arr.ravel().tolist() for arr in Y_pred]
    return flat_list


def create_background_sequences(keras_model):
    """Create background sequences to insert motif consensus into and return predicted sequences"""
    letters = list(alphabet)

    fasta_lines = []
    sequences = []

    for x in range(1, num_sequences_per_motif + 1):
        seq_name = ">backbone_" + str(x)
        seq = ""
        for pos in range(1, seq_len+1):
            random_pos = randrange(4)
            seq += letters[random_pos]
        fasta_lines.append(seq_name)
        fasta_lines.append(seq)
        sequences.append(seq)

    # Write to file
    with open(background_sequence_path, 'w') as f:
        for item in fasta_lines:
            f.write("%s\n" % item)

    # Predict with model
    return predict_activity(sequences, keras_model)

def create_sequences_with_motif(motif_id, consensus, keras_model):
    """Create sequences with the motif consensus and scrambled motif inserted"""
    motif_sequences = []
    scrambled_motif_sequences = []

    # Insert into each background sequence and store to file
    fasta_sequences = SeqIO.parse(open(background_sequence_path), 'fasta')
    for fasta in fasta_sequences:
        sequence = str(fasta.seq)

        # Randomly RC motif sequence
        if randint(0, 1) == 1:
            sequence = reverse_complement(sequence)

        # Choose a random position
        position = randint(0, len(sequence) - len(consensus))

        # Choose the middle position
        # position = int(len(sequence) / 2)

        # Insert motif into sequence at random position
        altered_sequence = insert_tfbs_into_sequence_at_pos(
            sequence, consensus, position)
        motif_sequences.append(altered_sequence)

        # Insert scrambled motif into sequence at random position
        scrambled_consensus = scramble_motif(consensus)
        altered_sequence = insert_tfbs_into_sequence_at_pos(
            sequence, scrambled_consensus, position)
        scrambled_motif_sequences.append(altered_sequence)

    # Predict with model
    return predict_activity(motif_sequences, keras_model), predict_activity(scrambled_motif_sequences, keras_model)

def plot_motif_activity(motif_id, motif_name, consensus, Y_pred_motifs, Y_pred_scrambled, Y_pred_background):
    """Plot the predicted activity for the three sets of sequences"""

    # Create a dataframe using 
    combined_pred_2il_col = np.array(
        [Y_pred_motifs[0], Y_pred_scrambled[0], Y_pred_background[0]]).flatten()
    combined_pred_sl_col = np.array(
        [Y_pred_motifs[1], Y_pred_scrambled[1], Y_pred_background[1]]).flatten()
    combined_type_col = np.array([['Motif'] * num_sequences_per_motif,
                                  ['Scrambled\nControl'] * num_sequences_per_motif,
                                  ['Background\nOnly'] * num_sequences_per_motif]).flatten()
    activity_df = pd.DataFrame(
        {'Y_pred_2il': combined_pred_2il_col, 'Y_pred_sl': combined_pred_sl_col, 'Type': combined_type_col})

    for condition in ['2il', 'sl']:
        ax = sns.boxplot(x='Type', y='Y_pred_' + condition, data=activity_df, hue='Type')
        ax.set_title(motif_name)
        ax.set_xlabel('Type')
        ax.set_ylabel('Predicted enhancer\nactivity (' + condition.upper() + ')')
        plt.savefig(png_path + motif_id + "_" +
                    motif_name.replace('::', '-') + "_" + condition + ".png", format='png')
        plt.savefig(svg_path + motif_id + "_" +
                    motif_name.replace('::', '-') + "_" + condition + ".svg", format='svg', dpi=300)
        plt.clf()
    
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

def calculate_effect_size(pred_sequence_activity, pred_background_activity, pos, motif_df):
    motif_vs_background_cd = cohen_d(
        pred_sequence_activity[pos], pred_background_activity[pos])
    
    # Perform significance test
    test_type = 'two-sided'
    
    test_stat, pval = stats.wilcoxon(np.array(pred_sequence_activity[pos]).flatten(),
                                     np.array(pred_background_activity[pos]).flatten(), alternative=test_type)

    return motif_vs_background_cd, pval, pval * len(motif_df)

def plot_volcano_plot2(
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
    right_xlim=(5.4, 8.1),
):
    """Plots a broken-x-axis volcano plot with ringed highlight markers and class-colored labels."""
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
        fig, (ax_left, ax_right) = plt.subplots(
            1,
            2,
            sharey=True,
            figsize=(8.0, 6.2),
            gridspec_kw={"width_ratios": width_ratios, "wspace": 0.06},
        )
        fig.subplots_adjust(left=0.12, right=0.97, top=0.88, bottom=0.15)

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

        ax_left.set_ylabel(y_label)
        ax_left.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=11.5)
        fig.suptitle(title, y=0.95, fontsize=16)
        fig.supxlabel(x_label, y=0.04, fontsize=14)

        fig.savefig(png_file, bbox_inches="tight", dpi=300)
        fig.savefig(svg_file, format="svg", bbox_inches="tight", dpi=300)
        plt.close(fig)

def plot_volcano_plot(result, condition, x_col, y_col, title, x_label, y_label, png_file, svg_file, labels=None):
    """Plots a volcano plot for the given result dataframe"""
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(x=result[x_col], y=result[y_col].apply(
        lambda x: -np.log10(x)), s=20, label="Not significant", edgecolors="black", color="gainsboro")

    # Highlight activators and repressors
    repressors = result[(result[x_col] <= min(result[f'control_cd_{condition}'])) & (result[y_col]
                                                                    <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01)]
    activators = result[(result[x_col] >= max(result[f'control_cd_{condition}'])) & (result[y_col]
                                                                    <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01)]

    plt.scatter(x=repressors[x_col], y=repressors[y_col].apply(
        lambda x: -np.log10(x)), s=20, label="Repressors", color="tab:cyan", edgecolors="black")
    plt.scatter(x=activators[x_col], y=activators[y_col].apply(
        lambda x: -np.log10(x)), s=20, label="Activators", color="tab:red", edgecolors="black")

    if labels is not None:
        texts = []

        for i, row in result.iterrows():
            if row['name'] in labels and row[f'type_{condition}'] != 'Neutral':
                texts.append(plt.text(row[x_col], -np.log10(row[y_col]), row['name'], fontsize=14, zorder=5, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'), ha="right"))
        adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black', lw=1.2, shrinkA=0, shrinkB=5), expand_points=(1.8, 2), expand_text=(1.4, 1.6))

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.axhline(2, color="darkgrey", linestyle="--")
    plt.axvline(min(result[f'control_cd_{condition}']), color="darkgrey", linestyle="--")
    plt.axvline(max(result[f'control_cd_{condition}']), color="darkgrey", linestyle="--")
    plt.legend()

    plt.savefig(png_file)
    plt.savefig(svg_file, format='svg', dpi=300)
    plt.clf()

def plot_scatterplot(result, condition, x_col, y_col, title, x_label, y_label, png_file, svg_file):
    """Plots a scatterplot for the given result dataframe"""
    fig = plt.figure(figsize=(6, 6))
    plt.scatter(x=result[x_col], y=result[y_col], s=20, label="Not significant", edgecolors="black", color="gainsboro")

    # Highlight activators and repressors
    repressors = result[(result[x_col] <= min(result[f'control_cd_{condition}'])) & (result[f'adj_p_val_motif_vs_bg_{condition}']
                                                                    <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01)]
    activators = result[(result[x_col] >= max(result[f'control_cd_{condition}'])) & (result[f'adj_p_val_motif_vs_bg_{condition}']
                                                                    <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01)]

    plt.scatter(x=repressors[x_col], y=repressors[y_col], s=20, label="Repressors", color="tab:cyan", edgecolors="black")
    plt.scatter(x=activators[x_col], y=activators[y_col], s=20, label="Activators", color="tab:red", edgecolors="black")

    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.axhline(0, color="darkgrey", linestyle="--")
    plt.axvline(0, color="darkgrey", linestyle="--")
    plt.legend()

    plt.savefig(png_file)
    plt.savefig(svg_file, format='svg', dpi=300)
    plt.clf()

# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    output_file = output_folder + '/' + 'motif_effect_size.tsv'

    # Skip if output file already exists
    if not os.path.exists(output_file):
        print("Calculating motif effect sizes...")
        # Load keras model
        keras_model = model_from_json(open(model_path_prefix + '.json').read())
        keras_model.load_weights(model_path_prefix + '.h5')

        # Create background sequences to insert motifs into
        pred_background_activity = create_background_sequences(keras_model)

        # Load the motif database
        motif_df = pd.read_csv(motif_db_path, sep='\t')

        # motif_df = motif_df.head(10)

        # Columns for Cohen's D file
        name_col = []
        id_col = []
        motif_vs_background_col_2il = []
        motif_vs_background_col_sl = []
        scrambled_motif_vs_background_col_2il = []
        scrambled_motif_vs_background_col_sl = []
        motif_vs_background_pval_col_2il = []
        motif_vs_background_pval_col_sl = []
        scrambled_motif_vs_background_pval_col_2il = []
        scrambled_motif_vs_background_pval_col_sl = []
        motif_vs_background_adj_pval_col_2il = []
        motif_vs_background_adj_pval_col_sl = []
        scrambled_motif_vs_background_adj_pval_col_2il = []
        scrambled_motif_vs_background_adj_pval_col_sl = []

        # Perform importance analysis on each motif from the database
        pbar = tqdm(motif_df.itertuples(), total=len(motif_df), desc="Processing motifs")
        for row in pbar:
            # Get motif info
            motif_id = row.motif_id
            motif_name = row.name
            consensus = row.consensus.upper()

            # Set pbar
            pbar.set_description(f"Processing motif: {motif_name} ({motif_id})")

            name_col.append(motif_name)
            id_col.append(motif_id)

            # Create sequences by inserting the consensus motif (and scrambled) into the background sequences
            pred_sequence_activity, pred_sequence_scrambled_activity = create_sequences_with_motif(
                motif_id, consensus, keras_model)
            
            # Plot the predicted activity of the motif vs scrambled vs background
            if create_figures:
                plot_motif_activity(motif_id, motif_name, consensus, pred_sequence_activity,
                                    pred_sequence_scrambled_activity, pred_background_activity)
            
            # Get 2iL effect sizes and pvalues
            motif_vs_background_cd_2il, pval, adj_pval = calculate_effect_size(pred_sequence_activity, pred_background_activity, 0, motif_df)
            motif_vs_background_pval_col_2il.append(pval)
            motif_vs_background_adj_pval_col_2il.append(pval * len(motif_df))
            motif_vs_background_col_2il.append(motif_vs_background_cd_2il)
            
            scrambled_motif_vs_background_cd_2il, pval, adj_pval = calculate_effect_size(pred_sequence_scrambled_activity, pred_background_activity, 0, motif_df)
            scrambled_motif_vs_background_pval_col_2il.append(pval)
            scrambled_motif_vs_background_adj_pval_col_2il.append(pval * len(motif_df))
            scrambled_motif_vs_background_col_2il.append(scrambled_motif_vs_background_cd_2il)

            # Get SL effect sizes and pvalues
            motif_vs_background_cd_sl, pval, adj_pval = calculate_effect_size(pred_sequence_activity, pred_background_activity, 1, motif_df)
            motif_vs_background_pval_col_sl.append(pval)
            motif_vs_background_adj_pval_col_sl.append(pval * len(motif_df))
            motif_vs_background_col_sl.append(motif_vs_background_cd_sl)
            
            scrambled_motif_vs_background_cd_sl, pval, adj_pval = calculate_effect_size(pred_sequence_scrambled_activity, pred_background_activity, 1, motif_df)
            scrambled_motif_vs_background_pval_col_sl.append(pval)
            scrambled_motif_vs_background_adj_pval_col_sl.append(pval * len(motif_df))
            scrambled_motif_vs_background_col_sl.append(scrambled_motif_vs_background_cd_sl)
            
        # Save effect size results to file
        motifs_cohen_d = pd.DataFrame(list(zip(id_col, name_col, motif_vs_background_col_2il, motif_vs_background_col_sl, scrambled_motif_vs_background_col_2il, scrambled_motif_vs_background_col_sl,
                                            motif_vs_background_pval_col_2il, motif_vs_background_pval_col_sl, motif_vs_background_adj_pval_col_2il, motif_vs_background_adj_pval_col_sl,
                                            scrambled_motif_vs_background_pval_col_2il, scrambled_motif_vs_background_pval_col_sl, scrambled_motif_vs_background_adj_pval_col_2il, scrambled_motif_vs_background_adj_pval_col_sl)),
                                            columns=['motif_id', 'name', 'motif_cd_2il', 'motif_cd_sl', 'control_cd_2il', 'control_cd_sl', 'p_val_motif_vs_bg_2il', 'p_val_motif_vs_bg_sl', 'adj_p_val_motif_vs_bg_2il', 'adj_p_val_motif_vs_bg_sl',
                                                        'p_val_control_vs_bg_2il', 'p_val_control_vs_bg_sl', 'adj_p_val_control_vs_bg_2il', 'adj_p_val_control_vs_bg_sl'])
        motif_name_df = pd.read_csv(motif_db_path, sep='\t')
        result = pd.merge(motif_name_df, motifs_cohen_d,
                        how="inner", on=["motif_id", "motif_id"])
        
        # Drop name_y
        result = result.drop(columns=['name_y'])

        # Rename name_x to name
        result = result.rename(columns={'name_x': 'name'})

        # Save to file
        for condition in ["2il", "sl"]:
            result[f"type_{condition}"] = "Neutral"
            result.loc[(result[f'motif_cd_{condition}'] <= min(result[f'control_cd_{condition}'])) & (result[f'adj_p_val_motif_vs_bg_{condition}'] <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01), f'type_{condition}'] = 'Repressor'
            result.loc[(result[f'motif_cd_{condition}'] >= max(result[f'control_cd_{condition}'])) & (result[f'adj_p_val_motif_vs_bg_{condition}'] <= 0.01) & (result[f'adj_p_val_control_vs_bg_{condition}'] > 0.01), f'type_{condition}'] = 'Activator'
            important_motifs = result[result[f'type_{condition}'] != 'Neutral'][['motif_id', 'name', 'consensus']]
            important_motifs.to_csv(output_folder + '/' + f'important_motifs_{condition}.tsv', sep='\t', index=False)

        result.to_csv(output_file, sep='\t', index=False)
    else:
        print("Motif effect sizes already calculated. Loading from file...")
        result = pd.read_csv(output_file, sep='\t')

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

    # Create 2iL volcano plot
    plot_volcano_plot2(
        result,
        "2il",
        "motif_cd_2il",
        "adj_p_val_motif_vs_bg_2il",
        "STARR-seq 2iL Enhancers",
        "Motif Effect Size (Cohen's d)",
        "-log10(adjusted p-value)",
        png_path + "motif_deep_starr_volcano_plot_2il.png",
        svg_path + "motif_deep_starr_volcano_plot_2il.svg",
        labels=highlight_motifs,
    )

    # Create SL volcano plot
    plot_volcano_plot2(
        result,
        "sl",
        "motif_cd_sl",
        "adj_p_val_motif_vs_bg_sl",
        "STARR-seq SL Enhancers",
        "Motif Effect Size (Cohen's d)",
        "-log10(adjusted p-value)",
        png_path + "motif_deep_starr_volcano_plot_sl.png",
        svg_path + "motif_deep_starr_volcano_plot_sl.svg",
        labels=highlight_motifs,
    )

    # Create 2iL volcano plot
    # plot_volcano_plot(result, "2il", 'motif_cd_2il', 'adj_p_val_motif_vs_bg_2il', 'STARR-seq 2iL Enhancers', "Motif Effect Size\n(Log2 Cohen's D)", "-log10 p-value", png_path +'motif_deep_starr_volcano_plot_2il.png', svg_path + 'motif_deep_starr_volcano_plot_2il.svg', labels=['Pou5f1::Sox2', 'KLF4', 'ESRRB', "NFIA", "NFIX", "NFIC", "TP53", "TP63", "TP73"])

    # Create SL volcano plot
    # plot_volcano_plot(result, "sl", 'motif_cd_sl', 'adj_p_val_motif_vs_bg_sl', 'STARR-seq SL Enhancers', "Motif Effect Size\n(Log2 Cohen's D)", "-log10 p-value", png_path +'motif_deep_starr_volcano_plot_sl.png', svg_path + 'motif_deep_starr_volcano_plot_sl.svg')

    # Create scatterplots
    # plot_scatterplot(result, 'both', 'motif_cd_2il', 'motif_cd_sl', 'STARR-seq 2iL vs SL Enhancers', "Motif Effect Size (2iL)", "Motif Effect Size (SL)", png_path +'motif_deep_starr_scatter_plot_2il_vs_sl.png', svg_path + 'motif_deep_starr_scatter_plot_2il_vs_sl.svg')
    plot_scatterplot(result, 'sl', 'motif_cd_sl', 'control_cd_sl', 'STARR-seq SL Enhancers vs Control', "Motif Effect Size (SL)", "Motif Effect Size of Control (SL)", png_path +'motif_deep_starr_scatter_plot_sl_vs_ctrl.png', svg_path + 'motif_deep_starr_scatter_plot_sl_vs_ctrl.svg')
    plot_scatterplot(result, '2il', 'motif_cd_2il', 'control_cd_2il', 'STARR-seq 2iL Enhancers vs Control', "Motif Effect Size (2iL)", "Motif Effect Size of Control (2iL)", png_path +'motif_deep_starr_scatter_plot_2il_vs_ctrl.png', svg_path + 'motif_deep_starr_scatter_plot_2il_vs_ctrl.svg')

    # Print summary
    print("===================================================================")
    print("Motif Effect Size Summary")
    print("===================================================================")

    # Print number of motifs
    total_motifs = len(result)
    print("Total number of motifs analyzed: " + str(total_motifs))

    # Print number of activators and repressors
    num_2il_activators = len(result[result['type_2il'] == 'Activator'])
    num_2il_repressors = len(result[result['type_2il'] == 'Repressor'])
    num_sl_activators = len(result[result['type_sl'] == 'Activator'])
    num_sl_repressors = len(result[result['type_sl'] == 'Repressor'])
    print("Number of 2iL Activators: " + str(num_2il_activators))
    print("Number of 2iL Repressors: " + str(num_2il_repressors))
    print("Number of SL Activators: " + str(num_sl_activators))
    print("Number of SL Repressors: " + str(num_sl_repressors))

if __name__ == "__main__":
    main()