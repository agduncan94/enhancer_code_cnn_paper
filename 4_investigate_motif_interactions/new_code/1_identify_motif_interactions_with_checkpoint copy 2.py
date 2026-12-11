# ####################################################################################################################
# investigate_motif_spacing_interactions_with_orientation.py
#
# Given two sets of consensus sequences for motifs, identify spacing rules
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

from keras.models import model_from_json
import tensorflow as tf
from Bio import SeqIO
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from random import randrange, randint
import seaborn as sns
import os
from scipy import stats
import itertools
import gc
from tqdm import tqdm
from keras import backend as K
import math
import sys
import json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Disable TensorFlow debugging logs
tf.debugging.set_log_device_placement(False)

# Define model path prefix
model_path_prefix = sys.argv[1]
num_sequences_per_motif = int(sys.argv[2])
output_folder = sys.argv[3]
motif_db_path = sys.argv[4]

# Define paths for background sequences, FASTA files, images, and data
background_sequence_path = output_folder + "fastas/background.sequence.fa"
image_path = output_folder + "figures/"
data_path = output_folder + "data/"
combined_figure_path = image_path + "combined/"
individual_figure_path = image_path + "individual/"

# Define parameters for sequence generation and analysis
sequence_length = 700
alphabet = "ACGT"
max_pos = 150
step_size = 5
checkpoint_file = output_folder + "motif_interaction_checkpoint.json"
center = True
pair_orientation = [[0, 0], [0, 1], [1, 0], [1, 1]]

# Create necessary output directories
os.makedirs(output_folder, exist_ok=True)
os.makedirs(image_path, exist_ok=True)
os.makedirs(data_path, exist_ok=True)
os.makedirs(combined_figure_path, exist_ok=True)
os.makedirs(individual_figure_path, exist_ok=True)

# Set GPU or CPU for TensorFlow
#os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# Update font size by 1.25x
# plt.rcParams.update({'font.size': 14})
# plt.rcParams['figure.constrained_layout.use'] = True

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def reverse_complement(dna):
    """Performs reverse complement on the given DNA sequence"""
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    return ''.join([complement[base] for base in dna[::-1]])

def one_hot_encode(seqs, standardize=None):
    """One-hot encodes all the sequences using numpy and dictionary lookup for speed"""
    seq_length = len(seqs[0]) if standardize is None else int(standardize)
    one_hot_data = np.zeros((len(seqs), seq_length, len(alphabet)), dtype=np.float32)
    nuc_to_idx = {nuc: idx for idx, nuc in enumerate(alphabet)}

    for i, seq in enumerate(seqs):
        for j in range(min(seq_length, len(seq))):
            if seq[j] in nuc_to_idx:
                one_hot_data[i, j, nuc_to_idx[seq[j]]] = 1

    return one_hot_data

def predict_activity(seqs, keras_model):
    """Predict the values of the given sequences"""
    X = one_hot_encode(seqs)
    Y_pred = keras_model.predict(X, verbose=None, batch_size=2048)
    return [2**item for item in Y_pred]

def create_background_sequences_2():
    """Create background sequences to insert motif consensus into and return predicted sequences"""
    letters = np.array(['A', 'T', 'C', 'G'])
    sequences = [''.join(np.random.choice(letters, sequence_length))
                 for _ in range(num_sequences_per_motif)]
    return sequences

def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
    """Inserts a consensus sequence into a sequence at a given position"""
    return seq[0:pos] + consensus + seq[pos + len(consensus):len(seq)]

def insert_tfbs_into_center(seq, consensus):
    """Function to insert a consensus sequence in the center of a larger sequence"""
    pos = int(len(seq)/2 - len(consensus)/2)
    return insert_tfbs_into_sequence_at_pos(seq, consensus, pos)

def scramble_motif(seq):
    """Scrambles the given motif consensus sequence"""
    shuffled_motif_list = list(seq)
    random.shuffle(shuffled_motif_list)
    return ''.join(shuffled_motif_list)

def create_sequences_with_motifs(motif_id_1, consensus_1, motif_id_2, consensus_2, motif_1_orientation, motif_2_orientation, keras_model):
    """Create sequences with the motif consensus sequences and scrambled motifs inserted"""
    pos_coop = []
    pos_coop_sd = []
    pos_coop_ctrl = []
    pos_coop_sd_ctrl = []

    A_ls = []
    B_ls = []
    AB_ls = []
    N_ls = []
    A_ls_ctrl = []
    B_ls_ctrl = []
    AB_ls_ctrl = []

    if motif_1_orientation == 1:
        consensus_1 = reverse_complement(consensus_1)

    if motif_2_orientation == 1:
        consensus_2 = reverse_complement(consensus_2)

    bg_seqs = create_background_sequences_2()
    center_position = int(sequence_length/2 - len(consensus_1)/2)

    for position in range(0, max_pos, step_size):
        for sequence in bg_seqs:
            motif_b_insertion_location = int(
                int(sequence_length/2) + len(consensus_1)/2) + position

            sequence_motif_a_only = insert_tfbs_into_sequence_at_pos(
                sequence, consensus_1, center_position)
            sequence_motif_b_only = insert_tfbs_into_sequence_at_pos(
                sequence, consensus_2, motif_b_insertion_location)
            sequence_both_motifs = insert_tfbs_into_sequence_at_pos(
                sequence_motif_a_only, consensus_2, motif_b_insertion_location)

            A_ls.append(sequence_motif_a_only)
            B_ls.append(sequence_motif_b_only)
            AB_ls.append(sequence_both_motifs)

            scrambled_motif = scramble_motif(consensus_2)
            sequence_motif_b_only = insert_tfbs_into_sequence_at_pos(
                sequence, scrambled_motif, motif_b_insertion_location)
            sequence_both_motifs = insert_tfbs_into_sequence_at_pos(
                sequence_motif_a_only, scrambled_motif, motif_b_insertion_location)

            A_ls_ctrl.append(sequence_motif_a_only)
            B_ls_ctrl.append(sequence_motif_b_only)
            AB_ls_ctrl.append(sequence_both_motifs)
            N_ls.append(sequence)

    seq_preds = predict_activity(
        A_ls + B_ls + AB_ls + A_ls_ctrl + B_ls_ctrl + AB_ls_ctrl + N_ls, keras_model
    )[0]

    pos_jumps = int(max_pos/step_size)

    for position in range(0, pos_jumps):
        cooperativity_ls = []
        cooperativity_ls_ctrl = []

        for idx in range(0, num_sequences_per_motif):
            A = seq_preds[idx + num_sequences_per_motif * position]
            B = seq_preds[idx + num_sequences_per_motif * pos_jumps + num_sequences_per_motif * position]
            AB = seq_preds[idx + (num_sequences_per_motif * pos_jumps) * 2 + num_sequences_per_motif * position]
            b = seq_preds[idx + (num_sequences_per_motif * pos_jumps) * 6 + num_sequences_per_motif * position]

            cooperativity = AB / (A + B - b)
            cooperativity_ls.append(cooperativity[0])

            A = seq_preds[idx + (num_sequences_per_motif * pos_jumps) * 3 + num_sequences_per_motif * position]
            B = seq_preds[idx + (num_sequences_per_motif * pos_jumps) * 4 + num_sequences_per_motif * position]
            AB = seq_preds[idx + (num_sequences_per_motif * pos_jumps) * 5 + num_sequences_per_motif * position]

            cooperativity = AB / (A + B - b)
            cooperativity_ls_ctrl.append(cooperativity[0])

        pos_coop.append(np.median(cooperativity_ls))
        pos_coop_sd.append(np.std(cooperativity_ls))

        pos_coop_ctrl.append(np.median(cooperativity_ls_ctrl))
        pos_coop_sd_ctrl.append(np.std(cooperativity_ls_ctrl))

    return pos_coop, pos_coop_sd, pos_coop_ctrl, pos_coop_sd_ctrl, consensus_1, consensus_2

def signed_abs_max(row):
    values = row[8:].values
    values = [math.log2(x) for x in values]
    max_index = np.argmax(np.abs(values))
    return values[max_index]

def signed_abs_max_from_list(values):
    max_index = np.argmax(np.abs(values))
    return values[max_index]

# ====================================================================================================================
# Analysis & classification functions
# ====================================================================================================================

def run_interaction_experiment(motif_combination_list, motif_id_to_seq_dict, motif_id_to_name_dict):
    """Runs the motif-pair spacing simulation with checkpointing and saves TSV results."""
    done_marker = data_path + "motif_interaction_analysis_complete.flag"

    if os.path.exists(done_marker) and not os.path.exists(checkpoint_file):
        print("Interaction experiment already completed (" + done_marker + " exists). Skipping to summary & plotting...")
        return

    if os.path.exists(checkpoint_file):
        print("Loading checkpoint from " + checkpoint_file)
        with open(checkpoint_file, 'r') as f:
            checkpoint_data = json.load(f)
        checkpoint_index = checkpoint_data.get('last_index', 0)
        print("Resuming from index: " + str(checkpoint_index))
    else:
        checkpoint_index = 0

    print("===================================================================")
    print(str(len(motif_combination_list)) + " pairs of motifs to investigate")
    print(str(len(motif_combination_list) - checkpoint_index) + " pairs of motifs remaining to investigate")
    print(str(num_sequences_per_motif) + " sequences generated at each position")
    print("Inserting motifs from 1 to " + str(max_pos) + "bp away")
    print("Step size: " + str(step_size))
    print("===================================================================")

    if checkpoint_index < len(motif_combination_list):
        print("Starting motif pair: " + motif_combination_list[checkpoint_index][0] + " and " + motif_combination_list[checkpoint_index][1])

        pbar = tqdm(motif_combination_list[checkpoint_index:], desc="Motif pairs", unit="pair")
        for element in pbar:
            pbar.set_description(f"Analyzing: {element[0]} and {element[1]}")
            motif_a_ls = []
            motif_b_ls = []
            cooperativity_ls = []
            cooperativity_ctrl_ls = []
            motif_a_orientation_ls = []
            motif_b_orientation_ls = []
            consensus_a_ls = []
            consensus_b_ls = []

            keras_model = model_from_json(open(model_path_prefix + '.json').read())
            keras_model.load_weights(model_path_prefix + '.h5')

            for r in pair_orientation:
                motif_a_id = element[0]
                motif_a_seq = motif_id_to_seq_dict[element[0]]
                motif_b_id = element[1]
                motif_b_seq = motif_id_to_seq_dict[element[1]]

                motif_a_ls.append(motif_a_id)
                motif_b_ls.append(motif_b_id)
                motif_a_orientation_ls.append(r[0])
                motif_b_orientation_ls.append(r[1])

                cooperativity_vals, cooperativity_sd, cooperativity_vals_ctrl, cooperativity_sd_ctrl, consensus_a, consensus_b = create_sequences_with_motifs(
                    motif_a_id, motif_a_seq, motif_b_id, motif_b_seq, r[0], r[1], keras_model
                )

                cooperativity_ls.append(cooperativity_vals)
                cooperativity_ctrl_ls.append(cooperativity_vals_ctrl)
                consensus_a_ls.append(consensus_a)
                consensus_b_ls.append(consensus_b)

            gc.collect()
            K.clear_session()
            del keras_model

            dist_cols = [str(x * step_size) + 'bp' for x in range(int(max_pos/step_size))]

            # Write out data for this motif pair
            coop_df = pd.DataFrame(cooperativity_ls, columns=dist_cols)
            coop_df.insert(0, 'motif_a_id', motif_a_ls)
            coop_df.insert(1, 'motif_b_id', motif_b_ls)
            coop_df.insert(2, 'motif_a_name', [motif_id_to_name_dict[motif] for motif in motif_a_ls])
            coop_df.insert(3, 'motif_b_name', [motif_id_to_name_dict[motif] for motif in motif_b_ls])
            coop_df.insert(4, 'motif_a_orientation', motif_a_orientation_ls)
            coop_df.insert(5, 'motif_b_orientation', motif_b_orientation_ls)
            coop_df.insert(6, 'consensus_a', consensus_a_ls)
            coop_df.insert(7, 'consensus_b', consensus_b_ls)
            coop_df.to_csv(
                data_path + 'motif_per_residue.tsv',
                index=False,
                header=not os.path.exists(data_path + 'motif_per_residue.tsv'),
                sep='\t',
                mode='a' if os.path.exists(data_path + 'motif_per_residue.tsv') else 'w',
            )

            # Write out control data for this motif pair
            coop_ctrl_df = pd.DataFrame(cooperativity_ctrl_ls, columns=dist_cols)
            coop_ctrl_df.insert(0, 'motif_a_id', motif_a_ls)
            coop_ctrl_df.insert(1, 'motif_b_id', motif_b_ls)
            coop_ctrl_df.insert(2, 'motif_a_name', [motif_id_to_name_dict[motif] for motif in motif_a_ls])
            coop_ctrl_df.insert(3, 'motif_b_name', [motif_id_to_name_dict[motif] for motif in motif_b_ls])
            coop_ctrl_df.insert(4, 'motif_a_orientation', motif_a_orientation_ls)
            coop_ctrl_df.insert(5, 'motif_b_orientation', motif_b_orientation_ls)
            coop_ctrl_df.insert(6, 'consensus_a', consensus_a_ls)
            coop_ctrl_df.insert(7, 'consensus_b', consensus_b_ls)
            coop_ctrl_df.to_csv(
                data_path + 'motif_per_residue_ctrl.tsv',
                index=False,
                header=not os.path.exists(data_path + 'motif_per_residue_ctrl.tsv'),
                sep='\t',
                mode='a' if os.path.exists(data_path + 'motif_per_residue_ctrl.tsv') else 'w',
            )

            # Write out normalized data for this motif pair
            normalized_coop_ls = [
                [a / b for a, b in zip(cooperativity_ls[i], cooperativity_ctrl_ls[i])]
                for i in range(len(cooperativity_ls))
            ]
            normalized_coop_df = pd.DataFrame(normalized_coop_ls, columns=dist_cols)
            normalized_coop_df.insert(0, 'motif_a_id', motif_a_ls)
            normalized_coop_df.insert(1, 'motif_b_id', motif_b_ls)
            normalized_coop_df.insert(2, 'motif_a_name', [motif_id_to_name_dict[motif] for motif in motif_a_ls])
            normalized_coop_df.insert(3, 'motif_b_name', [motif_id_to_name_dict[motif] for motif in motif_b_ls])
            normalized_coop_df.insert(4, 'motif_a_orientation', motif_a_orientation_ls)
            normalized_coop_df.insert(5, 'motif_b_orientation', motif_b_orientation_ls)
            normalized_coop_df.insert(6, 'consensus_a', consensus_a_ls)
            normalized_coop_df.insert(7, 'consensus_b', consensus_b_ls)
            normalized_coop_df.to_csv(
                data_path + 'motif_per_residue_normalized.tsv',
                index=False,
                header=not os.path.exists(data_path + 'motif_per_residue_normalized.tsv'),
                sep='\t',
                mode='a' if os.path.exists(data_path + 'motif_per_residue_normalized.tsv') else 'w',
            )

            checkpoint_index += 1
            with open(checkpoint_file, 'w') as f:
                json.dump({'last_index': checkpoint_index}, f)

    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    with open(done_marker, 'w') as f:
        f.write("done\n")

def classify_interactions():
    """Loads per-residue TSVs, classifies interactions into 3 types, and writes the summary table."""
    dedup_cols = [
        'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
        'motif_a_orientation', 'motif_b_orientation', 'consensus_a', 'consensus_b'
    ]
    merged_df = pd.read_csv(data_path + 'motif_per_residue.tsv', sep='\t').drop_duplicates(subset=dedup_cols)
    merged_ctrl_df = pd.read_csv(data_path + 'motif_per_residue_ctrl.tsv', sep='\t').drop_duplicates(subset=dedup_cols)
    merged_normalized_df = pd.read_csv(data_path + 'motif_per_residue_normalized.tsv', sep='\t').drop_duplicates(subset=dedup_cols)

    control_signed_absolute_max = merged_ctrl_df.apply(signed_abs_max, axis=1)
    control_values = control_signed_absolute_max.values
    q2_5_ctrl = np.percentile(control_values, 2.5)
    q97_5_ctrl = np.percentile(control_values, 97.5)

    print("===================================================================")
    print(f"Control data range: {q2_5_ctrl} to {q97_5_ctrl}")

    table_rows = [
        ['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
         'motif_a_orientation', 'motif_b_orientation', 'Interaction_Type', 'Directionality']
    ]
    for _, row in tqdm(merged_df.iterrows(), total=merged_df.shape[0], desc="Classifying interactions"):
        coop_values = row.iloc[8:].values
        ctrl_row = merged_ctrl_df[
            (merged_ctrl_df['motif_a_id'] == row['motif_a_id']) &
            (merged_ctrl_df['motif_b_id'] == row['motif_b_id']) &
            (merged_ctrl_df['motif_a_name'] == row['motif_a_name']) &
            (merged_ctrl_df['motif_b_name'] == row['motif_b_name']) &
            (merged_ctrl_df['motif_a_orientation'] == row['motif_a_orientation']) &
            (merged_ctrl_df['motif_b_orientation'] == row['motif_b_orientation'])
        ]
        ctrl_values = ctrl_row.iloc[0, 8:].values

        coop_values_log2 = [math.log2(x) for x in coop_values]
        ctrl_values_log2 = [math.log2(x) for x in ctrl_values]
        log2_fold_change = np.array(coop_values_log2) - np.array(ctrl_values_log2)

        index_max = np.argmax(np.abs(log2_fold_change))
        signed_abs_max_coop = signed_abs_max_from_list(log2_fold_change)
        other_values = np.delete(log2_fold_change, index_max)

        if signed_abs_max_coop < q2_5_ctrl or signed_abs_max_coop > q97_5_ctrl:
            if np.abs(signed_abs_max_coop - np.mean(other_values)) < (q97_5_ctrl - q2_5_ctrl)/2:
                interaction_type = "Distance-Independent"
            else:
                interaction_type = "Distance-Dependent"
        else:
            interaction_type = "Additive"

        if signed_abs_max_coop > 0:
            directionality = "Positive"
        elif signed_abs_max_coop < 0:
            directionality = "Negative"
        else:
            directionality = "Neutral"

        table_rows.append([
            row['motif_a_id'], row['motif_b_id'], row['motif_a_name'], row['motif_b_name'],
            row['motif_a_orientation'], row['motif_b_orientation'], interaction_type, directionality
        ])

    summary_path = data_path + 'motif_interaction_summary_table_3_types.tsv'
    with open(summary_path, 'w') as f:
        for row in table_rows:
            f.write('\t'.join(map(str, row)) + '\n')

    summary_df = pd.read_csv(summary_path, sep='\t')
    total_interactions = len(summary_df)
    same_as_control_interactions = len(summary_df[summary_df['Interaction_Type'] == 'Additive'])

    print("===================================================================")
    print(f"Total motif interactions analyzed: {total_interactions}")
    print(f"Additive interactions: {same_as_control_interactions} ({(same_as_control_interactions/total_interactions)*100:.2f}%)")
    print(f"Distance-dependent interactions: {len(summary_df[summary_df['Interaction_Type'] == 'Distance-Dependent'])} ({(len(summary_df[summary_df['Interaction_Type'] == 'Distance-Dependent'])/total_interactions)*100:.2f}%)")
    print(f"Distance-independent interactions: {len(summary_df[summary_df['Interaction_Type'] == 'Distance-Independent'])} ({(len(summary_df[summary_df['Interaction_Type'] == 'Distance-Independent'])/total_interactions)*100:.2f}%)")
    print("===================================================================")

    print("===================================================================")
    for interaction_type in summary_df['Interaction_Type'].unique():
        subset = summary_df[summary_df['Interaction_Type'] == interaction_type]
        directionality_counts = subset['Directionality'].value_counts()
        print(f"{interaction_type} interactions:")
        for directionality, count in directionality_counts.items():
            print(f"  {directionality}: {count} ({(count/len(subset))*100:.2f}%)")
    print("===================================================================")

    return merged_df, merged_ctrl_df, merged_normalized_df, summary_df

# ====================================================================================================================
# Plotting functions (run after analysis completes)
# ====================================================================================================================

def plot_cooperativity(cooperativity_vals, cooperativity_vals_ctrl, motif_a, motif_b, motif_1_orientation, motif_2_orientation):
    """Creates a plot demonstrating co-operativity of the two motifs"""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.axhline(y=1, color='grey', linestyle='--')
    x_range = [x * step_size for x in range(len(cooperativity_vals))]
    ax.plot(x_range, cooperativity_vals, label="Real Pair")
    ax.plot(x_range, cooperativity_vals_ctrl, label="Scrambled Control")

    motif_a_name = motif_a + (' (RC)' if motif_1_orientation == 1 else ' (FWD)')
    motif_b_name = motif_b + (' (RC)' if motif_2_orientation == 1 else ' (FWD)')

    ax.legend()
    ax.set_title(motif_a_name + ' vs ' + motif_b_name)
    ax.set_xlabel('Distance between motifs (bp)')
    ax.set_ylabel('Cooperativity')

    out_file = (
        individual_figure_path + '/' + motif_a + '_' + motif_b + '_'
        + str(motif_1_orientation) + '-' + str(motif_2_orientation) + '_spacing.svg'
    )
    fig.savefig(out_file, dpi=300, format='svg')
    plt.close(fig)
    
def plot_combined_cooperativity(pair_df, pair_ctrl_df):
    """Creates a combined plot of log2-normalized cooperativity across all 4 orientations for a motif pair."""
    x_values = [x * step_size for x in range(int(max_pos / step_size))]
    bp_cols = [f"{x}bp" for x in x_values]

    first_row = pair_df.iloc[0]
    motif_a_id = first_row['motif_a_id']
    motif_b_id = first_row['motif_b_id']
    motif_a_name = first_row['motif_a_name']
    motif_b_name = first_row['motif_b_name']

    # Build lookup dicts keyed by (int(motif_a_orientation), int(motif_b_orientation))
    real_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_df.iterrows()
    }
    ctrl_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_ctrl_df.iterrows()
    }

    orientations = [(0, 0), (0, 1), (1, 0), (1, 1)]
    log2_curves = {}
    for ori in orientations:
        if ori in real_rows and ori in ctrl_rows:
            log2_curves[ori] = np.log2(real_rows[ori] / ctrl_rows[ori])

    fig, ax = plt.subplots(figsize=(5, 4))
    for ori in orientations:
        if ori in log2_curves:
            ax.plot(x_values, log2_curves[ori], label=f"{ori[0]}-{ori[1]}")

    ax.set_xlabel('Distance (bp)')
    ax.axhline(y=0, color='grey', linestyle='--')
    ax.set_ylabel('Predicted Cooperativity \n(Log2 real/control)')
    ax.set_title(f"{motif_a_name} and {motif_b_name}")
    ax.legend(title='Orientations', loc='upper right')

    if log2_curves:
        all_vals = np.concatenate(list(log2_curves.values()))
        if all_vals.min() > -0.1 and all_vals.max() < 0.1:
            ax.set_ylim(-0.1, 0.1)

    out_file = os.path.join(
        combined_figure_path,
        f"{motif_a_name}_{motif_a_id}_{motif_b_name}_{motif_b_id}_orientation_comparison.svg",
    )
    fig.savefig(out_file, dpi=300, format='svg')
    plt.close(fig)

def plot_summary_barplots(summary_df):
    """Creates summary barplots of interaction type counts and directionality."""
    category_order = ["Additive", "Distance-Dependent", "Distance-Independent"]
    display_labels = ["Additive", "Distance\nDependent", "Distance\nIndependent"]

    # Map each cooperativity type explicitly to a Seaborn Set2 color
    set2_colors = sns.color_palette("Set2", n_colors=3)
    type_palette = dict(zip(category_order, set2_colors))

    interaction_counts = (
        summary_df["Interaction_Type"]
        .value_counts()
        .reindex(category_order, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(
        x=interaction_counts.index,
        y=interaction_counts.values,
        hue=interaction_counts.index,
        palette=type_palette,
        edgecolor="none",
        legend=False,
        ax=ax,
    )
    ax.set_title("TF Pair Cooperativity Types")
    ax.set_xlabel("Cooperativity Type")
    ax.set_ylabel("Count")
    ax.set_xticks(range(len(category_order)))
    ax.set_xticklabels(display_labels)
    fig.savefig(image_path + "interaction_type_counts_3_types.svg", dpi=300, format="svg", bbox_inches="tight")
    plt.close(fig)

    # Stacked directionality barplot (keeps consistent category order)
    interaction_directionality_counts = (
        summary_df.groupby(["Interaction_Type", "Directionality"])
        .size()
        .unstack(fill_value=0)
        .reindex(category_order, fill_value=0)
    )
    interaction_directionality_proportions = interaction_directionality_counts.div(
        interaction_directionality_counts.sum(axis=1), axis=0
    )

    fig, ax = plt.subplots(figsize=(6, 4.5))
    interaction_directionality_proportions.plot(
        kind="bar",
        stacked=False,
        color=["lightcoral", "lightblue", "lightgreen"],
        ax=ax,
    )
    ax.set_xlabel("Cooperativity Type")
    ax.set_ylabel("Proportion")
    ax.set_xticklabels(display_labels, rotation=0)
    ax.legend(title="Directionality")
    fig.savefig(
        image_path + "interaction_type_directionality_proportions_3_types.svg",
        dpi=300,
        format="svg",
        bbox_inches="tight"
    )
    plt.close(fig)

def generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=True):
    """Generates all interaction plots from the saved TSV tables."""
    print("Generating summary barplots...")
    plot_summary_barplots(summary_df)

    if plot_per_pair:
        print("Generating individual and combined spacing plots from saved data...")
        merge_keys = [
            'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
            'motif_a_orientation', 'motif_b_orientation'
        ]
        paired_df = pd.merge(merged_df, merged_ctrl_df, on=merge_keys, suffixes=('_real', '_ctrl'))
        dist_cols_real = [str(x * step_size) + 'bp_real' for x in range(int(max_pos/step_size))]
        dist_cols_ctrl = [str(x * step_size) + 'bp_ctrl' for x in range(int(max_pos/step_size))]

        # for _, row in tqdm(paired_df.iterrows(), total=len(paired_df), desc="Individual spacing plots"):
        #     plot_cooperativity(
        #         row[dist_cols_real].values.astype(float),
        #         row[dist_cols_ctrl].values.astype(float),
        #         row['motif_a_name'],
        #         row['motif_b_name'],
        #         int(row['motif_a_orientation']),
        #         int(row['motif_b_orientation']),
        #     )

        grouped_real = dict(tuple(merged_df.groupby(['motif_a_id', 'motif_b_id'])))
        grouped_ctrl = dict(tuple(merged_ctrl_df.groupby(['motif_a_id', 'motif_b_id'])))
        for pair_key, pair_df in tqdm(grouped_real.items(), total=len(grouped_real), desc="Combined orientation plots"):
            if pair_key in grouped_ctrl:
                plot_combined_cooperativity(pair_df, grouped_ctrl[pair_key])

# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    motif_df = pd.read_csv(motif_db_path, sep='\t')
    print(motif_df.head())

    motif_id_to_seq_dict = dict(zip(motif_df.motif_id, motif_df.consensus))
    motif_id_to_name_dict = dict(zip(motif_df.motif_id, motif_df.name.replace("::", "_")))
    motif_list = motif_df['motif_id'].tolist()
    motif_combination_list = list(itertools.combinations(motif_list, 2))

    # 1. Run interaction predictions (skipped automatically once done_marker exists)
    run_interaction_experiment(motif_combination_list, motif_id_to_seq_dict, motif_id_to_name_dict)

    # 2. Classify interactions and write summary table
    merged_df, merged_ctrl_df, merged_normalized_df, summary_df = classify_interactions()

    # 3. Generate all plots from the saved TSV tables
    generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=True)


if __name__ == "__main__":
    main()