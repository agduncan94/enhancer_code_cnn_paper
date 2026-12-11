# ####################################################################################################################
# investigate_motif_spacing_interactions_with_orientation.py
#
# Given two sets of consensus sequences for motifs, identify spacing rules
# ####################################################################################################################

# ====================================================================================================================
# Environment & Imports
# ====================================================================================================================

import os
import sys

# Must be set BEFORE importing TensorFlow / Keras
# os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import gc
import itertools
import json
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from keras import backend as K
from keras.models import model_from_json
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Disable TensorFlow debugging logs
tf.debugging.set_log_device_placement(False)

# Reproducibility seeds
random.seed(42)
np.random.seed(42)

# Command-line arguments
model_path_prefix = sys.argv[1]
num_sequences_per_motif = int(sys.argv[2])
output_folder = sys.argv[3]
motif_db_path = sys.argv[4]

# Output paths
background_sequence_path = os.path.join(output_folder, "fastas", "background.sequence.fa")
image_path = os.path.join(output_folder, "figures") + os.sep
data_path = os.path.join(output_folder, "data") + os.sep
combined_figure_path = os.path.join(image_path, "combined")
individual_figure_path = os.path.join(image_path, "individual")

# Simulation parameters
sequence_length = 700
alphabet = "ACGT"
max_pos = 150
step_size = 5
checkpoint_file = os.path.join(output_folder, "motif_interaction_checkpoint.json")
center = True
pair_orientation = [(0, 0), (0, 1), (1, 0), (1, 1)]

# Create necessary output directories
os.makedirs(output_folder, exist_ok=True)
os.makedirs(image_path, exist_ok=True)
os.makedirs(data_path, exist_ok=True)
os.makedirs(combined_figure_path, exist_ok=True)
os.makedirs(individual_figure_path, exist_ok=True)

# Precomputed ASCII -> one-hot lookup tables for fast encoding
_LUT = np.full(256, 4, dtype=np.uint8)
_LUT[ord('A')] = 0
_LUT[ord('C')] = 1
_LUT[ord('G')] = 2
_LUT[ord('T')] = 3
_EYE = np.eye(5, 4, dtype=np.float32)  # row 4 is all zeros for non-ACGT bases

_COMPLEMENT = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
_NUC_ARRAY = np.array(['A', 'T', 'C', 'G'])


# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def reverse_complement(dna):
    """Performs reverse complement on the given DNA sequence."""
    return ''.join(_COMPLEMENT[base] for base in dna[::-1])


def one_hot_encode(seqs, standardize=None):
    """Vectorized one-hot encoding via ASCII byte lookup."""
    n_seqs = len(seqs)
    seq_length = len(seqs[0]) if standardize is None else int(standardize)
    buf = np.frombuffer("".join(s[:seq_length] for s in seqs).encode("ascii"), dtype=np.uint8)
    idx = _LUT[buf].reshape(n_seqs, seq_length)
    return _EYE[idx]


def create_background_sequences_2():
    """Creates random background sequences of length `sequence_length`."""
    rand_idx = np.random.randint(0, 4, size=(num_sequences_per_motif, sequence_length))
    return [''.join(row) for row in _NUC_ARRAY[rand_idx]]


def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
    """Inserts a consensus sequence into a sequence at a given position."""
    return seq[:pos] + consensus + seq[pos + len(consensus):]


def insert_tfbs_into_center(seq, consensus):
    """Inserts a consensus sequence in the center of a larger sequence."""
    pos = int(len(seq) / 2 - len(consensus) / 2)
    return insert_tfbs_into_sequence_at_pos(seq, consensus, pos)


def scramble_motif(seq):
    """Scrambles the given motif consensus sequence."""
    shuffled_motif_list = list(seq)
    random.shuffle(shuffled_motif_list)
    return ''.join(shuffled_motif_list)


def evaluate_motif_pair_all_orientations(
    motif_a_id, motif_a_seq, motif_b_id, motif_b_seq, keras_model, task_idx=0
):
    """
    Evaluates all 4 orientation combinations for a motif pair in a single batched
    forward pass, predicting background (N) and single-motif A once per orientation.
    """
    pos_jumps = int(max_pos / step_size)
    n = num_sequences_per_motif

    all_seqs = []
    orient_meta = []
    # Number of sequences packed per orientation:
    # n (bg) + n (A) + n*pos_jumps (B) + n*pos_jumps (AB) + n*pos_jumps (B_ctrl) + n*pos_jumps (AB_ctrl)
    seqs_per_orientation = 2 * n + 4 * n * pos_jumps

    for ori_a, ori_b in pair_orientation:
        cons_a = reverse_complement(motif_a_seq) if ori_a == 1 else motif_a_seq
        cons_b = reverse_complement(motif_b_seq) if ori_b == 1 else motif_b_seq
        orient_meta.append((ori_a, ori_b, cons_a, cons_b))

        bg_seqs = create_background_sequences_2()
        center_pos = int(sequence_length / 2 - len(cons_a) / 2)
        a_base = [insert_tfbs_into_sequence_at_pos(seq, cons_a, center_pos) for seq in bg_seqs]

        b_ls, ab_ls, b_ctrl_ls, ab_ctrl_ls = [], [], [], []
        for position in range(0, max_pos, step_size):
            motif_b_loc = int(sequence_length / 2 + len(cons_a) / 2) + position
            for seq, seq_a in zip(bg_seqs, a_base):
                b_ls.append(insert_tfbs_into_sequence_at_pos(seq, cons_b, motif_b_loc))
                ab_ls.append(insert_tfbs_into_sequence_at_pos(seq_a, cons_b, motif_b_loc))

                scrambled = scramble_motif(cons_b)
                b_ctrl_ls.append(insert_tfbs_into_sequence_at_pos(seq, scrambled, motif_b_loc))
                ab_ctrl_ls.append(insert_tfbs_into_sequence_at_pos(seq_a, scrambled, motif_b_loc))

        all_seqs.extend(bg_seqs)
        all_seqs.extend(a_base)
        all_seqs.extend(b_ls)
        all_seqs.extend(ab_ls)
        all_seqs.extend(b_ctrl_ls)
        all_seqs.extend(ab_ctrl_ls)

    # Single batched encode + forward pass across all 4 orientations
    X = one_hot_encode(all_seqs)
    raw_preds = keras_model.predict(X, verbose=None, batch_size=4096)
    preds = (2.0 ** np.asarray(raw_preds[task_idx])).ravel()

    cooperativity_ls = []
    cooperativity_ctrl_ls = []
    span = n * pos_jumps

    for idx_ori in range(len(pair_orientation)):
        base_offset = idx_ori * seqs_per_orientation
        b_pred = preds[base_offset : base_offset + n]
        a_pred = preds[base_offset + n : base_offset + 2 * n]

        offset = base_offset + 2 * n
        b_mat = preds[offset : offset + span].reshape(pos_jumps, n)
        ab_mat = preds[offset + span : offset + 2 * span].reshape(pos_jumps, n)
        b_ctrl_mat = preds[offset + 2 * span : offset + 3 * span].reshape(pos_jumps, n)
        ab_ctrl_mat = preds[offset + 3 * span : offset + 4 * span].reshape(pos_jumps, n)

        coop_mat = ab_mat / (a_pred[None, :] + b_mat - b_pred[None, :])
        coop_ctrl_mat = ab_ctrl_mat / (a_pred[None, :] + b_ctrl_mat - b_pred[None, :])

        cooperativity_ls.append(np.median(coop_mat, axis=1).tolist())
        cooperativity_ctrl_ls.append(np.median(coop_ctrl_mat, axis=1).tolist())

    return cooperativity_ls, cooperativity_ctrl_ls, orient_meta


def signed_abs_max(row):
    values = np.log2(row.iloc[8:].to_numpy(dtype=np.float64))
    max_index = np.argmax(np.abs(values))
    return float(values[max_index])


# ====================================================================================================================
# Analysis & classification functions
# ====================================================================================================================

def _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, columns):
    """Appends buffered rows to the three per-residue TSV files and clears buffers."""
    if not coop_buffer:
        return

    files_and_buffers = [
        (data_path + 'motif_per_residue.tsv', coop_buffer),
        (data_path + 'motif_per_residue_ctrl.tsv', ctrl_buffer),
        (data_path + 'motif_per_residue_normalized.tsv', norm_buffer),
    ]
    for filepath, buf in files_and_buffers:
        file_exists = os.path.exists(filepath)
        df = pd.DataFrame(buf, columns=columns)
        df.to_csv(
            filepath,
            index=False,
            header=not file_exists,
            sep='\t',
            mode='a' if file_exists else 'w',
        )

    coop_buffer.clear()
    ctrl_buffer.clear()
    norm_buffer.clear()


def run_interaction_experiment(
    motif_combination_list, motif_id_to_seq_dict, motif_id_to_name_dict, flush_every=100
):
    """Runs the motif-pair spacing simulation with checkpointing and buffered TSV writes."""
    done_marker = data_path + "motif_interaction_analysis_complete.flag"

    if os.path.exists(done_marker) and not os.path.exists(checkpoint_file):
        print(
            "Interaction experiment already completed ("
            + done_marker
            + " exists). Skipping to summary & plotting..."
        )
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
        print(
            "Starting motif pair: "
            + motif_combination_list[checkpoint_index][0]
            + " and "
            + motif_combination_list[checkpoint_index][1]
        )

        # Load Keras model ONCE instead of inside the loop
        with open(model_path_prefix + '.json', 'r') as f:
            keras_model = model_from_json(f.read())
        keras_model.load_weights(model_path_prefix + '.h5')

        meta_cols = [
            'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
            'motif_a_orientation', 'motif_b_orientation', 'consensus_a', 'consensus_b'
        ]
        dist_cols = [f"{x * step_size}bp" for x in range(int(max_pos / step_size))]
        all_cols = meta_cols + dist_cols

        coop_buffer = []
        ctrl_buffer = []
        norm_buffer = []

        pbar = tqdm(motif_combination_list[checkpoint_index:], desc="Motif pairs", unit="pair")
        for step_idx, (motif_a_id, motif_b_id) in enumerate(pbar, start=1):
            pbar.set_description(f"Analyzing: {motif_a_id} and {motif_b_id}")

            motif_a_seq = motif_id_to_seq_dict[motif_a_id]
            motif_b_seq = motif_id_to_seq_dict[motif_b_id]
            motif_a_name = motif_id_to_name_dict[motif_a_id]
            motif_b_name = motif_id_to_name_dict[motif_b_id]

            cooperativity_ls, cooperativity_ctrl_ls, orient_meta = evaluate_motif_pair_all_orientations(
                motif_a_id, motif_a_seq, motif_b_id, motif_b_seq, keras_model, task_idx=0
            )

            for i, (ori_a, ori_b, cons_a, cons_b) in enumerate(orient_meta):
                meta_row = [
                    motif_a_id, motif_b_id, motif_a_name, motif_b_name,
                    ori_a, ori_b, cons_a, cons_b
                ]
                real_vals = cooperativity_ls[i]
                ctrl_vals = cooperativity_ctrl_ls[i]
                norm_vals = [a / b for a, b in zip(real_vals, ctrl_vals)]

                coop_buffer.append(meta_row + real_vals)
                ctrl_buffer.append(meta_row + ctrl_vals)
                norm_buffer.append(meta_row + norm_vals)

            checkpoint_index += 1

            # Flush buffers and update checkpoint periodically
            if step_idx % flush_every == 0:
                _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, all_cols)
                with open(checkpoint_file, 'w') as f:
                    json.dump({'last_index': checkpoint_index}, f)

        # Flush any remaining buffered rows
        _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, all_cols)
        with open(checkpoint_file, 'w') as f:
            json.dump({'last_index': checkpoint_index}, f)

        K.clear_session()
        del keras_model
        gc.collect()

    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    with open(done_marker, 'w') as f:
        f.write("done\n")


def classify_interactions():
    """Loads per-residue TSVs, classifies interactions in vectorized NumPy, and writes summary TSV."""
    dedup_cols = [
        'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
        'motif_a_orientation', 'motif_b_orientation', 'consensus_a', 'consensus_b'
    ]
    join_cols = [
        'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name',
        'motif_a_orientation', 'motif_b_orientation'
    ]
    dist_cols = [f"{x * step_size}bp" for x in range(int(max_pos / step_size))]

    merged_df = pd.read_csv(data_path + 'motif_per_residue.tsv', sep='\t').drop_duplicates(subset=dedup_cols)
    merged_ctrl_df = pd.read_csv(data_path + 'motif_per_residue_ctrl.tsv', sep='\t').drop_duplicates(subset=dedup_cols)
    merged_normalized_df = pd.read_csv(data_path + 'motif_per_residue_normalized.tsv', sep='\t').drop_duplicates(subset=dedup_cols)

    # Compute 2.5th and 97.5th percentiles of signed absolute max log2 cooperativity in controls
    ctrl_matrix = merged_ctrl_df[dist_cols].to_numpy(dtype=np.float64)
    ctrl_log2_all = np.log2(ctrl_matrix)
    ctrl_max_idx = np.argmax(np.abs(ctrl_log2_all), axis=1)
    control_values = ctrl_log2_all[np.arange(len(ctrl_log2_all)), ctrl_max_idx]
    q2_5_ctrl = float(np.percentile(control_values, 2.5))
    q97_5_ctrl = float(np.percentile(control_values, 97.5))

    print("===================================================================")
    print(f"Control data range: {q2_5_ctrl} to {q97_5_ctrl}")

    # Single vectorized merge replacing O(N^2) iterrows filtering
    paired = pd.merge(
        merged_df[join_cols + dist_cols],
        merged_ctrl_df[join_cols + dist_cols],
        on=join_cols,
        suffixes=('_real', '_ctrl'),
    )

    real_vals = paired[[f"{c}_real" for c in dist_cols]].to_numpy(dtype=np.float64)
    ctrl_vals = paired[[f"{c}_ctrl" for c in dist_cols]].to_numpy(dtype=np.float64)
    log2_fc = np.log2(real_vals) - np.log2(ctrl_vals)

    index_max = np.argmax(np.abs(log2_fc), axis=1)
    row_idx = np.arange(len(log2_fc))
    signed_abs_max_coop = log2_fc[row_idx, index_max]
    other_mean = (log2_fc.sum(axis=1) - signed_abs_max_coop) / (log2_fc.shape[1] - 1)

    outside_ctrl = (signed_abs_max_coop < q2_5_ctrl) | (signed_abs_max_coop > q97_5_ctrl)
    is_dist_indep = outside_ctrl & (
        np.abs(signed_abs_max_coop - other_mean) < (q97_5_ctrl - q2_5_ctrl) / 2.0
    )

    paired['Interaction_Type'] = np.where(
        ~outside_ctrl,
        'Additive',
        np.where(is_dist_indep, 'Distance-Independent', 'Distance-Dependent'),
    )
    paired['Directionality'] = np.where(
        signed_abs_max_coop > 0,
        'Positive',
        np.where(signed_abs_max_coop < 0, 'Negative', 'Neutral'),
    )

    summary_df = paired[join_cols + ['Interaction_Type', 'Directionality']]
    summary_path = data_path + 'motif_interaction_summary_table_3_types.tsv'
    summary_df.to_csv(summary_path, sep='\t', index=False)

    total_interactions = len(summary_df)
    same_as_control_interactions = int((summary_df['Interaction_Type'] == 'Additive').sum())
    dist_dep = int((summary_df['Interaction_Type'] == 'Distance-Dependent').sum())
    dist_indep = int((summary_df['Interaction_Type'] == 'Distance-Independent').sum())

    print("===================================================================")
    print(f"Total motif interactions analyzed: {total_interactions}")
    print(f"Additive interactions: {same_as_control_interactions} ({(same_as_control_interactions/total_interactions)*100:.2f}%)")
    print(f"Distance-dependent interactions: {dist_dep} ({(dist_dep/total_interactions)*100:.2f}%)")
    print(f"Distance-independent interactions: {dist_indep} ({(dist_indep/total_interactions)*100:.2f}%)")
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

def plot_cooperativity(
    cooperativity_vals, cooperativity_vals_ctrl, motif_a, motif_b, motif_1_orientation, motif_2_orientation
):
    """Creates a plot demonstrating co-operativity of the two motifs."""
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

    out_file = os.path.join(
        individual_figure_path,
        f"{motif_a}_{motif_b}_{motif_1_orientation}-{motif_2_orientation}_spacing.svg",
    )
    fig.savefig(out_file, dpi=300, format='svg', bbox_inches='tight')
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

    real_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_df.iterrows()
    }
    ctrl_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_ctrl_df.iterrows()
    }

    orientations = [(0, 0), (0, 1), (1, 0), (1, 1)]
    log2_curves = {
        ori: np.log2(real_rows[ori] / ctrl_rows[ori])
        for ori in orientations
        if ori in real_rows and ori in ctrl_rows
    }

    with plt.rc_context({'font.size': 12, 'figure.constrained_layout.use': True}):
        fig, ax = plt.subplots(figsize=(5, 4))
        for ori in orientations:
            if ori in log2_curves:
                ax.plot(x_values, log2_curves[ori], linewidth=1.3, label=f"{ori[0]}-{ori[1]}")

        ax.set_xlabel('Distance (bp)')
        ax.axhline(y=0, color='grey', linestyle='--', linewidth=1.0)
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
        fig.savefig(out_file, dpi=300, format='svg', bbox_inches='tight')
        plt.close(fig)


def plot_summary_barplots(summary_df):
    """Creates summary barplots of interaction type counts and directionality."""
    category_order = ["Additive", "Distance-Dependent", "Distance-Independent"]
    display_labels = ["Additive", "Distance\nDependent", "Distance\nIndependent"]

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
    fig.savefig(
        image_path + "interaction_type_counts_3_types.svg",
        dpi=300,
        format="svg",
        bbox_inches="tight",
    )
    plt.close(fig)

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
        bbox_inches="tight",
    )
    plt.close(fig)


def generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=True):
    """Generates all interaction plots from the saved TSV tables."""
    print("Generating summary barplots...")
    plot_summary_barplots(summary_df)

    if plot_per_pair:
        print("Generating combined spacing plots from saved data...")
        grouped_real = dict(tuple(merged_df.groupby(['motif_a_id', 'motif_b_id'])))
        grouped_ctrl = dict(tuple(merged_ctrl_df.groupby(['motif_a_id', 'motif_b_id'])))
        for pair_key, pair_df in tqdm(
            grouped_real.items(), total=len(grouped_real), desc="Combined orientation plots"
        ):
            if pair_key in grouped_ctrl:
                plot_combined_cooperativity(pair_df, grouped_ctrl[pair_key])


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    motif_df = pd.read_csv(motif_db_path, sep='\t')
    print(motif_df.head())

    motif_id_to_seq_dict = dict(zip(motif_df.motif_id, motif_df.consensus))
    motif_id_to_name_dict = dict(zip(motif_df.motif_id, motif_df.name.str.replace("::", "_", regex=False)))
    motif_list = motif_df['motif_id'].tolist()
    motif_combination_list = list(itertools.combinations(motif_list, 2))

    # 1. Run interaction predictions (skipped automatically once done_marker exists)
    run_interaction_experiment(
        motif_combination_list, motif_id_to_seq_dict, motif_id_to_name_dict, flush_every=100
    )

    # 2. Classify interactions and write summary table
    merged_df, merged_ctrl_df, merged_normalized_df, summary_df = classify_interactions()

    # 3. Generate all plots from the saved TSV tables
    generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=False)


if __name__ == "__main__":
    main()