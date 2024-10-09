# ####################################################################################################################
# identify_motif_spacing_patterns.py
#
# Given two sets of conensus sequences for motifs, identify spacing rules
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
from scipy.interpolate import spline

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
tf.debugging.set_log_device_placement(False)

output_folder = "./output_pluripotent_vs_activator_motifs/"
motif_db_1_path = "./input/jaspar.2022.vert.nr.tfbs.pluripotent.consensus.txt"
motif_db_2_path = "./input/jaspar.2022.vert.nr.tfbs.activators.consensus.20.random.txt"

background_sequence_path = output_folder + "fastas/background.sequence.fa"
fasta_path = output_folder + "fastas/"
image_path = output_folder + "figures/"
model_path_prefix = "/home/andrew/research/phd_research/deep_learning/mesc_700bp_deepstarr/build_model/deepstarr_default_params_700bp_attempt_1/model_output/Model_DeepSTARR"
num_sequences_per_motif = 30
sequence_length = 700
alphabet = "ACGT"

# Create folders
os.makedirs(output_folder, exist_ok=True)
os.makedirs(fasta_path, exist_ok=True)
os.makedirs(image_path, exist_ok=True)

# ====================================================================================================================
# Helper functions
# =================================================x===================================================================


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


def predict_activity(seqs):
    """Predict the values of the given sequences"""
    seqs_oh = one_hot_encode(seqs)
    X = np.nan_to_num(seqs_oh)
    del seqs_oh
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
    del X
    Y_pred = keras_model.predict(X_reshaped, verbose=None)
    del X_reshaped
    return [2**item for item in Y_pred]


def create_background_sequences():
    """Create background sequences to insert motif consensus into and return predicted sequences"""
    letters = ["A", "T", "C", "G"]

    fasta_lines = []
    sequences = []

    for x in range(1, num_sequences_per_motif + 1):
        seq_name = ">backbone_" + str(x)
        seq = ""
        for pos in range(1, sequence_length+1):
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
    return predict_activity(sequences)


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


def create_sequences_with_motifs(motif_id_1, consensus_1, motif_id_2, consensus_2, pred_background):
    """Create sequences with the motif consensus sequences and scrambled motifs inserted"""

    pos_coop = []
    pos_coop_sd = []

    pos_coop_ctrl = []
    pos_coop_sd_ctrl = []

    max_pos = int(sequence_length/2) - \
        int(len(consensus_1)/2) - int(len(consensus_2))

    for position in range(max_pos):
        cooperativity_ls = []
        cooperativity_ls_ctrl = []

        A_ls = []
        B_ls = []
        AB_ls = []

        A_ls_ctrl = []
        B_ls_ctrl = []
        AB_ls_ctrl = []

        fasta_sequences = SeqIO.parse(open(background_sequence_path), 'fasta')
        for fasta in fasta_sequences:
            sequence = str(fasta.seq)

            # Determine side for motif B (0 left, 1 right)
            side = randint(0, 1)

            # Determine position to insert motif B
            if (side == 0):
                motif_b_insertion_location = int(
                    int(sequence_length/2) - len(consensus_1)/2 - len(consensus_2)) - position
            else:
                motif_b_insertion_location = int(
                    int(sequence_length/2) + len(consensus_1)/2) + position

            # Determine RC
            rc = randint(0, 1)
            if (rc == 1):
                consensus_2 = reverse_complement(consensus_2)

            # Create sequences with consensus sites A, B, and AB
            sequence_motif_a_only = insert_tfbs_into_center(
                sequence, consensus_1)
            sequence_motif_b_only = insert_tfbs_into_sequence_at_pos(
                sequence, consensus_2, motif_b_insertion_location)
            sequence_both_motifs = insert_tfbs_into_sequence_at_pos(
                sequence_motif_a_only, consensus_2, motif_b_insertion_location)

            A_ls.append(sequence_motif_a_only)
            B_ls.append(sequence_motif_b_only)
            AB_ls.append(sequence_both_motifs)

            # Create control sequences with consensus sites A, B, and AB
            scrambled_motif = scramble_motif(consensus_2)
            sequence_motif_b_only = insert_tfbs_into_sequence_at_pos(
                sequence, scrambled_motif, motif_b_insertion_location)
            sequence_both_motifs = insert_tfbs_into_sequence_at_pos(
                sequence_motif_a_only, scrambled_motif, motif_b_insertion_location)

            A_ls_ctrl.append(sequence_motif_a_only)
            B_ls_ctrl.append(sequence_motif_b_only)
            AB_ls_ctrl.append(sequence_both_motifs)

        # Predict activity for generated sequences
        A_pred = predict_activity(A_ls)[0]
        B_pred = predict_activity(B_ls)[0]
        AB_pred = predict_activity(AB_ls)[0]

        A_pred_ctrl = predict_activity(A_ls_ctrl)[0]
        B_pred_ctrl = predict_activity(B_ls_ctrl)[0]
        AB_pred_ctrl = predict_activity(AB_ls_ctrl)[0]

        # Get median co-operativity for the current position
        for idx in range(0, num_sequences_per_motif):
            A = A_pred[idx]
            B = B_pred[idx]
            AB = AB_pred[idx]
            b = pred_background[idx]

            cooperativity = AB / (A + B - b)
            cooperativity_ls.append(cooperativity)

            A = A_pred_ctrl[idx]
            B = B_pred_ctrl[idx]
            AB = AB_pred_ctrl[idx]
            b = pred_background[idx]

            cooperativity = AB / (A + B - b)
            cooperativity_ls_ctrl.append(cooperativity)

        pos_coop.append(np.median(cooperativity_ls))
        pos_coop_sd.append(np.std(cooperativity_ls))

        pos_coop_ctrl.append(np.median(cooperativity_ls_ctrl))
        pos_coop_sd_ctrl.append(np.std(cooperativity_ls_ctrl))

        del fasta_sequences

    # Returns an array of length 350, where each position is the median cooperativity score, and sd
    return pos_coop, pos_coop_sd, pos_coop_ctrl, pos_coop_sd_ctrl


def plot_cooperativity(cooperativity_vals, cooperativity_sd, cooperativity_vals_ctrl, cooperativity_sd_ctrl, motif_a, motif_b):
    """Creates a plot demonstrating co-operativity of the two motifs"""
    plt.axhline(y=1, color='grey', linestyle='--')
    plt.plot(range(len(cooperativity_vals)), cooperativity_vals)
    plt.plot(range(len(cooperativity_vals_ctrl)), cooperativity_vals_ctrl)
    plt.title(motif_a + ' vs ' + motif_b)
    figure = plt.gcf()
    figure.set_size_inches(8, 6)
    plt.savefig(image_path + motif_a + '_' + motif_b + '_spacing.pdf', dpi=100)
    plt.clf()

# ====================================================================================================================
# Main code
# ====================================================================================================================


# Load keras model
keras_model = model_from_json(open(model_path_prefix + '.json').read())
keras_model.load_weights(model_path_prefix + '.h5')

# Create background sequences to insert motifs into
pred_background_activity = create_background_sequences()[0]

# Load the motif database for JASPAR CORE 2022 Vertebrates
motif_df_1 = pd.read_csv(motif_db_1_path, sep='\t')
motif_df_2 = pd.read_csv(motif_db_2_path, sep='\t')

# Create each combination of motifs in a list
motif_1_id_to_seq_dict = dict(zip(motif_df_1.motif_id, motif_df_1.consensus))
motif_2_id_to_seq_dict = dict(zip(motif_df_2.motif_id, motif_df_2.consensus))

motif_1_list = motif_df_1['motif_id'].tolist()
motif_2_list = motif_df_2['motif_id'].tolist()
motif_combination_list = list(itertools.product(motif_1_list, motif_2_list))

# Measurements
motif_a_ls = []
motif_b_ls = []
slope_ls = []
magnitude_ls = []
slope_ctrl_ls = []
magnitude_ctrl_ls = []

# For each pair of motifs, create a FASTA file for input to DeepSTARR
for element in motif_combination_list:
    print(element)
    motif_a_id = element[0]
    motif_a_seq = motif_1_id_to_seq_dict[element[0]]
    motif_b_id = element[1]
    motif_b_seq = motif_2_id_to_seq_dict[element[1]]

    motif_a_ls.append(motif_a_id)
    motif_b_ls.append(motif_b_id)

    # Determine the co-operativity values for each
    cooperativity_vals, cooperativity_sd, cooperativity_vals_ctrl, cooperativity_sd_ctrl = create_sequences_with_motifs(
        motif_a_id, motif_a_seq, motif_b_id, motif_b_seq, pred_background_activity)

    # Determine difference in bins
    bin_1 = cooperativity_vals[:100]
    bin_2 = cooperativity_vals[-100:]
    bin_diff = max(bin_1) - max(bin_2)
    slope_ls.append(bin_diff)

    bin_1_ctrl = cooperativity_vals_ctrl[:100]
    bin_2_ctrl = cooperativity_vals_ctrl[-100:]
    bin_diff_ctrl = max(bin_1_ctrl) - max(bin_2_ctrl)
    slope_ctrl_ls.append(bin_diff_ctrl)

    # Determine slope of the line
    #slope, intercept, r_value, p_value, std_err = stats.linregress(
    #    cooperativity_vals, list(range(len(cooperativity_vals))))
    #slope_ls.append(slope)

    #slope, intercept, r_value, p_value, std_err = stats.linregress(
    #    cooperativity_vals_ctrl, list(range(len(cooperativity_vals_ctrl))))
    #slope_ctrl_ls.append(slope)

    slope, intercept, r_value, p_value, std_err = stats.linregress(
        cooperativity_vals_ctrl, list(range(len(cooperativity_vals_ctrl))))
    slope_ctrl_ls.append(slope)

    # Determine the largest magnitude
    magnitude_ls.append(max(cooperativity_vals))
    magnitude_ctrl_ls.append(max(cooperativity_vals_ctrl))

    # Plot
    plot_cooperativity(cooperativity_vals, cooperativity_sd, cooperativity_vals_ctrl, cooperativity_sd_ctrl,
                       motif_a_id, motif_b_id)
    gc.collect()

final_df = pd.DataFrame(list(zip(motif_a_ls, motif_b_ls, magnitude_ls, magnitude_ctrl_ls, slope_ls, slope_ctrl_ls)), columns=[
                        'motif_a', 'motif_b', 'magnitude', 'magnitude ctrl', 'slope', 'slope_ctrl'])

final_df.to_csv(output_folder + 'motif_stats.tsv',
                index=False, header=True, sep='\t')
# %%
# What if I plot the difference between control and original?
# plt.axhline(y=1, color='grey', linestyle='--')
# plt.plot(range(len(cooperativity_vals)), cooperativity_vals)
# plt.plot(range(len(cooperativity_vals_ctrl)), cooperativity_vals_ctrl)

# plt.plot(range(len(cooperativity_vals_ctrl)), [
#          a_i - b_i for a_i, b_i in zip(cooperativity_vals, cooperativity_vals_ctrl)])
