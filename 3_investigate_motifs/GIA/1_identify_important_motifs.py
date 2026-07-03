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

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
model_path_prefix = sys.argv[1] # "/mnt/e/deep_learning/deep_learning/mesc_700bp_deepstarr/build_model/deepstarr_default_params_700bp_attempt_1/model_output/Model_DeepSTARR"
num_sequences_per_motif = int(sys.argv[2]) # 100
output_folder = sys.argv[3] # "./output/3_investigate_motifs/1_identify_important_motifs/"
motif_db_path = sys.argv[4] # "./input/jaspar.2022.core.vertebrate.consensus.sequences.tsv"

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

# Set GPU ID
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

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

def predict_activity(seqs):
    """Predict the values of the given sequences"""
    seqs_oh = one_hot_encode(seqs)
    X = np.nan_to_num(seqs_oh)
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
    Y_pred = keras_model.predict(X_reshaped)
    return Y_pred

def create_background_sequences():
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
    return predict_activity(sequences)

def create_sequences_with_motif(motif_id, consensus):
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
        #position = int(len(sequence) / 2)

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
    return predict_activity(motif_sequences), predict_activity(scrambled_motif_sequences)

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
    
    ax = sns.boxplot(x='Type', y='Y_pred_2il', data=activity_df, hue='Type')
    ax.set_title(motif_name)
    ax.set_xlabel('Type')
    ax.set_ylabel('Predicted enhancer\nactivity (2iL)')
    plt.savefig(png_path + motif_id + "_" +
                motif_name.replace('::', '-') + "_2il.png", format='png')
    plt.savefig(svg_path + motif_id + "_" +
                motif_name.replace('::', '-') + "_2il.svg", format='svg', dpi=300)
    plt.clf()

    ax = sns.boxplot(x='Type', y='Y_pred_sl', data=activity_df, hue='Type')
    ax.set_title(motif_name)
    ax.set_xlabel('Type')
    ax.set_ylabel('Predicted enhancer\nactivity (SL)')
    plt.savefig(png_path + motif_id + "_" +
                motif_name.replace('::', '-') + "_sl.png", format='png')
    plt.savefig(svg_path + motif_id + "_" +
                motif_name.replace('::', '-') + "_sl.svg", format='svg', dpi=300)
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

def calculate_effect_size(pred_sequence_activity, pred_background_activity, pos):
    motif_vs_background_cd = cohen_d(
        pred_sequence_activity[pos], pred_background_activity[pos])
    
    # Perform significance test
    test_type = 'less'
    if motif_vs_background_cd > 0:
        test_type = 'greater'
    else:
        test_type = 'less'
    
    test_stat, pval = stats.wilcoxon(np.array(pred_sequence_activity[pos]).flatten(),
                                     np.array(pred_background_activity[pos]).flatten(), alternative=test_type)

    return motif_vs_background_cd, pval, pval * len(motif_df)

# ====================================================================================================================
# Main code
# ====================================================================================================================

output_file = output_folder + '/' + 'motif_effect_size.tsv'

# Skip if output file already exists
if not os.path.exists(output_file):
    print("Calculating motif effect sizes...")
    # Load keras model
    keras_model = model_from_json(open(model_path_prefix + '.json').read())
    keras_model.load_weights(model_path_prefix + '.h5')

    # Create background sequences to insert motifs into
    pred_background_activity = create_background_sequences()

    # Load the motif database
    motif_df = pd.read_csv(motif_db_path, sep='\t')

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
            motif_id, consensus)
        
        # Plot the predicted activity of the motif vs scrambled vs background
        plot_motif_activity(motif_id, motif_name, consensus, pred_sequence_activity,
                            pred_sequence_scrambled_activity, pred_background_activity)
        
        # Get 2iL effect sizes and pvalues
        motif_vs_background_cd_2il, pval, adj_pval = calculate_effect_size(pred_sequence_activity, pred_background_activity, 0)
        motif_vs_background_pval_col_2il.append(pval)
        motif_vs_background_adj_pval_col_2il.append(pval * len(motif_df))
        motif_vs_background_col_2il.append(motif_vs_background_cd_2il)
        
        scrambled_motif_vs_background_cd_2il, pval, adj_pval = calculate_effect_size(pred_sequence_scrambled_activity, pred_background_activity, 0)
        scrambled_motif_vs_background_pval_col_2il.append(pval)
        scrambled_motif_vs_background_adj_pval_col_2il.append(pval * len(motif_df))
        scrambled_motif_vs_background_col_2il.append(scrambled_motif_vs_background_cd_2il)

        # Get SL effect sizes and pvalues
        motif_vs_background_cd_sl, pval, adj_pval = calculate_effect_size(pred_sequence_activity, pred_background_activity, 1)
        motif_vs_background_pval_col_sl.append(pval)
        motif_vs_background_adj_pval_col_sl.append(pval * len(motif_df))
        motif_vs_background_col_sl.append(motif_vs_background_cd_sl)
        
        scrambled_motif_vs_background_cd_sl, pval, adj_pval = calculate_effect_size(pred_sequence_scrambled_activity, pred_background_activity, 1)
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

    # Set the type for 2iL
    result['type_2il'] = 'Neutral'
    result.loc[(result['motif_cd_2il'] <= min(result['control_cd_2il'])) & (result['adj_p_val_motif_vs_bg_2il']
                                                                    <= 0.01) & (result['adj_p_val_control_vs_bg_2il'] > 0.01), 'type_2il'] = 'Repressor'

    result.loc[(result['motif_cd_2il'] >= max(result['control_cd_2il'])) & (result['adj_p_val_motif_vs_bg_2il']
                                                                    <= 0.01) & (result['adj_p_val_control_vs_bg_2il'] > 0.01), 'type_2il'] = 'Activator'

    # Set the type for SL
    result['type_sl'] = 'Neutral'
    result.loc[(result['motif_cd_sl'] <= min(result['control_cd_sl'])) & (result['adj_p_val_motif_vs_bg_sl']
                                                                    <= 0.01) & (result['adj_p_val_control_vs_bg_sl'] > 0.01), 'type_sl'] = 'Repressor'

    result.loc[(result['motif_cd_sl'] >= max(result['control_cd_sl'])) & (result['adj_p_val_motif_vs_bg_sl']
                                                                    <= 0.01) & (result['adj_p_val_control_vs_bg_sl'] > 0.01), 'type_sl'] = 'Activator'
    result.to_csv(output_folder + '/' +
                'motif_effect_size.tsv', sep='\t', index=False)

    # Create a TSV for important 2iL motifs using columns motif_id, name, and consensus
    important_motifs_2il = result[result['type_2il'] != 'Neutral'][['motif_id', 'name', 'consensus']]
    important_motifs_2il.to_csv(output_folder + '/' +
                                'important_motifs_2il.tsv', sep='\t', index=False)
    
    # Create a TSV for important SL motifs using columns motif_id, name, and consensus
    important_motifs_sl = result[result['type_sl'] != 'Neutral'][['motif_id', 'name', 'consensus']]
    important_motifs_sl.to_csv(output_folder + '/' +
                                'important_motifs_sl.tsv', sep='\t', index=False)

else:
    print("Motif effect sizes already calculated. Loading from file...")
    result = pd.read_csv(output_file, sep='\t')

# --------------------------------------------------------------------------------------------------------------------
# Create figures
# --------------------------------------------------------------------------------------------------------------------

# Create 2iL volcano plot
fig = plt.figure(figsize=(6, 6))
plt.scatter(x=result['motif_cd_2il'], y=result['adj_p_val_motif_vs_bg_2il'].apply(
    lambda x: -np.log10(x)), s=20, label="Not significant", edgecolors="black", color="gainsboro")

# Highlight activators and repressors
repressors = result[(result['motif_cd_2il'] <= min(result['control_cd_2il'])) & (result['adj_p_val_motif_vs_bg_2il']
                                                                   <= 0.01) & (result['adj_p_val_control_vs_bg_2il'] > 0.01)]
activators = result[(result['motif_cd_2il'] >= max(result['control_cd_2il'])) & (result['adj_p_val_motif_vs_bg_2il']
                                                                 <= 0.01) & (result['adj_p_val_control_vs_bg_2il'] > 0.01)]

# Create a list of points to highlight
# texts = []
# for i in range(len(activators)):
#     if activators.iloc[i]['motif_cd_2il'] >= 1:
#         texts.append(plt.text(activators.iloc[i]['motif_cd_2il'], -np.log10(
#             activators.iloc[i]['adj_p_val_motif_vs_bg_2il']), activators.iloc[i]['name'], fontsize=12, ha='right'))
# for i in range(len(repressors)):
#     if repressors.iloc[i]['motif_cd_2il'] <= -0.3:
#         texts.append(plt.text(repressors.iloc[i]['motif_cd_2il'], -np.log10(
#             repressors.iloc[i]['adj_p_val_motif_vs_bg_2il']), repressors.iloc[i]['name'], fontsize=12, ha='right'))

# Highlight specific motifs
texts = []
motifs = ['TP53', 'TP63', 'TP73', 'POU2F1::SOX2', 'Pou5f1::Sox2', 'KLF4', 'ESRRB', 'NFIC', 'NFIB', 'NFIX']

for motif in motifs:
    if motif in activators['name'].values:
        motif_row = activators[activators['name'] == motif].iloc[0]
        texts.append(plt.text(motif_row['motif_cd_2il'], -np.log10(
            motif_row['adj_p_val_motif_vs_bg_2il']), motif_row['name'], fontsize=14, ha='right'))
    if motif in repressors['name'].values:
        motif_row = repressors[repressors['name'] == motif].iloc[0]
        texts.append(plt.text(motif_row['motif_cd_2il'], -np.log10(
            motif_row['adj_p_val_motif_vs_bg_2il']), motif_row['name'], fontsize=14, ha='right'))
adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

plt.scatter(x=repressors['motif_cd_2il'], y=repressors['adj_p_val_motif_vs_bg_2il'].apply(
    lambda x: -np.log10(x)), s=20, label="Repressors", color="tab:cyan", edgecolors="black")
plt.scatter(x=activators['motif_cd_2il'], y=activators['adj_p_val_motif_vs_bg_2il'].apply(
    lambda x: -np.log10(x)), s=20, label="Activators", color="tab:red", edgecolors="black")

plt.xlabel("Motif Effect Size\n(Log2 Cohen's D)")
plt.ylabel("-log10 p-value")
plt.title("STARR-seq 2iL Enhancers")
plt.axhline(2, color="darkgrey", linestyle="--")
plt.axvline(min(result['control_cd_2il']), color="darkgrey", linestyle="--")
plt.axvline(max(result['control_cd_2il']), color="darkgrey", linestyle="--")
plt.legend()

plt.savefig(png_path +
            'motif_deep_starr_volcano_plot_2il.png')
plt.savefig(svg_path +
            'motif_deep_starr_volcano_plot_2il.svg', format='svg', dpi=300)
plt.clf()

# Create SL volcano plot
fig = plt.figure(figsize=(6, 6))
plt.scatter(x=result['motif_cd_sl'], y=result['adj_p_val_motif_vs_bg_sl'].apply(
    lambda x: -np.log10(x)), s=20, label="Not significant", edgecolors="black", color="gainsboro")

# Highlight activators and repressors
repressors = result[(result['motif_cd_sl'] <= min(result['control_cd_sl'])) & (result['adj_p_val_motif_vs_bg_sl']
                                                                   <= 0.01) & (result['adj_p_val_control_vs_bg_sl'] > 0.01)]
activators = result[(result['motif_cd_sl'] >= max(result['control_cd_sl'])) & (result['adj_p_val_motif_vs_bg_sl']
                                                                 <= 0.01) & (result['adj_p_val_control_vs_bg_sl'] > 0.01)]

# Create a list of points to highlight
# texts = []
# for i in range(len(activators)):
#     if activators.iloc[i]['motif_cd_sl'] >= 1:
#         texts.append(plt.text(activators.iloc[i]['motif_cd_sl'], -np.log10(
#             activators.iloc[i]['adj_p_val_motif_vs_bg_sl']), activators.iloc[i]['name'], fontsize=12, ha='right'))
# for i in range(len(repressors)):
#     if repressors.iloc[i]['motif_cd_sl'] <= -0.3:
#         texts.append(plt.text(repressors.iloc[i]['motif_cd_sl'], -np.log10(
#             repressors.iloc[i]['adj_p_val_motif_vs_bg_sl']), repressors.iloc[i]['name'], fontsize=12, ha='right'))

# Highlight specific motifs
texts = []
motifs = ['TP53', 'TP63', 'TP73', 'POU2F1::SOX2', 'Pou5f1::Sox2', 'KLF4', 'ESRRB', 'NFIC', 'NFIB', 'NFIX']

for motif in motifs:
    if motif in activators['name'].values:
        motif_row = activators[activators['name'] == motif].iloc[0]
        texts.append(plt.text(motif_row['motif_cd_sl'], -np.log10(
            motif_row['adj_p_val_motif_vs_bg_sl']), motif_row['name'], fontsize=14, ha='right'))
    if motif in repressors['name'].values:
        motif_row = repressors[repressors['name'] == motif].iloc[0]
        texts.append(plt.text(motif_row['motif_cd_sl'], -np.log10(
            motif_row['adj_p_val_motif_vs_bg_sl']), motif_row['name'], fontsize=14, ha='right'))

adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

plt.scatter(x=repressors['motif_cd_sl'], y=repressors['adj_p_val_motif_vs_bg_sl'].apply(
    lambda x: -np.log10(x)), s=20, label="Repressors", color="tab:cyan", edgecolors="black")
plt.scatter(x=activators['motif_cd_sl'], y=activators['adj_p_val_motif_vs_bg_sl'].apply(
    lambda x: -np.log10(x)), s=20, label="Activators", color="tab:red", edgecolors="black")

plt.xlabel("Motif Effect Size\n(Log2 Cohen's D)")
plt.ylabel("-log10 p-value")
plt.title("STARR-seq SL Enhancers")
plt.axhline(2, color="darkgrey", linestyle="--")
plt.axvline(min(result['control_cd_sl']), color="darkgrey", linestyle="--")
plt.axvline(max(result['control_cd_sl']), color="darkgrey", linestyle="--")
plt.legend()

plt.savefig(png_path +
            'motif_deep_starr_volcano_plot_sl.png')
plt.savefig(svg_path +
            'motif_deep_starr_volcano_plot_sl.svg', format='svg', dpi=300)
plt.clf()

# Create scatterplot
fig = plt.figure(figsize=(10, 10))
ax = plt.gca()
plt.scatter(result['motif_cd_2il'], result['motif_cd_sl'])
plt.plot([0, 1], [0, 1], linestyle=':', transform=ax.transAxes, color='red')
plt.xlabel('Motif Effect Size (2iL)')
plt.ylabel('Motif Effect Size (SL)')
plt.savefig(png_path +
            'motif_2il_vs_sl_effect_size_scatterplot.png')
plt.savefig(svg_path +
            'motif_2il_vs_sl_effect_size_scatterplot.svg', format='svg', dpi=300)
plt.clf()

fig = plt.figure(figsize=(10, 10))
ax = plt.gca()
plt.scatter(result['motif_cd_sl'], result['control_cd_sl'])
plt.plot([0, 1], [0, 1], linestyle=':', transform=ax.transAxes, color='red')
plt.xlabel('Motif Effect Size (SL)')
plt.ylabel('Motif Effect Size of Control (SL)')
plt.savefig(png_path +
            'motif_sl_vs_ctrl_effect_size_scatterplot.png')
#plt.savefig(svg_path +
#            'motif_sl_vs_ctrl_effect_size_scatterplot.svg', format='svg', dpi=300)
plt.clf()

fig = plt.figure(figsize=(10, 10))
ax = plt.gca()
plt.scatter(result['motif_cd_2il'], result['control_cd_2il'])
plt.plot([0, 1], [0, 1], linestyle=':', transform=ax.transAxes, color='red')
plt.xlabel('Motif Effect Size (2iL)')
plt.ylabel('Motif Effect Size of Control (2iL)')
plt.savefig(png_path +
            'motif_2il_vs_ctrl_effect_size_scatterplot.png')
#plt.savefig(svg_path +
#            'motif_2il_vs_ctrl_effect_size_scatterplot.svg', format='svg', dpi=300)
plt.clf()

# --------------------------------------------------------------------------------------------------------------------
# Print high level results
# --------------------------------------------------------------------------------------------------------------------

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