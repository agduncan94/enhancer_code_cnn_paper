# ####################################################################################################################
# identifyImportantMotifs.py
#
# Given a set of conensus sequences for motifs, determines which are used by the CNN to make predictions
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
from Bio import SeqIO
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from random import randrange, randint
import seaborn as sns

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
output_folder = "./output/"
motif_db_path = "./input/jaspar.2022.core.vertebrate.consensus.sequences.tsv"
background_sequence_path = "./output/fastas/background.sequence.fa"
fasta_path = "./output/fastas/"
model_path_prefix = "../train_models/output/Model_deepstarr_1"
num_sequences_per_motif = 5
alphabet = "ACGT"

# Load keras model
from keras.models import model_from_json
keras_model_weights = model_path_prefix + '.h5'
keras_model_json = model_path_prefix + '.json'
keras_model = model_from_json(open(keras_model_json).read())
keras_model.load_weights(keras_model_weights)

# ====================================================================================================================
# Helper functions
# ====================================================================================================================
def one_hot_encode(seqs, standardize=None):
	"""One-hot encodes all the sequences"""
	one_hot_data = []
	for seq in seqs:
		seq_length = len(seq)
		if (standardize is not None): 
			seq_length = int(standardize)
		one_hot_seq = np.zeros((seq_length,len(alphabet)))
		seq_length = min(seq_length,len(seq))
		
		for b in range(0, len(alphabet)):
			index = [j for j in range(0,seq_length) if seq[j] == alphabet[b]]
			one_hot_seq[index,b] = 1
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
	seq_len = 700
	letters = ["A", "T", "C", "G"]
	
	fasta_lines = []
	sequences = []
	
	for x in range(1, num_sequences_per_motif + 1):
	    seq_name = ">backbone_" + str(x)
	    seq = ""
	    for pos in range(1,seq_len+1):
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

        # Choose a random position
        position = randint(0, len(sequence) - len(consensus))

        # Insert motif into sequence at random position
        altered_sequence = insert_tfbs_into_sequence_at_pos(sequence, consensus, position)
        motif_sequences.append(altered_sequence)

        # Insert scrambled motif into sequence at random position
        scrambled_consensus = scramble_motif(consensus)
        altered_sequence = insert_tfbs_into_sequence_at_pos(sequence, scrambled_consensus, position)
        scrambled_motif_sequences.append(altered_sequence)
			
    # Predict with model
    return predict_activity(motif_sequences), predict_activity(scrambled_motif_sequences)

def plot_motif_activity(motif_id, consensus, Y_pred_motifs, Y_pred_scrambled, Y_pred_background):
	combined_pred_col = np.array([Y_pred_motifs, Y_pred_scrambled, Y_pred_background]).flatten()
	combined_type_col = np.array([['actual'] * len(Y_pred_motifs), ['control'] * len(Y_pred_scrambled), ['background'] * len(Y_pred_background)]).flatten()
	activity_df = pd.DataFrame(np.array(combined_pred_col, combined_type_col), columns=['Y_pred', 'Type'])
	my_pal = {"actual": "#b2df8a", "control": "#1f78b4", "background":"#a6cee3"}
	ax = sns.boxplot(x='type', y='Predictions_2iL', data=activity_df, palette=my_pal)
	ax.set_title(motif_df[motif_id])
	ax.set_xlabel('Type')
	ax.set_ylabel('Predicted enhancer activity')
	plt.savefig(output_folder + '/' + motif_id + "_" + motif_df[motif_id].replace('::', '-') + ".png", format='png')
	plt.clf()
	# TODO: Add significance

def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
	"""Inserts a consensus sequence into a sequence at a given position"""
	return seq[0:pos] + consensus + seq[pos + len(consensus):len(seq)]

# Function to scramble a motif
def scramble_motif(seq):
    """Scrambles the given motif consensus sequence"""
    shuffled_motif_list = list(seq)
    random.shuffle(shuffled_motif_list)
    return ''.join(shuffled_motif_list)

# Function to compute Cohen's D
def cohen_d(x,y):
    """Computes the Cohen's D between two lists"""
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) ** 2 + (ny-1)*np.std(y, ddof=1) ** 2) / dof)

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Create background sequences to insert motifs into
pred_background_activity = create_background_sequences()

# Load the motif database for JASPAR CORE 2022 Vertebrates
motif_df = pd.read_csv(motif_db_path, sep = '\t')

# Columns for Cohen's D file
name_col = []
motif_vs_background_col = []
scrambled_motif_vs_background_col = []

# Perform importance analysis on each motif from the database
for index, row in motif_df.iterrows():
    motif_id = row['motif_id']
    consensus = row['consensus']
    print(motif_id)
	
	# Create sequences by inserting the consensus motif (and scrambled) into the background sequences
    pred_sequence_activity, pred_sequence_scrambled_activity = create_sequences_with_motif(motif_id, consensus)
	
	# Plot the predicted activity of the motif vs scrambled vs background
    plot_motif_activity(motif_id, consensus, pred_sequence_activity, pred_sequence_scrambled_activity, pred_background_activity)
	
    # Measure effect size
    motif_vs_background_cd = cohen_d(pred_sequence_activity, pred_background_activity)
    scrambled_motif_vs_background_cd = cohen_d(pred_sequence_scrambled_activity, pred_background_activity)
	
    motif_vs_background_col.append(motif_vs_background_cd)
    scrambled_motif_vs_background_col.append(scrambled_motif_vs_background_cd)


# Save effect size results to file
motifs_cohen_d = pd.DataFrame(list(zip(name_col, motif_vs_background_col, scrambled_motif_vs_background_col)), columns = ['motif_id', 'motif_cd', 'control_cd'])
motif_name_df = pd.read_csv(motif_db_path, sep = '\t')
result = pd.merge(motif_name_df, motifs_cohen_d, how="inner", on=["motif_id", "motif_id"])
result.to_csv(output_folder + '/' + 'jaspar.expressed.tfbs.effect.size.tsv', sep = '\t', index=False)


