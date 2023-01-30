# ####################################################################################################################
# identifyImportantMotifs.py
#
# Given a set of conensus sequences for motifs, determines which are used by the CNN to make predictions
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import sys
from Bio import SeqIO
import numpy as np
import pandas as pd
import itertools
import os
import random
import matplotlib.pyplot as plt
from random import randrange, randint
from statannot import add_stat_annotation
import seaborn as sns

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
output_folder = "./output/"
motif_db_path = "./input/jaspar.2022.core.vertebrate.consensus.sequences.tsv"
background_sequence_path = "./output/fastas/background.sequence.fa"
fasta_path = "./output/fastas/"
model_path_prefix = "../train_models/output/Model_deepstarr_1"
num_sequences_per_motif = 5000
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

# Predicts the activity of the given 
def predict_activity(seqs):
	seqs_oh = one_hot_encode(seqs)
	X = np.nan_to_num(seqs_oh)
	X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
	Y_pred = keras_model.predict(X)
	
	# Save predictions to file
	
	return Y_pred
	
def create_background_sequences():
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
    fasta_lines = []
    sequences = []
    
    # Insert into each background sequence and store to file
    fasta_sequences = SeqIO.parse(open(background_sequence_path), 'fasta')
    for fasta in fasta_sequences:
        name, sequence = fasta.id, str(fasta.seq)

        # Choose a random position
        position = randint(0, len(sequence) - len(consensus))

        # Insert motif into sequence at random position
        altered_sequence = insert_tfbs_into_sequence_at_pos(sequence, consensus, position)

        fasta_lines.append('>' + name + '::' + motif_id + '::' + consensus + '::' + str(position) + '::actual')
        fasta_lines.append(altered_sequence)
        sequences.append(altered_sequence)

        # Insert scrambled motif into sequence at random position
        scrambled_consensus = scramble_motif(consensus)
        altered_sequence = insert_tfbs_into_sequence_at_pos(sequence, scrambled_consensus, position)

        fasta_lines.append('>' + name + '::' + motif_id + '::' + scrambled_consensus + '::' + str(position) + '::control')
        fasta_lines.append(altered_sequence)
        sequences.append(altered_sequence)
    
    # Write to file
    with open(fasta_path + '/' + motif_id + '_inserted_into_background.fa', 'w') as f:
        for item in fasta_lines:
            f.write("%s\n" % item)
			
	# Predict with model
    return predict_activity(sequences)

def plot_motif_effect_size(motif_id, consensus, Y_pred):
	print("plot_motif_effect_size")
	# Will need to one hot encode sequences, then pass to model
	# Will also need to load model
	# No need for a generator, only doing small batches

# Function for inserting a motif into position x of a sequence
def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
    return seq[0:pos] + consensus + seq[pos + len(consensus):len(seq)]

# Function to scramble a motif
def scramble_motif(seq):
    shuffled_motif_list = list(seq)
    random.shuffle(shuffled_motif_list)
    return ''.join(shuffled_motif_list)

# Function to compute Cohen's D
def cohen_d(x,y):
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) ** 2 + (ny-1)*np.std(y, ddof=1) ** 2) / dof)

# ====================================================================================================================
# Main code
# ====================================================================================================================
pred_backround_activity = create_background_sequences()
motif_df = pd.read_csv(motif_db_path, sep = '\t')

for index, row in motif_df.iterrows():
    motif_id = row['motif_id']
    consensus = row['consensus']
    print(motif_id)
	
    pred_sequence_activity = create_sequences_with_motif(motif_id, consensus)
    plot_motif_effect_size(motif_id, consensus, pred_sequence_activity)


