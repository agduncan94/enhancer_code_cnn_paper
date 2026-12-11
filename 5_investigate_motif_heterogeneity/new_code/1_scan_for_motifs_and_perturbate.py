# #########################################################################################################################
# 1_scan_for_motifs_and_perturbate.py
#
# Scan STARR-seq peaks for motifs and perturbate them with model.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
from keras.models import model_from_json
import tensorflow as tf
import os
from tqdm import tqdm
from keras import backend as K
import sys
from Bio import motifs
from Bio.Seq import Seq
import lightmotif
from Bio import SeqIO
import random
import gc

# ===================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Disable tensorflow debugging logs
tf.debugging.set_log_device_placement(False)

# Model and data paths
model_path_prefix = sys.argv[1]
fasta_file_path = sys.argv[2]
output_folder = sys.argv[3]
important_motif_file = sys.argv[4]
motif_file = sys.argv[5]

# Define parameters
alphabet = "ACGT"
sequence_length = 700
# motif_file = "../../input/common/motifs/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
# important_motif_file = "../../3_investigate_motifs/GIA/output_deepstarr_500/important_motifs_2il.tsv"
relative_score_cutoff = 0.8

# Make sure the output folder exists
if not os.path.exists(output_folder):
	os.makedirs(output_folder)

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def dinucleotide_shuffle(seq):
	"""Performs dinucleotide shuffle on the given sequence"""
	if len(seq) < 2:
		return seq  # Can't shuffle if the sequence is too short

	# Create a list of dinucleotides
	dinucleotides = [seq[i:i+2] for i in range(len(seq)-1)]

	# Shuffle the dinucleotides
	random.shuffle(dinucleotides)

	# Reconstruct the shuffled sequence
	shuffled_seq = dinucleotides[0][0]  # Start with the first nucleotide of the first dinucleotide
	for dinucleotide in dinucleotides:
		shuffled_seq += dinucleotide[1]  # Add the second nucleotide of each dinucleotide

	return shuffled_seq

def get_max_score(pssm, striped_seq):
	scores = np.array(pssm.calculate(striped_seq))
	if scores.size == 0:
		print(f"Warning: empty scores array for motif", flush=True)
		return 0

	scores = scores.flatten()
	max_score = np.max(scores)
	max_score_loc = np.argmax(scores)
	rel_score = max_score/pssm.max_score()
	#if rel_score < relative_score_cutoff:
	#	max_score_loc = -1
	return max_score, max_score_loc, rel_score

def reverse_complement(dna):
	"""Performs reverse complement on the given DNA sequence"""
	complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
	return ''.join([complement[base] for base in dna[::-1]])

def scan_sequences_for_motif_match(sequences, motif):
	scores = []
	rel_scores = []
	locs = []
	for seq in sequences:
		seq = seq.upper()
		rev_comp_seq = reverse_complement(seq)

		striped_seq = lightmotif.stripe(seq)
		max_score, max_score_loc, rel_score = get_max_score(motif, striped_seq)

		striped_rev_comp_seq = lightmotif.stripe(rev_comp_seq)
		max_score_rev, max_score_loc_rev, rel_score_rev = get_max_score(motif, striped_rev_comp_seq)

		if max_score_rev > max_score:
			max_score = max_score_rev
			max_score_loc = len(seq) - max_score_loc_rev - len(motif)
			rel_score = rel_score_rev
			
		scores.append(max_score)
		locs.append(max_score_loc)
		rel_scores.append(rel_score)

		if max_score == 0:
			print("Warning: No match found for sequence:", seq)

	return scores, locs, rel_scores

def bp_motifs_to_lightmotif_matrix(motifs, important_motif_ids):
	motif_matrices = {}
	for motif in motifs:
		if motif.matrix_id not in important_motif_ids:
			continue
		counts = {nuc: [int(x) for x in motif.counts[nuc]] for nuc in alphabet}
		motif_matrix = lightmotif.CountMatrix(counts)
		motif_pssm = motif_matrix.normalize(pseudocount=1).log_odds()
		motif_matrices[motif.matrix_id] = motif_pssm
	
	print(len(motif_matrices), "important motifs loaded from JASPAR file.")

	return motif_matrices

def predict_activity(seqs):
	"""Predict the values of the given sequences"""
	X = one_hot_encode(seqs)
	Y_pred = keras_model.predict(X, verbose=None, batch_size=2048)
	return Y_pred

def one_hot_encode(seqs, standardize=None):
	"""One-hot encodes all the sequences using numpy and dictionary lookup for speed"""
	# Determine sequence length
	seq_length = len(seqs[0]) if standardize is None else int(standardize)
	
	# Pre-allocate array
	one_hot_data = np.zeros((len(seqs), seq_length, len(alphabet)), dtype=np.float32)
	
	# Create mapping from nucleotide to index
	nuc_to_idx = {nuc: idx for idx, nuc in enumerate(alphabet)}
	
	# Fill in the one-hot encoded values
	for i, seq in enumerate(seqs):
		for j in range(min(seq_length, len(seq))):
			if seq[j] in nuc_to_idx:
				one_hot_data[i, j, nuc_to_idx[seq[j]]] = 1
	
	return one_hot_data

def scramble_text(text, motif_length, position):
	start = int(position)
	end = start + motif_length

	# Extract the part to be scrambled
	part_to_scramble = text[start:end]

	# Convert to a list and shuffle
	scrambled_part = list(part_to_scramble)
	random.shuffle(scrambled_part)
	
	# Join the scrambled part back into a string
	scrambled_part = ''.join(scrambled_part)
	
	# Reconstruct the final string
	scrambled_text = text[:start] + scrambled_part + text[end:]
	
	return scrambled_text

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Define file paths
motif_match_file = os.path.join(output_folder, "motif_matches.tsv")
motif_match_file_pos = os.path.join(output_folder, "motif_match_positions.tsv")
motif_rel_match_file = os.path.join(output_folder, "motif_matches_relative.tsv")

# Load FASTA file into dictionary
print("Loading FASTA file...")
sequences = {record.id: str(record.seq).upper() for record in SeqIO.parse(fasta_file_path, "fasta")}

# Remove sequences with N
sequences = {id: seq for id, seq in sequences.items() if 'N' not in seq}

# Read important motifs and store motif_id column into list
important_motif_df = pd.read_csv(important_motif_file, sep="\t")
important_motif_ids = important_motif_df['motif_id'].tolist()
important_motif_ids_to_length = dict(zip(important_motif_df['motif_id'], important_motif_df['consensus'].apply(len)))

# Load motif file
print("Loading motif file...")
with open(motif_file) as f:
	motif_records = motifs.parse(f, "jaspar")

motifs = bp_motifs_to_lightmotif_matrix(motif_records, important_motif_ids)

motif_id_to_name = {motif.matrix_id: motif.name + "-" + motif.matrix_id for motif in motif_records}

# Scan sequences for motif matches and keep the best match for each sequence
if not os.path.exists(motif_match_file) or not os.path.exists(motif_match_file_pos):
	print(f"Scanning {len(sequences)} sequences for motif matches...")
	motif_scores = []
	motif_positions = []
	motif_rel_scores = []
	for motif_id, motif_pssm in tqdm(motifs.items(), desc="Scanning for motifs", unit="motif", total=len(motifs)):
		best_scores, best_locs, best_rel_scores = scan_sequences_for_motif_match(list(sequences.values()), motif_pssm)
		motif_scores.append((motif_id, best_scores))
		motif_positions.append((motif_id, best_locs))
		motif_rel_scores.append((motif_id, best_rel_scores))

	# Create a dataframe to store the motif scores
	motif_score_df = pd.DataFrame({motif_id: scores for motif_id, scores in motif_scores})
	motif_score_df.insert(0, "sequence_id", list(sequences.keys()))

	# Create a dataframe to store the motif relative scores
	motif_rel_score_df = pd.DataFrame({motif_id: scores for motif_id, scores in motif_rel_scores})
	motif_rel_score_df.insert(0, "sequence_id", list(sequences.keys()))

	# Create a dataframe to store the motif positions
	motif_position_df = pd.DataFrame({motif_id: locs for motif_id, locs in motif_positions})
	motif_position_df.insert(0, "sequence_id", list(sequences.keys()))

	# Save the dataframes to TSV files
	motif_score_df.to_csv(motif_match_file, sep="\t", index=False)
	motif_position_df.to_csv(motif_match_file_pos, sep="\t", index=False)
	motif_rel_score_df.to_csv(motif_rel_match_file, sep="\t", index=False)

	print(motif_score_df.head(5))
	print(motif_position_df.head(5))
	print(motif_rel_score_df.head(5))

else:
	print("Motif match file already exists. Loading...")
	motif_score_df = pd.read_csv(motif_match_file, sep="\t")
	motif_position_df = pd.read_csv(motif_match_file_pos, sep="\t")
	motif_rel_score_df = pd.read_csv(motif_rel_match_file, sep="\t")

# File paths
fold_change_2il_sub_path = os.path.join(output_folder, "fold_changes_2il_sub.tsv")
fold_change_sl_sub_path = os.path.join(output_folder, "fold_changes_sl_sub.tsv")

if not os.path.exists(fold_change_2il_sub_path) or not os.path.exists(fold_change_sl_sub_path):
	# Load keras model
	print("Loading Keras model...")
	keras_model = model_from_json(open(model_path_prefix + '.json').read())
	keras_model.load_weights(model_path_prefix + '.h5')

	# Create a dictionary of seq_id to predicted activity for the original sequences
	original_activities_2il = {}
	original_activities_sl = {}

	# Predict activities for original sequences
	predicted_activities = predict_activity(list(sequences.values()))

	predicted_activities_2il = predicted_activities[0].tolist()
	predicted_activities_sl = predicted_activities[1].tolist()
	for i, seq_id in enumerate(sequences.keys()):
		original_activities_2il[seq_id] = predicted_activities_2il[i][0]
		original_activities_sl[seq_id] = predicted_activities_sl[i][0]
		
	# Iterate over each sequence and mutate
	motif_names = motif_position_df.columns[1:]
	all_fold_changes_2il = []
	all_fold_changes_sl = []
	all_fold_changes_2il_sub = []
	all_fold_changes_sl_sub = []

	for index, row in tqdm(motif_position_df.iterrows(), total=motif_position_df.shape[0]):
		if index % 10 == 0:
			gc.collect()
			K.clear_session()
			del keras_model
			keras_model = model_from_json(open(model_path_prefix + '.json').read())
			keras_model.load_weights(model_path_prefix + '.h5')

		seq_id = row['sequence_id']
		positions = row[1:]

		# Create sequences with scrambled motifs
		scrambled_sequences = []
		for i, position in enumerate(positions):
			if position == -1:
				scrambled_sequences.append(sequences[seq_id])
			else:
				motif_id = motif_names[i]
				scrambled_sequences.append(scramble_text(sequences[seq_id], important_motif_ids_to_length[motif_id], position))

		# Predict the activity of the scrambled sequences (log2 fold change)
		scrambled_seq_activity_2il = predict_activity(scrambled_sequences)[0]
		scrambled_seq_activity_2il = [item for sublist in scrambled_seq_activity_2il for item in sublist]
		scrambled_seq_activity_sl = predict_activity(scrambled_sequences)[1]
		scrambled_seq_activity_sl = [item for sublist in scrambled_seq_activity_sl for item in sublist]

		# Calculate the fold change between the original sequence activity and the scrambled sequence activity
		og_seq_activity_2il = original_activities_2il[seq_id]
		og_seq_activity_sl = original_activities_sl[seq_id]

		fold_changes_2il_sub = [scrambled_seq_activity_2il[i] - og_seq_activity_2il for i in range(len(scrambled_seq_activity_2il))]
		fold_changes_sl_sub = [scrambled_seq_activity_sl[i] - og_seq_activity_sl for i in range(len(scrambled_seq_activity_sl))]

		all_fold_changes_2il_sub.append(fold_changes_2il_sub)
		all_fold_changes_sl_sub.append(fold_changes_sl_sub)

	# Save the fold changes to a TSV file
	fold_change_2il_sub_df = pd.DataFrame(all_fold_changes_2il_sub)
	fold_change_2il_sub_df.insert(0, 'sequence_id', motif_position_df['sequence_id'].str.split("::").str[0])
	fold_change_2il_sub_df.columns = motif_position_df.columns
	fold_change_2il_sub_df.rename(columns=motif_id_to_name, inplace=True)

	fold_change_sl_sub_df = pd.DataFrame(all_fold_changes_sl_sub)
	fold_change_sl_sub_df.insert(0, 'sequence_id', motif_position_df['sequence_id'].str.split("::").str[0])
	fold_change_sl_sub_df.columns = motif_position_df.columns
	fold_change_sl_sub_df.rename(columns=motif_id_to_name, inplace=True)

	# Save fold change df to file as tsv
	fold_change_2il_sub_df.to_csv(fold_change_2il_sub_path, sep="\t", index=False)
	fold_change_sl_sub_df.to_csv(fold_change_sl_sub_path, sep="\t", index=False)
else:
	print("Fold change files already exist. Exiting...")