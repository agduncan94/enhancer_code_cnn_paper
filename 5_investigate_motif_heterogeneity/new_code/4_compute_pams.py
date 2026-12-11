# #########################################################################################################################
# compute_pams.py
#
# Compute PAMS for a set of sequences and homologs.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import sys
import os
import pandas as pd
import lightmotif
from gimmemotifs.motif import read_motifs
from Bio import SeqIO
import numpy as np
import multiprocessing as mp
from tqdm import tqdm
from Bio import AlignIO

# ===================================================================================================================
# Global settings and parameters
# ===================================================================================================================

fasta_folder = sys.argv[1]
output_folder = sys.argv[2]
motif_path = sys.argv[3]
important_motifs_path = sys.argv[4]

# Parameters
# JASPAR_MOTIFS = "input/JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
# IMPORTANT_MOTIFS = "../3_investigate_motifs/GIA/output/important_motifs_2il.tsv"
NUM_SCRAMBLED_SCANNERS = 100
alphabet = ["A", "C", "G", "T"]
MIN_CPUS = 90
MIN_HOMOLOGS = 4

n_cpu = min(MIN_CPUS, mp.cpu_count() - 1)

# Create output folder if it doesn't exist
if not os.path.exists(output_folder):
	os.makedirs(output_folder)

# ====================================================================================================================
# Functions
# ====================================================================================================================

def init_worker(motif_names, real_pssms, scrambled_pssms_dict):
	global shared_motif_names
	global shared_real_pssms
	global shared_scrambled_pssms_dict
	shared_motif_names = motif_names
	shared_real_pssms = real_pssms
	shared_scrambled_pssms_dict = scrambled_pssms_dict
	
def scramble_sequence(sequence):
	return ''.join(np.random.permutation(list(sequence)))

def get_max_score(motif_name, pssm, striped_seq):
	scores = np.array(pssm.calculate(striped_seq))
	if scores.size == 0:
		print(f"Warning: empty scores array for motif {motif_name}", flush=True)
		return 0
	max_one = np.max(scores, axis=1)
	max_score = np.max(max_one)
	return max_score

def gimme_to_lightmotif(motif):
	pfm = motif.pfm
	transposed_pfm = np.array(pfm).T
	transposed_pfm = np.floor(transposed_pfm).astype(int)
	motif_dict = {base: transposed_pfm[i, :] for i, base in enumerate(alphabet)}
	pssm = lightmotif.CountMatrix(motif_dict)
	return pssm.normalize(1).log_odds()

def prepare_motifs(motif_path, important_motifs_path, n_shuffles=100):
	important_motifs = pd.read_csv(important_motifs_path, sep="\t")["motif_id"].tolist()

	# Create dictionary of motif_id to name from the important motifs file
	important_motifs_dict = pd.read_csv(important_motifs_path, sep="\t").set_index("motif_id")["name"].to_dict()

	gm_motifs = read_motifs(motif_path, fmt='jaspar')
	real_pssms = []
	scrambled_pssms_dict = {}
	motif_names = []

	for gm in tqdm(gm_motifs, desc="Preparing motifs", unit="motif", total=len(gm_motifs)):
		name = gm.id

		# Only keep motifs that are in the important motifs list
		if name not in important_motifs:
			continue

		# Create name by appending name to motif_name
		name = important_motifs_dict[name] + "_" + name

		motif_names.append(name)

		real_pssm = gimme_to_lightmotif(gm)
		real_pssms.append(real_pssm)

		shuffled_list = []
		for _ in range(n_shuffles):
			shuffled_pssm = gm.shuffle()
			shuffled_pssm = gimme_to_lightmotif(shuffled_pssm)
			shuffled_list.append(shuffled_pssm)
		scrambled_pssms_dict[name] = shuffled_list

	return motif_names, real_pssms, scrambled_pssms_dict

def process_enhancer_set(file, motif_names, real_pssms, scrambled_pssms_dict):
	# Read the MSA file and replace gaps with empty string
	alignment = AlignIO.read(file[1], "fasta")
	seq_records = []
	for record in alignment:
		seq_str = str(record.seq).replace("-", "").upper()
		if "N" in seq_str:
			continue
		seq_records.append(seq_str)

	# Sample up to 63 sequences
	if len(seq_records) < MIN_HOMOLOGS:
		# Return NaN scores if there are too few homologs
		return [np.nan] * len(motif_names)
	
	# Scan the sequences for motif matches and get scores
	motif_scores = scan_sequence_set(seq_records)

	# Calculate the average motif score for each motif across all sequences
	avg_motif_scores = np.mean(motif_scores, axis=0)

	# Calculate motif scores for scrambled motifs
	with mp.Pool(processes=n_cpu, initializer=init_worker, initargs=(motif_names, real_pssms, scrambled_pssms_dict)) as pool:
		scrambled_scores = pool.starmap(scan_sequence_set, [(seq_records, True, i) for i in range(NUM_SCRAMBLED_SCANNERS)])
	scrambled_scores = np.array(scrambled_scores)

	# For each scrambling, calculate the average motif score for each motif across all sequences
	avg_scrambled_scores = np.mean(scrambled_scores, axis=1)

	# For each motif, calculate the mean and standard deviation of the average scrambled scores across all scramblings
	scrambled_means = np.mean(avg_scrambled_scores, axis=0)
	scrambled_stds = np.std(avg_scrambled_scores, axis=0)

	# Calculate z-scores for each motif
	z_scores = (avg_motif_scores - scrambled_means) / (scrambled_stds + 1e-6)

	return z_scores

def scan_sequence_set(sequences, scrambled=False, index=None):
	striped_sequences = [lightmotif.stripe(seq) for seq in sequences]
	scores = np.zeros((len(striped_sequences), len(motif_names)))

	for n, sequence in enumerate(striped_sequences):
		sequence_scores = np.zeros(len(motif_names))
		for i, name in enumerate(motif_names):
			if len(sequences[n]) < np.array(real_pssms[i]).shape[1]:
				sequence_scores[i] = 0.0
				continue
			if not scrambled:
				real_pssm = real_pssms[i]
				score = get_max_score(name, real_pssm, sequence)
				sequence_scores[i] = score
			else:
				null_pssm = scrambled_pssms_dict[name][index]
				null_score = get_max_score(name, null_pssm, sequence)
				sequence_scores[i] = null_score
		scores[n, :] = sequence_scores
	return scores

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load files
sequence_files = []
for file in os.listdir(fasta_folder):
	if file.endswith(".fa.aln"):
		sequence_files.append((file, os.path.join(fasta_folder, file)))

print(f"Found {len(sequence_files)} sequence files to process.")

# Prepare motifs
motif_names, real_pssms, scrambled_pssms_dict = prepare_motifs(motif_path, important_motifs_path, n_shuffles=NUM_SCRAMBLED_SCANNERS)

results = []
for file in tqdm(sequence_files, desc="Processing sequence files"):
	results.append(process_enhancer_set(file, motif_names, real_pssms, scrambled_pssms_dict))

# Convert results to DataFrame and save as TSV
results_df = pd.DataFrame(results, columns=motif_names, index=[file[0] for file in sequence_files])
results_df.to_csv(os.path.join(output_folder, "pams_results.tsv"), sep="\t")