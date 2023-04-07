# ####################################################################################################################
# utils.py
#
# Utility classes and functions for model training
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
from Bio import SeqIO, motifs
import numpy as np
import random

# ====================================================================================================================
# FASTA class
# ====================================================================================================================
class fasta:
	"""
	Class for performing operations on FASTA files
	"""
	def __init__(self, fasta_file_path):
		self.fasta_file_path = fasta_file_path
		self.fasta_names = []
		self.fasta_seqs = []
		self.read_fasta_file(self.fasta_file_path)
		self.alphabet = "ACGT"
	
	def read_fasta_file(self, fasta_file_path):
		"""Read FASTA file into object"""
		self.fasta_names = []
		self.fasta_seqs = []
		with open(fasta_file_path) as handle:
			for values in SeqIO.FastaIO.SimpleFastaParser(handle):
				self.fasta_names.append(values[0])
				self.fasta_seqs.append(values[1].upper())
					
	def one_hot_encode(self, standardize=None):
		"""One-hot encodes all the sequences"""
		one_hot_data = []
		for seq in self.fasta_seqs:
			seq_length = len(seq)
			if (standardize is not None): 
				seq_length = int(standardize)
			one_hot_seq = np.zeros((seq_length,len(self.alphabet)))
			seq_length = min(seq_length,len(seq))
			
			for b in range(0, len(self.alphabet)):
				index = [j for j in range(0,seq_length) if seq[j] == self.alphabet[b]]
				one_hot_seq[index,b] = 1
			one_hot_data.append(one_hot_seq)
		one_hot_data = np.array(one_hot_data)
		return one_hot_data
				
	def one_hot_encode_batch(self, indices, standardize=None):
		"""One-hot encodes a batch of sequences"""
		seqs = []
		for ii in indices:
			seq = self.fasta_seqs[ii]
			seqs.append(seq)
			
		one_hot_data = []
		for seq in seqs:
			seq_length = len(seq)
			if (standardize is not None): 
				seq_length = int(standardize)
			one_hot_seq = np.zeros((seq_length,len(self.alphabet)))
			seq_length = min(seq_length,len(seq))
			
			for b in range(0, len(self.alphabet)):
				index = [j for j in range(0,seq_length) if seq[j] == self.alphabet[b]]
				one_hot_seq[index,b] = 1
			one_hot_data.append(one_hot_seq)
		one_hot_data = np.array(one_hot_data)
		return one_hot_data

	def augment_data(self, seq):
		"""Performs reverse complement on sequences"""
		return seq if random.randint(0, 1) == 0 else reverse_complement(seq)

# ====================================================================================================================
# Utility functions
# ====================================================================================================================
def reverse_complement(dna):
    """
    Performs reverse complement on the given DNA sequence
    """
    complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
    return ''.join([complement[base] for base in dna[::-1]])

def count_lines_in_file(file_path):
	"""
	Counts the number of lines in a file
	"""
	return sum(1 for line in open(file_path))

class motif_db:
	"""Class for PWM files"""
	
	def __init__(self, pfm_file_path):
		self.pfm_file_path = pfm_file_path
		self.motif_db = {}
		self.read_pfm_db(self.pfm_file_path)
		
	def read_pfm_db(self, pfm_file_path):
	    self.motif_db = {}
	    fh = open(pfm_file_path)
	    for m in motifs.parse(fh, "jaspar"):
	        self.motif_db[m.matrix_id] = m
	

def convert_pwms_to_filter(motif):
	pwm = motif.counts.normalize(1).log_odds()
	pwm_np = np.array([pwm['A'], pwm['C'], pwm['G'], pwm['T']])
	return pwm_np.T
