# Import libraries
from Bio import SeqIO
import pandas as pd
import numpy as np
import os
from collections import OrderedDict
import sys

# Arguments
fasta_file = sys.argv[1]
activity_file = sys.argv[2]
set_name = sys.argv[3]

# Load the FASTA file
fasta_names = []
fasta_seqs = []

with open(fasta_file) as handle:
        for values in SeqIO.FastaIO.SimpleFastaParser(handle):
                name = values[0]
                seq = values[1].upper()
                fasta_names.append(name)
                fasta_seqs.append(seq)

fasta_df = pd.DataFrame([fasta_names, fasta_seqs], index=["name", "seq"]).T

# Load the activity file
activity = pd.read_table(activity_file)
activity_red_df = activity[['log2foldchange_2il', 'log2foldchange_sl']]

# Merge into one file
merged_df = pd.merge(fasta_df, activity_red_df, left_index=True, right_index=True)

# Remove sequences with Ns
merged_df_no_n = merged_df[~merged_df.seq.str.contains('N')]

# Write new FASTA file
with open('Sequences_' + set_name + '.fa', 'w') as f:
        for index, row in merged_df_no_n.iterrows():
                f.write(">%s\n" % row['name'])
                f.write("%s\n" % row['seq'])

# Write new activity file
with open('Sequences_activity_' + set_name + '.txt', 'w') as f:
        f.write("%s\t%s\n" % ('log2foldchange_2il', 'log2foldchange_sl'))
        for index, row in merged_df_no_n.iterrows():
                f.write("%s\t%s\n" % (row['log2foldchange_2il'], row['log2foldchange_sl']))
