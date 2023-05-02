#!/usr/bin/python

# Arguments
# 1) Path to file with a list of JASPAR IDs
# 2) Output file path

from pyjaspar import jaspardb
import numpy as np
import pandas as pd
import sys

# Load database
jdb_obj = jaspardb(release='JASPAR2022')

# Load motif file
motif_file_path = sys.argv[1]
motifs_df = pd.read_csv(motif_file_path, names=['id'])

# Output file
output_file_path = sys.argv[2]

# Create the output dataframe
output_df = pd.DataFrame(columns = ['motif_id', 'consensus', 'name'])
missing_motifs_df = pd.DataFrame(columns = ['motif_id'])

# Iterate over motifs
for i, row in motifs_df.iterrows():
	motif_id = row['id']
	try:
		motif = jdb_obj.fetch_motif_by_id(motif_id)
		consensus = str(motif.counts.consensus)
		name = motif.name
		output_entry = pd.DataFrame.from_dict({
			'motif_id': [motif_id],
			'consensus': [consensus],
			'name': [name]
		})
		output_df = pd.concat([output_df, output_entry], ignore_index = True)
	except:
		print("The following motif ID was not found: " + motif_id)
		output_entry = pd.DataFrame.from_dict({
			'motif_id': [motif_id]
		})
		missing_motifs_df = pd.concat([missing_motifs_df, output_entry], ignore_index = True)

# Save to file
output_df.to_csv(output_file_path, sep = "\t", index = False)
missing_motifs_df.to_csv(output_file_path + ".invalid", sep = "\t", index = False)
