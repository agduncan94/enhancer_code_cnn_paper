#!/usr/bin/python

# Arguments
# 1) Output file path

from pyjaspar import jaspardb
import numpy as np
import pandas as pd
import sys

# Load database
jdb_obj = jaspardb(release='JASPAR2022')

# Output file
output_file_path = sys.argv[1]

# Create the output dataframe
output_df = pd.DataFrame(columns = ['motif_id', 'consensus', 'name'])
missing_motifs_df = pd.DataFrame(columns = ['motif_id'])

# Search JASPAR for motifs
motifs = jdb_obj.fetch_motifs(
	collection = 'CORE',
	tax_group = ['vertebrates']
)

# Iterate over motifs
for motif in motifs:
	motif_id = motif.matrix_id
	consensus = str(motif.counts.consensus)
	name = motif.name
	output_entry = pd.DataFrame.from_dict({
		'motif_id': [motif_id],
		'consensus': [consensus],
		'name': [name]
	})
	output_df = pd.concat([output_df, output_entry], ignore_index = True)

# Save to file
output_df.to_csv(output_file_path, sep = "\t", index = False)
