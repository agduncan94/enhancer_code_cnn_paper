# ####################################################################################################################
# findConsensusSequencesForJaspar.py
#
# Retrieves the consensus sequences for the JASPAR 2022 core vertebrate profiles
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
from pyjaspar import jaspardb
import numpy as np
import pandas as pd
import sys

# ====================================================================================================================
# Main code
# ====================================================================================================================
# Load database
jdb_obj = jaspardb(release='JASPAR2022')

# Output file
output_file_path = "./input/jaspar.2022.core.vertebrate.consensus.sequences.tsv"

# Create the output dataframe
output_df = pd.DataFrame(columns = ['motif_id', 'name'])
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
