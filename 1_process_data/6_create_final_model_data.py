import pandas as pd
from Bio import SeqIO
import sys

def reverse_complement(seq):
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    return ''.join(complement[base] for base in reversed(seq))

# Get directory from argument
directory = sys.argv[1]
rc = False

for val in ["Train", "Validation", "Test"]:
    print(f"Processing {val} data...")
    # Read the TSV file
    tsv_file = f"{directory}/Sequences_{val}.txt"
    df = pd.read_csv(tsv_file, sep='\t')

    # Read the FASTA file
    fasta_file = f"{directory}/Sequences_{val}.fa"
    sequences = {record.id: str(record.seq).upper() for record in SeqIO.parse(fasta_file, "fasta")}

    # Add the sequence column to the DataFrame
    df['sequence'] = df['name'].map(sequences)

    # Filter out sequences that contain any N's
    df = df[~df['sequence'].str.contains('N')]

    if rc == True:
        # Create a reverse complement dataframe
        df_rc = df.copy()
        df_rc['sequence'] = df_rc['sequence'].apply(reverse_complement)
        df_rc['name'] = df_rc['name'].apply(lambda x: x + "_rc")

        # Combine the original and reverse complement dataframes
        df = pd.concat([df, df_rc], ignore_index=True)

    # Save the updated DataFrame to a new TSV file
    df.to_csv(f"{directory}/Sequences_{val}_with_seqs.tsv", sep='\t', index=False)

    if val == "Test":
        # Read the TSV file
        tsv_file = f"{directory}/Sequences_{val}_peaks_only.txt"
        df = pd.read_csv(tsv_file, sep='\t')

        # Read the FASTA file
        fasta_file = f"{directory}/Sequences_{val}_peaks_only.fa"
        sequences = {record.id: str(record.seq).upper() for record in SeqIO.parse(fasta_file, "fasta")}

        # Add the sequence column to the DataFrame
        df['sequence'] = df['name'].map(sequences)

        # Filter out sequences that contain any N's
        df = df[~df['sequence'].str.contains('N')]

        if rc == True:
            # Create a reverse complement dataframe
            df_rc = df.copy()
            df_rc['sequence'] = df_rc['sequence'].apply(reverse_complement)
            df_rc['name'] = df_rc['name'].apply(lambda x: x + "_rc")

            # Combine the original and reverse complement dataframes
            df = pd.concat([df, df_rc], ignore_index=True)
        
        # Save the updated DataFrame to a new TSV file
        df.to_csv(f"{directory}/Sequences_{val}_peaks_only.tsv", sep='\t', index=False)
