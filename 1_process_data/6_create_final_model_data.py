import pandas as pd
from Bio import SeqIO
import sys

def reverse_complement(seq):
    complement = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
    return ''.join(complement[base] for base in reversed(seq))

# Get directory from argument
directory = sys.argv[1]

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

    # Create a reverse complement dataframe
    df_rc = df.copy()
    df_rc['sequence'] = df_rc['sequence'].apply(reverse_complement)
    df_rc['name'] = df_rc['name'].apply(lambda x: x + "_rc")

    # Combine the original and reverse complement dataframes
    df = pd.concat([df, df_rc], ignore_index=True)

    # if val == "Train":
    #     # Load 2iL peaks
    #     peaks_2il_file = "./combined_starr_seq_2il.tsv"
    #     peaks_2il = pd.read_csv(peaks_2il_file, sep='\t')

    #     # Load SL peaks
    #     peaks_sl_file = "./combined_starr_seq_sl.tsv"
    #     peaks_sl = pd.read_csv(peaks_sl_file, sep='\t')

    #     # Merge the peaks into one DataFrame
    #     peaks_combined = pd.concat([peaks_2il, peaks_sl], ignore_index=True)

    #     # Sample 60,000 peaks
    #     sampled_peaks = peaks_combined.sample(n=60000, random_state=42)
        
    #     # Split the name column by :: into name and homolog_location
    #     sampled_peaks[['name', 'homolog_location']] = sampled_peaks['name'].str.split('::', expand=True)

    #     # Drop species and homolog_location columns
    #     sampled_peaks = sampled_peaks.drop(columns=['species', 'homolog_location'])

    #     # Copy df into a new dataframe but don't include the 'sequence' column
    #     df_copy = df.copy()
    #     df_copy = df_copy.drop(columns=['sequence'])

    #     # Inner join df with sampled_peaks on the 'name' column keeping all columns
    #     df_copy = df_copy.merge(sampled_peaks, on='name', how='inner')

    #     # Combine df_copy and and df into a new DataFrame
    #     df = pd.concat([df_copy, df], ignore_index=True)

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

        # Create a reverse complement dataframe
        df_rc = df.copy()
        df_rc['sequence'] = df_rc['sequence'].apply(reverse_complement)
        df_rc['name'] = df_rc['name'].apply(lambda x: x + "_rc")

        # Combine the original and reverse complement dataframes
        df = pd.concat([df, df_rc], ignore_index=True)
        
        # Save the updated DataFrame to a new TSV file
        df.to_csv(f"{directory}/Sequences_{val}_peaks_only.tsv", sep='\t', index=False)
