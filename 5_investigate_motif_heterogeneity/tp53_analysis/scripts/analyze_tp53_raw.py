import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

high_file = "../inputs/raw_fasta/v2/15High_S1_L001_clustered.fa"
mid_file = "../inputs/raw_fasta/v2/15Mid_S2_L001_clustered.fa"
low_file = "../inputs/raw_fasta/v2/15Low_S3_L001_clustered.fa"
neg_file = "../inputs/raw_fasta/v2/15Neg_S4_L001_clustered.fa"


from Bio import SeqIO

# Read fasta files with biopython with id into table
high_df = pd.DataFrame([(seq.id, str(seq.seq)) for seq in SeqIO.parse(high_file, "fasta")], columns=["id", "sequence"])
mid_df = pd.DataFrame([(seq.id, str(seq.seq)) for seq in SeqIO.parse(mid_file, "fasta")], columns=["id", "sequence"])
low_df = pd.DataFrame([(seq.id, str(seq.seq)) for seq in SeqIO.parse(low_file, "fasta")], columns=["id", "sequence"])
neg_df = pd.DataFrame([(seq.id, str(seq.seq)) for seq in SeqIO.parse(neg_file, "fasta")], columns=["id", "sequence"])

# Add label column to each dataframe
high_df["label"] = "high"
mid_df["label"] = "medium"
low_df["label"] = "low"
neg_df["label"] = "negative"

# Merge dataframes into one
combined_df = pd.concat([high_df, mid_df, low_df, neg_df], ignore_index=True)

print(combined_df["label"].value_counts())

# Load TP53 match file
high_match_file = pd.read_csv("../inputs/raw_fasta/v2/tp53_matches/high_bin_TP53_match.tsv", names=["seq_id", "motif_id", "position", "strand", "rel_score", "abs_score"])
mid_match_file = pd.read_csv("../inputs/raw_fasta/v2/tp53_matches/mid_bin_TP53_match.tsv", names=["seq_id", "motif_id", "position", "strand", "rel_score", "abs_score"])
low_match_file = pd.read_csv("../inputs/raw_fasta/v2/tp53_matches/low_bin_TP53_match.tsv", names=["seq_id", "motif_id", "position", "strand", "rel_score", "abs_score"])
neg_match_file = pd.read_csv("../inputs/raw_fasta/v2/tp53_matches/neg_bin_TP53_match.tsv", names=["seq_id", "motif_id", "position", "strand", "rel_score", "abs_score"])

print(high_match_file.head())
# Group by seq_id and keep match with highest rel_score
high_match_file = high_match_file.groupby("seq_id").apply(lambda x: x.loc[x["rel_score"].idxmax()]).reset_index(drop=True)
mid_match_file = mid_match_file.groupby("seq_id").apply(lambda x: x.loc[x["rel_score"].idxmax()]).reset_index(drop=True)
low_match_file = low_match_file.groupby("seq_id").apply(lambda x: x.loc[x["rel_score"].idxmax()]).reset_index(drop=True)
neg_match_file = neg_match_file.groupby("seq_id").apply(lambda x: x.loc[x["rel_score"].idxmax()]).reset_index(drop=True)

# Merge match files into one
combined_match_df = pd.concat([high_match_file, mid_match_file, low_match_file, neg_match_file], ignore_index=True)

# Merge combined_df with combined_match_df on seq_id
combined_df = combined_df.merge(combined_match_df, left_on="id", right_on="seq_id", how="left")

# Print combined_df head
print(combined_df.head())

# Where seq_id is NaN, set has_tp53 to False, else True
combined_df["has_tp53"] = ~combined_df["seq_id"].isna()

# For each label, calculate the percentage of sequences with has_tp53 True
percentages = combined_df.groupby("label")["has_tp53"].mean() * 100

print(percentages)
