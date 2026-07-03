#!/usr/bin/env python3
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact
from pybedtools import BedTool
from tqdm import tqdm


def fisher_from_bed(a, b, genome_size, pseudocount=1):
	overlap = a.intersect(b, u=True).count()
	a_n = a.count()
	b_n = b.count()

	total = genome_size

	# Raw contingency table
	a_and_b = overlap
	a_not_b = a_n - overlap
	not_a_b = b_n - overlap
	not_a_not_b = total - (a_and_b + a_not_b + not_a_b)

	# Add pseudocount
	table = np.array([
		[a_and_b + pseudocount,     a_not_b + pseudocount],
		[not_a_b + pseudocount,     not_a_not_b + pseudocount]
	])

	odds, p = fisher_exact(table, alternative="greater")
	return odds, p, table[0, 0], table[0, 1], table[1, 0], table[1, 1]


def main(folder_a, folder_b, genome_size,
		 out_tsv_raw):

	beds_a = sorted([os.path.join(folder_a, f) for f in os.listdir(folder_a) if f.endswith(".bed")])
	beds_b = sorted([os.path.join(folder_b, f) for f in os.listdir(folder_b) if f.endswith(".bed")])

	odds_matrix = pd.DataFrame(index=[os.path.basename(f).split('.')[0] for f in beds_a],
							   columns=[os.path.basename(f).split('.')[0] for f in beds_b],
							   dtype=float)

	# Create table with bed_a, bed_b, p-value, and log2(odds)
	results = []

	# Compute pairwise Fisher tests
	for a_path in tqdm(beds_a, desc="Folder A files"):
		a_name = os.path.basename(a_path).split('.')[0]
		a_bed = BedTool(a_path)

		for b_path in tqdm(beds_b, desc=f"Comparing to {a_name}", leave=False):
			b_name = os.path.basename(b_path).split('.')[0]
			b_bed = BedTool(b_path)

			odds, p, a_and_b, a_not_b, not_a_b, not_a_not_b = fisher_from_bed(a_bed, b_bed, genome_size, pseudocount=1)
			log_odds = np.log2(odds) if np.isfinite(odds) else np.inf

			odds_matrix.loc[a_name, b_name] = log_odds

			# Apply multiple testing correction later after collecting all p-values
			adjusted_p = p * len(beds_a) * len(beds_b)  # Bonferroni correction
			adjusted_p = min(adjusted_p, 1.0)  #

			results.append((a_name, b_name, a_and_b, a_not_b, not_a_b, not_a_not_b, odds, log_odds, p, adjusted_p))  # Store the contingency table as well
	# Convert results to DataFrame
	results_df = pd.DataFrame(results, columns=['Enhancer_Class', 'TF', 'a_overlap', 'b_no_overlap', 'c_TF_only', 'd_neither', 'Odds_Ratio', 'Log2_Odds', 'p_value', 'p_value_adjusted'])

	# Group by Bed_A and sort by descending log-odds
	results_df = results_df.sort_values(by=['Enhancer_Class', 'Log2_Odds'], ascending=[True, False])

	# Save to file
	results_df.to_csv(out_tsv_raw, sep="\t", index=False)

	# # -----------------------------
	# # Save raw log-odds table
	# # -----------------------------
	# odds_matrix.to_csv(out_tsv_raw, sep="\t")

	# # -----------------------------
	# # Heatmap 1: Raw log-odds (clustered)
	# # -----------------------------
	# cg1 = sns.clustermap(
	#     odds_matrix.astype(float),
	#     cmap="viridis",
	#     metric="euclidean",
	#     method="average",
	#     figsize=(6, 6),
	#     linewidths=0,
	#     xticklabels=True,
	#     yticklabels=True
	# )
	# cg1.fig.suptitle("Log2 Odds Ratio (Fisher Exact Test)", y=1.02)
	# cg1.savefig(out_png_raw, dpi=300)
	# plt.close()

	# # -----------------------------
	# # Row-normalized matrix
	# # -----------------------------
	# normalized = odds_matrix.astype(float).apply(
	#     lambda row: (row - row.mean()) / row.std(ddof=0),
	#     axis=1
	# )

	# # Save normalized table
	# normalized.to_csv(out_tsv_norm, sep="\t")

	# # -----------------------------
	# # Heatmap 2: Normalized log-odds (clustered)
	# # -----------------------------
	# cg2 = sns.clustermap(
	#     normalized,
	#     cmap="coolwarm",
	#     center=0,
	#     metric="euclidean",
	#     method="average",
	#     figsize=(6, 6),
	#     linewidths=0,
	#     xticklabels=True,
	#     yticklabels=True
	# )
	# cg2.fig.suptitle("Row-normalized Log2 Odds", y=1.02)
	# cg2.savefig(out_png_norm, dpi=300)
	# plt.close()

	# # -----------------------------
	# # Heatmap 3: Normalized by column mean (clustered)
	# # -----------------------------
	# col_normalized = odds_matrix.astype(float).apply(
	#     lambda col: (col - col.mean()) / col.std(ddof=0),
	#     axis=0
	# )

	# cg3 = sns.clustermap(
	#     col_normalized,
	#     cmap="coolwarm",
	#     center=0,
	#     metric="euclidean",
	#     method="average",
	#     figsize=(6, 6),
	#     linewidths=0,
	#     xticklabels=True,
	#     yticklabels=True
	# )

	# cg3.fig.suptitle("Column-normalized Log2 Odds", y=1.02)
	# cg3.savefig(out_png_norm.replace(".png", "_col_normalized.png"), dpi=300)
	# plt.close()


if __name__ == "__main__":
	if len(sys.argv) != 5:
		print("Usage: fisher_heatmap.py <folderA> <folderB> <genome_size> <raw.tsv>")
		sys.exit(1)

	folder_a = sys.argv[1]
	folder_b = sys.argv[2]
	genome_size = int(sys.argv[3])
	out_tsv_raw = sys.argv[4]
	# out_png_raw = sys.argv[4]
	# out_png_norm = sys.argv[5]
	# out_tsv_raw = sys.argv[6]
	# out_tsv_norm = sys.argv[7]

	# main(folder_a, folder_b, genome_size, out_png_raw, out_png_norm,
	#      out_tsv_raw, out_tsv_norm)
	main(folder_a, folder_b, genome_size, out_tsv_raw)