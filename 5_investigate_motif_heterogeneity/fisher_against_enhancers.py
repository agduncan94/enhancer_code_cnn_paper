import os
import pybedtools
from scipy.stats import fisher_exact
import pandas as pd
from tqdm import tqdm
import numpy as np

# -----------------------------
# Paths (edit these)
# -----------------------------
ALL_ENHANCERS_BED = "input/starr.seq.mesc.2il.mm10_peaks.bed"
ENHANCER_CLASSES_DIR = "output_fixed_fc/perturbation_clusters//"
TF_DIR = "input/chip_data_pretty_name/"

# -----------------------------
# Load universe of all enhancers
# -----------------------------
all_enhancers = pybedtools.BedTool(ALL_ENHANCERS_BED)
total_enhancers = len(all_enhancers)

results = []

# -----------------------------
# Iterate over enhancer classes
# -----------------------------
for enh_file in tqdm(os.listdir(ENHANCER_CLASSES_DIR), desc="Processing enhancer classes"):
	if not enh_file.endswith(".bed"):
		continue

	class_name = enh_file.replace(".bed", "")
	class_bed = pybedtools.BedTool(os.path.join(ENHANCER_CLASSES_DIR, enh_file))

	# Enhancers NOT in this class
	other_bed = all_enhancers.subtract(class_bed)
	total_class = len(class_bed)
	total_other = len(other_bed)

	# -----------------------------
	# Iterate over TF peak files
	# -----------------------------
	for tf_file in os.listdir(TF_DIR):
		if not tf_file.endswith(".bed"):
			continue

		tf_name = tf_file.replace(".bed", "")
		tf_bed = pybedtools.BedTool(os.path.join(TF_DIR, tf_file))

		# Overlaps in class
		a = len(class_bed.intersect(tf_bed, u=True))
		b = total_class - a

		# Overlaps in other enhancers
		c = len(other_bed.intersect(tf_bed, u=True))
		d = total_other - c

		# Fisher's exact test
		odds_ratio, p_value = fisher_exact([[a, b], [c, d]], alternative="greater")

		# Also calculate fold enrichment for reference
		fold_enrichment = (a / total_class) / (c / total_other) if c > 0 else np.inf

		# Calculate adjusted p-value using Bonferroni correction
		adjusted_p = p_value * len(os.listdir(ENHANCER_CLASSES_DIR)) * len(os.listdir(TF_DIR))
		adjusted_p = min(adjusted_p, 1.0)  # Cap at 1.0

		results.append({
			"enhancer_class": class_name,
			"TF": tf_name,
			"class_with_tf_overlap": a,
			"class_without_tf_overlap": b,
			"other_with_tf_overlap": c,
			"other_without_tf_overlap": d,
			"odds_ratio": odds_ratio,
			"p_value": p_value,
			"adjusted_p_value": adjusted_p,
			"fold_enrichment": fold_enrichment
		})

# -----------------------------
# Save results
# -----------------------------
df = pd.DataFrame(results)
df.to_csv("enhancer_TF_fisher_results.tsv", index=False, sep="\t")

# ------------------------------
# Plot a heatmap of log2(odds_ratio) for each enhancer class and TF
# ------------------------------
import seaborn as sns
import matplotlib.pyplot as plt
# Pivot the DataFrame for heatmap
heatmap_data = df.pivot(index="enhancer_class", columns="TF", values="odds_ratio")
# Take log2 of odds ratio, handling infinite values
heatmap_data = heatmap_data.replace(0, 1e-10)  # Avoid log(0)
heatmap_data = heatmap_data.applymap(lambda x: np.log2(x) if np.isfinite(x) else np.inf)
# Plot heatmap
plt.figure(figsize=(12, 8))

plt.tight_layout()
# Set vmax and vmin for better color scaling
max_log_odds = np.nanmax(5)
min_log_odds = np.nanmin(-5)
sns.heatmap(heatmap_data, annot=True, cmap="coolwarm", center=0, vmax=max_log_odds, vmin=min_log_odds)
plt.title("Log2 Odds Ratio of TF Overlap Enrichment in Enhancer Classes")
plt.xlabel("Transcription Factor")
plt.ylabel("Enhancer Class")
plt.xticks(rotation=45, ha="right")
plt.savefig("enhancer_TF_fisher_heatmap.png")

# Also create a clustered heatmap of log2(odds_ratio)
cg = sns.clustermap(heatmap_data, cmap="coolwarm", center=0, vmax=max_log_odds, vmin=min_log_odds)
cg.fig.suptitle("Clustered Log2 Odds Ratio of TF Overlap Enrichment in Enhancer Classes", y=1.02)
cg.savefig("enhancer_TF_fisher_clustered_heatmap.png")

# Plot log2 fold enrichment heatmap
heatmap_data_fe = df.pivot(index="enhancer_class", columns="TF", values="fold_enrichment")
heatmap_data_fe = heatmap_data_fe.replace(0, 1e-10)  # Avoid log(0)
heatmap_data_fe = heatmap_data_fe.applymap(lambda x: np.log2(x) if np.isfinite(x) else np.inf)
plt.figure(figsize=(12, 8))
plt.tight_layout()
max_log_fe = np.nanmax(5)
min_log_fe = np.nanmin(-5)
sns.heatmap(heatmap_data_fe, annot=True, cmap="viridis", center=0)
plt.title("Log2 Fold Enrichment of TF Overlap in Enhancer Classes")
plt.xlabel("Transcription Factor")
plt.ylabel("Enhancer Class")
plt.xticks(rotation=45, ha="right")
plt.savefig("enhancer_TF_fold_enrichment_heatmap.png")

print("Done. Results saved to enhancer_TF_fisher_results.tsv")

