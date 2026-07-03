import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

high_file = "../inputs/15High_S1_L001.annot.tsv"
mid_file = "../inputs/15Mid_S2_L001.annot.tsv"
low_file = "../inputs/15Low_S3_L001.annot.tsv"
neg_file = "../inputs/15Neg_S4_L001.annot.tsv"

high_file = "../inputs/v2/15High_S1_L001.annot.tsv"
mid_file = "../inputs/v2/15Mid_S2_L001.annot.tsv"
low_file = "../inputs/v2/15Low_S3_L001.annot.tsv"
neg_file = "../inputs/v2/15Neg_S4_L001.annot.tsv"

high_df = pd.read_csv(high_file, sep="\t")
mid_df = pd.read_csv(mid_file, sep="\t")
low_df = pd.read_csv(low_file, sep="\t")
neg_df = pd.read_csv(neg_file, sep="\t")

high_df["label"] = "high"
mid_df["label"] = "medium"
low_df["label"] = "low"
neg_df["label"] = "negative"

combined_df = pd.concat([high_df, mid_df, low_df, neg_df], ignore_index=True)

print(combined_df["label"].value_counts())

print(combined_df.head())

# Add column for has tp53 if count_TP53 > 0
combined_df["has_tp53"] = combined_df["count_TP53"] > 0

# Filter to sequences with only 1 motif with n_motifs_total
filtered_df = combined_df[combined_df["n_motifs_total"] == 1]

# Filter to where pct_annotated is greater than 0.9
filtered_df = filtered_df[filtered_df["pct_annotated"] > 80]

# Print seq_id column
print(combined_df["label"].value_counts())

print(combined_df.head())
print(filtered_df["seq_id"].head())

# Merge high, medium, low into one category called "positive"
#filtered_df["label"] = filtered_df["label"].replace({"high": "positive", "medium": "positive", "low": "positive"})

# Plot a histogram for each label, colored by has_tp53
plt.figure(figsize=(10, 6))
sns.histplot(data=filtered_df, x="label", hue="has_tp53", multiple="dodge", shrink=0.8)
plt.title("Sequence with single motif")
plt.xlabel("Label")
plt.ylabel("Count")
plt.show()

filtered_df["label"] = filtered_df["label"].replace({"high": "positive", "medium": "positive", "low": "positive"})

# Plot a histogram for each label, colored by has_tp53
plt.figure(figsize=(10, 6))
sns.histplot(data=filtered_df, x="label", hue="has_tp53", multiple="dodge", shrink=0.8)
plt.title("Sequence with single motif")
plt.xlabel("Label")
plt.ylabel("Count")
plt.show()

# PErform fishers exact test
from scipy.stats import fisher_exact
contingency_table = pd.crosstab(filtered_df["label"], filtered_df["has_tp53"])
print(contingency_table)
oddsratio, p_value = fisher_exact(contingency_table)
print(f"Odds Ratio: {oddsratio}, P-value: {p_value}")
