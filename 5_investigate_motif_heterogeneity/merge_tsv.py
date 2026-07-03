import pandas as pd

# Load the two TSV files
df1 = pd.read_csv("output_fixed_fc/motif_match_positions.tsv", sep="\t")
df2 = pd.read_csv("output_fixed_fc/motif_matches.tsv", sep="\t")

# Split sequence_id by :: and drop the second part
df1['sequence_id'] = df1['sequence_id'].str.split("::").str[0]
df2['sequence_id'] = df2['sequence_id'].str.split("::").str[0]

# Filter to where column is equal to peak_name
peak_name = "starr.seq.mesc.2il.mm10_peak_8631"
df1 = df1[df1['sequence_id'] == peak_name]
df2 = df2[df2['sequence_id'] == peak_name]

# Drop sequence_id columns
df1 = df1.drop(columns=["sequence_id"])
df2 = df2.drop(columns=["sequence_id"])

# Extract the single data row from each
row1 = df1.iloc[0]
row2 = df2.iloc[0]

# Build a new table where each row is a column name
out = pd.DataFrame({
    "motif_id": df1.columns,
    "position": row1.values,
    "score": row2.values
})


# Sort by the first column (the column names)
out = out.sort_values("position").reset_index(drop=True)
print(out.head())

# Read other file with motif names
df3 = pd.read_csv("../3_investigate_motifs/GIA/output/important_motifs_2il.tsv", sep="\t")

# Join by motif id
out = out.merge(df3, on="motif_id", how="left")

# Save to file
out.to_csv(f"merged_{peak_name}.tsv", sep="\t", index=False)