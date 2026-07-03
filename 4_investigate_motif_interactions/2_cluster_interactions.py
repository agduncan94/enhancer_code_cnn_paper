# #########################################################################################################################
# 2_cluster_interactions.py
#
# Clusters motif interactions based on cooperativity profiles using K-means clustering.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from umap import UMAP
from sklearn.cluster import AgglomerativeClustering
import time
#import plotly.express as px
#import plotly.graph_objects as go
import math
#from plotly.subplots import make_subplots
import os
from scipy.cluster.hierarchy import linkage, leaves_list
import matplotlib
import sys
from sklearn.metrics import silhouette_score
# from tslearn.clustering import KShape
# from tslearn.preprocessing import TimeSeriesScalerMeanVariance
# from tslearn.clustering import TimeSeriesKMeans
# from sklearn.preprocessing import MaxAbsScaler
# from scipy.spatial.distance import pdist, squareform
# from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

#cooperativity_file = "../output/motif_interaction_real_cooperativity.tsv"
cooperativity_file = sys.argv[1]
control_cooperativity_file = sys.argv[2]
summary_file = sys.argv[3]
output_dir = sys.argv[4]

if not os.path.exists(output_dir):
	os.makedirs(output_dir)

# Print start time
start_time = time.time()
print(f"Starting clustering at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

# Set seed
np.random.seed(42)

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

# Bar plot
def plot_cluster_proportions_bar(cluster_props, cluster_names, filename):
	# Sort by cluster names
	sorted_indices = sorted(cluster_props.index, key=lambda x: cluster_names[x])
	sorted_cluster_props = cluster_props.loc[sorted_indices]
	plt.figure(figsize=(8, 5))
	plt.bar([f'{cluster_names[clust]}' for clust in sorted_cluster_props.index], sorted_cluster_props.values, color='skyblue')
	plt.ylabel('Proportion')
	plt.title('Proportion of Each Cluster')
	plt.tight_layout()
	plt.savefig(os.path.join(output_dir, filename), dpi=300)
	plt.savefig(os.path.join(output_dir, filename.replace('.png', '.svg')), dpi=300, format='svg')
	plt.close()

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Read TSV file
cooperativity_df = pd.read_csv(cooperativity_file, sep='\t')

# Get all columns that end in bp
cooperativity_cols = [col for col in cooperativity_df.columns if col.endswith('bp')]
print("Cooperativity columns:", cooperativity_cols)

# Read summary file
summary_data = pd.read_csv(summary_file, sep='\t')

# Merge by motif_a_id	motif_b_id	motif_a_name	motif_b_name	motif_a_orientation	motif_b_orientation
cooperativity_df = pd.merge(cooperativity_df, summary_data, on=['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation'], how='left')

# Filter to only Distance_Independent interactions
cooperativity_df = cooperativity_df[cooperativity_df['Interaction_Type'].isin(['Distance-Dependent'])]
print(f"Number of distance-dependent and independent interactions: {len(cooperativity_df)}")
cooperativity_df['id'] = cooperativity_df['motif_a_id'].astype(str) + '_' + cooperativity_df['motif_b_id'].astype(str) + '_' + cooperativity_df['motif_a_name'].astype(str) + '_' + cooperativity_df['motif_b_name'].astype(str) + '_' + cooperativity_df['motif_a_orientation'].astype(str) + '_' + cooperativity_df['motif_b_orientation'].astype(str)

# Read control cooperativity file
control_cooperativity_df = pd.read_csv(control_cooperativity_file, sep='\t')
control_cooperativity_df['id'] = control_cooperativity_df['motif_a_id'].astype(str) + '_' + control_cooperativity_df['motif_b_id'].astype(str) + '_' + control_cooperativity_df['motif_a_name'].astype(str) + '_' + control_cooperativity_df['motif_b_name'].astype(str) + '_' + control_cooperativity_df['motif_a_orientation'].astype(str) + '_' + control_cooperativity_df['motif_b_orientation'].astype(str)

# Merge real and control cooperativity data on id
merged_df = pd.merge(cooperativity_df, control_cooperativity_df[['id'] + cooperativity_cols], on='id', suffixes=('', '_control'))

# Compute log2 fold change of real vs control cooperativity
for col in cooperativity_cols:
	merged_df[col] = np.log2((merged_df[col] + 1e-6) / (merged_df[f"{col}_control"] + 1e-6))

# Drop control columns
merged_df = merged_df.drop(columns=[f"{col}_control" for col in cooperativity_cols])

# Add column for direction, which is based on the sign of the signed absolute maximum
merged_df['direction'] = merged_df[cooperativity_cols].apply(lambda row: 'synergy' if row.abs().max() > 0 and row[row.abs() == row.abs().max()].values[0] > 0 else 'antagonism', axis=1)

# Separate the id column back into its components
merged_df[['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation']] = merged_df['id'].str.split('_', expand=True)

# Drop the id column
#merged_df = merged_df.drop(columns=['id'])

# Move motif_a_id, motif_b_id, motif_a_name, motif_b_name, motif_a_orientation, motif_b_orientation to the front
merged_df = merged_df[['id', 'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation'] + cooperativity_cols + ['direction']]

# Save to file
merged_df.to_csv(os.path.join(output_dir, "motif_interactions_log2_distance_dependent.tsv"), sep='\t', index=False)

# Save a version with only synergy interactions
synergy_df = merged_df[merged_df['direction'] == 'synergy']
# Drop 'motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation'
synergy_df = synergy_df.drop(columns=['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation', 'direction'])
synergy_df.to_csv(os.path.join(output_dir, "motif_interactions_log2_distance_dependent_synergy.tsv"), sep='\t', index=False)

# Save a version with only antagonism interactions
antagonism_df = merged_df[merged_df['direction'] == 'antagonism']
antagonism_df = antagonism_df.drop(columns=['motif_a_id', 'motif_b_id', 'motif_a_name', 'motif_b_name', 'motif_a_orientation', 'motif_b_orientation', 'direction'])
antagonism_df.to_csv(os.path.join(output_dir, "motif_interactions_log2_distance_dependent_antagonism.tsv"), sep='\t', index=False)

exit()
# OLD


# Log2 transform
x_log = np.log2(X)

# Save a log2 transformed version of the data for later use
log2_data = data.copy()
log2_data[cooperativity_cols] = x_log

# Add id column
log2_data['id'] = log2_data['motif_a_id'].astype(str) + '_' + log2_data['motif_b_id'].astype(str) + '_' + log2_data['motif_a_name'].astype(str) + '_' + log2_data['motif_b_name'].astype(str) + '_' + log2_data['motif_a_orientation'].astype(str) + '_' + log2_data['motif_b_orientation'].astype(str)
# Drop columns except id and cooperativity_cols
log2_data = log2_data[['id'] + cooperativity_cols]

log2_data.to_csv(os.path.join(output_dir, "motif_interactions_log2_distance_dependent.tsv"), sep='\t', index=False)

# Scale with standard scaler
#scaler = StandardScaler()
#x_log = scaler.fit_transform(x_log)

# Perform savitzky golay smoothing
from scipy.signal import savgol_filter
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from tslearn.metrics import cdist_dtw
x_log = savgol_filter(x_log, window_length=5, polyorder=2, axis=1)

# Compute DTW distance matrix
print("Computing DTW distance matrix...")
dtw_distance_matrix = cdist_dtw(x_log, n_jobs=14)

print("Performing hierarchical clustering...")
Z = linkage(squareform(dtw_distance_matrix), method='complete')

print("Assigning cluster labels...")
k = 6
clusters = fcluster(Z, k, criterion='maxclust')
data['cluster_label'] = clusters
data.to_csv(os.path.join(output_dir, f"motif_interaction_clusters_k_{k}_dtw_log2.tsv"), sep='\t', index=False)

# Plot the centroids
plt.figure(figsize=(15, 10))
for i in range(1, k + 1):
	cluster_mean = x_log[clusters == i].mean(axis=0)
	plt.plot(cluster_mean, label=f'Cluster {i} Centroid', linewidth=3)

plt.axhline(0, color='black', linestyle='--', alpha=0.5)
plt.title("Representative Distance-Dependent Modes (Centroids)")
plt.xlabel("Distance (bp)")
plt.ylabel("log2 Cooperativity")
plt.legend()
plt.savefig(os.path.join(output_dir, f"dtw_clusters_k_{k}_centroids_log2.png"), dpi=300)


cluster_palette = sns.color_palette("hls", k)
cluster_colors = pd.Series(clusters, index=data.index).map(dict(zip(range(1, k+1), cluster_palette)))

# 2. Plot the Clustermap
# We use the smoothed_data for the colors, but the DTW linkage (Z) for the tree
g = sns.clustermap(
    x_log, 
    row_linkage=Z,          # Use the DTW linkage matrix you computed
    col_cluster=False,      # Keep distances in chronological order (0 to 150bp)
    cmap="RdBu_r",          # Red = Synergy, Blue = Repressive
    center=0,               # Ensures 0 (log2 of 1.0) is the neutral color
    row_colors=cluster_colors, 
    yticklabels=False,      # Hide motif names if there are too many
    xticklabels=list(range(0, 155, 5)),
    cbar_kws={'label': 'log2 Cooperativity'}
)

g.ax_heatmap.set_xlabel("Distance (bp)")
g.ax_heatmap.set_ylabel("Motif Pairs")
plt.savefig(os.path.join(output_dir, f"dtw_clusters_k_{k}_clustermap_log2.png"), dpi=300)

exit()
# Cluster with standard KMeans first to get a baseline
print("Performing KMeans clustering...")
k_range = range(2,8)
for n_clusters in k_range:
	start_time = time.time()
	print(f"Clustering with K={n_clusters}...")
	kmeans = KMeans(n_clusters=n_clusters, random_state=42)
	cluster_assignments_kmeans = kmeans.fit_predict(x_log)

	# Save cluster assignments to the original data
	data['cluster_label'] = cluster_assignments_kmeans
	data.to_csv(os.path.join(output_dir, f"motif_interaction_clusters_k_{n_clusters}_kmeans_log2.tsv"), sep='\t', index=False)

	print(f"Time taken for K={n_clusters}: {time.time() - start_time:.2f} seconds")

	plt.figure(figsize=(15, 10))
	for i in range(n_clusters):
		rows = math.ceil(n_clusters / 2)
		cols = 3
		plt.subplot(rows, cols, i + 1)
		
		# Plot the centroid (the average 'shape' of this cluster)
		cluster_profile = kmeans.cluster_centers_[i].ravel()
		plt.plot(cluster_profile, color='red', linewidth=3, label='Centroid')
		
		# Plot a subset of the actual motif pairs in this cluster to see the variance
		cluster_data = x_log[cluster_assignments_kmeans == i]
		num_to_plot = min(20, len(cluster_data))
		for j in range(num_to_plot):
			plt.plot(cluster_data[j].ravel(), color='black', alpha=0.2)
			
		plt.title(f"KMeans Cluster {i}\n({len(cluster_data)} pairs)")
		plt.xlabel("Distance Index")
		plt.ylabel("Cooperativity (log2)")
	
	plt.tight_layout()
	plt.savefig(os.path.join(output_dir, f"kmeans_clusters_k_{n_clusters}_log2.png"), dpi=300)
	plt.savefig(os.path.join(output_dir, f"kmeans_clusters_k_{n_clusters}_log2.svg"), dpi=300, format='svg')
	plt.close()


exit()
# Perform dtw
print("Performing DTW clustering...")
k_range = range(5,8)
for n_clusters in k_range:
	start_time = time.time()
	print(f"Clustering with K={n_clusters}...")
	dtw_km = TimeSeriesKMeans(n_clusters=n_clusters, 
							n_init=2,
							metric="softdtw", 
							max_iter=50,
							random_state=42, 
							n_jobs=14)

	cluster_assignments_dtw = dtw_km.fit_predict(x_log)

	plt.figure(figsize=(15, 10))
	cluster_profiles = []
	for i in range(n_clusters):
		rows = math.ceil(n_clusters / 2)
		cols = 3
		plt.subplot(rows, cols, i + 1)
		
		# Plot the centroid (the average 'shape' of this cluster)
		cluster_profile = dtw_km.cluster_centers_[i].ravel()
		cluster_profiles.append(cluster_profile)
		plt.plot(cluster_profile, color='red', linewidth=3, label='Centroid')
		
		# Plot a subset of the actual motif pairs in this cluster to see the variance
		cluster_data = x_log[cluster_assignments_dtw == i]
		num_to_plot = min(20, len(cluster_data))
		for j in range(num_to_plot):
			plt.plot(cluster_data[j].ravel(), color='black', alpha=0.2)
			
		plt.title(f"DTW Cluster {i}\n({len(cluster_data)} pairs)")
		plt.xlabel("Distance Index")
		plt.ylabel("Scaled Cooperativity")

	plt.tight_layout()
	plt.savefig(os.path.join(output_dir, f"dtw_clusters_k_{n_clusters}_log2.png"), dpi=300)
	plt.savefig(os.path.join(output_dir, f"dtw_clusters_k_{n_clusters}_log2.svg"), dpi=300, format='svg')
	plt.close()

	# Save cluster assignments to the original data
	data['cluster_label'] = cluster_assignments_dtw
	data.to_csv(os.path.join(output_dir, f"motif_interaction_clusters_k_{n_clusters}_dtw_log2.tsv"), sep='\t', index=False)

	# Plot the cluster centroids together for comparison
	plt.figure(figsize=(8, 5))
	for i in range(n_clusters):
		plt.plot(cluster_profiles[i], label=f'Cluster {i} Centroid')
	plt.title("DTW Cluster Centroids")
	plt.xlabel("Distance Index")
	plt.ylabel("Scaled Cooperativity")
	plt.legend()
	plt.tight_layout()
	plt.savefig(os.path.join(output_dir, f"dtw_cluster_centroids_k_{n_clusters}_log2.png"), dpi=300)
	plt.savefig(os.path.join(output_dir, f"dtw_cluster_centroids_k_{n_clusters}_log2.svg"), dpi=300, format='svg')
	plt.close()

	# Plot proportion of each cluster as a bar plot
	cluster_counts = data['cluster_label'].value_counts().sort_index()
	cluster_props = cluster_counts / cluster_counts.sum()
	plot_cluster_proportions_bar(cluster_props, {i: f'Cluster {i}' for i in range(n_clusters)}, f"cluster_proportions_k_{n_clusters}.png")

	print(f"Time taken for K={n_clusters}: {time.time() - start_time:.2f} seconds")


exit()
#inertia = []
#silhouette_scores = []
#K_range = range(2, 11)

# Normalize cooperativity columns for clustering
scaler = StandardScaler()
normalized_cooperativity_cols = [f"{col}_norm" for col in cooperativity_cols]

data[normalized_cooperativity_cols] = scaler.fit_transform(data[cooperativity_cols])

# ====================================================================================================================
# K-means clustering
# ====================================================================================================================

# Clustering with KMeans
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(data[normalized_cooperativity_cols])

# Update original data with best clusters
data['Cluster'] = clusters

# Create a maping of cluster numbers to names
# cluster_names = {
# 		0: 'Close-range synergy',
# 		1: 'Weak decaying antagonism',
# 		2: 'Weak decaying synergy',
# 		3: 'Close-range antagonism',
# 		4: 'Distance independent synergy'
# 	}

# Normalized
# cluster_names = {
#     0: 'S1',
#     1: 'A2',
#     2: 'S2',
#     3: 'A1',
#     4: 'S3'
# }

# cluster_names = {
#     0: 'S2',
#     1: 'A2',
#     2: 'A1',
#     3: 'S3',
#     4: 'S1'
# }
cluster_names = {
	0: '1',
	1: '2',
	2: '3',
	3: '4',
	4: '5'
}

# Add cluster names to the data
#data['Cluster_Names'] = data['Cluster'].map(cluster_names)

# Save to TSV file
output_file = os.path.join(output_dir, "motif_interaction_clusters.tsv")
data.to_csv(output_file, sep='\t', index=False)

# ====================================================================================================================
# Get cluster counts and orientation distribution
# ====================================================================================================================

# Print number of interactions per cluster
cluster_counts = data['Cluster'].value_counts()
print("Number of interactions per cluster:")
print(cluster_counts)

# Optionally, print orientation distribution per cluster if 'orientation' column exists
if 'orientation' in data.columns:
	orientation_counts = data.groupby(['Cluster', 'orientation']).size().unstack(fill_value=0)
	print("\nOrientation distribution per cluster:")
	print(orientation_counts)

# ====================================================================================================================
# Create a UMAP embedding of the clusters
# ====================================================================================================================

# # Plot UMAP embedding with clusters using plotly
# fig = px.scatter(
#     data, 
#     x='UMAP1', 
#     y='UMAP2', 
#     color='Cluster_Names', 
#     labels={'UMAP1': 'UMAP 1', 'UMAP2': 'UMAP 2', 'Cluster': 'Cluster'},
#     hover_data=['motif_a_name', 'motif_b_name', 'orientation', 'Cluster'],
#     title="Motif Pair Interactions by Cluster"
# )

# # Show figure
# fig.update_traces(marker=dict(size=5))
# fig.show()

# ====================================================================================================================
# Plot cluster proportions
# ====================================================================================================================

# # Plot the proportion of each cluster as a pie chart and as a bar plot
# cluster_counts = data['Cluster'].value_counts().sort_index()
# cluster_props = cluster_counts / cluster_counts.sum()

# # Bar chart
# plot_cluster_proportions_bar(cluster_props, cluster_names)

# # For each motif, count the number of unique motifs it interacts with (as motif_a or motif_b)
# motif_interactions = pd.concat([
#     data[['motif_a_id', 'motif_b_id']],
#     data[['motif_b_id', 'motif_a_id']].rename(columns={'motif_b_id': 'motif_a_id', 'motif_a_id': 'motif_b_id'})
# ])
# unique_interactions = motif_interactions.drop_duplicates()
# motif_partner_counts = unique_interactions.groupby('motif_a_id')['motif_b_id'].nunique()
# print("\nNumber of unique motifs each motif interacts with:")
# print(motif_partner_counts.sort_values(ascending=False))

# print("\nNumber of rows in each cluster:")
# print(data['Cluster'].value_counts())

# ====================================================================================================================
# Plot mean profile per cluster
# ====================================================================================================================

# Plot the mean profile per cluster with plotly
unique_clusters = sorted(data['Cluster'].unique(), key=lambda x: int(x))
n_clusters = len(unique_clusters)
n_cols = 3
n_rows = math.ceil(n_clusters / n_cols)

#fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=[f'Cluster {cluster_names[clust]}' for clust in unique_clusters])
fig = make_subplots(rows=n_rows, cols=n_cols)

for idx, clust in enumerate(unique_clusters):
	row = idx // n_cols + 1
	col = idx % n_cols + 1
	subset = data[data['Cluster'] == clust]
	mean_profile = subset[cooperativity_cols].mean(axis=0)
	std_profile = subset[cooperativity_cols].std(axis=0)
	x_vals = list(range(len(cooperativity_cols)))
	# Mean line
	fig.add_trace(
		go.Scatter(
			x=x_vals,
			y=mean_profile,
			mode='lines',
			#name=f'{cluster_names[clust]} Mean',
			line=dict(width=2, color='blue'),
			showlegend=False
		),
		row=row, col=col
	)
	# Std fill
	fig.add_trace(
		go.Scatter(
			x=x_vals + x_vals[::-1],
			y=(mean_profile + std_profile).tolist() + (mean_profile - std_profile).tolist()[::-1],
			fill='toself',
			fillcolor='rgba(0,123,255,0.2)',
			line=dict(color='rgba(255,255,255,0)'),
			hoverinfo="skip",
			showlegend=False
		),
		row=row, col=col
	)

fig.update_layout(
	height=300 * n_rows,
	width=400 * n_cols,
	title_text="Mean ± Std Interaction Profile per Cluster (filtered, log2fc)",
)
for i in range(n_rows * n_cols):
	fig.update_xaxes(title_text="Distance (bp)", row=(i // n_cols) + 1, col=(i % n_cols) + 1)
	fig.update_yaxes(title_text="Cooperativity", row=(i // n_cols) + 1, col=(i % n_cols) + 1)
fig.show()

# Print end time
end_time = time.time()
print(f"Clustering completed at {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
print(f"Total time taken: {end_time - start_time:.2f} seconds")

# ====================================================================================================================
# Cluster types of interactions for each motif pair
# ====================================================================================================================

# # Group by motif_a_id and motif_b_id, count number of each cluster per motif pair
# cluster_names = data['Cluster_Names'].unique()
# cluster_count_cols = cluster_names

# # Count clusters per motif pair
# cluster_counts_per_pair = (
#     data.groupby(['motif_a_id', 'motif_b_id'])['Cluster_Names']
#     .value_counts()
#     .unstack(fill_value=0)
#     .reset_index()
# )

# # Ensure all cluster columns exist
# for clust in cluster_names:
#     if clust not in cluster_counts_per_pair.columns:
#         cluster_counts_per_pair[clust] = 0

# # Add another column which is the difference between 4 and the sum of all cluster counts
# cluster_counts_per_pair['Additive'] = 4 - cluster_counts_per_pair[cluster_count_cols].sum(axis=1)

# # Append 'Additive' to cluster count columns
# cluster_count_cols = list(cluster_count_cols) + ['Additive']

# # Cluster the cluster counts per pair (excluding motif id columns)

# # Select only cluster count columns for clustering
# X = cluster_counts_per_pair[cluster_count_cols].values

# # Standardize the data
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Perform hierarchical clustering
# row_linkage = linkage(X_scaled, method='ward')

# # Plot heatmap with seaborn clustermap

# # Set motif pair labels for rows
# row_labels = [
#     f"{row['motif_a_id']}_{row['motif_b_id']}"
#     for _, row in cluster_counts_per_pair.iterrows()
# ]

# # Create a DataFrame for seaborn
# heatmap_df = pd.DataFrame(
#     X,
#     index=row_labels,
#     columns=cluster_count_cols
# )

# # Plot clustermap
# g = sns.clustermap(
#     heatmap_df,
#     row_linkage=row_linkage,
#     col_cluster=False,
#     cmap="viridis",
#     figsize=(10, 12),
#     yticklabels=False
# )
# plt.title("Cluster Counts per Motif Pair (Hierarchical Clustering)")
# plt.show()

# ====================================================================================================================
# Plot motif pair interactions with orientation combined in one figure
# ====================================================================================================================

# For each motif interaction pair, plot the interaction profile with orientation using the smoothed data. For each line, set type based on cluster
import gc
orientation_colors = {
	'0_0': 'blue',
	'0_1': 'green',
	'1_0': 'orange',
	'1_1': 'red'
}
# fallback if orientation not in dict
def get_orientation_color(orientation):
	return orientation_colors.get(orientation, 'gray')

# line dash styles for clusters (cycle if more clusters)
# dash_styles = ['solid', 'dash', 'dot', 'dashdot', 'longdash', 'longdashdot']
# def get_dash_style(cluster):
#     try:
#         return dash_styles[int(cluster) % len(dash_styles)]
#     except Exception:
#         return 'solid'

# Group by motif_a_id and motif_b_id
data_og = pd.read_csv(cooperativity_file, sep='\t')
#data_og['Cluster'] = data['Cluster']  # Add cluster information to original data
# Replace nan cluster with 5
#data_og['Cluster'] = data_og['Cluster'].fillna(5)
grouped = data_og.groupby(['motif_a_id', 'motif_b_id'])
matplotlib.use('Agg') 
for (motif_a_id, motif_b_id), group in tqdm(grouped, desc="Plotting motif pairs"):
	plt.figure(figsize=(8, 5))
	for orientation, orient_group in group.groupby('orientation'):
		# There may be multiple rows per orientation (e.g. different clusters), plot each
		for idx, row in orient_group.iterrows():
			y = row[cooperativity_cols].values
			#cluster = row['Cluster']
			plt.plot(
				list(range(len(cooperativity_cols))),
				y,
				#label=f"{orientation} ({cluster})",
				label=f"{orientation}",
				color=get_orientation_color(orientation),
				linewidth=2
			)
	# Add horizontal line at y=1
	plt.axhline(y=0, color='black', linestyle='dotted', linewidth=1)
	motif_a_name = group['motif_a_name'].iloc[0] if 'motif_a_name' in group else str(motif_a_id)
	motif_b_name = group['motif_b_name'].iloc[0] if 'motif_b_name' in group else str(motif_b_id)
	plt.title(f"Motif Pair: {motif_a_name} ({motif_a_id}) vs {motif_b_name} ({motif_b_id})")
	plt.xlabel("Distance (bp)")
	plt.ylabel("Cooperativity (log2fc)")
	plt.legend(title="Orientation", loc="upper right")
	plt.tight_layout()
	motif_a_name = motif_a_name.replace('::', '_')
	motif_b_name = motif_b_name.replace('::', '_')
	outpath = os.path.join(output_dir, f"{motif_a_id}_{motif_b_id}_{motif_a_name}_{motif_b_name}.png")
	plt.savefig(outpath, dpi=150)
	plt.close()

	gc.collect()
