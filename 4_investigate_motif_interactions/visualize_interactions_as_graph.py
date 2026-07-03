import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import sys
import os

motif_interactions_file = sys.argv[1]
output_folder = sys.argv[2]

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

df = pd.read_csv(motif_interactions_file, sep='\t')

df_filtered = df[df['Interaction_Type'] == 'Distance-Dependent'].copy()

# If multiple matches for the same motif pair, take only the first
df_filtered = df_filtered.drop_duplicates(subset=['motif_a_name', 'motif_b_name'], keep='first')

# Only keep interactions where one of the motifs is TP53
df_filtered = df_filtered[(df_filtered['motif_a_name'] == 'Pou5f1::Sox2') | (df_filtered['motif_b_name'] == 'Pou5f1::Sox2')]

# Print length
print(f"Number of interactions involving Pou5f1::Sox2: {len(df_filtered)}")

G = nx.Graph()

for _, row in df_filtered.iterrows():
    G.add_edge(
        row['motif_a_name'], 
        row['motif_b_name'], 
        type=row['Interaction_Type'],
        orientations=f"{row['motif_a_orientation']}/{row['motif_b_orientation']}"
    )

plt.figure(figsize=(12, 12))
pos = nx.spring_layout(G, k=0.5, iterations=50)  # k adjusts the distance between nodes

# Draw nodes
nx.draw_networkx_nodes(G, pos, node_size=700, node_color='skyblue', alpha=0.8)

nx.draw_networkx_edges(G, pos, width=1.5, alpha=0.5)

# Add labels
nx.draw_networkx_labels(G, pos, font_size=10, font_family='sans-serif')

plt.title("Transcription Factor Interaction Network (Distance-Dependent)", fontsize=15)
plt.axis('off')

plt.savefig(output_folder + '/motif_interaction_graph.png', dpi=300, bbox_inches='tight')
print("Graph saved as '" + output_folder + "/motif_interaction_graph.png'")
