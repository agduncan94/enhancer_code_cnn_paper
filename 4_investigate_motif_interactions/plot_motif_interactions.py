# ####################################################################################################################
# plot_motif_interactions.py
#
# Plot motif interactions
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
from random import randrange, randint
import seaborn as sns
import os
from tqdm import tqdm
import math
import sys
from multiprocessing import Pool

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Define model path prefix
interaction_file = sys.argv[1]
output_folder = sys.argv[2]
motif_db_path = sys.argv[3]

# Create necessary output directories
os.makedirs(output_folder, exist_ok=True)

# Define parameters for sequence generation and analysis
max_pos = 150
step_size = 5

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load interaction data
interactions_df = pd.read_csv(interaction_file, sep='\t')

# Create subfolders of up to 100 interactions each
num_interactions = interactions_df.shape[0]
num_subfolders = math.ceil(num_interactions / 100)
for i in range(num_subfolders):
    os.makedirs(os.path.join(output_folder, f'interactions_{i}'), exist_ok=True)

# Load the motif database for JASPAR CORE 2022 Vertebrates
motif_df = pd.read_csv(motif_db_path, sep='\t')

# Create motif id to name
motif_id_to_name_dict = dict(zip(motif_df.motif_id, motif_df.name.replace("::", "_")))

# Convert motif_a_orientation and motif_b_orientation to string
interactions_df['motif_a_orientation'] = interactions_df['motif_a_orientation'].astype(str)
interactions_df['motif_b_orientation'] = interactions_df['motif_b_orientation'].astype(str)

bp_cols = interactions_df.columns[interactions_df.columns.str.endswith('bp')]
x_values = bp_cols.astype(str).tolist()
x_values = [int(col.replace('bp', '')) for col in x_values]

def make_plot(args):
    motif_a_id, motif_b_id, group, bp_cols, x_values, sub_output_folder, motif_id_to_name_dict = args
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['figure.constrained_layout.use'] = True
    plt.rcParams.update({'font.size': 12})

    # Build a dict keyed by ('motif_a_orientation', 'motif_b_orientation')
    rows = {
        (row.motif_a_orientation, row.motif_b_orientation): row[bp_cols].astype(float).values
        for _, row in group.iterrows()
    }
    fwd_fwd = np.log2(rows.get(('0', '0')))
    fwd_rev = np.log2(rows.get(('0', '1')))
    rev_fwd = np.log2(rows.get(('1', '0')))
    rev_rev = np.log2(rows.get(('1', '1')))

    # Plot
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(x_values, fwd_fwd, label='0-0')
    ax.plot(x_values, fwd_rev, label='0-1')
    ax.plot(x_values, rev_fwd, label='1-0')
    ax.plot(x_values, rev_rev, label='1-1')
    ax.set_xlabel('Distance (bp)')
    ax.axhline(y=0, color='grey', linestyle='--')
    #ax.set_xticks(ticks=np.arange(0, len(x_values), 4), labels=np.array(x_values)[::4])
    ax.set_ylabel('Predicted Cooperativity \n(Log2 real/control)')
    ax.set_title(f'{motif_id_to_name_dict[motif_a_id]} and {motif_id_to_name_dict[motif_b_id]}')
    ax.legend(title='Orientations', loc='upper right')
    if min(fwd_fwd.min(), fwd_rev.min(), rev_fwd.min(), rev_rev.min()) > -0.1 and max(fwd_fwd.max(), fwd_rev.max(), rev_fwd.max(), rev_rev.max()) < 0.1:
        ax.set_ylim(-0.1, 0.1)
    plt.savefig(os.path.join(sub_output_folder, f'{motif_id_to_name_dict[motif_a_id]}_{motif_a_id}_{motif_id_to_name_dict[motif_b_id]}_{motif_b_id}_orientation_comparison.svg'), dpi=300, format='svg')
    plt.close(fig)

jobs = []

for (motif_a_id, motif_b_id), group in tqdm(interactions_df.groupby(['motif_a_id', 'motif_b_id']), total=interactions_df.groupby(['motif_a_id', 'motif_b_id']).ngroups):
    # Select output folder based on interaction index
    interaction_index = group.index[0]
    subfolder_index = interaction_index // 100
    sub_output_folder = os.path.join(output_folder, f'interactions_{subfolder_index}')

    jobs.append((motif_a_id, motif_b_id, group, bp_cols, x_values, sub_output_folder, motif_id_to_name_dict))

with Pool(processes=48) as pool:
    list(tqdm(pool.imap_unordered(make_plot, jobs), total=len(jobs)))