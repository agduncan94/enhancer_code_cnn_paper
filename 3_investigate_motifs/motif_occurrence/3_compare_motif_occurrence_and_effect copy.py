# ####################################################################################################################
# 3_compare_motif_occurrence_and_effect.py
#
# Compare motif occurrence log odds with motif effect sizes from STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import numpy as np
import pandas as pd
import scipy.stats as stats
import statistics
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import sys
import os
from adjustText import adjust_text
import lightmotif

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

starr_2il_path = sys.argv[1]
starr_sl_path = sys.argv[2]
motif_effect_size_path = sys.argv[3]
output_folder = sys.argv[4]
motif_db = sys.argv[5]

figure_folder = f"{output_folder}/figures"

if not os.path.exists(figure_folder):
    os.makedirs(figure_folder)

# ==============================================================================================================================================
# Helper functions
# ==============================================================================================================================================


records = []

with open(motif_db, "r") as f:
    for line in f:
        line = line.strip()
        if line.startswith(">"):
            # Strip leading '>' and split on the first whitespace
            parts = line[1:].split(maxsplit=1)
            motif_id = parts[0]
            motif_name = parts[1] if len(parts) > 1 else None
            records.append({"id": motif_id, "name": motif_name})

motif_names_and_ids = pd.DataFrame(records)

# Make output folder if it does not exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Update font size by 1.25x
plt.rcParams.update({'font.size': 14})
plt.rcParams['figure.constrained_layout.use'] = True

def prepare_starr_df(path):
    """Read a STARR-seq motif table and add motif names and plotting fields."""
    df = pd.read_csv(path, sep='\t')
    df.rename(columns={'motif_id': 'id'}, inplace=True)
    df = pd.merge(df, motif_names_and_ids, on='id', how='inner')
    df['neg_log10_p_value'] = -np.log10(df['FDR_p_value'] + 1e-300)
    df['color'] = np.where(
        df['FDR_p_value'] < 0.05,
        np.where(df['log_odds'] > 0, 'red', 'blue'),
        'grey'
    )
    return df

# def plot_volcano(df, title, output_prefix):
#     """Create and save a STARR-seq motif volcano plot."""
#     plt.figure(figsize=(6, 6))
#     sns.scatterplot(data=df, x='log_odds', y='neg_log10_p_value', hue='color',
#                     palette=['blue', 'grey', 'red'], legend=False, s=5)
#     plt.axhline(y=-np.log10(0.05), color='r', linestyle='--')
#     plt.xlabel('Log Odds')
#     plt.ylabel('-Log10(FDR-corrected p-value)')
#     plt.title(title)
#     texts = [
#         plt.annotate(row['name'], (row['log_odds'], row['neg_log10_p_value']),
#                      fontsize=14, ha='right', zorder=5, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none'))
#         for _, row in df.iterrows()
#         if row['FDR_p_value'] < 0.05 and abs(row['log_odds']) > 2
#     ]
#     adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))
#     plt.savefig(f'{figure_folder}/{output_prefix}.png')
#     plt.savefig(f'{figure_folder}/{output_prefix}.svg', format='svg', dpi=300)

# group_colors = {'Neutral': 'tab:grey', 'Activator': 'tab:red', 'Repressor': 'tab:cyan'}

# def plot_log_odds_vs_effect_size(df, condition, output_prefix):
#     """Create and save a scatter plot of log odds vs effect size for a given condition."""
#     plt.figure(figsize=(6, 6))
#     colors = df[f'type_{condition}'].map(group_colors)
#     plt.scatter(df['log_odds'], df[f'motif_cd_{condition}'], c=colors, s=20, edgecolors="black")
#     plt.axhline(0, color='darkgray', linestyle='--')
#     plt.axvline(0, color='darkgray', linestyle='--')
#     plt.title(f'STARR-seq {condition.upper()} Enhancers')
#     plt.xlabel('Motif Enrichment\n(Log Odds)')
#     plt.ylabel('Motif Effect Size (Cohen\'s D)')
    
#     texts = []
#     for i, row in df.iterrows():
#         if abs(row['log_odds']) > 2 or abs(row[f'motif_cd_{condition}']) > 2:
#             texts.append(plt.annotate(row['name'], (row['log_odds'], row[f'motif_cd_{condition}']),
#                                        fontsize=12, ha='right'))
#     adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))
    
#     plt.savefig(f'{figure_folder}/{output_prefix}.png')
#     plt.savefig(f'{figure_folder}/{output_prefix}.svg', format='svg', dpi=300)
#     plt.clf()

# ==============================================================================================================================================
# Main code
# ==============================================================================================================================================

def main():
    starr_2il_df = prepare_starr_df(starr_2il_path)
    # plot_volcano(starr_2il_df, 'STARR-seq 2iL Motif Analysis',
    #             'starr_seq_2il_log_odds_volcano')

    starr_sl_df = prepare_starr_df(starr_sl_path)
    # plot_volcano(starr_sl_df, 'STARR-seq SL Motif Analysis',
    #             'starr_seq_sl_log_odds_volcano')

    # Merge into one dataframe
    starr_seq_df = pd.merge(starr_2il_df, starr_sl_df, on='name', how='inner')
    # print(starr_seq_df.head())

    # Plot log odds
    plt.clf()
    plt.scatter(starr_seq_df['log_odds_x'], starr_seq_df['log_odds_y'], s=5)
    plt.axhline(0, color='darkgray', linestyle='--')
    plt.axvline(0, color='darkgray', linestyle='--')
    plt.title('2iL Log Odds vs. SL Log Odds')
    plt.xlabel('2iL Log Odds')
    plt.ylabel('SL Log Odds')

    # Add text annotations for points based on the 'name' column
    texts = []
    for i, row in starr_seq_df.iterrows():
        if abs(row['log_odds_x']) > 2 or abs(row['log_odds_y']) > 2:  # Label only significant points
            texts.append(plt.annotate(row['name'], (row['log_odds_x'], row['log_odds_y']), fontsize=12, ha='right'))

    adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

    plt.savefig(f'{figure_folder}/peaks_2il_vs_sl_log_odds.png')
    plt.savefig(f'{figure_folder}/peaks_2il_vs_sl_log_odds.svg', format='svg', dpi=300)

    # Read effect size dataframe
    starr_seq_effect_df = pd.read_csv(motif_effect_size_path, sep='\t')
    starr_seq_effect_df.rename(columns={'motif_id': 'id'}, inplace=True)
            
    starr_seq_2il_combined_df = pd.merge(starr_2il_df, starr_seq_effect_df, on='id', how='inner')
    # print(starr_seq_2il_combined_df.head())

    # Map group names to colors
    group_colors = {'Neutral': 'tab:grey', 'Activator': 'tab:red', 'Repressor': 'tab:cyan'}
    colors_2il = starr_seq_2il_combined_df['type_2il'].map(group_colors)

    # Plot log odds vs effect size
    plt.clf()
    plt.scatter(starr_seq_2il_combined_df['log_odds'], starr_seq_2il_combined_df['motif_cd_2il'], c=colors_2il, s=20, edgecolors="black")
    plt.axhline(0, color='darkgray', linestyle='--')
    plt.axvline(0, color='darkgray', linestyle='--')
    plt.title('STARR-seq 2iL Enhancers')
    plt.xlabel('Motif Enrichment\n(Log Odds)')
    plt.ylabel('Motif Effect Size (Cohen\'s D)')

    # Add text annotations for points based on the 'name' column
    texts = []
    for i, row in starr_seq_2il_combined_df.iterrows():
        # Label repressors with abs log odds > 2
        if row['type_2il'] == 'Repressor' and abs(row['log_odds']) > 1.5:
            texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), ha='right', fontsize=12, zorder=5, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none')))
        # Label activators with abs log odds > 2
        if row['type_2il'] == 'Activator'  and row['motif_cd_2il'] > 1:
            texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), ha='right', fontsize=12, zorder=5, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none')))
        # Label neutrals with abs effect size > 2
        # if row['type_2il'] == 'Neutral' and abs(row['log_odds']) > 4:
        #     texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), ha='right', fontsize=12, zorder=5, bbox=dict(facecolor='white', alpha=0.5, edgecolor='none')))
        # Label activators with enrichment < 0
        # if row['type_2il'] == 'Activator' and row['log_odds'] < 0:
            # print(f"Activator with negative log odds: {row['name_x']} (log_odds={row['log_odds']}, effect_size={row['motif_cd_2il']})")
            #texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_2il']), fontsize=12, ha='right'))

    adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

    plt.savefig(f'{figure_folder}/peaks_2il_log_odds_vs_effect_size.png')
    plt.savefig(f'{figure_folder}/peaks_2il_log_odds_vs_effect_size.svg', format='svg', dpi=300)

    starr_seq_2il_combined_df.to_csv(f'{output_folder}/peaks_2il.motif_importance_and_log_odds.tsv', sep='\t', index=False)

    starr_seq_sl_combined_df = pd.merge(starr_sl_df, starr_seq_effect_df, on='id', how='inner')

    # Map group names to colors
    colors_sl = starr_seq_sl_combined_df['type_sl'].map(group_colors)

    # Plot log odds vs effect size
    plt.clf()
    plt.scatter(starr_seq_sl_combined_df['log_odds'], starr_seq_sl_combined_df['motif_cd_sl'], c=colors_sl, s=20, edgecolors="black")
    plt.axhline(0, color='darkgray', linestyle='--')
    plt.axvline(0, color='darkgray', linestyle='--')
    plt.title('STARR-seq SL Enhancers')
    plt.xlabel('Motif Enrichment\n(Log Odds)')
    plt.ylabel('Motif Effect Size (Cohen\'s D)')

    # Add text annotations for points based on the 'name' column
    # texts = []
    # for i, row in starr_seq_sl_combined_df.iterrows():
    #     if abs(row['log_odds']) > 2 and abs(row['motif_cd_sl']) > 2:  # Label only significant points
    #         texts.append(plt.annotate(row['name_x'], (row['log_odds'], row['motif_cd_sl']), fontsize=12, ha='right'))

    # adjust_text(texts, arrowprops=dict(arrowstyle='->', color='black'))

    plt.savefig(f'{figure_folder}/starr_seq_log_odds_vs_effect_size_sl.png')
    plt.savefig(f'{figure_folder}/starr_seq_log_odds_vs_effect_size_sl.svg', format='svg', dpi=300)

    starr_seq_sl_combined_df.to_csv(f'{output_folder}/peaks_sl.motif_importance_and_log_odds.tsv', sep='\t', index=False)

    # Count number of activators, repressors, and neutrals for 2il and sl
    print("2iL STARR-seq:")
    print(starr_seq_2il_combined_df['type_2il'].value_counts())
    print("\nSL STARR-seq:")
    print(starr_seq_sl_combined_df['type_sl'].value_counts())

if __name__ == "__main__":
    main()