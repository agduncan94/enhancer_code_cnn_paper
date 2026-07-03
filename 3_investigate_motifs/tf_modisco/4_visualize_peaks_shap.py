# ####################################################################################################################
# 4_visualize_peaks_shap.py
#
# Visualizes SHAP scores for sequences from the 2iL condition, highlighting known motif peaks.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import numpy as np
import pandas as pd
import logomaker
import matplotlib.pyplot as plt
import os
import sys

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
output_folder = sys.argv[1] # "./output/3_investigate_motifs/1_identify_important_motifs/"
cond = "2iL"  # Condition to visualize: "2iL" or "SL"

ohe_file = os.path.join(output_folder, f"{cond}_onehot.npz")
shap_file = os.path.join(output_folder, f"{cond}_shap_scores.npz")

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def plot_importance_logo(ohe_seq, shap_scores, title="Motif Importance", restrict_range=None, highlight_range=None, motif_names=None):
    # Calculate Contribution Scores (CWM)
    # This represents what the model actually "sees"
    cwm = ohe_seq * shap_scores
    partial_cwm = cwm.copy()

    # Convert to pandas for Logomaker
    counts_df = pd.DataFrame(cwm, columns=['A', 'C', 'G', 'T'])
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(20, 3))
    logo = logomaker.Logo(counts_df, ax=ax)
    
    logo.style_spines(visible=False)
    logo.style_spines(spines=['left'], visible=True)
    ax.set_title(title)
    ax.set_ylabel("SHAP Score")

    # Highlight a specific region (e.g., a known motif peak)
    if highlight_range:
        for (start, end), motif_name in zip(highlight_range, motif_names):
            print(f"Highlighting motif {motif_name} from {start} to {end}")
            ax.axvspan(start, end, color='yellow', alpha=0.3, label=motif_name)
            # Add text label
            ax.text((start + end) / 2, ax.get_ylim()[1]*0.9, motif_name, color='black', fontsize=12, fontweight='bold', ha='center')
        #ax.legend()


    # If restricting range, add another plot for the partial CWM
    if restrict_range:
        for pair in restrict_range:
            start, end = pair
            partial_cwm = cwm[start:end, :]
            fig, ax = plt.subplots(figsize=(10, 3))
            partial_counts_df = pd.DataFrame(partial_cwm, columns=['A', 'C', 'G', 'T'])
            logo = logomaker.Logo(partial_counts_df, ax=ax)
            
            logo.style_spines(visible=False)
            logo.style_spines(spines=['left'], visible=True)
            ax.set_title(f"{title} (Restricted Range: {pair[0]}-{pair[1]})")
            ax.set_ylabel("SHAP Score")

    plt.show()

def find_motif_matches(sequence, motif_consensus):
    """Simple exact match finder for highlighting"""
    import re
    matches = [m.start() for m in re.finditer(f'(?={motif_consensus})', sequence)]
    return matches

# ====================================================================================================================
# Main code
# ====================================================================================================================

# (N, 4, 700) -> transpose back to (N, 700, 4)
ohe_data = np.load(ohe_file)['arr_0'].transpose(0, 2, 1)
shap_data = np.load(shap_file)['arr_0'].transpose(0, 2, 1)

# Pick a specific sequence to visualize (e.g., index 0)

# idx 2 seems to have multiple motifs (oct4, sox2)
# idx 3 is a TP53
# idx 5 appears to have sox factor, klf4, and esrrb
# idx 6 has sox2, two esrrb side by side, 
idx = 6
seq_ohe = ohe_data[idx]
seq_shap = shap_data[idx]
raw_seq = "".join(["ACGT"[i] for i in np.argmax(seq_ohe, axis=1)])

restricted_ranges = None
#restricted_ranges = [(320, 380), (40, 100), (415, 475)]  # Example ranges to zoom in on
#restricted_ranges = [(500, 550)]
restricted_ranges = [(140,240), (280,320), (500,575), (600,650), (650,700)]

# Plot and highlight the first match
highlights = None
motif_names = None
#highlights = [(340,385), (40,60)]  # Example positions to highlight
#motif_names = ["Oct4", "Sox2"]

#plot_importance_logo(seq_ohe, seq_shap, title=f"Sequence {idx} | {cond}", highlight_range=highlight)
plot_importance_logo(seq_ohe, seq_shap, title=f"Sequence {idx} | {cond}", restrict_range=restricted_ranges, highlight_range=highlights, motif_names=motif_names)