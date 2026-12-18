# ####################################################################################################################
# 4_visualize_peaks_shap.py
#
# Visualizes SHAP scores for sequences for sequence evolution designs.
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
from matplotlib.backends.backend_pdf import PdfPages
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
output_folder = sys.argv[1] # "./output/3_investigate_motifs/1_identify_important_motifs/"
peak_name = sys.argv[2]
cond = "2iL"  # Condition to visualize: "2iL" or "SL"

ohe_file = os.path.join(output_folder, f"{cond}_onehot.npz")
shap_file = os.path.join(output_folder, f"{cond}_shap_scores.npz")
peaks_2il_file = os.path.join(output_folder, f"2iL_peak_sequences.tsv")

# Figure aesthetics
plt.rcParams['font.size'] *= 3
# Constrained layout
plt.rcParams['figure.constrained_layout.use'] = True
# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def plot_importance_logo(ohe_seq, shap_scores, sequence, title="Motif Importance", restrict_range=None, highlight_range=None, motif_names=None, show_annotations=True):
    cwm = ohe_seq * shap_scores
    partial_cwm = cwm.copy()

    counts_df = pd.DataFrame(cwm, columns=['A', 'C', 'G', 'T'])
    fig, ax = plt.subplots(figsize=(40, 4))
    logo = logomaker.Logo(counts_df, ax=ax)
    
    logo.style_spines(visible=False)
    logo.style_spines(spines=['left'], visible=True)
    #ax.set_title(title)
    ax.set_ylabel("SHAP Score")

    # Add sequence annotation below the logo
    #ax.set_xticks(range(len(sequence)))
    #ax.set_xticklabels(list(sequence), fontsize=7)
    ax.set_xlabel("Sequence Position")

    # Highlight a specific region (e.g., a known motif peak)
    if show_annotations:
        if highlight_range:
            for (start, end), motif_name in zip(highlight_range, motif_names):
                ax.axvspan(start, end, facecolor='lightgrey', alpha=0.3, label=motif_name, edgecolor='black', linewidth=2)
                ax.text((start + end) / 2, 1.02, motif_name, color='black', fontsize=30, fontweight='bold', ha='center', transform=ax.get_xaxis_transform())

    # If restricting range, add another plot for the partial CWM
    if restrict_range:
        for pair in restrict_range:
            start, end = pair
            partial_cwm = cwm[start:end, :]
            fig, ax = plt.subplots(figsize=(10, 4))
            partial_counts_df = pd.DataFrame(partial_cwm, columns=['A', 'C', 'G', 'T'])
            logo = logomaker.Logo(partial_counts_df, ax=ax)
            
            logo.style_spines(visible=False)
            logo.style_spines(spines=['left'], visible=True)
            #ax.set_title(f"{title} (Restricted Range: {pair[0]}-{pair[1]})")
            ax.set_ylabel("SHAP Score")

            if show_annotations:
                if highlight_range:
                    for (h_start, h_end), motif_name in zip(highlight_range, motif_names):
                        # Only highlight if within the restricted range
                        if h_start >= start and h_end <= end:
                            ax.axvspan(h_start - start, h_end - start, color='lightgrey', alpha=0.3, label=motif_name)
                            ax.text((h_start + h_end) / 2 - start, 1.02, motif_name, color='black', fontsize=30, fontweight='bold', ha='center', transform=ax.get_xaxis_transform())


# ====================================================================================================================
# Main code
# ====================================================================================================================

# (N, 4, 700) -> transpose back to (N, 700, 4)
ohe_data = np.load(ohe_file)['arr_0'].transpose(0, 2, 1)
shap_data = np.load(shap_file)['arr_0'].transpose(0, 2, 1)

# Read peaks 2il file to get sequences
peak_df = pd.read_csv(peaks_2il_file, sep="\t")

# Set empty elements in peak_df to NA
peak_df = peak_df.fillna("0")

# Join peak_df with ohe_data and shap_data based on index
peak_df['OHE'] = list(ohe_data)
peak_df['SHAP'] = list(shap_data)

# select a random peak
#random_index = np.random.choice(len(peak_df))
#peak_name = peak_df['Sequence_ID'].iloc[random_index]

# Filter peak_df to where Sequence_ID equals peak_name
peak_df = peak_df[peak_df['Sequence_ID'] == peak_name]

if len(peak_df) == 0:
    print(f"No sequence found for {peak_name} in {peaks_2il_file}")
    sys.exit(1)

# Get OHE of the sequence
seq_ohe = peak_df['OHE'].values[0]
seq_shap = peak_df['SHAP'].values[0]
sequence = peak_df['Sequence'].values[0]

# Correct SHAP values by subtracting the mean SHAP value across the sequence for each nucleotide
seq_shap = seq_shap - np.mean(seq_shap, axis=-1, keepdims=True)

pdf_path = os.path.join(output_folder, f"{cond}_shap_logos_{peak_name}_koo.pdf")
# Iterate over each row in the group
#raw_seq = "".join(["ACGT"[i] for i in np.argmax(seq_ohe, axis=1)])
restricted_ranges = None

highlights = None
motif_names = None
restricted_ranges = None
#restricted_ranges = [(350, 600)]

# 4781
#highlights = [(411,425), (471,481), (567,578)]
#motif_names = ['Pou5f1::Sox2', 'ESRRB', 'Unknown']
#highlights = [(127, 134), (149,163)]
#motif_names = ['Klf4', 'Pou5f1::Sox2']
#restricted_ranges = [(255,330)]

# 3730 
#highlights = [(327,337), (388,398)]
#motif_names = ['Esrrb', 'Nfe2l2']

# 6128
#highlights =[(494,505)]
#motif_names = ['Yy1']

# 8631
#highlights = [(300,305), (307,318),(435,457)]
#restricted_ranges = [(432,459)]
#motif_names = ['Unknown', 'Yy1', 'Unknown']
#highlights = [(298,320), (435,459)]
#motif_names = ['F\'', 'F\'\'']

#highlights = [(435,461)]
#motif_names = ['Unknown']
#restricted_ranges = [(429, 467)]

# ?
#highlights = [(149,163), (358,369), (567,578)]
#motif_names = ['Pou5f1::Sox2', 'ESRRB', 'Unknown']

# 1466
highlights = [(385,402)]
motif_names = ['Tp53']
restricted_ranges = [(382, 405)]
#highlights = [(383,404)]
#motif_names = ['E\'']

# 573
#highlights = [(411,425), (472,482), (560,580)]
#motif_names = ['Pou5f1::Sox2', 'Esrrb', 'Unknown']
#restricted_ranges = [(555,585)]

# 998
#highlights = [(292,306),(211,218),(84,95),(178,200),(156,176)]
#motif_names = ['Pou5f1::Sox2','KLF4','NR2F1', 'Unknown','ZNF701']
#restricted_ranges = [(290,308)]

#highlights = [(84,95),(154,220), (290,308)]
#motif_names = ['D\'', 'D\'\'', 'D\'\'\'']

show_annotations = True

plot_importance_logo(seq_ohe, seq_shap, sequence, title=f"{peak_name}", restrict_range=restricted_ranges, highlight_range=highlights, motif_names=motif_names, show_annotations=show_annotations)

# Save as an SVG file as well
svg_path = os.path.join(output_folder, f"{cond}_shap_logos_{peak_name}_koo.svg")
plt.savefig(svg_path, format='svg')
print(f"SHAP logos saved to {svg_path}")