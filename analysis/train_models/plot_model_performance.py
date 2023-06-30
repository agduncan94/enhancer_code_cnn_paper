# ####################################################################################################################
# plot_model_performance.py
#
# Plot the PCC/SCC for the DeepSTARR, ExplaiNN, and simple models. Includes all replicates.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

from keras.models import model_from_json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredText
import seaborn as sns
from Bio import SeqIO
import os
from scipy import stats

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

output_folder = "./output_correlation/"
model_path_prefix = "/home/andrew/Documents/research/phd_research/deep_learning/mesc_700bp_deepstarr/build_model/deepstarr_default_params_700bp_attempt_1/model_output/Model_DeepSTARR"
alphabet = "ACGT"
fasta_file = "/home/andrew/Documents/research/phd_research/papers/enhancer_code_cnn_paper/analysis/process_data/output/filtered_N/Sequences_Test.fa"
measurement_file = "/home/andrew/Documents/research/phd_research/papers/enhancer_code_cnn_paper/analysis/process_data/output/filtered_N/Sequences_activity_Test.txt"

# Create folders
os.makedirs(output_folder, exist_ok=True)

# ====================================================================================================================
# Helper function
# ====================================================================================================================


def one_hot_encode(seqs, standardize=None):
    """One-hot encodes all the sequences"""
    one_hot_data = []
    for seq in seqs:
        seq_length = len(seq)
        if (standardize is not None):
            seq_length = int(standardize)
        one_hot_seq = np.zeros((seq_length, len(alphabet)))
        seq_length = min(seq_length, len(seq))

        for b in range(0, len(alphabet)):
            index = [j for j in range(0, seq_length) if seq[j] == alphabet[b]]
            one_hot_seq[index, b] = 1
        one_hot_data.append(one_hot_seq)
    one_hot_data = np.array(one_hot_data)
    return one_hot_data


def predict_activity(seqs):
    """Predict the values of the given sequences"""
    seqs_oh = one_hot_encode(seqs)
    X = np.nan_to_num(seqs_oh)
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
    Y_pred = keras_model.predict(X_reshaped)
    return Y_pred

# ====================================================================================================================
# Main code
# ====================================================================================================================


# Load keras model
keras_model = model_from_json(open(model_path_prefix + '.json').read())
keras_model.load_weights(model_path_prefix + '.h5')

# Load sequences
seqs = []
fasta_sequences = SeqIO.parse(open(fasta_file), 'fasta')
for fasta in fasta_sequences:
    sequence = str(fasta.seq)
    seqs.append(sequence)

# Predict activity
preds = predict_activity(seqs)

# Load measured activity
activity = pd.read_table(measurement_file)
activity_2il = activity['log2foldchange_2il']
activity_sl = activity['log2foldchange_sl']

Y = [activity_2il.to_numpy(), activity_sl.to_numpy()]

# Plot a PCC figure
# %%
# Calculate PCC
correlation_2il = stats.pearsonr(Y[0], preds[0].squeeze())[0]
correlation_sl = stats.pearsonr(Y[1], preds[1].squeeze())[0]

# Plot 2iL correlation (density)
df_2il = pd.DataFrame({'measured': Y[0], 'predicted': preds[0].squeeze()})
values = np.vstack([df_2il['measured'], df_2il['predicted']])
kernel = stats.gaussian_kde(values)(values)
fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlabel('Measured activity (Log2FC)')
ax.set_ylabel('Predicted activity (Log2FC)')
at = AnchoredText("PCC:" + str(round(correlation_2il, 2)),
                  prop=dict(size=15), frameon=True, loc='upper left')
at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
ax.add_artist(at)
sns.scatterplot(
    data=df_2il,
    x="measured",
    y="predicted",
    c=kernel,
    cmap="viridis",
    ax=ax)
plt.savefig(output_folder + 'deepstarr_2iL_correlation_depth_scale.png')
plt.clf()

# Plot SL correlation (density)
df_sl = pd.DataFrame({'measured': Y[1], 'predicted': preds[1].squeeze()})
values = np.vstack([df_sl['measured'], df_sl['predicted']])
kernel = stats.gaussian_kde(values)(values)
fig, ax = plt.subplots(figsize=(6, 6))
ax.set_xlabel('Measured activity (Log2FC)')
ax.set_ylabel('Predicted activity (Log2FC)')
at = AnchoredText("PCC:" + str(round(correlation_sl, 2)),
                  prop=dict(size=15), frameon=True, loc='upper left')
at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
ax.add_artist(at)
sns.scatterplot(
    data=df_sl,
    x="measured",
    y="predicted",
    c=kernel,
    cmap="viridis",
    ax=ax)
plt.savefig(output_folder + 'deepstarr_SL_correlation_depth.png')
plt.clf()

# Plot 2iL correlation
fig, ax = plt.subplots()
ax.scatter(Y[0], preds[0].squeeze())
ax.set_title("2iL Correlation")
ax.set_xlabel('Measured activity (Log2FC)')
ax.set_ylabel('Predicted activity (Log2FC)')
at = AnchoredText("PCC:" + str(round(correlation_2il, 2)),
                  prop=dict(size=15), frameon=True, loc='upper left')
at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
ax.add_artist(at)
plt.savefig(output_folder + 'deepstarr_2iL_correlation.png')
plt.clf()

# Plot SL correlation
fig, ax = plt.subplots()
ax.scatter(Y[1], preds[1].squeeze())
ax.set_title("SL Correlation")
ax.set_xlabel('Measured activity (Log2FC)')
ax.set_ylabel('Predicted activity (Log2FC)')
at = AnchoredText("PCC:" + str(round(correlation_sl, 2)),
                  prop=dict(size=15), frameon=True, loc='upper left')
at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
ax.add_artist(at)
plt.savefig(output_folder + 'deepstarr_SL_correlation.png')
plt.clf()
