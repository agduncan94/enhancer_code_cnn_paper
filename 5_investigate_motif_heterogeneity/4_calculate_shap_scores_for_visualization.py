# ####################################################################################################################
# 4_calculate_shap_scores_for_visualization.py
#
# Calculates the SHAP scores for designed sequences corresponding using a trained DeepSTARR model.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import numpy as np
import shap
import tensorflow as tf
from keras.models import model_from_json
from tensorflow.keras.layers import Concatenate
from tensorflow.keras.models import Model
import sys
import os
from Bio import SeqIO
import pandas as pd
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
model_path_prefix = sys.argv[1] # "/mnt/e/deep_learning/deep_learning/mesc_700bp_deepstarr/build_model/deepstarr_default_params_700bp_attempt_1/model_output/Model_DeepSTARR"
output_folder = sys.argv[2] # "./output/3_investigate_motifs/1_identify_important_motifs/"
peak_fasta_path = sys.argv[3]
alphabet = "ACGT"
seq_length = 700

# Create folders
os.makedirs(output_folder, exist_ok=True)

# Set GPU ID
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

# Get start time
start_time = tf.timestamp()

# Print header with parameters
print("===================================================================")
print("Calculating SHAP scores for designed sequences")
print("Model path prefix: " + model_path_prefix)
print("Output folder: " + output_folder)
print("Peak fasta path: " + peak_fasta_path)
print("===================================================================")

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def make_merged_output_model(model):
    if isinstance(model.output, list):
        merged_output = Concatenate()(model.output)
        return Model(inputs=model.input, outputs=merged_output)
    return model  # already merged

def dinuc_shuffle(seq):
    import random
    pairs = [seq[i:i+2] for i in range(0, len(seq)-1, 2)]
    random.shuffle(pairs)
    shuffled = ''.join(pairs)
    return shuffled[:len(seq)]

def decode_one_hot(x):
    return ''.join("ACGT"[i] for i in np.argmax(x, axis=1))

def make_reference_set(X_input, n_refs=100):
    refs = []
    for i in tqdm(range(min(n_refs, len(X_input))), desc="Generating reference sequences"):
        decoded = decode_one_hot(X_input[i])
        shuffled = dinuc_shuffle(decoded)
        refs.append(one_hot_encode_sequences([shuffled])[0])
    return np.array(refs)

def one_hot_encode_sequences(seqs, standardize=None):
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

def compute_shap_values_batched(explainer, X_input, batch_size=100):
    all_shap = []
    for i in tqdm(range(0, len(X_input), batch_size), desc="Computing SHAP values in batches"):
        batch = X_input[i:i+batch_size]
        shap_vals = explainer.shap_values(batch)
        all_shap.append(shap_vals)
    
    if isinstance(all_shap[0], np.ndarray):
        return np.concatenate(all_shap, axis=0)
    
    out = []
    for task in tqdm(range(len(all_shap[0])), desc="Concatenating SHAP values for each task"):
        task_shap = np.concatenate([b[task] for b in all_shap], axis=0)
        out.append(task_shap)
    return out

def run_pipeline(dna_sequences, condition, keras_model, output_index):
    print("Encoding sequences...")
    X_input = one_hot_encode_sequences(dna_sequences, seq_length)
    print(f"Input shape: {X_input.shape}")

    print("Generating background reference sequences...")
    X_ref = make_reference_set(X_input, n_refs=100)

    print("Running SHAP DeepExplainer...")
    explainer = shap.DeepExplainer(keras_model, X_ref)
    shap_values = compute_shap_values_batched(explainer, X_input, batch_size=100)

    print(shap_values.shape)

    # If multiple outputs, select just one
    if isinstance(shap_values, list):
        shap_values = shap_values[output_index]
    if shap_values.ndim == 4:
        shap_values = shap_values[..., output_index]

    print(f"SHAP shape: {shap_values.shape}")
    X_input = np.transpose(X_input, (0, 2, 1))
    shap_values = np.transpose(shap_values, (0, 2, 1))
    
    # Save one-hot encoded sequences
    ohe_path = os.path.join(output_folder, f"{condition}_onehot.npz")
    np.savez_compressed(ohe_path, X_input)
    print(f"Saved one-hot encoded sequences to {ohe_path}")
    
    # Save SHAP scores
    shap_path = os.path.join(output_folder, f"{condition}_shap_scores.npz")
    np.savez_compressed(shap_path, shap_values)
    print(f"Saved SHAP values to {shap_path}")

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load keras model
keras_model = model_from_json(open(model_path_prefix + '.json').read())
keras_model.load_weights(model_path_prefix + '.h5')

model_merged = make_merged_output_model(keras_model)

# Read peak sequences for 2iL condition
peak_seqs_2il = []
peaks_ids_2il = []
for record in SeqIO.parse(peak_fasta_path, "fasta"):
    peak_seqs_2il.append(str(record.seq).upper())
    peaks_ids_2il.append(record.id.split("::")[0])

# Run the pipeline for 2iL condition
print("Running pipeline for 2iL condition...")
run_pipeline(peak_seqs_2il, "2iL", model_merged, output_index=0)

# Create dataframe with columns index, seq, and id
peaks_df_2il = pd.DataFrame({
    "Sequence_ID": peaks_ids_2il,
    "Sequence": peak_seqs_2il
})

# Save to file
peaks_df_2il.to_csv(os.path.join(output_folder, "2iL_peak_sequences.tsv"), index=False, sep="\t")
print(f"Saved peak sequences to {os.path.join(output_folder, '2iL_peak_sequences.tsv')}")