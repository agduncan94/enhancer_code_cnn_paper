# ####################################################################################################################
# 2_calculate_shap_scores_for_tf_modisco.py
#
# Calculates the SHAP scores for sequences corresponding to TF-MoDISco motifs using a trained DeepSTARR model.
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
import random

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Get command line arguments
model_path_prefix = sys.argv[1]
output_folder = sys.argv[2]
peaks_2il_path = sys.argv[3]
peaks_sl_path = sys.argv[4]

alphabet = "ACGT"
seq_length = 700

# Create folders
os.makedirs(output_folder, exist_ok=True)
os.makedirs(os.path.join(output_folder, "2iL_modisco_results"), exist_ok=True)
os.makedirs(os.path.join(output_folder, "SL_modisco_results"), exist_ok=True)

# Set GPU ID
os.environ["CUDA_VISIBLE_DEVICES"] = '0'

# Set seed
random.seed(42)

# Get start time
start_time = tf.timestamp()

# Print header with parameters
print("===================================================================")
print("Calculating SHAP scores for TF-MoDISco motifs")
print("Model path prefix: " + model_path_prefix)
print("Output folder: " + output_folder)
print("Peaks 2iL path: " + peaks_2il_path)
print("Peaks SL path: " + peaks_sl_path)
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
    for i in range(min(n_refs, len(X_input))):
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
    for i in range(0, len(X_input), batch_size):
        batch = X_input[i:i+batch_size]
        shap_vals = explainer.shap_values(batch)
        all_shap.append(shap_vals)
    
    if isinstance(all_shap[0], np.ndarray):
        return np.concatenate(all_shap, axis=0)
    
    out = []
    for task in range(len(all_shap[0])):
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
    ohe_path = os.path.join(output_folder, f"{condition}_modisco_results", f"{condition}_onehot.npz")
    np.savez_compressed(ohe_path, X_input)
    print(f"Saved one-hot encoded sequences to {ohe_path}")
    
    # Save SHAP scores
    shap_path = os.path.join(output_folder, f"{condition}_modisco_results", f"{condition}_shap_scores.npz")
    np.savez_compressed(shap_path, shap_values)
    print(f"Saved SHAP values to {shap_path}")

# ====================================================================================================================
# Main code
# ====================================================================================================================

# Load keras model
keras_model = model_from_json(open(model_path_prefix + '.json').read())
keras_model.load_weights(model_path_prefix + '.h5')

model_merged = make_merged_output_model(keras_model)

# Read 2iL fasta file
peaks_2il = []
for record in SeqIO.parse(peaks_2il_path, "fasta"):
    peaks_2il.append(str(record.seq.upper()))

# Read SL fasta file
peaks_sl = []
for record in SeqIO.parse(peaks_sl_path, "fasta"):
    peaks_sl.append(str(record.seq.upper()))

# Run the pipeline for both conditions
print("Running pipeline for 2iL condition...")
run_pipeline(peaks_2il, "2iL", model_merged, output_index=0)

print("Running pipeline for SL condition...")
run_pipeline(peaks_sl, "SL", model_merged, output_index=1)