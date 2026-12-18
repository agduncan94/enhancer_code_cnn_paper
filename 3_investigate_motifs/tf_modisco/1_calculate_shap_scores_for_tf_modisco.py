# ####################################################################################################################
# 1_calculate_shap_scores_for_tf_modisco.py
#
# Calculates the SHAP scores for sequences corresponding to TF-MoDISco motifs using a trained DeepSTARR model.
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import random

import numpy as np
from Bio import SeqIO

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

ALPHABET = "ACGT"
SEQ_LENGTH = 700

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Calculate SHAP scores for TF-MoDISco using a trained DeepSTARR model."
    )
    parser.add_argument("model_path_prefix", help="Prefix for Keras model (.json and .h5).")
    parser.add_argument("output_folder", help="Base output directory for modisco results.")
    parser.add_argument("peaks_2il_path", help="Path to 2iL peaks FASTA file.")
    parser.add_argument("peaks_sl_path", help="Path to SL peaks FASTA file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--n-refs",
        type=int,
        default=100,
        help="Number of dinucleotide-shuffled background reference sequences (default: 100).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for SHAP DeepExplainer (default: 100).",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU device ID for CUDA_VISIBLE_DEVICES (set before importing TensorFlow).",
    )
    return parser.parse_args()


def make_merged_output_model(model):
    """Merge multi-output Keras model heads into a single concatenated output tensor."""
    from tensorflow.keras.layers import Concatenate
    from tensorflow.keras.models import Model

    if isinstance(model.output, list):
        merged_output = Concatenate()(model.output)
        return Model(inputs=model.input, outputs=merged_output)
    return model


def dinuc_shuffle(seq):
    """Shuffle non-overlapping dinucleotide pairs of a DNA sequence."""
    pairs = [seq[i : i + 2] for i in range(0, len(seq) - 1, 2)]
    random.shuffle(pairs)
    shuffled = "".join(pairs)
    return shuffled[: len(seq)]


def decode_one_hot(x):
    """Decode a (L, 4) one-hot array back into a DNA string."""
    return "".join(ALPHABET[i] for i in np.argmax(x, axis=1))


def one_hot_encode_sequences(seqs, standardize=None):
    """One-hot encodes all the sequences."""
    one_hot_data = []
    for seq in seqs:
        seq_len = len(seq)
        if standardize is not None:
            seq_len = int(standardize)
        one_hot_seq = np.zeros((seq_len, len(ALPHABET)))
        seq_len = min(seq_len, len(seq))

        for b in range(len(ALPHABET)):
            index = [j for j in range(seq_len) if seq[j] == ALPHABET[b]]
            one_hot_seq[index, b] = 1
        one_hot_data.append(one_hot_seq)
    return np.array(one_hot_data)


def make_reference_set(X_input, n_refs=100):
    """Create a background reference set by dinucleotide-shuffling input sequences."""
    refs = []
    for i in range(min(n_refs, len(X_input))):
        decoded = decode_one_hot(X_input[i])
        shuffled = dinuc_shuffle(decoded)
        refs.append(one_hot_encode_sequences([shuffled])[0])
    return np.array(refs)


def compute_shap_values_batched(explainer, X_input, batch_size=100):
    """Compute SHAP values in batches."""
    all_shap = []
    for i in range(0, len(X_input), batch_size):
        batch = X_input[i : i + batch_size]
        shap_vals = explainer.shap_values(batch)
        all_shap.append(shap_vals)

    if isinstance(all_shap[0], np.ndarray):
        return np.concatenate(all_shap, axis=0)

    out = []
    for task in range(len(all_shap[0])):
        task_shap = np.concatenate([b[task] for b in all_shap], axis=0)
        out.append(task_shap)
    return out


def run_pipeline(
    dna_sequences,
    condition,
    keras_model,
    output_index,
    output_folder,
    n_refs=100,
    batch_size=100,
):
    """Run SHAP scoring for a condition and save one-hot and SHAP .npz files."""
    import shap

    print("Encoding sequences...")
    X_input = one_hot_encode_sequences(dna_sequences, SEQ_LENGTH)
    print(f"Input shape: {X_input.shape}")

    print("Generating background reference sequences...")
    X_ref = make_reference_set(X_input, n_refs=n_refs)

    print("Running SHAP DeepExplainer...")
    explainer = shap.DeepExplainer(keras_model, X_ref)
    shap_values = compute_shap_values_batched(explainer, X_input, batch_size=batch_size)

    # If multiple outputs, select just one
    if isinstance(shap_values, list):
        shap_values = shap_values[output_index]
    if shap_values.ndim == 4:
        shap_values = shap_values[..., output_index]

    print(f"SHAP shape: {shap_values.shape}")
    X_input = np.transpose(X_input, (0, 2, 1))
    shap_values = np.transpose(shap_values, (0, 2, 1))

    condition_dir = os.path.join(output_folder, f"{condition}_modisco_results")
    os.makedirs(condition_dir, exist_ok=True)

    ohe_path = os.path.join(condition_dir, f"{condition}_onehot.npz")
    np.savez_compressed(ohe_path, X_input)
    print(f"Saved one-hot encoded sequences to {ohe_path}")

    shap_path = os.path.join(condition_dir, f"{condition}_shap_scores.npz")
    np.savez_compressed(shap_path, shap_values)
    print(f"Saved SHAP values to {shap_path}")


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    random.seed(args.seed)

    os.makedirs(args.output_folder, exist_ok=True)
    os.makedirs(os.path.join(args.output_folder, "2iL_modisco_results"), exist_ok=True)
    os.makedirs(os.path.join(args.output_folder, "SL_modisco_results"), exist_ok=True)

    print("===================================================================")
    print("Calculating SHAP scores for TF-MoDISco motifs")
    print(f"Model path prefix: {args.model_path_prefix}")
    print(f"Output folder: {args.output_folder}")
    print(f"Peaks 2iL path: {args.peaks_2il_path}")
    print(f"Peaks SL path: {args.peaks_sl_path}")
    print("===================================================================")

    from keras.models import model_from_json

    with open(f"{args.model_path_prefix}.json", "r") as json_file:
        keras_model = model_from_json(json_file.read())
    keras_model.load_weights(f"{args.model_path_prefix}.h5")

    model_merged = make_merged_output_model(keras_model)

    peaks_2il = [str(record.seq.upper()) for record in SeqIO.parse(args.peaks_2il_path, "fasta")]
    peaks_sl = [str(record.seq.upper()) for record in SeqIO.parse(args.peaks_sl_path, "fasta")]

    print("Running pipeline for 2iL condition...")
    run_pipeline(
        peaks_2il,
        "2iL",
        model_merged,
        output_index=0,
        output_folder=args.output_folder,
        n_refs=args.n_refs,
        batch_size=args.batch_size,
    )

    print("Running pipeline for SL condition...")
    run_pipeline(
        peaks_sl,
        "SL",
        model_merged,
        output_index=1,
        output_folder=args.output_folder,
        n_refs=args.n_refs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()