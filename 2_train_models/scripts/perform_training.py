# Train model using the STARR-seq data

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import random

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train a DeepSTARR model on STARR-seq data.")
    parser.add_argument("model_type", help="Model architecture name (e.g., deepstarr).")
    parser.add_argument("replicate", help="Replicate identifier (e.g., 1..5).")
    parser.add_argument("input_dir", help="Directory containing Sequences_*_with_seqs.tsv files.")
    parser.add_argument("output_dir", help="Directory to save trained model weights and plots.")
    parser.add_argument("sequence_length", type=int, help="Input DNA sequence length.")
    parser.add_argument(
        "--gpu",
        default=None,
        help="Optional GPU device ID for CUDA_VISIBLE_DEVICES (set before importing TensorFlow).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed (defaults to 42 + replicate if integer, else 42).",
    )
    return parser.parse_args()


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    args = parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    if args.seed is not None:
        seed = args.seed
    else:
        try:
            seed = 42 + int(args.replicate)
        except ValueError:
            seed = 42

    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        pass

    import models

    print(
        f"[perform_training] Model: {args.model_type} | Replicate: {args.replicate} "
        f"| Seed: {seed} | Seq length: {args.sequence_length} bp"
    )

    if args.model_type == "deepstarr":
        models.train_deepstarr(
            args.replicate,
            args.input_dir,
            args.output_dir,
            args.sequence_length,
            args.model_type,
        )
    else:
        print(f"Model type {args.model_type} not recognized.")

if __name__ == "__main__":
    main()
