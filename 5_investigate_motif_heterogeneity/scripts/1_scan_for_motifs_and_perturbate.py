# #########################################################################################################################
# 1_scan_for_motifs_and_perturbate.py
#
# Scan STARR-seq peaks for motifs and perturbate them with model.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os
import random

import lightmotif
import numpy as np
import pandas as pd
from Bio import SeqIO, motifs
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

ALPHABET = "ACGT"

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan STARR-seq peaks for motifs and predict perturbation effects."
    )
    parser.add_argument("model_path_prefix", help="Prefix for Keras model (.json and .h5).")
    parser.add_argument("fasta_file_path", help="Path to input peaks FASTA file.")
    parser.add_argument("output_folder", help="Base output directory.")
    parser.add_argument("important_motif_file", help="TSV of important motifs (motif_id, name, consensus).")
    parser.add_argument("motif_file", help="Path to JASPAR PFM file.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2048,
        help="Batch size for model inference (default: 2048).",
    )
    return parser.parse_args()


def get_max_score(pssm, striped_seq):
    """Return (max_score, max_score_loc, rel_score) for a PSSM on a striped sequence."""
    scores = np.array(pssm.calculate(striped_seq))
    if scores.size == 0:
        print("Warning: empty scores array for motif", flush=True)
        return 0.0, -1, 0.0

    scores = scores.flatten()
    max_score = float(np.max(scores))
    max_score_loc = int(np.argmax(scores))
    rel_score = float(max_score / pssm.max_score())
    return max_score, max_score_loc, rel_score


def reverse_complement(dna):
    """Performs reverse complement on the given DNA sequence."""
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    return "".join(complement[base] for base in dna[::-1])


def scan_sequences_for_motif_match(sequences, motif_pssm):
    """Scan sequences on both strands and return best (scores, locs, rel_scores)."""
    scores = []
    rel_scores = []
    locs = []
    for seq in sequences:
        seq = seq.upper()
        rev_comp_seq = reverse_complement(seq)

        striped_seq = lightmotif.stripe(seq)
        max_score, max_score_loc, rel_score = get_max_score(motif_pssm, striped_seq)

        striped_rev_comp_seq = lightmotif.stripe(rev_comp_seq)
        max_score_rev, max_score_loc_rev, rel_score_rev = get_max_score(
            motif_pssm, striped_rev_comp_seq
        )

        if max_score_rev > max_score:
            max_score = max_score_rev
            max_score_loc = len(seq) - max_score_loc_rev - len(motif_pssm)
            rel_score = rel_score_rev

        scores.append(max_score)
        locs.append(max_score_loc)
        rel_scores.append(rel_score)

        if max_score == 0:
            print("Warning: No match found for sequence:", seq)

    return scores, locs, rel_scores


def bp_motifs_to_lightmotif_matrix(motif_records, important_motif_ids):
    """Convert selected Biopython JASPAR motifs to lightmotif log-odds PSSMs."""
    motif_matrices = {}
    important_set = set(important_motif_ids)
    for motif in motif_records:
        if motif.matrix_id not in important_set:
            continue
        counts = {nuc: [int(x) for x in motif.counts[nuc]] for nuc in ALPHABET}
        motif_matrix = lightmotif.CountMatrix(counts)
        motif_matrices[motif.matrix_id] = motif_matrix.normalize(pseudocount=1).log_odds()

    print(len(motif_matrices), "important motifs loaded from JASPAR file.")
    return motif_matrices


def one_hot_encode(seqs, standardize=None):
    """One-hot encodes all the sequences using numpy and dictionary lookup."""
    seq_length = len(seqs[0]) if standardize is None else int(standardize)
    one_hot_data = np.zeros((len(seqs), seq_length, len(ALPHABET)), dtype=np.float32)
    nuc_to_idx = {nuc: idx for idx, nuc in enumerate(ALPHABET)}

    for i, seq in enumerate(seqs):
        for j in range(min(seq_length, len(seq))):
            if seq[j] in nuc_to_idx:
                one_hot_data[i, j, nuc_to_idx[seq[j]]] = 1

    return one_hot_data


def predict_activity(seqs, keras_model, batch_size=2048):
    """Predict 2iL and SL activities in a single pass without predict() loop memory leaks."""
    X = one_hot_encode(seqs)
    out_2il = []
    out_sl = []
    for start in range(0, len(X), batch_size):
        preds = keras_model(X[start : start + batch_size], training=False)
        out_2il.append(np.asarray(preds[0]).ravel())
        out_sl.append(np.asarray(preds[1]).ravel())
    return np.concatenate(out_2il), np.concatenate(out_sl)


def scramble_text(text, motif_length, position):
    """Randomly shuffle nucleotides within [position, position + motif_length)."""
    start = int(position)
    end = start + motif_length
    scrambled_part = list(text[start:end])
    random.shuffle(scrambled_part)
    return text[:start] + "".join(scrambled_part) + text[end:]


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    motif_match_dir = os.path.join(args.output_folder, "motif_matches")
    pert_dir = os.path.join(args.output_folder, "perturbations")
    os.makedirs(motif_match_dir, exist_ok=True)
    os.makedirs(pert_dir, exist_ok=True)

    motif_match_file = os.path.join(motif_match_dir, "motif_matches.tsv")
    motif_match_file_pos = os.path.join(motif_match_dir, "motif_match_positions.tsv")
    motif_rel_match_file = os.path.join(motif_match_dir, "motif_matches_relative.tsv")

    print("Loading FASTA file...")
    sequences = {
        record.id: str(record.seq).upper()
        for record in SeqIO.parse(args.fasta_file_path, "fasta")
    }
    sequences = {seq_id: seq for seq_id, seq in sequences.items() if "N" not in seq}

    important_motif_df = pd.read_csv(args.important_motif_file, sep="\t")
    important_motif_ids = important_motif_df["motif_id"].tolist()
    important_motif_ids_to_length = dict(
        zip(important_motif_df["motif_id"], important_motif_df["consensus"].apply(len))
    )

    print("Loading motif file...")
    with open(args.motif_file) as f:
        motif_records = motifs.parse(f, "jaspar")

    motif_pssms = bp_motifs_to_lightmotif_matrix(motif_records, important_motif_ids)
    motif_id_to_name = {
        motif.matrix_id: f"{motif.name}-{motif.matrix_id}" for motif in motif_records
    }

    if not os.path.exists(motif_match_file) or not os.path.exists(motif_match_file_pos):
        print(f"Scanning {len(sequences)} sequences for motif matches...")
        seq_ids = list(sequences.keys())
        seq_values = list(sequences.values())

        motif_scores = {}
        motif_positions = {}
        motif_rel_scores = {}
        for motif_id, motif_pssm in tqdm(
            motif_pssms.items(), desc="Scanning for motifs", unit="motif", total=len(motif_pssms)
        ):
            best_scores, best_locs, best_rel_scores = scan_sequences_for_motif_match(
                seq_values, motif_pssm
            )
            motif_scores[motif_id] = best_scores
            motif_positions[motif_id] = best_locs
            motif_rel_scores[motif_id] = best_rel_scores

        motif_score_df = pd.DataFrame(motif_scores)
        motif_score_df.insert(0, "sequence_id", seq_ids)

        motif_rel_score_df = pd.DataFrame(motif_rel_scores)
        motif_rel_score_df.insert(0, "sequence_id", seq_ids)

        motif_position_df = pd.DataFrame(motif_positions)
        motif_position_df.insert(0, "sequence_id", seq_ids)

        motif_score_df.to_csv(motif_match_file, sep="\t", index=False)
        motif_position_df.to_csv(motif_match_file_pos, sep="\t", index=False)
        motif_rel_score_df.to_csv(motif_rel_match_file, sep="\t", index=False)
    else:
        print("Motif match file already exists. Loading...")
        motif_position_df = pd.read_csv(motif_match_file_pos, sep="\t")

    fold_change_2il_sub_path = os.path.join(pert_dir, "fold_changes_2il_sub.tsv")
    fold_change_sl_sub_path = os.path.join(pert_dir, "fold_changes_sl_sub.tsv")

    if not os.path.exists(fold_change_2il_sub_path) or not os.path.exists(fold_change_sl_sub_path):
        import tensorflow as tf
        from keras.models import model_from_json

        tf.debugging.set_log_device_placement(False)

        print("Loading Keras model...")
        with open(f"{args.model_path_prefix}.json", "r") as json_file:
            keras_model = model_from_json(json_file.read())
        keras_model.load_weights(f"{args.model_path_prefix}.h5")

        seq_ids = list(sequences.keys())
        orig_2il, orig_sl = predict_activity(
            list(sequences.values()), keras_model, batch_size=args.batch_size
        )
        original_activities_2il = dict(zip(seq_ids, orig_2il.tolist()))
        original_activities_sl = dict(zip(seq_ids, orig_sl.tolist()))

        motif_names = list(motif_position_df.columns[1:])
        all_fold_changes_2il_sub = []
        all_fold_changes_sl_sub = []

        for _, row in tqdm(
            motif_position_df.iterrows(),
            total=motif_position_df.shape[0],
            desc="Perturbing sequences",
        ):
            seq_id = row["sequence_id"]
            orig_seq = sequences[seq_id]
            positions = row.iloc[1:]

            scrambled_sequences = [
                orig_seq
                if position == -1
                else scramble_text(
                    orig_seq, important_motif_ids_to_length[motif_names[i]], position
                )
                for i, position in enumerate(positions)
            ]

            scrambled_2il, scrambled_sl = predict_activity(
                scrambled_sequences, keras_model, batch_size=args.batch_size
            )

            all_fold_changes_2il_sub.append(
                (scrambled_2il - original_activities_2il[seq_id]).tolist()
            )
            all_fold_changes_sl_sub.append(
                (scrambled_sl - original_activities_sl[seq_id]).tolist()
            )

        clean_seq_ids = motif_position_df["sequence_id"].str.split("::").str[0]
        for fold_changes, out_path in (
            (all_fold_changes_2il_sub, fold_change_2il_sub_path),
            (all_fold_changes_sl_sub, fold_change_sl_sub_path),
        ):
            df = pd.DataFrame(fold_changes, columns=motif_names)
            df.insert(0, "sequence_id", clean_seq_ids)
            df.rename(columns=motif_id_to_name, inplace=True)
            df.to_csv(out_path, sep="\t", index=False)
    else:
        print("Fold change files already exist. Exiting...")


if __name__ == "__main__":
    main()