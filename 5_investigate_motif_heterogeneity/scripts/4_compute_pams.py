# #########################################################################################################################
# compute_pams.py
#
# Compute Phylogenetic Average Motif Scores (PAMS) for a set of sequences and homologs using lightmotif only.
# Usage: python 4_compute_pams.py <fasta_folder> <output_folder> <motif_path> <important_motifs_path>
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import multiprocessing as mp
import os
import sys

import lightmotif
import numpy as np
import pandas as pd
from Bio import SeqIO
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

fasta_folder = sys.argv[1]
output_folder = sys.argv[2]
motif_path = sys.argv[3]
important_motifs_path = sys.argv[4]

# Parameters
NUM_SCRAMBLED_SCANNERS = 100
PSEUDOCOUNT = 0.1
ALPHABET = ["A", "C", "G", "T"]
MIN_CPUS = 84
MIN_HOMOLOGS = 4
SEED = 42

n_cpu = max(1, min(MIN_CPUS, mp.cpu_count() - 1))

# Create output folders if they don't exist
os.makedirs(output_folder, exist_ok=True)
pams_folder = os.path.join(output_folder, "pams")
os.makedirs(pams_folder, exist_ok=True)

# Worker-shared state
shared_motif_names = None
shared_motif_lengths = None
shared_real_pssms = None
shared_scrambled_pssms_dict = None


# ====================================================================================================================
# Functions
# ====================================================================================================================

def init_worker(motif_names, motif_lengths, real_pssms, scrambled_pssms_dict):
    global shared_motif_names
    global shared_motif_lengths
    global shared_real_pssms
    global shared_scrambled_pssms_dict
    shared_motif_names = motif_names
    shared_motif_lengths = motif_lengths
    shared_real_pssms = real_pssms
    shared_scrambled_pssms_dict = scrambled_pssms_dict


def get_max_score(motif_name, pssm_pair, striped_seq):
    """Returns the maximum log-odds score across forward and reverse-complement strands."""
    pssm_fwd, pssm_rev = pssm_pair
    scores_fwd = np.asarray(pssm_fwd.calculate(striped_seq))
    scores_rev = np.asarray(pssm_rev.calculate(striped_seq))

    if scores_fwd.size == 0 and scores_rev.size == 0:
        print(f"Warning: empty scores array for motif {motif_name}", flush=True)
        return 0.0

    max_fwd = float(np.max(scores_fwd)) if scores_fwd.size > 0 else -np.inf
    max_rev = float(np.max(scores_rev)) if scores_rev.size > 0 else -np.inf
    return max(max_fwd, max_rev)


def shuffle_count_matrix(counts_arr, rng, pseudocount=0.1):
    """Permutes motif positions (columns) of an (L, 4) count matrix and returns (pssm_fwd, pssm_rev)."""
    perm = rng.permutation(counts_arr.shape[0])
    shuffled = counts_arr[perm, :]
    motif_dict = {base: shuffled[:, i].tolist() for i, base in enumerate(ALPHABET)}
    cm = lightmotif.CountMatrix(motif_dict)
    pssm_fwd = cm.normalize(pseudocount).log_odds()
    pssm_rev = pssm_fwd.reverse_complement()
    return (pssm_fwd, pssm_rev)


def prepare_motifs(motif_path, important_motifs_path, n_shuffles=100, pseudocount=0.1, seed=42):
    """Loads important motifs with lightmotif and builds real and position-shuffled PSSMs."""
    imp_df = pd.read_csv(important_motifs_path, sep="\t")
    important_motifs = set(imp_df["motif_id"].astype(str).tolist())
    # Sample motifs
    # important_motifs = set(list(important_motifs)[:5])
    important_motifs_dict = imp_df.set_index("motif_id")["name"].to_dict()

    lm_motifs = list(lightmotif.load(motif_path, format="jaspar16"))
    rng = np.random.default_rng(seed)

    real_pssms = []
    scrambled_pssms_dict = {}
    motif_names = []
    motif_lengths = []

    for lm in tqdm(lm_motifs, desc="Preparing motifs", unit="motif", total=len(lm_motifs)):
        raw_id = lm.name or getattr(lm, "matrix_id", "Unknown")

        # Only keep motifs in the important motifs list
        if raw_id not in important_motifs:
            continue

        display_name = f"{important_motifs_dict[raw_id]}_{raw_id}"
        motif_names.append(display_name)
        motif_lengths.append(len(lm.counts))

        # Real PSSM (forward & reverse complement)
        pssm_fwd = lm.counts.normalize(pseudocount).log_odds()
        pssm_rev = pssm_fwd.reverse_complement()
        real_pssms.append((pssm_fwd, pssm_rev))

        # Extract integer count matrix of shape (L, 4) in A, C, G, T order
        counts_arr = np.asarray(lm.counts, dtype=int)
        if counts_arr.shape[1] != 4 and counts_arr.shape[0] == 4:
            counts_arr = counts_arr.T

        shuffled_list = [
            shuffle_count_matrix(counts_arr, rng, pseudocount=pseudocount)
            for _ in range(n_shuffles)
        ]
        scrambled_pssms_dict[display_name] = shuffled_list

    print(f"[4_compute_pams] Prepared {len(motif_names)} important motifs from {motif_path} (seed={seed})")
    return motif_names, motif_lengths, real_pssms, scrambled_pssms_dict


def scan_sequence_set(sequences, scrambled=False, index=None):
    """Scans a list of unaligned homolog sequences against either real or scrambled PSSMs."""
    striped_sequences = [lightmotif.stripe(seq) for seq in sequences]
    n_motifs = len(shared_motif_names)
    scores = np.zeros((len(striped_sequences), n_motifs), dtype=np.float64)

    for n, striped_seq in enumerate(striped_sequences):
        seq_len = len(sequences[n])
        for i, name in enumerate(shared_motif_names):
            if seq_len < shared_motif_lengths[i]:
                scores[n, i] = 0.0
                continue
            pssm_pair = (
                shared_real_pssms[i]
                if not scrambled
                else shared_scrambled_pssms_dict[name][index]
            )
            scores[n, i] = get_max_score(name, pssm_pair, striped_seq)

    return scores


def process_enhancer_set(file_tuple, pool, n_motifs):
    """Computes PAMS z-scores for a single enhancer MSA file."""
    alignment = SeqIO.parse(file_tuple[1], "fasta")
    seq_records = []
    for record in alignment:
        seq_str = str(record.seq).replace("-", "").upper()
        if "N" in seq_str or len(seq_str) == 0:
            continue
        seq_records.append(seq_str)

    if len(seq_records) < MIN_HOMOLOGS:
        return [np.nan] * n_motifs

    # Real motif scores across homologs
    motif_scores = scan_sequence_set(seq_records, scrambled=False)
    avg_motif_scores = np.mean(motif_scores, axis=0)

    # Scrambled motif scores across homologs (parallelized over NUM_SCRAMBLED_SCANNERS)
    scrambled_scores = pool.starmap(
        scan_sequence_set,
        [(seq_records, True, i) for i in range(NUM_SCRAMBLED_SCANNERS)],
    )
    scrambled_scores = np.asarray(scrambled_scores)  # (NUM_SCRAMBLED_SCANNERS, n_seqs, n_motifs)

    avg_scrambled_scores = np.mean(scrambled_scores, axis=1)
    scrambled_means = np.mean(avg_scrambled_scores, axis=0)
    scrambled_stds = np.std(avg_scrambled_scores, axis=0)

    z_scores = (avg_motif_scores - scrambled_means) / (scrambled_stds + 1e-6)
    return z_scores.tolist()


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    sequence_files = sorted(
        (file, os.path.join(fasta_folder, file))
        for file in os.listdir(fasta_folder)
        if file.endswith(".fa")
    )
    print(f"[4_compute_pams] Found {len(sequence_files)} sequence files to process (cpus={n_cpu}).")

    motif_names, motif_lengths, real_pssms, scrambled_pssms_dict = prepare_motifs(
        motif_path,
        important_motifs_path,
        n_shuffles=NUM_SCRAMBLED_SCANNERS,
        pseudocount=PSEUDOCOUNT,
        seed=SEED,
    )

    # Initialize globals in main process (for real motif scan) and worker processes (for scrambled scans)
    init_worker(motif_names, motif_lengths, real_pssms, scrambled_pssms_dict)

    results = []
    with mp.Pool(
        processes=n_cpu,
        initializer=init_worker,
        initargs=(motif_names, motif_lengths, real_pssms, scrambled_pssms_dict),
    ) as pool:
        for file_tuple in tqdm(sequence_files, desc="Processing sequence files"):
            results.append(process_enhancer_set(file_tuple, pool, len(motif_names)))

    results_df = pd.DataFrame(
        results,
        columns=motif_names,
        index=[file_tuple[0] for file_tuple in sequence_files],
    )
    out_path = os.path.join(pams_folder, "pams_results.tsv")
    results_df.to_csv(out_path, sep="\t")
    print(f"[4_compute_pams] Saved PAMS results to {out_path}")


if __name__ == "__main__":
    main()