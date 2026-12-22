# ####################################################################################################################
# 1_identify_motif_interactions_with_checkpoint_multijob.py
#
# Multi-process CPU-optimized motif spacing/orientation interaction analysis with checkpointing.
# ####################################################################################################################

import argparse
import gc
import itertools
import json
import multiprocessing as mp
import os
import random

parser = argparse.ArgumentParser(
    description="Identify motif spacing and orientation interactions across motif pairs."
)
parser.add_argument("model_path_prefix", help="Prefix for Keras model (.json and .h5).")
parser.add_argument("num_sequences_per_motif", type=int, help="Background sequences per position.")
parser.add_argument("output_folder", help="Directory to write interaction data and figures.")
parser.add_argument("motif_db_path", help="TSV of important motifs (motif_id, name, consensus).")
parser.add_argument("--workers", type=int, default=32, help="Number of CPU worker processes (default: 32).")
parser.add_argument("--threads-per-worker", type=int, default=4, help="TF/OMP threads per worker (default: 4).")
parser.add_argument("--no-pair-plots", action="store_true", help="Skip generating per-pair SVG plots.")
_ARGS = parser.parse_args()

# Force CPU mode and set thread limits BEFORE importing TensorFlow / Keras / NumPy
NUM_WORKERS = _ARGS.workers
THREADS_PER_WORKER = _ARGS.threads_per_worker

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["OMP_NUM_THREADS"] = str(THREADS_PER_WORKER)
os.environ["MKL_NUM_THREADS"] = str(THREADS_PER_WORKER)
os.environ["TF_NUM_INTRAOP_THREADS"] = str(THREADS_PER_WORKER)
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from keras.models import model_from_json
from tqdm import tqdm

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

model_path_prefix = _ARGS.model_path_prefix
num_sequences_per_motif = _ARGS.num_sequences_per_motif
output_folder = _ARGS.output_folder
motif_db_path = _ARGS.motif_db_path

image_path = os.path.join(output_folder, "figures") + os.sep
data_path = os.path.join(output_folder, "data") + os.sep
combined_figure_path = os.path.join(image_path, "combined")

sequence_length = 700
alphabet = "ACGT"
max_pos = 150
step_size = 5
checkpoint_file = os.path.join(output_folder, "motif_interaction_checkpoint.json")
pair_orientation = [(0, 0), (0, 1), (1, 0), (1, 1)]

os.makedirs(output_folder, exist_ok=True)
os.makedirs(image_path, exist_ok=True)
os.makedirs(data_path, exist_ok=True)
os.makedirs(combined_figure_path, exist_ok=True)

# Precomputed ASCII -> one-hot lookup tables
_LUT = np.full(256, 4, dtype=np.uint8)
_LUT[ord("A")] = 0
_LUT[ord("C")] = 1
_LUT[ord("G")] = 2
_LUT[ord("T")] = 3
_EYE = np.eye(5, 4, dtype=np.float32)

_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
_NUC_ARRAY = np.array(["A", "T", "C", "G"])

# Worker-local globals (populated once per worker process)
_WORKER_MODEL = None
_WORKER_SEQ_DICT = None
_WORKER_NAME_DICT = None


# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def reverse_complement(dna):
    return "".join(_COMPLEMENT[base] for base in dna[::-1])


def one_hot_encode(seqs, standardize=None):
    n_seqs = len(seqs)
    seq_length = len(seqs[0]) if standardize is None else int(standardize)
    buf = np.frombuffer("".join(s[:seq_length] for s in seqs).encode("ascii"), dtype=np.uint8)
    idx = _LUT[buf].reshape(n_seqs, seq_length)
    return _EYE[idx]


def create_background_sequences_2(rng):
    rand_idx = rng.integers(0, 4, size=(num_sequences_per_motif, sequence_length))
    return ["".join(row) for row in _NUC_ARRAY[rand_idx]]


def insert_tfbs_into_sequence_at_pos(seq, consensus, pos):
    return seq[:pos] + consensus + seq[pos + len(consensus):]


def scramble_motif(seq, py_rng):
    shuffled_motif_list = list(seq)
    py_rng.shuffle(shuffled_motif_list)
    return "".join(shuffled_motif_list)


def _init_worker(model_prefix, seq_dict, name_dict):
    """Initializes TensorFlow and loads the Keras model once per worker process."""
    global _WORKER_MODEL, _WORKER_SEQ_DICT, _WORKER_NAME_DICT

    tf.config.threading.set_intra_op_parallelism_threads(THREADS_PER_WORKER)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    with open(model_prefix + ".json", "r") as f:
        _WORKER_MODEL = model_from_json(f.read())
    _WORKER_MODEL.load_weights(model_prefix + ".h5")

    _WORKER_SEQ_DICT = seq_dict
    _WORKER_NAME_DICT = name_dict


def _process_pair_chunk(indexed_pairs):
    """
    Evaluates a small batch of motif pairs inside a single worker process so
    `keras_model.predict()` runs over a CPU-cache-friendly batch without excessive RAM buildup.
    """
    pos_jumps = int(max_pos / step_size)
    n = num_sequences_per_motif
    seqs_per_orientation = 2 * n + 4 * n * pos_jumps
    seqs_per_pair = len(pair_orientation) * seqs_per_orientation

    all_seqs = []
    pair_records = []

    for pair_idx, (motif_a_id, motif_b_id) in indexed_pairs:
        # Deterministic per-pair RNG so results do not depend on worker scheduling
        np_rng = np.random.default_rng(42 + pair_idx)
        py_rng = random.Random(42 + pair_idx)

        motif_a_seq = _WORKER_SEQ_DICT[motif_a_id]
        motif_b_seq = _WORKER_SEQ_DICT[motif_b_id]
        motif_a_name = _WORKER_NAME_DICT[motif_a_id]
        motif_b_name = _WORKER_NAME_DICT[motif_b_id]

        orient_meta = []
        for ori_a, ori_b in pair_orientation:
            cons_a = reverse_complement(motif_a_seq) if ori_a == 1 else motif_a_seq
            cons_b = reverse_complement(motif_b_seq) if ori_b == 1 else motif_b_seq
            orient_meta.append((ori_a, ori_b, cons_a, cons_b))

            bg_seqs = create_background_sequences_2(np_rng)
            center_pos = int(sequence_length / 2 - len(cons_a) / 2)
            a_base = [insert_tfbs_into_sequence_at_pos(seq, cons_a, center_pos) for seq in bg_seqs]

            b_ls, ab_ls, b_ctrl_ls, ab_ctrl_ls = [], [], [], []
            for position in range(0, max_pos, step_size):
                motif_b_loc = int(sequence_length / 2 + len(cons_a) / 2) + position
                for seq, seq_a in zip(bg_seqs, a_base):
                    b_ls.append(insert_tfbs_into_sequence_at_pos(seq, cons_b, motif_b_loc))
                    ab_ls.append(insert_tfbs_into_sequence_at_pos(seq_a, cons_b, motif_b_loc))

                    scrambled = scramble_motif(cons_b, py_rng)
                    b_ctrl_ls.append(insert_tfbs_into_sequence_at_pos(seq, scrambled, motif_b_loc))
                    ab_ctrl_ls.append(insert_tfbs_into_sequence_at_pos(seq_a, scrambled, motif_b_loc))

            all_seqs.extend(bg_seqs)
            all_seqs.extend(a_base)
            all_seqs.extend(b_ls)
            all_seqs.extend(ab_ls)
            all_seqs.extend(b_ctrl_ls)
            all_seqs.extend(ab_ctrl_ls)

        pair_records.append((motif_a_id, motif_b_id, motif_a_name, motif_b_name, orient_meta))

    # Single batched CPU forward pass across all pairs in this chunk
    X = one_hot_encode(all_seqs)
    raw_preds = _WORKER_MODEL.predict(X, verbose=0, batch_size=1024)
    preds = (2.0 ** np.asarray(raw_preds[0])).ravel()

    coop_rows, ctrl_rows, norm_rows = [], [], []
    span = n * pos_jumps

    for p_i, (motif_a_id, motif_b_id, motif_a_name, motif_b_name, orient_meta) in enumerate(pair_records):
        pair_offset = p_i * seqs_per_pair
        for idx_ori, (ori_a, ori_b, cons_a, cons_b) in enumerate(orient_meta):
            base_offset = pair_offset + idx_ori * seqs_per_orientation
            b_pred = preds[base_offset : base_offset + n]
            a_pred = preds[base_offset + n : base_offset + 2 * n]

            offset = base_offset + 2 * n
            b_mat = preds[offset : offset + span].reshape(pos_jumps, n)
            ab_mat = preds[offset + span : offset + 2 * span].reshape(pos_jumps, n)
            b_ctrl_mat = preds[offset + 2 * span : offset + 3 * span].reshape(pos_jumps, n)
            ab_ctrl_mat = preds[offset + 3 * span : offset + 4 * span].reshape(pos_jumps, n)

            coop_mat = ab_mat / (a_pred[None, :] + b_mat - b_pred[None, :])
            coop_ctrl_mat = ab_ctrl_mat / (a_pred[None, :] + b_ctrl_mat - b_pred[None, :])

            real_vals = np.median(coop_mat, axis=1)
            ctrl_vals = np.median(coop_ctrl_mat, axis=1)
            norm_vals = real_vals / ctrl_vals

            meta = [
                motif_a_id, motif_b_id, motif_a_name, motif_b_name,
                ori_a, ori_b, cons_a, cons_b,
            ]
            coop_rows.append(meta + real_vals.tolist())
            ctrl_rows.append(meta + ctrl_vals.tolist())
            norm_rows.append(meta + norm_vals.tolist())

    del X, all_seqs, raw_preds, preds
    gc.collect()

    return len(indexed_pairs), coop_rows, ctrl_rows, norm_rows


# ====================================================================================================================
# Analysis & classification functions
# ====================================================================================================================

def _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, columns):
    if not coop_buffer:
        return
    for filepath, buf in [
        (data_path + "motif_per_residue.tsv", coop_buffer),
        (data_path + "motif_per_residue_ctrl.tsv", ctrl_buffer),
        (data_path + "motif_per_residue_normalized.tsv", norm_buffer),
    ]:
        file_exists = os.path.exists(filepath)
        pd.DataFrame(buf, columns=columns).to_csv(
            filepath,
            index=False,
            header=not file_exists,
            sep="\t",
            mode="a" if file_exists else "w",
        )
    coop_buffer.clear()
    ctrl_buffer.clear()
    norm_buffer.clear()


def run_interaction_experiment(
    motif_combination_list,
    motif_id_to_seq_dict,
    motif_id_to_name_dict,
    pairs_per_chunk=1,
    flush_chunks=25,
):
    """Distributes motif-pair spacing simulations across `NUM_WORKERS` CPU processes."""
    done_marker = data_path + "motif_interaction_analysis_complete.flag"

    if os.path.exists(done_marker) and not os.path.exists(checkpoint_file):
        print(f"Interaction experiment already completed ({done_marker} exists). Skipping to summary & plotting...")
        return

    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "r") as f:
            checkpoint_index = json.load(f).get("last_index", 0)
        print(f"Resuming from checkpoint index: {checkpoint_index}")
    else:
        checkpoint_index = 0

    total_pairs = len(motif_combination_list)
    print(
        f"[1_identify_motif_interactions] Pairs: {total_pairs} (remaining: {total_pairs - checkpoint_index}) | "
        f"Workers: {NUM_WORKERS} x {THREADS_PER_WORKER} threads | "
        f"Seqs/pos: {num_sequences_per_motif} | Max dist: {max_pos} bp (step {step_size} bp)"
    )

    if checkpoint_index < total_pairs:
        remaining = list(enumerate(motif_combination_list[checkpoint_index:], start=checkpoint_index))
        chunks = [remaining[i : i + pairs_per_chunk] for i in range(0, len(remaining), pairs_per_chunk)]

        meta_cols = [
            "motif_a_id", "motif_b_id", "motif_a_name", "motif_b_name",
            "motif_a_orientation", "motif_b_orientation", "consensus_a", "consensus_b",
        ]
        dist_cols = [f"{x * step_size}bp" for x in range(int(max_pos / step_size))]
        all_cols = meta_cols + dist_cols

        coop_buffer, ctrl_buffer, norm_buffer = [], [], []

        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=NUM_WORKERS,
            initializer=_init_worker,
            initargs=(model_path_prefix, motif_id_to_seq_dict, motif_id_to_name_dict),
            maxtasksperchild=15,
        ) as pool:
            pbar = tqdm(total=len(remaining), desc="Motif pairs", unit="pair")
            for chunk_idx, (n_done, c_rows, ctrl_rows, n_rows) in enumerate(
                pool.imap(_process_pair_chunk, chunks, chunksize=1), start=1
            ):
                coop_buffer.extend(c_rows)
                ctrl_buffer.extend(ctrl_rows)
                norm_buffer.extend(n_rows)
                checkpoint_index += n_done
                pbar.update(n_done)

                if chunk_idx % flush_chunks == 0:
                    _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, all_cols)
                    with open(checkpoint_file, "w") as f:
                        json.dump({"last_index": checkpoint_index}, f)

            pbar.close()

        _flush_buffers(coop_buffer, ctrl_buffer, norm_buffer, all_cols)
        with open(checkpoint_file, "w") as f:
            json.dump({"last_index": checkpoint_index}, f)

    if os.path.exists(checkpoint_file):
        os.remove(checkpoint_file)
    with open(done_marker, "w") as f:
        f.write("done\n")


def classify_interactions():
    """Loads per-residue TSVs, classifies interactions in vectorized NumPy, and writes summary TSV."""
    dedup_cols = [
        "motif_a_id", "motif_b_id", "motif_a_name", "motif_b_name",
        "motif_a_orientation", "motif_b_orientation", "consensus_a", "consensus_b",
    ]
    join_cols = [
        "motif_a_id", "motif_b_id", "motif_a_name", "motif_b_name",
        "motif_a_orientation", "motif_b_orientation",
    ]
    dist_cols = [f"{x * step_size}bp" for x in range(int(max_pos / step_size))]

    merged_df = pd.read_csv(data_path + "motif_per_residue.tsv", sep="\t").drop_duplicates(subset=dedup_cols)
    merged_ctrl_df = pd.read_csv(data_path + "motif_per_residue_ctrl.tsv", sep="\t").drop_duplicates(subset=dedup_cols)

    ctrl_matrix = merged_ctrl_df[dist_cols].to_numpy(dtype=np.float64)
    ctrl_log2_all = np.log2(ctrl_matrix)
    ctrl_max_idx = np.argmax(np.abs(ctrl_log2_all), axis=1)
    control_values = ctrl_log2_all[np.arange(len(ctrl_log2_all)), ctrl_max_idx]
    q2_5_ctrl = float(np.percentile(control_values, 2.5))
    q97_5_ctrl = float(np.percentile(control_values, 97.5))

    print(f"[1_identify_motif_interactions] Control log2 range (2.5–97.5%): {q2_5_ctrl:.4f} to {q97_5_ctrl:.4f}")

    paired = pd.merge(
        merged_df[join_cols + dist_cols],
        merged_ctrl_df[join_cols + dist_cols],
        on=join_cols,
        suffixes=("_real", "_ctrl"),
    )

    real_vals = paired[[f"{c}_real" for c in dist_cols]].to_numpy(dtype=np.float64)
    ctrl_vals = paired[[f"{c}_ctrl" for c in dist_cols]].to_numpy(dtype=np.float64)
    log2_fc = np.log2(real_vals) - np.log2(ctrl_vals)

    index_max = np.argmax(np.abs(log2_fc), axis=1)
    row_idx = np.arange(len(log2_fc))
    signed_abs_max_coop = log2_fc[row_idx, index_max]
    other_mean = (log2_fc.sum(axis=1) - signed_abs_max_coop) / (log2_fc.shape[1] - 1)

    outside_ctrl = (signed_abs_max_coop < q2_5_ctrl) | (signed_abs_max_coop > q97_5_ctrl)
    is_dist_indep = outside_ctrl & (
        np.abs(signed_abs_max_coop - other_mean) < (q97_5_ctrl - q2_5_ctrl) / 2.0
    )

    paired["Interaction_Type"] = np.where(
        ~outside_ctrl,
        "Additive",
        np.where(is_dist_indep, "Distance-Independent", "Distance-Dependent"),
    )
    paired["Directionality"] = np.where(
        signed_abs_max_coop > 0,
        "Positive",
        np.where(signed_abs_max_coop < 0, "Negative", "Neutral"),
    )

    summary_df = paired[join_cols + ["Interaction_Type", "Directionality"]]
    summary_path = data_path + "motif_interaction_summary_table_3_types.tsv"
    summary_df.to_csv(summary_path, sep="\t", index=False)

    total_interactions = len(summary_df)
    same_as_control_interactions = int((summary_df["Interaction_Type"] == "Additive").sum())
    dist_dep = int((summary_df["Interaction_Type"] == "Distance-Dependent").sum())
    dist_indep = int((summary_df["Interaction_Type"] == "Distance-Independent").sum())

    print(
        f"[1_identify_motif_interactions] Classified {total_interactions:,} interactions | "
        f"Additive: {same_as_control_interactions:,} ({(same_as_control_interactions/total_interactions)*100:.2f}%) | "
        f"Dist-dep: {dist_dep:,} ({(dist_dep/total_interactions)*100:.2f}%) | "
        f"Dist-indep: {dist_indep:,} ({(dist_indep/total_interactions)*100:.2f}%)"
    )

    return merged_df, merged_ctrl_df, summary_df


# ====================================================================================================================
# Plotting functions
# ====================================================================================================================

def plot_combined_cooperativity(pair_df, pair_ctrl_df):
    x_values = [x * step_size for x in range(int(max_pos / step_size))]
    bp_cols = [f"{x}bp" for x in x_values]

    first_row = pair_df.iloc[0]
    motif_a_id = first_row["motif_a_id"]
    motif_b_id = first_row["motif_b_id"]
    motif_a_name = first_row["motif_a_name"]
    motif_b_name = first_row["motif_b_name"]

    real_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_df.iterrows()
    }
    ctrl_rows = {
        (int(row.motif_a_orientation), int(row.motif_b_orientation)): row[bp_cols].astype(float).values
        for _, row in pair_ctrl_df.iterrows()
    }

    orientations = [(0, 0), (0, 1), (1, 0), (1, 1)]
    log2_curves = {
        ori: np.log2(real_rows[ori] / ctrl_rows[ori])
        for ori in orientations
        if ori in real_rows and ori in ctrl_rows
    }

    with plt.rc_context({"font.size": 12, "figure.constrained_layout.use": True}):
        fig, ax = plt.subplots(figsize=(5, 4))
        for ori in orientations:
            if ori in log2_curves:
                ax.plot(x_values, log2_curves[ori], linewidth=1.3, label=f"{ori[0]}-{ori[1]}")

        ax.set_xlabel("Distance (bp)")
        ax.set_xlim(-2, 150)
        ax.set_xticks(range(0, 151, 25))
        ax.axhline(y=0, color="grey", linestyle="--", linewidth=1.0)
        ax.set_ylabel("Predicted Cooperativity \n(Log2 real/control)")
        ax.set_title(f"{motif_a_name} and {motif_b_name}")
        ax.legend(title="Orientations", loc="upper right")

        if log2_curves:
            all_vals = np.concatenate(list(log2_curves.values()))
            if all_vals.min() > -0.1 and all_vals.max() < 0.1:
                ax.set_ylim(-0.1, 0.1)

        out_file = os.path.join(
            combined_figure_path,
            f"{motif_a_name}_{motif_a_id}_{motif_b_name}_{motif_b_id}_orientation_comparison.svg",
        )
        fig.savefig(out_file, dpi=300, format="svg", bbox_inches="tight")
        plt.close(fig)


def plot_summary_barplots(summary_df):
    category_order = ["Additive", "Distance-Dependent", "Distance-Independent"]
    display_labels = ["Additive", "Distance\nDependent", "Distance\nIndependent"]

    set2_colors = sns.color_palette("Set2", n_colors=3)
    type_palette = dict(zip(category_order, set2_colors))

    interaction_counts = (
        summary_df["Interaction_Type"]
        .value_counts()
        .reindex(category_order, fill_value=0)
    )

    pub_rc = {
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.title_fontsize": 14,
    }
    with plt.rc_context(pub_rc):
        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        sns.barplot(
            x=interaction_counts.index,
            y=interaction_counts.values,
            hue=interaction_counts.index,
            palette=type_palette,
            edgecolor="none",
            legend=False,
            ax=ax,
        )
        total_interactions = interaction_counts.sum()
        ax.set_title("TF Pair Interaction Types (n={:,})".format(total_interactions))
        ax.set_xlabel("Interaction Type")
        ax.set_ylabel("Count")
        ax.set_xticks(range(len(category_order)))
        ax.set_xticklabels(display_labels)
        fig.savefig(
            image_path + "interaction_type_counts_3_types.svg",
            dpi=300,
            format="svg",
            bbox_inches="tight",
        )
        plt.close(fig)

        interaction_directionality_counts = (
            summary_df.groupby(["Interaction_Type", "Directionality"])
            .size()
            .unstack(fill_value=0)
            .reindex(category_order, fill_value=0)
        )
        interaction_directionality_proportions = interaction_directionality_counts.div(
            interaction_directionality_counts.sum(axis=1), axis=0
        )

        fig, ax = plt.subplots(figsize=(6.5, 5.0))
        interaction_directionality_proportions.plot(
            kind="bar",
            stacked=False,
            color=["lightcoral", "lightblue", "lightgreen"],
            ax=ax,
        )
        ax.set_xlabel("Cooperativity Type")
        ax.set_ylabel("Proportion")
        ax.set_xticklabels(display_labels, rotation=0)
        ax.legend(title="Directionality")
        fig.savefig(
            image_path + "interaction_type_directionality_proportions_3_types.svg",
            dpi=300,
            format="svg",
            bbox_inches="tight",
        )
        plt.close(fig)


def generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=True):
    print("Generating summary barplots...")
    plot_summary_barplots(summary_df)

    if plot_per_pair:
        print("Generating combined spacing plots from saved data...")
        grouped_real = dict(tuple(merged_df.groupby(["motif_a_id", "motif_b_id"])))
        grouped_ctrl = dict(tuple(merged_ctrl_df.groupby(["motif_a_id", "motif_b_id"])))
        for pair_key, pair_df in tqdm(
            grouped_real.items(), total=len(grouped_real), desc="Combined orientation plots"
        ):
            if pair_key in grouped_ctrl:
                plot_combined_cooperativity(pair_df, grouped_ctrl[pair_key])


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    motif_df = pd.read_csv(motif_db_path, sep="\t")
    print(f"[1_identify_motif_interactions] Loaded {len(motif_df)} motifs from {motif_db_path}")

    motif_id_to_seq_dict = dict(zip(motif_df.motif_id, motif_df.consensus.str.upper()))
    motif_id_to_name_dict = dict(zip(motif_df.motif_id, motif_df.name.str.replace("::", "_", regex=False)))
    motif_list = motif_df["motif_id"].tolist()
    motif_combination_list = list(itertools.combinations(motif_list, 2))

    # 1. Run interaction predictions across CPU workers with worker recycling
    run_interaction_experiment(
        motif_combination_list,
        motif_id_to_seq_dict,
        motif_id_to_name_dict,
        pairs_per_chunk=1,
        flush_chunks=25,
    )

    # 2. Classify interactions and write summary table
    merged_df, merged_ctrl_df, summary_df = classify_interactions()

    # 3. Generate all plots from the saved TSV tables
    generate_all_plots(merged_df, merged_ctrl_df, summary_df, plot_per_pair=not _ARGS.no_pair_plots)


if __name__ == "__main__":
    main()