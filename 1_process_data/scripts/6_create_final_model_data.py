import argparse
import os

from Bio import SeqIO
import pandas as pd

"""Create final model data by attaching DNA sequences from FASTA files to Train/Validation/Test activity tables."""

def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Attach DNA sequences from FASTA to Train/Validation/Test activity tables."
    )
    parser.add_argument("directory", help="Directory containing Sequences_*.txt and Sequences_*.fa files.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for final TSVs (defaults to directory).",
    )
    parser.add_argument(
        "--rc",
        action="store_true",
        help="Also append reverse-complement sequences to the Train split.",
    )
    return parser.parse_args()


def reverse_complement(seq):
    """Return the reverse complement of a DNA sequence."""
    complement = {"A": "T", "T": "A", "C": "G", "G": "C"}
    return "".join(complement[base] for base in reversed(seq))


def attach_sequences(tsv_file, fasta_file, out_file, rc=False):
    """Map FASTA sequences onto a region activity TSV, drop N-containing rows, and save."""
    df = pd.read_csv(tsv_file, sep="\t")
    sequences = {
        record.id: str(record.seq).upper()
        for record in SeqIO.parse(fasta_file, "fasta")
    }

    df["sequence"] = df["name"].map(sequences)
    df = df.dropna(subset=["sequence"])
    df = df[~df["sequence"].str.contains("N", na=False)]

    if rc:
        df_rc = df.copy()
        df_rc["sequence"] = df_rc["sequence"].apply(reverse_complement)
        df_rc["name"] = df_rc["name"] + "_rc"
        df = pd.concat([df, df_rc], ignore_index=True)

    df.to_csv(out_file, sep="\t", index=False)
    print(f"[6_create_final_model_data] Saved {len(df):,} sequences to {out_file}")


def main():
    args = parse_args()
    out_dir = args.out_dir or args.directory
    os.makedirs(out_dir, exist_ok=True)

    for split in ("Train", "Validation", "Test"):
        print(f"[6_create_final_model_data] Processing {split} data...")
        attach_sequences(
            tsv_file=os.path.join(args.directory, f"Sequences_{split}.txt"),
            fasta_file=os.path.join(args.directory, f"Sequences_{split}.fa"),
            out_file=os.path.join(out_dir, f"Sequences_{split}_with_seqs.tsv"),
            rc=(args.rc and split == "Train"),
        )

        if split == "Validation":
            attach_sequences(
                tsv_file=os.path.join(args.directory, "Sequences_Validation_peaks_only.txt"),
                fasta_file=os.path.join(args.directory, "Sequences_Validation_peaks_only.fa"),
                out_file=os.path.join(out_dir, "Sequences_Validation_peaks_only.tsv"),
                rc=False,
            )

        if split == "Test":
            attach_sequences(
                tsv_file=os.path.join(args.directory, "Sequences_Test_peaks_only.txt"),
                fasta_file=os.path.join(args.directory, "Sequences_Test_peaks_only.fa"),
                out_file=os.path.join(out_dir, "Sequences_Test_peaks_only.tsv"),
                rc=False,
            )


if __name__ == "__main__":
    main()
