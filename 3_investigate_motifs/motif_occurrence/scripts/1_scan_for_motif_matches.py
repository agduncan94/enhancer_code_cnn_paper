# ####################################################################################################################
# 1_scan_for_motif_matches.py
#
# Finds matches to motifs in peaks using lightmotif.
# Usage: python 1_scan_for_motif_matches.py <fasta_path> <motif_db_path> <output_name> <output_folder>
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import lightmotif
import pandas as pd
from Bio import SeqIO
from tqdm import tqdm

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

OUTPUT_COLUMNS = [
    "sequence_id",
    "motif_id",
    "strand",
    "start",
    "end",
    "score",
    "p_value",
    "matched_seq",
]


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Scan FASTA sequences for JASPAR motif matches using lightmotif."
    )
    parser.add_argument("fasta_file", help="Path to input FASTA file.")
    parser.add_argument("motif_file", help="Path to JASPAR motif database file.")
    parser.add_argument("output_name", help="Output filename (e.g., peaks_2il_motif_matches.tsv).")
    parser.add_argument("output_folder", help="Base output directory.")
    parser.add_argument(
        "--p-value",
        type=float,
        default=1e-5,
        help="P-value threshold for motif scanning (default: 1e-5).",
    )
    parser.add_argument(
        "--pseudocount",
        type=float,
        default=0.1,
        help="Pseudocount for PSSM normalization (default: 0.1).",
    )
    return parser.parse_args()


def scan_motifs_to_dataframe(
    fasta_path: str,
    motif_path: str,
    p_value: float = 1e-5,
    pseudocount: float = 0.1,
    output_path: str = "motif_matches.tsv",
) -> pd.DataFrame:
    """Scan FASTA sequences for JASPAR motifs and save matches to a file."""
    # 1. Pre-load and configure motifs
    motif_models = []
    for motif in lightmotif.load(motif_path, format="jaspar16"):
        pssm_fwd = motif.counts.normalize(pseudocount).log_odds()
        pssm_rev = pssm_fwd.reverse_complement()
        threshold = pssm_fwd.score(p_value)

        motif_models.append(
            {
                "motif_id": motif.name or getattr(motif, "matrix_id", "Unknown"),
                "motif_len": len(motif.counts),
                "pssm_fwd": pssm_fwd,
                "pssm_rev": pssm_rev,
                "threshold": threshold,
            }
        )

    print(f"[1_scan_for_motif_matches] Loaded {len(motif_models)} motifs from {motif_path}")

    # 2. Scan records and collect hit metadata
    fasta_records = list(SeqIO.parse(fasta_path, "fasta"))
    records = []
    for record in tqdm(fasta_records, desc="Scanning sequences", unit="sequence", total=len(fasta_records)):
        seq_str = str(record.seq).upper()
        striped_seq = lightmotif.stripe(seq_str)

        for m in motif_models:
            m_len = m["motif_len"]
            for strand, pssm in (("+", m["pssm_fwd"]), ("-", m["pssm_rev"])):
                for hit in lightmotif.scan(pssm, striped_seq, threshold=m["threshold"]):
                    start = hit.position
                    end = start + m_len
                    records.append(
                        {
                            "sequence_id": record.id,
                            "motif_id": m["motif_id"],
                            "strand": strand,
                            "start": start,
                            "end": end,
                            "score": round(hit.score, 4),
                            "p_value": float(f"{pssm.pvalue(hit.score):.4e}"),
                            "matched_seq": seq_str[start:end],
                        }
                    )

    # 3. Create DataFrame and export
    df = pd.DataFrame(records, columns=OUTPUT_COLUMNS)

    if output_path.endswith(".csv"):
        df.to_csv(output_path, index=False)
    elif output_path.endswith(".parquet"):
        df.to_parquet(output_path, index=False)
    else:
        df.to_csv(output_path, sep="\t", index=False)

    print(f"[1_scan_for_motif_matches] Saved {len(df):,} match(es) to {output_path}")
    return df


# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    args = parse_args()

    motif_match_folder = os.path.join(args.output_folder, "motif_matches")
    os.makedirs(motif_match_folder, exist_ok=True)
    output_file = os.path.join(motif_match_folder, args.output_name)

    scan_motifs_to_dataframe(
        fasta_path=args.fasta_file,
        motif_path=args.motif_file,
        p_value=args.p_value,
        pseudocount=args.pseudocount,
        output_path=output_file,
    )


if __name__ == "__main__":
    main()