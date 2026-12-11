# ####################################################################################################################
# scan_peaks_for_matches.py
#
# Finds matches to motifs in peaks using lightmotif
# Usage: python scan_peaks_for_matches.py <fasta_path> <motif_db_path> <output_folder>
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import lightmotif
import pandas as pd
from Bio import SeqIO
from tqdm import tqdm
import sys
import os

# ====================================================================================================================
# Helper functions
# ====================================================================================================================

def scan_motifs_to_dataframe(
    fasta_path: str,
    motif_path: str,
    p_value: float = 1e-4,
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

    print(f"Loaded {len(motif_models)} motifs from {motif_path}")

    # 2. Scan records and collect hit metadata
    fasta_records = list(SeqIO.parse(fasta_path, "fasta"))
    records = []
    for record in tqdm(fasta_records, desc="Scanning sequences", unit="sequence", total=len(fasta_records)):
        seq_str = str(record.seq).upper()
        striped_seq = lightmotif.stripe(seq_str)

        for m in motif_models:
            m_len = m["motif_len"]

            # Forward strand (+)
            for hit in lightmotif.scan(
                m["pssm_fwd"], striped_seq, threshold=m["threshold"]
            ):
                start = hit.position
                end = start + m_len
                records.append(
                    {
                        "sequence_id": record.id,
                        "motif_id": m["motif_id"],
                        "strand": "+",
                        "start": start,
                        "end": end,
                        "score": round(hit.score, 4),
                        "p_value": float(f"{m['pssm_fwd'].pvalue(hit.score):.4e}"),
                        "matched_seq": seq_str[start:end],
                    }
                )

            # Reverse complement strand (-)
            for hit in lightmotif.scan(
                m["pssm_rev"], striped_seq, threshold=m["threshold"]
            ):
                start = hit.position
                end = start + m_len
                records.append(
                    {
                        "sequence_id": record.id,
                        "motif_id": m["motif_id"],
                        "strand": "-",
                        "start": start,
                        "end": end,
                        "score": round(hit.score, 4),
                        "p_value": float(f"{m['pssm_rev'].pvalue(hit.score):.4e}"),
                        "matched_seq": seq_str[start:end],
                    }
                )

    # 3. Create DataFrame and export
    df = pd.DataFrame(records)

    if output_path.endswith(".csv"):
        df.to_csv(output_path, index=False)
    elif output_path.endswith(".parquet"):
        df.to_parquet(output_path, index=False)
    else:  # Default to TSV/tab-delimited
        df.to_csv(output_path, sep="\t", index=False)

    print(f"Saved {len(df):,} match(es) to {output_path}")
    return df

# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
    FASTA_FILE = sys.argv[1]
    MOTIF_FILE = sys.argv[2]
    OUTPUT_NAME = sys.argv[3]
    OUTPUT_FOLDER = sys.argv[4]

    # Get output name based on FASTA file name
    fasta_basename = os.path.basename(FASTA_FILE)

    # Make sure output folder exists
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Define the full output path
    motif_match_folder = os.path.join(OUTPUT_FOLDER, "motif_matches")
    os.makedirs(motif_match_folder, exist_ok=True)
    
    OUTPUT_FILE = os.path.join(motif_match_folder, OUTPUT_NAME)

    scan_motifs_to_dataframe(
        fasta_path=FASTA_FILE,
        motif_path=MOTIF_FILE,
        p_value=1e-5,
        output_path=OUTPUT_FILE,
    )

if __name__ == "__main__":
    main()