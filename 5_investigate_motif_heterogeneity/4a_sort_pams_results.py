# #########################################################################################################################
# 4a_sort_pams_results.py
#
# Sorts the PAMS results to match the row and column order of the clustered perturbation CDT file and saves as TSV.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import pandas as pd

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Sort PAMS results to match the row and column order of a clustered perturbation CDT file."
    )
    parser.add_argument(
        "clustered_perturbation_file",
        help="Path to clustered perturbation .cdt file.",
    )
    parser.add_argument("pams_file", help="Path to raw pams_results.tsv file.")
    parser.add_argument("output_folder", help="Directory to write pams_results_sorted.tsv.")
    return parser.parse_args()


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()
    os.makedirs(args.output_folder, exist_ok=True)

    pams_df = pd.read_csv(args.pams_file, sep="\t")
    pams_df.rename(columns={pams_df.columns[0]: "sequence_id"}, inplace=True)
    pams_df["sequence_id"] = pams_df["sequence_id"].astype(str).str.replace(".fa", "", regex=False)

    raw_cdt_df = pd.read_csv(args.clustered_perturbation_file, sep="\t", dtype=str, low_memory=False)
    if "GID" in raw_cdt_df.columns:
        clustered_perturbation_df = raw_cdt_df[~raw_cdt_df["GID"].isin(["AID", "EWEIGHT"])].copy()
    else:
        clustered_perturbation_df = raw_cdt_df.copy()

    # Reorder rows to match the clustered perturbation file
    clustered_seq_ids = clustered_perturbation_df["sequence_id"].astype(str)
    pams_df = pams_df.set_index("sequence_id").loc[clustered_seq_ids].reset_index()

    # Match motif column naming convention (underscores -> dashes) and order
    pams_df.columns = [col.replace("_", "-") for col in pams_df.columns]
    pams_df.rename(columns={"sequence-id": "sequence_id"}, inplace=True)

    row_meta_cols = {"GID", "sequence_id", "NAME", "GWEIGHT"}
    ordered_columns = [col for col in clustered_perturbation_df.columns if col not in row_meta_cols]
    pams_df = pams_df[["sequence_id"] + ordered_columns]

    output_tsv = os.path.join(args.output_folder, "pams_results_sorted.tsv")
    pams_df.to_csv(output_tsv, index=False, sep="\t")
    print(f"Saved sorted PAMS results to {output_tsv}")


if __name__ == "__main__":
    main()
