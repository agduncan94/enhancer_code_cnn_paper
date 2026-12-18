# #########################################################################################################################
# 2_get_overlap_with_tfs.py
#
# Determines overlap between ChIP-seq peaks and STARR-seq peaks.
# #########################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import os

import pandas as pd
import pybedtools
from tqdm import tqdm

# ====================================================================================================================
# Helper functions
# ====================================================================================================================


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Determine binary overlap between ChIP-seq peaks and STARR-seq peaks."
    )
    parser.add_argument("bed_file_path", help="Path to STARR-seq peaks BED/narrowPeak file.")
    parser.add_argument("chip_folder", help="Directory containing ChIP-seq .bed files.")
    parser.add_argument(
        "clustered_perturbation_file",
        help="Clustered perturbation .cdt file used to order rows by sequence_id.",
    )
    parser.add_argument("output_folder", help="Base output directory.")
    return parser.parse_args()


# ====================================================================================================================
# Main code
# ====================================================================================================================


def main():
    args = parse_args()

    overlap_folder = os.path.join(args.output_folder, "overlap_with_chipseq")
    os.makedirs(overlap_folder, exist_ok=True)

    starr_bed = pybedtools.BedTool(args.bed_file_path)
    starr_names = starr_bed.to_dataframe(usecols=[3], names=["name"])["name"]

    chip_files = sorted(f for f in os.listdir(args.chip_folder) if f.endswith(".bed"))

    overlap_data = {"sequence_id": starr_names}
    for chip_file in tqdm(chip_files, desc="Processing ChIP-seq files"):
        chip_bed = pybedtools.BedTool(os.path.join(args.chip_folder, chip_file))
        overlaps = starr_bed.intersect(chip_bed, u=True)
        overlap_ids = {feature.name for feature in overlaps}

        col_name = chip_file.split(".")[0]
        overlap_data[col_name] = starr_names.isin(overlap_ids).astype(int)

    overlap_table = pd.DataFrame(overlap_data)

    clustered_perturbation_df = pd.read_csv(
        args.clustered_perturbation_file, sep="\t", low_memory=False
    )
    if "GID" in clustered_perturbation_df.columns:
        clustered_perturbation_df = clustered_perturbation_df[
            ~clustered_perturbation_df["GID"].astype(str).str.strip().isin(["AID", "EWEIGHT"])
        ]

    overlap_table = (
        overlap_table.set_index("sequence_id")
        .loc[clustered_perturbation_df["sequence_id"].astype(str)]
        .reset_index()
    )

    output_file = os.path.join(overlap_folder, "starr_chipseq_overlap_table.tsv")
    overlap_table.to_csv(output_file, index=False, sep="\t")
    print(f"Saved ChIP-seq overlap table to {output_file}")


if __name__ == "__main__":
    main()
