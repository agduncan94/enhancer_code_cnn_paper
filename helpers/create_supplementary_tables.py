#!/usr/bin/env python3
"""
create_supplementary_tables.py

Builds a multi-sheet Excel workbook for supplementary tables with a Table of Contents (TOC)
on the first sheet and one sheet per table.

Requirements:
    pip install pandas openpyxl
"""

import argparse
import os
import pandas as pd


# Map table number -> (TOC description, path to input TSV/CSV/BED file)
SUPPLEMENTARY_TABLES = {
    1: ("STARR-seq 2iL Peaks", "../input/2il/peaks/starr.seq.mesc.2il.mm10_peaks.narrowPeak"),
    2: ("STARR-seq SL Peaks", "../input/sl/peaks/starr.seq.mesc.sl.mm10_peaks.narrowPeak"),
    3: ("Model Performance Metrics", "../2_train_models/output/model_correlation.tsv"),
    4: ("Global Importance Analysis", "../3_investigate_motifs/GIA/output/motif_effect_size.tsv"),
    5: ("Motif Occurrence", "../3_investigate_motifs/motif_occurrence/output/motif_occurrence/peaks_2il_motif_occurrence.tsv"),
    6: ("TF-MoDISco Results", "../3_investigate_motifs/tf_modisco/output/2iL_modisco_results/2il_modisco_patterns.tsv"),
    7: ("Distance Profiles", "../4_investigate_motif_interactions/output/data/motif_per_residue_normalized.tsv"),
    8: ("Distance Classes", "../4_investigate_motif_interactions/output/data/motif_interaction_summary_table_3_types.tsv"),
    9: ("Motif Orientation Class Summary", "../4_investigate_motif_interactions/output/data/orientation_summary/orientation_class_summary.tsv"),
    10: ("Enhancer Perturbation", "../5_investigate_motif_heterogeneity/output/perturbations/fold_changes_2il_sub_ma_cam_g1_e1.cdt"),
    11: ("Luciferase Assay", "../5_investigate_motif_heterogeneity/output/luciferase/luciferase_ttest_results.tsv"),
    12: ("Enhancer Clusters ChIP-seq Overlap", "../5_investigate_motif_heterogeneity/output/cluster_enrichment/all_clusters_tf_enrichment.tsv"),
    13: ("Enhancer ChIP-seq Overlap", "../5_investigate_motif_heterogeneity/output/overlap_with_chipseq/starr_chipseq_overlap_table_e1.cdt"),
    14: ("Phylogenetic Average Motif Score", "../5_investigate_motif_heterogeneity/output/pams/pams_results_sorted.tsv"),
}

def load_table(file_path):
    """Load a CSV or tab-delimited (TSV/BED/narrowPeak/NRM) file into a DataFrame."""
    sep = "," if file_path.lower().endswith(".csv") else "\t"
    return pd.read_csv(file_path, sep=sep, low_memory=False)


def build_supplementary_excel(tables_map, output_xlsx):
    """Create the supplementary Excel workbook with a TOC sheet followed by each table sheet."""
    toc_rows = [
        {"Table": f"Table {num}", "Contents": title}
        for num, (title, _) in sorted(tables_map.items())
    ]
    toc_df = pd.DataFrame(toc_rows)

    os.makedirs(os.path.dirname(os.path.abspath(output_xlsx)), exist_ok=True)

    with pd.ExcelWriter(output_xlsx, engine="openpyxl") as writer:
        toc_df.to_excel(writer, sheet_name="TOC", index=False)

        for num, (title, file_path) in sorted(tables_map.items()):
            sheet_name = f"Table {num}"
            if not file_path:
                print(f"Skipping {sheet_name} ({title}): no file path provided.")
                continue
            if not os.path.exists(file_path):
                print(f"Warning: skipping {sheet_name} ({title}), file not found: {file_path}")
                continue

            print(f"Writing {sheet_name} ({title}) from {file_path}...")
            df = load_table(file_path)
            df.to_excel(writer, sheet_name=sheet_name, index=False)

    print(f"Saved supplementary workbook to {output_xlsx}")


def main():
    parser = argparse.ArgumentParser(
        description="Build a multi-sheet Excel supplementary workbook from TSV/CSV files."
    )
    parser.add_argument(
        "-o",
        "--output",
        default="supplementary_tables.xlsx",
        help="Output Excel file path (default: supplementary_tables.xlsx).",
    )
    args = parser.parse_args()
    build_supplementary_excel(SUPPLEMENTARY_TABLES, args.output)


if __name__ == "__main__":
    main()
