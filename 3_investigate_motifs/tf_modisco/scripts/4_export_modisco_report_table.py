#!/usr/bin/env python3
"""
4_export_modisco_report_table.py

Converts a TF-MoDISco HTML report (e.g. motifs.html / report.html) into a clean,
deduplicated TSV summary table suitable for supplementary tables.
"""

import argparse
import csv
from html.parser import HTMLParser
import os
import re


class ModiscoTableParser(HTMLParser):
    """Extract text cells from HTML table rows."""

    def __init__(self):
        super().__init__()
        self.in_table = False
        self.in_row = False
        self.in_cell = False
        self.rows = []
        self.cur_row = []
        self.cur_cell = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.in_table = True
        elif self.in_table and tag == "tr":
            self.in_row = True
            self.cur_row = []
        elif self.in_row and tag in ("th", "td"):
            self.in_cell = True
            self.cur_cell = []

    def handle_endtag(self, tag):
        if tag in ("th", "td") and self.in_cell:
            self.in_cell = False
            self.cur_row.append(" ".join("".join(self.cur_cell).split()))
        elif tag == "tr" and self.in_row:
            self.in_row = False
            if any(self.cur_row):
                self.rows.append(self.cur_row)
        elif tag == "table" and self.in_table:
            self.in_table = False

    def handle_data(self, data):
        if self.in_cell:
            self.cur_cell.append(data)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a TF-MoDISco HTML report into a deduplicated TSV table."
    )
    parser.add_argument("input_html", help="Path to TF-MoDISco report HTML file.")
    parser.add_argument("output_tsv", help="Path to output TSV file.")
    return parser.parse_args()


def export_report_to_tsv(input_html, output_tsv):
    """Parse unique TF-MoDISco patterns and top-3 TOMTOM matches into a TSV."""
    with open(input_html, "r", encoding="utf-8") as f:
        parser = ModiscoTableParser()
        parser.feed(f.read())

    seen = set()
    clean_rows = []
    for r in parser.rows:
        if len(r) < 14 or r[0] == "Pattern":
            continue
        m = re.search(r"((?:pos|neg)_patterns\.pattern_\d+)", r[0])
        if not m:
            continue
        pat_id = m.group(1)
        if pat_id in seen:
            continue
        seen.add(pat_id)
        clean_rows.append([
            pat_id,
            r[1],   # n_seqlets
            r[2],   # avg_contribution
            r[3],   # median_center_dist
            r[6],   # match_0
            r[7],   # qval_0
            r[9],   # match_1
            r[10],  # qval_1
            r[12],  # match_2
            r[13],  # qval_2
        ])

    header = [
        "pattern",
        "n_seqlets",
        "avg_contribution",
        "median_center_dist",
        "match_0",
        "qval_0",
        "match_1",
        "qval_1",
        "match_2",
        "qval_2",
    ]

    os.makedirs(os.path.dirname(os.path.abspath(output_tsv)), exist_ok=True)
    with open(output_tsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(clean_rows)

    q05 = sum(1 for r in clean_rows if r[5] not in ("", "NaN", "None") and float(r[5]) < 0.05)
    q01 = sum(1 for r in clean_rows if r[5] not in ("", "NaN", "None") and float(r[5]) < 0.01)
    print(
        f"[4_export_modisco_report_table] Saved {len(clean_rows)} unique patterns "
        f"(q<0.05: {q05}, q<0.01: {q01}) to {output_tsv}"
    )


def main():
    args = parse_args()
    export_report_to_tsv(args.input_html, args.output_tsv)


if __name__ == "__main__":
    main()
