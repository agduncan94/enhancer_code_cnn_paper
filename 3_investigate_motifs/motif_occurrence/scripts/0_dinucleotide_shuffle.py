# ####################################################################################################################
# 0_dinucleotide_shuffle.py
#
# Generates dinucleotide-shuffled negative sequences from an input FASTA using the Altschul-Erickson
# Eulerian-path algorithm, preserving exact sequence length, base composition, and dinucleotide frequencies.
# ####################################################################################################################

import argparse
import os
import random
from collections import defaultdict

from Bio import SeqIO


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Dinucleotide-shuffle sequences in a FASTA file (Altschul-Erickson algorithm)."
    )
    parser.add_argument("input_fasta", help="Input FASTA file containing positive peak sequences.")
    parser.add_argument("output_fasta", help="Output FASTA file for dinucleotide-shuffled sequences.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed (default: 1234).")
    return parser.parse_args()


def _reaches_target(start, target, last_edge):
    """Return True if following last_edge from start reaches target without cycling."""
    visited = set()
    curr = start
    while curr != target:
        if curr in visited or curr not in last_edge:
            return False
        visited.add(curr)
        curr = last_edge[curr]
    return True


def dinucleotide_shuffle(seq, rng):
    """Return a dinucleotide-shuffled copy of seq preserving first/last base and all dinucleotide counts."""
    seq = seq.upper()
    if len(seq) <= 2:
        return seq

    edges = defaultdict(list)
    for i in range(len(seq) - 1):
        edges[seq[i]].append(seq[i + 1])

    start = seq[0]
    last = seq[-1]
    nodes_needing_last = [u for u in edges if u != last]

    # Pick a random spanning in-tree rooted at `last` (Altschul-Erickson).
    # Guaranteed to exist because the original sequence defines an Eulerian path from `start` to `last`.
    while True:
        last_edge = {u: rng.choice(edges[u]) for u in nodes_needing_last}
        if all(_reaches_target(u, last, last_edge) for u in nodes_needing_last):
            break

    # Remove the chosen last edge from each node, shuffle remaining outgoing edges, then append last edge.
    ordered_edges = {}
    for u, out_list in edges.items():
        remaining = list(out_list)
        if u in last_edge:
            remaining.remove(last_edge[u])
            rng.shuffle(remaining)
            remaining.append(last_edge[u])
        else:
            rng.shuffle(remaining)
        ordered_edges[u] = remaining

    # Traverse the randomized Eulerian path from `start`.
    idx = defaultdict(int)
    curr = start
    result = [curr]
    while curr in ordered_edges and idx[curr] < len(ordered_edges[curr]):
        nxt = ordered_edges[curr][idx[curr]]
        idx[curr] += 1
        result.append(nxt)
        curr = nxt

    return "".join(result)


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    out_dir = os.path.dirname(args.output_fasta)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    count = 0
    with open(args.output_fasta, "w") as out_f:
        for i, record in enumerate(SeqIO.parse(args.input_fasta, "fasta"), start=1):
            shuffled = dinucleotide_shuffle(str(record.seq), rng)
            out_f.write(f">negative_{i}\n{shuffled}\n")
            count += 1

    print(
        f"[0_dinucleotide_shuffle] Wrote {count:,} dinucleotide-shuffled sequences "
        f"to {args.output_fasta} (seed={args.seed})"
    )


if __name__ == "__main__":
    main()
