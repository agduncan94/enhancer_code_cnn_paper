from collections import Counter
from Bio import SeqIO
import sys

fasta_file = sys.argv[1]

lengths = []

for record in SeqIO.parse(fasta_file, "fasta"):
    seq = str(record.seq).upper()
    lengths.append(len(seq))

dist = Counter(lengths)

for length, count in sorted(dist.items()):
    print(f"{length}\t{count}")

# Visualize the distribution of lengths using a histogram
import matplotlib.pyplot as plt

plt.hist(lengths, bins=50, edgecolor='black')
plt.xlabel('Sequence Length')
plt.ylabel('Frequency')
plt.title('Distribution of Sequence Lengths')
plt.show()