from Bio import SeqIO
import random
import statistics
import sys
from scipy import stats
import numpy as np

# Arguments
fasta_file = sys.argv[1]
seq = sys.argv[2]

# Filter FASTA for entries that contain seq
fasta_lines = []
fasta_sequences = SeqIO.parse(open(fasta_file), 'fasta')
count = 0
counter = 0
for fasta in fasta_sequences:
    name = str(fasta.name)
    sequence = str(fasta.seq)
    count += 1
    if seq in sequence:
        counter += 1

print('The sequence (' + seq + ') appears in ' + str(counter) + ' of ' + str(count) + ' sequences.')

# Compare to random shuffles
counts = []
times = 50

for i in range(times):
    fasta_lines = []
    counter_shuf = 0

    fasta_sequences = SeqIO.parse(open(fasta_file), 'fasta')

    for fasta in fasta_sequences:
        name = str(fasta.name)
        sequence = str(fasta.seq)
        l = list(sequence)
        random.shuffle(l)
        shuffled_fasta_seq = ''.join(l)
        if seq in shuffled_fasta_seq:
            counter_shuf += 1

    counts.append(counter_shuf)


print('The sequence (' + seq + ') appears in shuffled sequences min(' + str(min(counts)) + '), avg(' + str(statistics.mean(counts)) + '), max(' + str(max(counts)) + ').')

# Z score
zscore = (counter - statistics.mean(counts)) / statistics.stdev(counts)
print("z-score: " + str(zscore))
