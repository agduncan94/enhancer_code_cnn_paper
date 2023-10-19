from Bio import SeqIO
import random
import statistics
import sys
from scipy import stats
import numpy as np
import pandas as pd

# Arguments
input_file = sys.argv[1]
seq = sys.argv[2]
shuffle = bool(int(sys.argv[3]))

# Read file
df = pd.read_csv(input_file, sep='\t', header=0)

# Shuffle if necessary
seq = seq.upper()
if shuffle:
    l = list(seq)
    random.shuffle(l)
    seq = ''.join(l)

# Filter based on sequences
df_with_seq = df[df['Seq'].str.contains(seq)]
df_without_seq = df[~df['Seq'].str.contains(seq)]

# Compare effect size
def cohen_d(x, y):
    """Computes the Cohen's D between two lists"""
    nx = len(x)
    ny = len(y)
    dof = nx + ny - 2
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) ** 2 + (ny-1)*np.std(y, ddof=1) ** 2) / dof)


activity_with_seq = df_with_seq[['log2foldchange_2il']].to_numpy()
activity_without_seq = df_without_seq[['log2foldchange_2il']].to_numpy()

cd = cohen_d(activity_with_seq, activity_without_seq)

if shuffle:
    print('The shuffled sequence (' + seq + ') has an effect size ' + str(cd) + '.')
else:
    print('The sequence (' + seq + ') has an effect size ' + str(cd) + '.')
