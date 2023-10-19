# ####################################################################################################################
# utils.py
#
# Utility classes and functions for post hoc analyisis
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
from collections import OrderedDict
from Bio import SeqIO, motifs
import numpy as np
import random
import h5py


# ====================================================================================================================
# Motif Database Class
# ====================================================================================================================
class motif_db:
    """Class for PWM files"""

    def __init__(self, pfm_file_path):
        self.pfm_file_path = pfm_file_path
        self.motif_db = {}
        self.read_pfm_db(self.pfm_file_path)

    def read_pfm_db(self, pfm_file_path):
        self.motif_db = {}
        fh = open(pfm_file_path)
        for m in motifs.parse(fh, "jaspar"):
            self.motif_db[m.matrix_id] = m

    def sample_pwm(self, motif_id, alphabet):
        seq = ""
        motif = self.motif_db[motif_id]
        for i in range(len(motif)):
            letter = np.random.choice(list(alphabet), size=1, p=[
                                      motif.pwm[alphabet[0]][i], motif.pwm[alphabet[1]][i], motif.pwm[alphabet[2]][i], motif.pwm[alphabet[3]][i]])
            seq = seq + letter[0]
        return seq
