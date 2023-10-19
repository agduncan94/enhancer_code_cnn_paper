# ####################################################################################################################
# identifyImportantMotifs.py
#
# Given a set of conensus sequences for motifs, determines which are used by the CNN to make predictions
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import matplotlib.colors as mcolors
from keras.models import model_from_json
from Bio import SeqIO
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from random import randrange, randint
import seaborn as sns
import os
from scipy import stats

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
output_folder = "./output_cohen/"
motif_importance_path = output_folder + 'jaspar.expressed.tfbs.effect.size.tsv'
figure_path = output_folder + \
    'jaspar_vertebrate_important_deep_starr_volcano_no_annotations.png'

# ====================================================================================================================
# Helper functions
# ====================================================================================================================
result = pd.read_csv(motif_importance_path, sep="\t", header=0)

fig = plt.figure(figsize=(10, 10))
plt.rcParams.update({'font.size': 17})
plt.scatter(x=result['motif_cd'], y=result['adj_p_val_motif_vs_bg'].apply(
    lambda x: -np.log10(x)), s=40, label="Not significant", edgecolors="black", color="gainsboro")

# highlight down- or up- regulated genes
#down = result[(result['motif_cd'].apply(lambda x:np.log2(x))<=-1)&(result['adj_p_val_motif_vs_bg']<=0.01)&(result['adj_p_val_control_vs_bg']>0.01)]
#up = result[(result['motif_cd'].apply(lambda x:np.log2(x))>=1)&(result['adj_p_val_motif_vs_bg']<=0.01)&(result['adj_p_val_control_vs_bg']>0.01)]

down = result[(result['motif_cd'] <= min(result['control_cd'])) & (result['adj_p_val_motif_vs_bg']
                                                                   <= 0.01) & (result['adj_p_val_control_vs_bg'] > 0.01)]
up = result[(result['motif_cd'] >= max(result['control_cd'])) & (result['adj_p_val_motif_vs_bg']
                                                                 <= 0.01) & (result['adj_p_val_control_vs_bg'] > 0.01)]

plt.scatter(x=down['motif_cd'], y=down['adj_p_val_motif_vs_bg'].apply(
    lambda x: -np.log10(x)), s=40, label="Repressors", color="tab:cyan", edgecolors="black")
plt.scatter(x=up['motif_cd'], y=up['adj_p_val_motif_vs_bg'].apply(
    lambda x: -np.log10(x)), s=40, label="Activators", color="tab:red", edgecolors="black")

plt.xlabel("log2 fold change")
plt.ylabel("-log10 p-value")
plt.axhline(2, color="black", linestyle="--")
plt.axvline(min(result['control_cd']), color="black", linestyle="--")
plt.axvline(max(result['control_cd']), color="black", linestyle="--")

# Repressors
# plt.annotate('NFIB/C/X', xy=(-0.39, 31.3), xycoords='data',
#               xytext=(-15, 25), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# # Activators
# plt.annotate('TP53', xy=(5.6, 31.6), xycoords='data',
#               xytext=(-15, 25), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('TP73', xy=(5.53, 30.7), xycoords='data',
#               xytext=(30, -45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('TP63', xy=(5.1, 30.7), xycoords='data',
#               xytext=(-5, -45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('POU2F1::SOX2', xy=(2.35, 31.5), xycoords='data',
#               xytext=(65, 45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('Nfe2l2', xy=(2, 31.6), xycoords='data',
#               xytext=(55, 30), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('Pou5f1::SOX2', xy=(1.7, 31), xycoords='data',
#               xytext=(35, -45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('KLF4', xy=(0.22, 12.2), xycoords='data',
#               xytext=(65, -45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

# plt.annotate('Esrrb', xy=(0.32, 24.9), xycoords='data',
#               xytext=(65, -45), textcoords='offset points',
#               arrowprops=dict(facecolor='black', shrink=0.05),
#               horizontalalignment='right', verticalalignment='bottom')

plt.legend()

plt.savefig(figure_path)
