import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Read luciferase data
luciferase_file = sys.argv[1]
luciferase_data = pd.read_csv(luciferase_file, sep='\t')
sns.set_theme(style="ticks")
# Set matplotlib to constrained layout
plt.rcParams['figure.constrained_layout.use'] = True

# Normalize each row by the control condition pPOU5F1
luciferase_data_normalized = luciferase_data.copy()
control_col = 'pPOU5F1'
for col in luciferase_data.columns:
    if col != 'Replicates':
        luciferase_data_normalized[col] = luciferase_data[col] / luciferase_data[control_col]

# Change name of pPOU5F1 to pPOU5F1 promoter
#luciferase_data_normalized = luciferase_data_normalized.rename(columns={'pPOU5F1': 'pPOU5F1\nPromoter'})

# Convert to long format for plotting
luciferase_data_normalized_long = luciferase_data_normalized.melt(id_vars='Replicates', var_name='Sequence', value_name='Activity')

# Perform ttest on all pairs with pPOU5F1 promoter
ttest_results = []
from scipy.stats import ttest_ind
control_values = luciferase_data_normalized[control_col]
for col in luciferase_data_normalized.columns:
    if col != control_col and col != 'Replicates':
        t_stat, p_value = ttest_ind(control_values, luciferase_data_normalized[col])
        ttest_results.append({'Sequence': col, 't_stat': t_stat, 'p_value': p_value})

# Do ttest between TP53_0 and TP53_1
tp53_0_values = luciferase_data_normalized['TP53_0']
tp53_1_values = luciferase_data_normalized['TP53_1']
t_stat, p_value = ttest_ind(tp53_0_values, tp53_1_values)
ttest_results.append({'Sequence': 'TP53_0 vs TP53_1', 't_stat': t_stat, 'p_value': p_value})

print("T-test results:")
for result in ttest_results:
    print(f"Comparing {result['Sequence']} to {control_col}: t-statistic = {result['t_stat']:.4f}, p-value = {result['p_value']:.4e}")

# Perform multiple testing correction using Benjamini-Hochberg
from statsmodels.stats.multitest import multipletests
p_values = [result['p_value'] for result in ttest_results]
reject, pvals_corrected, _, _ = multipletests(p_values, method='fdr_bh')
for i, result in enumerate(ttest_results):
    result['p_value_corrected'] = pvals_corrected[i]
    result['significant'] = reject[i]

print("\nT-test results after Benjamini-Hochberg correction:")
for result in ttest_results:
    print(f"Comparing {result['Sequence']} to {control_col}: t-statistic = {result['t_stat']:.4f}, p-value = {result['p_value_corrected']:.4e}, Significant = {result['significant']}")

sns.set_theme(style="ticks")
plt.figure(figsize=(6,5))

ax = sns.barplot(data=luciferase_data_normalized_long, x='Sequence', y='Activity', 
                 palette='colorblind', errorbar='se', 
                 capsize=.1, errwidth=1.5, alpha=0.7)

sns.stripplot(data=luciferase_data_normalized_long, x='Sequence', y='Activity', 
              color=".2", size=6, jitter=False)

# Add significance lines and stars using statannotations
from statannotations.Annotator import Annotator
pairs = [(control_col, col) for col in luciferase_data_normalized.columns if col != control_col and col != 'Replicates']
pairs.append(('TP53_0', 'TP53_1'))
annotator = Annotator(ax, pairs, data=luciferase_data_normalized_long, x='Sequence', y='Activity')
annotator.configure(test='t-test_ind', text_format='star', loc='inside', verbose=2, comparisons_correction='bonferroni')
annotator.apply_and_annotate()

sns.despine()
plt.ylabel("Relative Luciferase Activity to pPOU5F1\n(Firefly/Renilla)")
plt.xlabel("Sequences")
plt.xticks(rotation=45, ha='right')

plt.savefig("luciferase_activity_barplot.png", dpi=300)
plt.savefig("luciferase_activity_barplot.svg", format="svg", dpi=300)
plt.close()