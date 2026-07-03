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

sns.set_theme(style="ticks")
plt.figure(figsize=(6,5))

ax = sns.barplot(data=luciferase_data_normalized_long, x='Sequence', y='Activity', 
                 palette='colorblind', errorbar='se', 
                 capsize=.1, errwidth=1.5, alpha=0.7)

sns.stripplot(data=luciferase_data_normalized_long, x='Sequence', y='Activity', 
              color=".2", size=6, jitter=False)

sns.despine()
plt.ylabel("Relative Luciferase Activity to pPOU5F1\n(Firefly/Renilla)")
plt.xlabel("Sequences")
plt.xticks(rotation=45, ha='right')

plt.savefig("luciferase_activity_all_barplot.png", dpi=300)
plt.savefig("luciferase_activity_all_barplot.svg", format="svg", dpi=300)
plt.close()