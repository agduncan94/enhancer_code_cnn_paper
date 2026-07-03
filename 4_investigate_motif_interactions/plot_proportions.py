import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys

# Create a DataFrame for plotting
data = pd.DataFrame({
    'Cooperativity Type': ['Additive', 'Distance\nDependent', 'Distance\nIndependent'],
    'Count': [53798, 37094, 13523]
})

plt.rcParams['figure.constrained_layout.use'] = True

sns.set_theme(style="ticks")
plt.figure(figsize=(4,3))
ax = sns.barplot(data=data, x='Cooperativity Type', y='Count', palette='Set2')
ax.set_xlabel('Cooperativity Type')
ax.set_ylabel('Count')
plt.title('TF Pair Cooperativity Types')
plt.savefig('motif_interaction_proportions.svg', format='svg', dpi=300)
plt.close()