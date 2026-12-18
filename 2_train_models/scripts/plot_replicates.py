# ####################################################################################################################
# plot_replicates.py
#
# Plots figures for the replicates of the DeepSTARR models
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================

import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

plt.rcParams.update({
	"font.size": 16,
	"axes.titlesize": 18,
	"axes.labelsize": 16,
	"xtick.labelsize": 14,
	"ytick.labelsize": 14,
	"legend.fontsize": 14,
})

# ====================================================================================================================
# Functions
# ====================================================================================================================

def plot_columns(dataframe, column1, column2, column1_name, column2_name, title, output_filepath):
	"""
	Plots a bar chart comparing the means of two columns with error bars representing the standard error of the mean.
	"""
	values = dataframe[[column1, column2]].apply(pd.to_numeric, errors="coerce")
	means = values.mean()
	standard_errors = values.sem()

	fig, ax = plt.subplots()
	ax.bar(
		[column1_name, column2_name],
		means.values,
		yerr=standard_errors.values,
		capsize=5,
		color=["tab:blue", "tab:orange"],
	)
	ax.set_ylabel("Pearson Correlation Coefficient (PCC)")
	ax.set_xlabel("Model")
	ax.set_title(title)
	fig.tight_layout()
	fig.savefig(output_filepath, dpi=300)
	plt.close(fig)



def plot_test_vs_test_peaks(dataframe, output_filepath):
	"""
	Plots test correlation against test peak correlation, with replicate colours and 2iL/SL markers.
	"""
	plot_df = dataframe[["replicate", "pcc_test_2il", "pcc_test_sl", "pcc_test_peaks_2il", "pcc_test_peaks_sl"]].copy()

	test_values = plot_df[["replicate", "pcc_test_2il", "pcc_test_sl"]].melt(
		id_vars="replicate", var_name="condition", value_name="test_correlation"
	)
	test_values["condition"] = test_values["condition"].replace({
		"pcc_test_2il": "2iL",
		"pcc_test_sl": "SL",
	})

	peak_values = plot_df[["replicate", "pcc_test_peaks_2il", "pcc_test_peaks_sl"]].melt(
		id_vars="replicate", var_name="condition", value_name="test_peak_correlation"
	)
	peak_values["condition"] = peak_values["condition"].replace({
		"pcc_test_peaks_2il": "2iL",
		"pcc_test_peaks_sl": "SL",
	})

	values = test_values.merge(peak_values, on=["replicate", "condition"])
	values["test_correlation"] = pd.to_numeric(values["test_correlation"], errors="coerce")
	values["test_peak_correlation"] = pd.to_numeric(values["test_peak_correlation"], errors="coerce")
	values = values.dropna(subset=["test_correlation", "test_peak_correlation"])

	fig, ax = plt.subplots()
	sns.scatterplot(
		data=values,
		x="test_correlation",
		y="test_peak_correlation",
		hue="replicate",
		style="condition",
		palette="tab10",
		markers={"2iL": "o", "SL": "X"},
		s=90,
		ax=ax,
	)

	all_values = values[["test_correlation", "test_peak_correlation"]].to_numpy().ravel()
	if all_values.size:
		line_min = all_values.min()
		line_max = all_values.max()
		padding = (line_max - line_min) * 0.05 if line_max > line_min else 0.05
		line_min -= padding
		line_max += padding
		ax.plot([line_min, line_max], [line_min, line_max], linestyle=":", color="0.35")
		ax.set_xlim(line_min, line_max)
		ax.set_ylim(line_min, line_max)

	ax.set_xlabel("Test Correlation (PCC)")
	ax.set_ylabel("Test Peak Correlation (PCC)")
	ax.set_title("Test vs Test Peak Correlation")
	ax.legend(title="")
	fig.tight_layout()
	fig.savefig(output_filepath, dpi=300)
	fig.savefig(output_filepath.replace(".png", ".svg"), dpi=300)
	plt.close(fig)

# ====================================================================================================================
# Main code
# ====================================================================================================================

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"model_correlation_tsv",
		type=str,
		help="Path to the model_correlation.tsv file",
	)
	args = parser.parse_args()

	model_correlation_tsv = args.model_correlation_tsv
	print(f"[plot_replicates] Loading {model_correlation_tsv}")

	plot_df = pd.read_csv(model_correlation_tsv, sep="\t")
	# Columns are name	type	replicate	pcc_train_2il	pcc_train_sl	pcc_val_2il	pcc_val_sl	pcc_test_2il	pcc_test_sl	pcc_test_peaks_2il	pcc_test_peaks_sl
	output_dir = os.path.join(os.path.dirname(os.path.abspath(model_correlation_tsv)), "figures")
	os.makedirs(output_dir, exist_ok=True)

	# Plot the test correlation and test peak correlation
	plot_columns(plot_df, "pcc_test_2il", "pcc_test_sl", "2il", "sl", "Test Correlation", os.path.join(output_dir, "test_correlation_plot.png"))
	plot_columns(plot_df, "pcc_test_peaks_2il", "pcc_test_peaks_sl", "2il", "sl", "Test Peaks Correlation", os.path.join(output_dir, "test_peaks_correlation_plot.png"))

	# Plot test correlation vs test peak correlation
	plot_test_vs_test_peaks(plot_df, os.path.join(output_dir, "test_vs_test_peaks_plot.png"))

	# Calculate the best test correlation and best test peak correlation
	test_correlations = plot_df[["pcc_test_2il", "pcc_test_sl"]].apply(pd.to_numeric, errors="coerce")
	test_peak_correlations = plot_df[["pcc_test_peaks_2il", "pcc_test_peaks_sl"]].apply(pd.to_numeric, errors="coerce")
	best_test_index = test_correlations.stack().idxmax()[0]
	best_test_peak_index = test_peak_correlations.stack().idxmax()[0]
	print(
		"[plot_replicates] Best test correlation replicate:",
		plot_df.loc[best_test_index, "name"]
	)
	print(
		"[plot_replicates] Best test peak correlation replicate:",
		plot_df.loc[best_test_peak_index, "name"]
	)

	
if __name__ == "__main__":
	main()	

