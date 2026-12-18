# ####################################################################################################################
# models.py
#
# Class to train Keras models on mESC STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import os
import os.path
import pickle
import math

from keras import backend as K
import keras
import keras.layers as kl
from keras.callbacks import EarlyStopping, History
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnchoredText
import numpy as np
import pandas as pd
from scipy import stats
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.layers import MaxPooling1D, BatchNormalization, Dropout, Activation, Flatten

import utils

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================

# Constants
ALPHABET_SIZE = 4
BATCH_SIZE = 256
EPOCHS = 100
EARLY_STOP = 10
ALPHABET = "ACGT"

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "figure.constrained_layout.use": True,
})

# Update font size by 1.25x
plt.rcParams.update({'font.size': 15})
plt.rcParams['figure.constrained_layout.use'] = True

# ====================================================================================================================
# Common model code
# ====================================================================================================================

def augment_data(seq):
	"""Performs reverse complement on sequences"""
	# return seq if random.randint(0, 1) == 0 else reverse_complement(seq)
	return seq

def reverse_complement(dna):
	"""
	Performs reverse complement on the given DNA sequence
	"""
	complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A'}
	return ''.join([complement[base] for base in dna[::-1]])

def one_hot_encode_batch(seqs, standardize=None, augment=False):
	one_hot_data = []
	for seq in seqs:
		seq = seq.upper()
		if augment:
			seq = augment_data(seq)
		seq_length = len(seq)
		if (standardize is not None): 
			seq_length = int(standardize)
		one_hot_seq = np.zeros((seq_length, ALPHABET_SIZE))
		seq_length = min(seq_length,len(seq))
		
		for b in range(0, ALPHABET_SIZE):
			index = [j for j in range(0,seq_length) if seq[j] == ALPHABET[b]]
			one_hot_seq[index,b] = 1
		one_hot_data.append(one_hot_seq)
	one_hot_data = np.array(one_hot_data)
	return one_hot_data

def get_batch(Measurements, indices, sequence_length, augment=False):
	"""
	Creates a batch of the input and one-hot encodes the sequences
	"""

	# One-hot encode a batch of sequences
	# Update to use Measurements file
	seqs = Measurements['sequence'][indices]
	oh_seqs = one_hot_encode_batch(seqs, sequence_length, augment)

	X = np.nan_to_num(oh_seqs)
	X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))

	# Retrieve batch of measurements
	activity_2il = Measurements['log2foldchange_2il'][indices]
	activity_sl = Measurements['log2foldchange_sl'][indices]

	Y = [activity_2il.to_numpy(), activity_sl.to_numpy()]

	return X_reshaped, Y


def data_gen(activity_file, batch_size, sequence_length, shuffle_epoch_end=True, order=False, augment=False):
	"""
	Generator function for loading input data in batches
	"""

	# Read the measurement file
	Measurements = pd.read_table(activity_file)

	# Create the batch indices
	n_data = len(Measurements)
	if not order:
		indices = np.random.choice(list(range(n_data)), n_data, replace=False)
	else:
		indices = list(range(n_data))
	ii = 0

	while True:
		yield get_batch(Measurements, indices[ii:ii + batch_size], sequence_length, augment)
		ii += batch_size
		if shuffle_epoch_end and ii >= n_data:
			ii = 0
			if not order:
				indices = np.random.choice(
					list(range(n_data)), n_data, replace=False)
			else:
				indices = list(range(n_data))


def Pearson(y_true, y_pred):
	"""
	Calculate the correlation between measured and predicted
	"""
	x = y_true
	y = y_pred
	mx = K.mean(x, axis=0)
	my = K.mean(y, axis=0)
	xm, ym = x - mx, y - my
	r_num = K.sum(xm * ym)
	x_square_sum = K.sum(xm * xm)
	y_square_sum = K.sum(ym * ym)
	r_den = K.sqrt(x_square_sum * y_square_sum)
	r = r_num / r_den
	return K.mean(r)

# ====================================================================================================================
# Models
# ====================================================================================================================

def DeepSTARR(sequence_length):
	"""
	DeepSTARR architecture from de Almeida et al, 2022
	"""

	# Define parameters for the encoder
	params = {'epochs': 100,
			  'early_stop': 10,
			  'kernel_size1': 7,
			  'kernel_size2': 3,
			  'kernel_size3': 5,
			  'kernel_size4': 3,
			  'lr': 0.002,
			  'num_filters': 256,
			  'num_filters2': 60,
			  'num_filters3': 60,
			  'num_filters4': 120,
			  'n_conv_layer': 4,
			  'n_add_layer': 2,
			  'dropout_prob': 0.4,
			  'dense_neurons1': 256,
			  'dense_neurons2': 256,
			  'activation': 'relu',
			  'padding': 'same'}

	input = kl.Input(shape=(sequence_length, ALPHABET_SIZE))
	x = kl.Conv1D(params['num_filters'], kernel_size=params['kernel_size1'],
				  padding=params['padding'],
				  name='Conv1D_1st')(input)
	x = BatchNormalization()(x)
	x = Activation(params['activation'])(x)
	x = MaxPooling1D(2)(x)

	for i in range(1, params['n_conv_layer']):
		x = kl.Conv1D(params['num_filters'+str(i+1)],
					  kernel_size=params['kernel_size'+str(i+1)],
					  padding=params['padding'],
					  name=str('Conv1D_'+str(i+1)))(x)
		x = BatchNormalization()(x)
		x = Activation(params['activation'])(x)
		x = MaxPooling1D(2)(x)

	x = Flatten()(x)

	for i in range(0, params['n_add_layer']):
		x = kl.Dense(params['dense_neurons'+str(i+1)],
					 name=str('Dense_'+str(i+1)))(x)
		x = BatchNormalization()(x)
		x = Activation(params['activation'])(x)
		x = Dropout(params['dropout_prob'])(x)
	bottleneck = x

	tasks = ['2iL_activity', 'SL_activity']
	outputs = []
	for task in tasks:
		outputs.append(kl.Dense(1, activation='linear',
					   name=str('Dense_' + task))(bottleneck))


	model = keras.models.Model([input], outputs)
	model.compile(keras.optimizers.Adam(learning_rate=params['lr']),
				  loss=['mse', 'mse'],
				  loss_weights=[1, 1],
				  metrics=[Pearson])
	
	return model

# ====================================================================================================================
# Train models
# ====================================================================================================================

def train(model, model_type, replicate, file_folder, output_folder, sequence_length):
	# print(model.summary())
	# Create a unique identifier
	model_id = model_type + "_rep" + str(replicate)

	# Create nested output folders (keep Model_*.json/.h5 at replicate root for downstream scripts)
	model_output_folder = os.path.join(output_folder, model_id)
	figures_dir = os.path.join(model_output_folder, "figures")
	train_fig_dir = os.path.join(figures_dir, "training")
	val_fig_dir = os.path.join(figures_dir, "val")
	test_fig_dir = os.path.join(figures_dir, "test")
	test_peaks_fig_dir = os.path.join(figures_dir, "test_peaks")
	for d in (model_output_folder, train_fig_dir, val_fig_dir, test_fig_dir, test_peaks_fig_dir):
		os.makedirs(d, exist_ok=True)
	model_output_folder = model_output_folder + os.sep

	# Determine the number of sequences in training and validation (For generator)
	num_samples_train = utils.count_lines_in_file(
		file_folder + "Sequences_Train_with_seqs.tsv") - 1
	num_samples_val = utils.count_lines_in_file(
		file_folder + "Sequences_Validation_with_seqs.tsv") - 1
	num_samples_test = utils.count_lines_in_file(
		file_folder + "Sequences_Test_with_seqs.tsv") - 1
	num_samples_test_peaks = utils.count_lines_in_file(
		file_folder + "Sequences_Test_peaks_only.tsv") - 1

	# Data for train and validation sets
	datagen_train = data_gen(file_folder + "Sequences_Train_with_seqs.tsv", BATCH_SIZE, sequence_length, augment=True)
	datagen_val = data_gen(file_folder + "Sequences_Validation_with_seqs.tsv", BATCH_SIZE, sequence_length)

	# Fit model
	print(
		f"[train] Fitting {model_id} (train={num_samples_train:,}, val={num_samples_val:,}, "
		f"test={num_samples_test:,}, test_peaks={num_samples_test_peaks:,})..."
	)
	history = model.fit(datagen_train,
						validation_data=datagen_val,
						epochs=EPOCHS,
						steps_per_epoch=math.ceil(
							num_samples_train / BATCH_SIZE),
						validation_steps=math.ceil(
							num_samples_val / BATCH_SIZE),
						callbacks=[EarlyStopping(patience=EARLY_STOP, monitor="val_loss", restore_best_weights=True),
								   History()])

	# Save the model and history
	save_model(model_id, model, history, model_output_folder)
	print(f"[train] Saved model weights and history to {model_output_folder}")

	# Save plots for performance and loss
	plot_scatterplot(history, 'Dense_2iL_activity_Pearson', 'val_Dense_2iL_activity_Pearson', 'PCC', 'epoch',
					 'Model performance 2iL (Pearson)', train_fig_dir, f'Model_{model_id}_2iL_pearson')
	plot_scatterplot(history, 'Dense_SL_activity_Pearson', 'val_Dense_SL_activity_Pearson', 'PCC', 'epoch',
					 'Model performance SL (Pearson)', train_fig_dir, f'Model_{model_id}_SL_pearson')

	plot_scatterplot(history, 'Dense_2iL_activity_loss', 'val_Dense_2iL_activity_loss', 'loss', 'epoch',
					 'Model loss 2iL', train_fig_dir, f'Model_{model_id}_2iL_loss')
	plot_scatterplot(history, 'Dense_SL_activity_loss', 'val_Dense_SL_activity_loss', 'loss', 'epoch',
					 'Model loss SL', train_fig_dir, f'Model_{model_id}_SL_loss')

	# Create correlation plots
	val_correlation_2il, val_correlation_sl = plot_prediction_vs_actual(
		model, os.path.join(file_folder, "Sequences_Validation_with_seqs.tsv"), val_fig_dir, f'Model_{model_id}_Val', num_samples_val, sequence_length)
	test_correlation_2il, test_correlation_sl = plot_prediction_vs_actual(
		model, os.path.join(file_folder, "Sequences_Test_with_seqs.tsv"), test_fig_dir, f'Model_{model_id}_Test', num_samples_test, sequence_length)
	test_correlation_peaks_2il, test_correlation_peaks_sl = plot_prediction_vs_actual(
		model, os.path.join(file_folder, "Sequences_Test_peaks_only.tsv"), test_peaks_fig_dir, f'Model_{model_id}_Test_peaks', num_samples_test_peaks, sequence_length)
	
	# Save correlation information from best validation-loss epoch (matching restore_best_weights=True)
	best_epoch = int(np.argmin(history.history['val_loss']))
	print(
		f"[train] {model_id} best epoch={best_epoch + 1} | "
		f"Test PCC (2iL={test_correlation_2il:.3f}, SL={test_correlation_sl:.3f}) | "
		f"Test Peaks PCC (2iL={test_correlation_peaks_2il:.3f}, SL={test_correlation_peaks_sl:.3f})"
	)
	write_to_file(
		f"{model_id}\t{model_type}\t{replicate}\t"
		f"{history.history['Dense_2iL_activity_Pearson'][best_epoch]}\t"
		f"{history.history['Dense_SL_activity_Pearson'][best_epoch]}\t"
		f"{history.history['val_Dense_2iL_activity_Pearson'][best_epoch]}\t"
		f"{history.history['val_Dense_SL_activity_Pearson'][best_epoch]}\t"
		f"{test_correlation_2il}\t{test_correlation_sl}\t"
		f"{test_correlation_peaks_2il}\t{test_correlation_peaks_sl}\n",
		output_folder,
	)

def train_deepstarr(replicate, input_dir, output_dir, sequence_length, model_type="DeepSTARR"):
	model = DeepSTARR(sequence_length)
	train(model, model_type, replicate, input_dir, output_dir, sequence_length)

# ====================================================================================================================
# Plot model performance
# ====================================================================================================================

def save_figure(fig, output_dir, stem):
	"""Save a figure to <output_dir>/png/<stem>.png and <output_dir>/svg/<stem>.svg and close it."""
	png_dir = os.path.join(output_dir, "png")
	svg_dir = os.path.join(output_dir, "svg")
	os.makedirs(png_dir, exist_ok=True)
	os.makedirs(svg_dir, exist_ok=True)
	fig.savefig(os.path.join(png_dir, f"{stem}.png"), dpi=300, bbox_inches='tight')
	fig.savefig(os.path.join(svg_dir, f"{stem}.svg"), format='svg', dpi=300, bbox_inches='tight')
	plt.close(fig)


def plot_prediction_vs_actual(model, activity_file, output_dir, prefix, num_samples, sequence_length):
	"""Plot the predicted activity against the actual activity."""
	steps = math.ceil(num_samples / BATCH_SIZE)

	# Load the activity data using a generator
	Y_0 = np.array([])
	Y_1 = np.array([])
	for count, (x, y) in enumerate(data_gen(activity_file, BATCH_SIZE, sequence_length, order=True), start=1):
		Y_0 = np.concatenate((Y_0, y[0]), axis=0)
		Y_1 = np.concatenate((Y_1, y[1]), axis=0)
		if count >= steps:
			break

	Y = [Y_0[:num_samples], Y_1[:num_samples]]

	# Get model predictions
	data_generator = data_gen(activity_file, BATCH_SIZE, sequence_length, order=True)
	Y_pred = model.predict(data_generator, steps=steps)
	pred_2il = Y_pred[0].squeeze()[:num_samples]
	pred_sl = Y_pred[1].squeeze()[:num_samples]

	# Calculate PCC
	correlation_2il = stats.pearsonr(Y[0], pred_2il)[0]
	correlation_sl = stats.pearsonr(Y[1], pred_sl)[0]

	# Plot 2iL correlation (density)
	df_2il = pd.DataFrame({'measured': Y[0], 'predicted': pred_2il})
	values = np.vstack([df_2il['measured'], df_2il['predicted']])
	kernel = stats.gaussian_kde(values)(values)
	fig, ax = plt.subplots(figsize=(6, 6))
	sns.scatterplot(data=df_2il, x="measured", y="predicted", c=kernel, cmap="viridis", ax=ax)
	ax.set_title("2iL Correlation with Density")
	ax.set_xlabel('Measured 2iL Activity (Log2FC)')
	ax.set_ylabel('Predicted 2iL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_2il:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_2iL_correlation_depth')

	# Plot SL correlation (density)
	df_sl = pd.DataFrame({'measured': Y[1], 'predicted': pred_sl})
	values = np.vstack([df_sl['measured'], df_sl['predicted']])
	kernel = stats.gaussian_kde(values)(values)
	fig, ax = plt.subplots(figsize=(6, 6))
	sns.scatterplot(data=df_sl, x="measured", y="predicted", c=kernel, cmap="viridis", ax=ax)
	ax.set_title("SL Correlation with Density")
	ax.set_xlabel('Measured SL Activity (Log2FC)')
	ax.set_ylabel('Predicted SL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_sl:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_SL_correlation_depth')

	# Plot correlation between predictions
	correlation_2il_sl = stats.pearsonr(pred_2il, pred_sl)[0]
	fig, ax = plt.subplots(figsize=(6, 6))
	ax.scatter(pred_2il, pred_sl, s=2)
	ax.set_title("2iL vs SL Predictions")
	ax.set_xlabel('Predicted 2iL Activity (Log2FC)')
	ax.set_ylabel('Predicted SL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_2il_sl:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_2iL_vs_SL_predictions')

	# Plot correlation between measurements
	correlation_2il_sl = stats.pearsonr(Y[0], Y[1])[0]
	fig, ax = plt.subplots(figsize=(6, 6))
	ax.scatter(Y[0], Y[1], s=2)
	ax.set_title("2iL vs SL Measurements")
	ax.set_xlabel('Measured 2iL Activity (Log2FC)')
	ax.set_ylabel('Measured SL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_2il_sl:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_2iL_vs_SL_measurements')

	# Plot 2iL correlation
	fig, ax = plt.subplots(figsize=(6, 6))
	ax.scatter(Y[0], pred_2il)
	ax.set_title("2iL Correlation")
	ax.set_xlabel('Measured 2iL Activity (Log2FC)')
	ax.set_ylabel('Predicted 2iL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_2il:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_2iL_correlation')

	# Plot SL correlation
	fig, ax = plt.subplots(figsize=(6, 6))
	ax.scatter(Y[1], pred_sl)
	ax.set_title("SL Correlation")
	ax.set_xlabel('Measured SL Activity (Log2FC)')
	ax.set_ylabel('Predicted SL Activity (Log2FC)')
	at = AnchoredText(f"PCC: {correlation_sl:.2f}", prop=dict(size=16, weight="bold"), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.2,rounding_size=0.2")
	ax.add_artist(at)
	save_figure(fig, output_dir, f'{prefix}_SL_correlation')

	return correlation_2il, correlation_sl

def plot_scatterplot(history, a, b, x, y, title, output_dir, stem):
	"""Plots training vs. validation metric curves across epochs."""
	fig, ax = plt.subplots(figsize=(6, 5))
	ax.plot(history.history[a])
	ax.plot(history.history[b])
	ax.set_title(title)
	ax.set_ylabel(x)
	ax.set_xlabel(y)
	ax.legend(['train', 'val'], loc='upper left')
	save_figure(fig, output_dir, stem)

# ====================================================================================================================
# Helpers
# ====================================================================================================================

def write_to_file(line, output_folder):
	"""Writes correlation of a model to the correlation file."""
	correlation_file_path = os.path.join(output_folder, 'model_correlation.tsv')
	write_header = not os.path.isfile(correlation_file_path)
	with open(correlation_file_path, "a") as f:
		if write_header:
			f.write("name\ttype\treplicate\tpcc_train_2il\tpcc_train_sl\tpcc_val_2il\tpcc_val_sl\tpcc_test_2il\tpcc_test_sl\tpcc_test_peaks_2il\tpcc_test_peaks_sl\n")
		f.write(line)


def save_model(model_name, model, history, model_output_folder):
	"""Saves the Keras model to file"""
	model_json = model.to_json()
	with open(model_output_folder + 'Model_' + model_name + '.json', "w") as json_file:
		json_file.write(model_json)

	model.save_weights(model_output_folder + 'Model_' + model_name + '.h5')

	with open(model_output_folder + 'Model_' + model_name + '_history', 'wb') as file_pi:
		pickle.dump(history.history, file_pi)
