# ####################################################################################################################
# models.py
#
# Class to train Keras models on mESC STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
import pandas as pd
import numpy as np
import tensorflow as tf
import keras
import keras.layers as kl
from keras.layers.convolutional import MaxPooling1D
from keras.layers.core import Dropout, Activation, Flatten
from keras.layers import BatchNormalization
from keras.callbacks import EarlyStopping, History
import math
import pickle
import os
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnchoredText
from scipy import stats
import os.path
import utils

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
tf.debugging.set_log_device_placement(False)
file_folder = "../process_data/output/"
output_folder = "./output/"
correlation_file_path = output_folder + 'model_correlation.tsv'
batch_size = 128

# ====================================================================================================================
# Common model code
# ====================================================================================================================
def get_batch(fasta_obj, activity_2il_array, activity_sl_array, indices, batch_size):
	"""
	Creates a batch of the input and one-hot encodes the sequences
	"""
	sequence_length = len(fasta_obj.fasta_seqs[0])
	
	# One-hot encode the sequences
	seqs = fasta_obj.one_hot_encode_batch(indices, sequence_length)
	X = np.nan_to_num(seqs)
	X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
	
	# Get batch of activity values
	activity_2il_array_batch = activity_2il_array[indices]
	activity_sl_array_batch = activity_sl_array[indices]
	Y = [activity_2il_array_batch.to_numpy(), activity_sl_array_batch.to_numpy()]
	
	return X_reshaped, Y
		
def data_gen(fasta_file, activity_file, batch_size, shuffle_epoch_end=True, order=False):
	"""
	Generator function for loading input data in batches
	"""
	fasta_obj = utils.fasta(fasta_file)
	
	Activity = pd.read_table(activity_file)
	activity_2il_array = Activity['log2foldchange_2il']
	activity_sl_array = Activity['log2foldchange_sl']
	
	# Get indicies of FASTA seqs with N's
	# Filter from FASTA names, FASTA seqs, and activity
	
	n_data = len(fasta_obj.fasta_names)
	
	if not order:
		indices = np.random.choice(list(range(n_data)), n_data, replace=False)
	else:
		indices = list(range(n_data))
	ii = 0
	
	while True:
		yield get_batch(fasta_obj, activity_2il_array, activity_sl_array, indices[ii:ii + batch_size], batch_size)
		ii += batch_size
		if shuffle_epoch_end and ii >= n_data:
			ii = 0
			if not order:
				indices = np.random.choice(list(range(n_data)), n_data, replace=False)
			else:
				indices = list(range(n_data))
			
from scipy.stats import spearmanr
def Spearman(y_true, y_pred):
     return (tf.py_function(spearmanr, [tf.cast(y_pred, tf.float32), tf.cast(y_true, tf.float32)], Tout = tf.float32))
 
 
from keras import backend as K
def Pearson(y_true, y_pred):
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
	          'pad':'same'}

def DeepSTARR():
    """
	DeepSTARR architecture from de Almeida et al, 2022
    """
    lr = params['lr']
    dropout_prob = params['dropout_prob']
    n_conv_layer = params['n_conv_layer']
    n_add_layer = params['n_add_layer']
    
    input = kl.Input(shape=(700, 4))
    x = kl.Conv1D(params['num_filters'], kernel_size=params['kernel_size1'],
                  padding=params['pad'],
                  name='Conv1D_1st')(input)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(2)(x)

    for i in range(1, n_conv_layer):
        x = kl.Conv1D(params['num_filters'+str(i+1)],
                      kernel_size=params['kernel_size'+str(i+1)],
                      padding=params['pad'],
                      name=str('Conv1D_'+str(i+1)))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = MaxPooling1D(2)(x)
    
    x = Flatten()(x)
    
    for i in range(0, n_add_layer):
        x = kl.Dense(params['dense_neurons'+str(i+1)],
                     name=str('Dense_'+str(i+1)))(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        x = Dropout(dropout_prob)(x)
    bottleneck = x
    
    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear', name=str('Dense_' + task))(bottleneck))

    model = keras.models.Model([input], outputs)
    model.compile(keras.optimizers.Adam(learning_rate=lr),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Spearman, Pearson])

    return model

def ExplaiNN():
    """
    ExplaiNN architecture from Novakosky et al, 2022
    """
    input = kl.Input(shape=(700, 4))
	
    # Each CNN unit represents a motif
    cnns = []
	
    for i in range(100):		
		# 1st convolutional layer
        cnn_x = kl.Conv1D(1, kernel_size=19, padding='same', name=str('cnn_' + str(i)))(input)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation('exponential')(cnn_x)
        cnn_x = MaxPooling1D(pool_size=7, strides=7)(cnn_x)
        cnn_x = Flatten()(cnn_x)
		
		# 1st FC layer
        cnn_x = kl.Dense(20, name=str('FC_' + str(i) + '_a'))(cnn_x)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation('relu')(cnn_x)
        cnn_x = Dropout(0.3)(cnn_x)
		
		# 2nd FC layer
        cnn_x = kl.Dense(1, name=str('FC_' + str(i) + '_b'))(cnn_x)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation('relu')(cnn_x)
        cnn_x = Flatten()(cnn_x)
		
        cnns.append(cnn_x)
		
    cnns = kl.concatenate(cnns)
            
    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear', name=str('Dense_' + task))(cnns))

    model = keras.models.Model([input], outputs)
    model.compile(keras.optimizers.Adam(learning_rate=0.002),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Spearman, Pearson])

    return model

def SimpleModel():
    """
    Simple architecture 
    """
    lr = 0.002
	
    input = kl.Input(shape=(700, 4))
	
	# Convolutional layer
    x = kl.Conv1D(128, kernel_size=19,
                  padding=params['pad'],
                  name='Conv1D')(input)
    x = BatchNormalization()(x)
    x = Activation('exponential')(x)
    x = MaxPooling1D(10)(x) # try 10, peter did 24
    
    x = Flatten()(x)
    
    # First dense layer
    x = kl.Dense(128, name='Dense_a')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.3)(x)
	
    # Second dense layer
    x = kl.Dense(128, name='Dense_b')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Dropout(0.3)(x)
	
    bottleneck = x
    
    # heads per task (2iL and SL enhancer activities)
    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear', name=str('Dense_' + task))(bottleneck))

    model = keras.models.Model([input], outputs)
    model.compile(keras.optimizers.Adam(learning_rate=lr),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Spearman, Pearson])

    return model

# ====================================================================================================================
# Train models
# ====================================================================================================================
def train(model, model_type, replicate):
	# Parameters
	epochs = 100
	early_stop = 10
	
	# Create a unique identifier
	model_id = model_type + "_rep" + str(replicate)
	
	# Create folder for output
	model_output_folder = output_folder + model_id + "/"
	os.makedirs(model_output_folder, exist_ok=True)
	
	# Determine the number of sequences in training and validation (For generator)
	num_samples_train = utils.count_lines_in_file(file_folder + "Sequences_activity_Train.txt") - 1
	num_samples_val = utils.count_lines_in_file(file_folder + "Sequences_activity_Val.txt") - 1
	num_samples_test = utils.count_lines_in_file(file_folder + "Sequences_activity_Test.txt") - 1

	# Data for train and validation sets
	datagen_train = data_gen(file_folder + "Sequences_Train.fa", file_folder + "Sequences_activity_Train.txt", batch_size)
	datagen_val = data_gen(file_folder + "Sequences_Val.fa", file_folder + "Sequences_activity_Val.txt", batch_size)
	
	# Fit model
	history=model.fit(datagen_train,
                                  validation_data=datagen_val,
								  epochs=epochs,
								  steps_per_epoch=math.ceil(num_samples_train / batch_size),
								  validation_steps=math.ceil(num_samples_val / batch_size),
                                  callbacks=[EarlyStopping(patience=early_stop, monitor="val_loss", restore_best_weights=True),
                                             History()])
	
	# Save the model and history
	save_model(model_id, model, history, model_output_folder)

	# Save plots for performance and loss
	plot_scatterplot(history, 'Dense_2iL_Spearman', 'val_Dense_2iL_Spearman', 'SCC', 'epoch', 'Model performance 2iL (Spearman)', model_output_folder + 'Model_' + model_id + '_2iL_spearman.png')
	plot_scatterplot(history, 'Dense_SL_Spearman', 'val_Dense_SL_Spearman', 'SCC', 'epoch', 'Model performance SL (Spearman)', model_output_folder + 'Model_' + model_id + '_SL_spearman.png')
	
	plot_scatterplot(history, 'Dense_2iL_Pearson', 'val_Dense_2iL_Pearson', 'PCC', 'epoch', 'Model performance 2iL (Pearson)', model_output_folder + 'Model_' + model_id + '_2iL_pearson.png')
	plot_scatterplot(history, 'Dense_SL_Pearson', 'val_Dense_SL_Pearson', 'PCC', 'epoch', 'Model performance SL (Pearson)', model_output_folder + 'Model_' + model_id + '_SL_pearson.png')

	plot_scatterplot(history, 'Dense_2iL_loss', 'val_Dense_2iL_loss', 'loss', 'epoch', 'Model loss 2iL', model_output_folder + 'Model_' + model_id + '_2iL_loss.png')		
	plot_scatterplot(history, 'Dense_SL_loss', 'val_Dense_SL_loss', 'loss', 'epoch', 'Model loss SL', model_output_folder + 'Model_' + model_id + '_SL_loss.png')

	# Create correlation plots
	val_correlation_2il, val_correlation_sl = plot_prediction_vs_actual(model, file_folder + "Sequences_Val.fa", file_folder + "Sequences_activity_Val.txt", model_output_folder + 'Model_' + model_id + "_Val", num_samples_val)
	train_correlation_2il, train_correlation_sl = plot_prediction_vs_actual(model, file_folder + "Sequences_Train.fa", file_folder + "Sequences_activity_Train.txt", model_output_folder + 'Model_' + model_id + "_Train", num_samples_train)
	test_correlation_2il, test_correlation_sl = plot_prediction_vs_actual(model, file_folder + "Sequences_Test.fa", file_folder + "Sequences_activity_Test.txt", model_output_folder + 'Model_' + model_id + "_Test", num_samples_test)
	
	# Save correlation information to file
	epochs_total = len(history.history['val_Dense_2iL_Pearson'])
	write_to_file(model_id + "\t" + model_type + "\t" + str(replicate) + "\t" + str(history.history['Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(history.history['Dense_SL_Pearson'][epochs_total-1]) + "\t" + str(history.history['val_Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(history.history['val_Dense_SL_Pearson'][epochs_total-1]) + "\t" + str(test_correlation_2il) + "\t" + str(test_correlation_sl) + "\n")

def train_deepstarr(replicate, model_type="DeepSTARR"):
	model = DeepSTARR()
	train(model, model_type, replicate)

def train_explainn(replicate, model_type="ExplaiNN"):
	model = ExplaiNN()
	train(model, model_type, replicate)
	
def train_simple_model(replicate, model_type="SimpleModel"):
	model = SimpleModel()
	train(model, model_type, replicate)
	
# ====================================================================================================================
# Plot model performance
# ====================================================================================================================
def plot_prediction_vs_actual(model, fasta_file, activity_file, output_file_prefix, num_samples):
	"""Plot the predicted activity against the actual activity"""
	
	# Load the activity data using a generator
	Y_0 = np.array([])
	Y_1 = np.array([])
	
	count = 0
	for x,y in data_gen(fasta_file, activity_file, batch_size, order=True):
		Y_0 = np.concatenate((Y_0, y[0]), axis=0)
		Y_1 = np.concatenate((Y_1, y[1]), axis=0)
		count += 1
		if count > (num_samples / batch_size):
			break
		
	Y = [Y_0, Y_1]
		
	# Get model predictions
	data_generator = data_gen(fasta_file, activity_file, batch_size, order=True)
	Y_pred = model.predict(data_generator, steps=math.ceil(num_samples / batch_size))
	
	# Calculate PCC
	correlation_2il = stats.pearsonr(Y[0], Y_pred[0].squeeze())[0]
	correlation_sl = stats.pearsonr(Y[1], Y_pred[1].squeeze())[0]
	
	# Plot 2iL correlation
	fig, ax = plt.subplots()
	ax.scatter(Y[0], Y_pred[0].squeeze())
	ax.set_title("2iL Correlation")
	ax.set_xlabel('Measured')
	ax.set_ylabel('Predicted')
	at = AnchoredText("PCC:" + str(correlation_2il), prop=dict(size=15), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
	ax.add_artist(at)
	plt.savefig(output_file_prefix + '_2iL_correlation.png')
	plt.clf()
	
	# Plot SL correlation
	fig, ax = plt.subplots()
	ax.scatter(Y[1], Y_pred[1].squeeze())
	ax.set_title("SL Correlation")
	ax.set_xlabel('Measured')
	ax.set_ylabel('Predicted')
	at = AnchoredText("PCC:" + str(correlation_sl), prop=dict(size=15), frameon=True, loc='upper left')
	at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
	ax.add_artist(at)
	plt.savefig(output_file_prefix + '_SL_correlation.png')
	plt.clf()
	
	return correlation_2il, correlation_sl
	
def plot_scatterplot(history, a, b, x, y, title, filename):
	"""Plots a scatterplot for the two lists of values"""
	plt.plot(history.history[a])
	plt.plot(history.history[b])
	plt.title(title)
	plt.ylabel(x)
	plt.xlabel(y)
	plt.legend(['train', 'val'], loc='upper left')
	plt.savefig(filename)
	plt.clf()

# ====================================================================================================================
# Helpers
# ====================================================================================================================
def write_to_file(line):
	"""Writes correlation of a model to the correlation file"""
	if os.path.isfile(correlation_file_path):
		f = open(correlation_file_path, "a")
		f.write(line)
		f.close()
	else:
		f = open(correlation_file_path, "w")
		f.write("name\ttype\treplicate\tpcc_train_2il\tpcc_train_sl\tpcc_val_2il\tpcc_val_sl\tpcc_test_2il\tpcc_test_sl\n")
		f.write(line)
		f.close()

def save_model(model_name, model, history, model_output_folder):
	"""Saves the Keras model to file"""
	model_json = model.to_json()
	with open(model_output_folder + 'Model_' + model_name + '.json', "w") as json_file:
	    json_file.write(model_json)
		
	model.save_weights(model_output_folder + 'Model_' + model_name + '.h5')
	
	with open(model_output_folder + 'Model_' + model_name + '_history', 'wb') as file_pi:
	    pickle.dump(history.history, file_pi)