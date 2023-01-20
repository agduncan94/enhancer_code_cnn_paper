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

import utils

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
tf.debugging.set_log_device_placement(False)
file_folder = "../process_data/output/"
output_folder = "./output/"

# ====================================================================================================================
# Common model code
# ====================================================================================================================
def get_batch(fasta_obj, dev_activity_array, hk_activity_array, indices, batch_size):
	"""
	Creates a batch of the input and one-hot encodes the sequences
	"""
	sequence_length = len(fasta_obj.fasta_seqs[0])
	
	# One-hot encode the sequences
	seqs = fasta_obj.one_hot_encode_batch(indices, sequence_length)
	X = np.nan_to_num(seqs)
	X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))
	
	# Get batch of activity values
	dev_activity_array_batch = dev_activity_array[indices]
	hk_activity_array_batch = hk_activity_array[indices]
	Y = [dev_activity_array_batch.to_numpy(), hk_activity_array_batch.to_numpy()]
	
	return X_reshaped, Y
		
def data_gen(fasta_file, activity_file, batch_size, shuffle_epoch_end=True):
	"""
	Generator function for loading input data in batches
	"""
	fasta_obj = utils.fasta(fasta_file)
	
	Activity = pd.read_table(activity_file)
	dev_activity_array = Activity['2iL_log2_enrichment']
	hk_activity_array = Activity['SL_log2_enrichment']
	
	n_data = len(fasta_obj.fasta_names)
	indices = np.random.choice(list(range(n_data)), n_data, replace=False)
	ii = 0
	
	while True:
		yield get_batch(fasta_obj, dev_activity_array, hk_activity_array, indices[ii:ii + batch_size], batch_size)
		ii += batch_size
		if shuffle_epoch_end and ii >= n_data:
			ii = 0
			indices = np.random.choice(list(range(n_data)), n_data, replace=False)

from scipy.stats import spearmanr
def Spearman(y_true, y_pred):
     return (tf.py_function(spearmanr, [tf.cast(y_pred, tf.float32), tf.cast(y_true, tf.float32)], Tout = tf.float32))
 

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

def DeepSTARR(params=params):
    """
	DeepSTARR architecture
    """
    lr = params['lr']
    dropout_prob = params['dropout_prob']
    n_conv_layer = params['n_conv_layer']
    n_add_layer = params['n_add_layer']
    
    # body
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
    
    # dense layers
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
    model.compile(keras.optimizers.Adam(lr=lr),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Spearman])

    return model, params

def ExplaiNN():
    """
    ExplaiNN architecture from Novakosky et al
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
                  metrics=[Spearman])

    return model

# ====================================================================================================================
# Train models
# ====================================================================================================================
def train(model, model_name):
	# Parameters
	batch_size = 96
	epochs = 100
	early_stop = 10
	
	# Create folder for output
	model_output_folder = output_folder + model_name + "/"
	os.makedirs("/tmp/path/to/desired/directory", exist_ok=True)

	# Data for train and validation sets
	datagen_train = data_gen(file_folder + "Sequences_Train.fa", file_folder + "Sequences_activity_Train.txt", batch_size)
	datagen_val = data_gen(file_folder + "Sequences_Val.fa", file_folder + "Sequences_activity_Val.txt", batch_size)
	
	# Determine the number of sequences in training and validation (For generator)
	num_samples_train = utils.count_lines_in_file(file_folder + "Sequences_activity_Train.txt") - 1
	num_samples_val = utils.count_lines_in_file(file_folder + "Sequences_activity_Val.txt") - 1
	
	# Fit model
	history=model.fit(datagen_train,
                                  validation_data=datagen_val,
								  epochs=epochs,
								  steps_per_epoch=math.ceil(num_samples_train / batch_size),
								  validation_steps=math.ceil(num_samples_val / batch_size),
                                  callbacks=[EarlyStopping(patience=early_stop, monitor="val_loss", restore_best_weights=True),
                                             History()])
	
	# Save the model and history
	model_json = model.to_json()
	with open(model_output_folder + 'Model_' + model_name + '.json', "w") as json_file:
	    json_file.write(model_json)
		
	model.save_weights(model_output_folder + 'Model_' + model_name + '.h5')
	
	with open(model_output_folder + 'Model_' + model_name + '_history', 'wb') as file_pi:
	    pickle.dump(history.history, file_pi)
    
	# Save plots
	plt.plot(history.history['Dense_2iL_Spearman'])
	plt.plot(history.history['val_Dense_2iL_Spearman'])
	plt.title('model accuracy')
	plt.ylabel('accuracy')
	plt.xlabel('epoch')
	plt.legend(['train', 'val'], loc='upper left')
	plt.savefig(model_output_folder + 'Model_' + model_name + '_tf_sum_acc.png')
	plt.clf()
	 	
	plt.plot(history.history['Dense_SL_Spearman'])
	plt.plot(history.history['val_Dense_SL_Spearman'])
	plt.title('model accuracy')
	plt.ylabel('accuracy')
	plt.xlabel('epoch')
	plt.legend(['train', 'val'], loc='upper left')
	plt.savefig(model_output_folder + 'Model_' + model_name + '_h3k27ac_acc.png')
	plt.clf()
 	
	plt.plot(history.history['loss'])
	plt.plot(history.history['val_loss'])
	plt.title('model loss')
	plt.ylabel('loss')
	plt.xlabel('epoch')
	plt.legend(['train', 'val'], loc='upper left')
	plt.savefig(model_output_folder + 'Model_' + model_name + '_loss.png')
	plt.clf()
	 
def train_deepstarr(model_name="DeepSTARR"):
	model, main_params = DeepSTARR()
	train(model, model_name)

def train_explainn(model_name="ExplaiNN"):
	model, main_params = ExplaiNN()
	train(model, model_name)
