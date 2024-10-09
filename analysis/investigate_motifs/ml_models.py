# ####################################################################################################################
# ml_models.py
#
# Class containing model encoder and decoder implementations
# ####################################################################################################################


# ====================================================================================================================
# Imports
# ====================================================================================================================

import pandas as pd
import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
import pickle
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnchoredText
from scipy import stats
import os.path
import utils
from sklearn import metrics
from tensorflow.python.keras.metrics import MeanMetricWrapper


# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
tf.debugging.set_log_device_placement(False)
ALPHABET = "ACGT"
MOTIF_DB_PATH = "head.jaspar.txt"
#MOTIF_DB_PATH = "JASPAR2022_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
#MOTIF_DB_PATH = "jaspar_2022_core_vert_clustered.tf"

# ====================================================================================================================
# Custom loss and metric functions
# ====================================================================================================================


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

class CustomPearson(MeanMetricWrapper):
    def __init__(self, **kwargs):
        super(CustomPearson, self).__init__(self.Pearson, **kwargs)
    
    def Pearson(self, y_true, y_pred):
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

def auprc(y_true, y_pred):
    """
    Calculate the AUPPRC using SciKit Learn
    """
    return metrics.average_precision_score(y_true, y_pred)

# ====================================================================================================================
# Models encoders
# ====================================================================================================================


def DeepSTARREncoder(sequence_size):
    """
    Encoder for DeepSTARR from de Almeida et al
    """

    # Define parameters for the encoder
    params = {
        'kernel_size1': 7,
        'kernel_size2': 3,
        'kernel_size3': 5,
        'kernel_size4': 3,
        'num_filters': 256,
        'num_filters2': 60,
        'num_filters3': 60,
        'num_filters4': 120,
        'n_conv_layer': 4,
        'n_add_layer': 2,
        'dropout_prob': 0.4,
        'dense_neurons1': 256,
        'dense_neurons2': 256,
        'pad': 'same'
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Define encoder to create embedding vector
    x = tf.keras.layers.Conv1D(params['num_filters'], kernel_size=params['kernel_size1'],
                  padding=params['pad'],
                  name='Conv1D_1st')(input_shape)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation('relu')(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)

    for i in range(1, params['n_conv_layer']):
        x = tf.keras.layers.Conv1D(params['num_filters'+str(i+1)],
                      kernel_size=params['kernel_size'+str(i+1)],
                      padding=params['pad'],
                      name=str('Conv1D_'+str(i+1)))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = tf.keras.layers.MaxPooling1D(2)(x)

    x = tf.keras.layers.Flatten()(x)

    for i in range(0, params['n_add_layer']):
        x = tf.keras.layers.Dense(params['dense_neurons'+str(i+1)],
                     name=str('Dense_'+str(i+1)))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation('relu')(x)
        x = tf.keras.layers.Dropout(params['dropout_prob'])(x)
    encoder = x

    return input_shape, encoder

def MotifDeepSTARREncoder(sequence_size):
    """
    Encoder for a model like DeepSTARR, but with an interpretable motif layer
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_kernel_size': 19,
        'conv1_shape': 256,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout': 0.4
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Define encoder to create embedding vector
    encoder = tf.keras.layers.Conv1D(params['conv1_shape'], kernel_size=params['conv1_kernel_size'],
                        padding=params['padding'],
                        name='Conv1D')(input_shape)
    encoder = tf.keras.layers.BatchNormalization()(encoder)
    encoder = tf.keras.layers.Activation('exponential')(encoder)
    encoder = tf.keras.layers.MaxPooling1D(params['conv1_pool_size'])(encoder)
    encoder = tf.keras.layers.Flatten()(encoder)

    # First dense layer
    encoder = tf.keras.layers.Dense(params['dense_shape'], name='Dense_a')(encoder)
    encoder = tf.keras.layers.BatchNormalization()(encoder)
    encoder = tf.keras.layers.Activation('relu')(encoder)
    encoder = tf.keras.layers.Dropout(params['dropout'])(encoder)

    # Second dense layer
    encoder = tf.keras.layers.Dense(params['dense_shape'], name='Dense_b')(encoder)
    encoder = tf.keras.layers.BatchNormalization()(encoder)
    encoder = tf.keras.layers.Activation('relu')(encoder)
    encoder = tf.keras.layers.Dropout(params['dropout'])(encoder)

    return input_shape, encoder

def MotifDBLinearModel(sequence_size):
    """
    Linear combination of motifs from a DB (no deep learning)
    """

    # Define parameters for the encoder
    params = {
        'padding': 'valid',
        'conv1_shape': 1,
        'conv1_pool_size': 10
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Load the motif DB
    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id)(input_shape)
        motif_layer = tf.keras.layers.GlobalMaxPooling1D(name=motif_id + '_global_max_pool')(motif_layer)

        motif_layers.append(motif_layer)

    encoder = tf.keras.layers.concatenate(motif_layers)

    return input_shape, encoder

def MotifDBDeepSTARRModel(sequence_size):
    """
    Motif DB with DeepSTARR FC layers
    """

    # Define parameters for the encoder
    params = {
        'padding': 'valid',
        'conv1_shape': 1,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout_prob': 0.4
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Load the motif DB
    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id)(input_shape)
        

        motif_layer = tf.keras.layers.GlobalMaxPooling1D(name=motif_id + '_global_max_pool')(motif_layer)

        motif_layers.append(motif_layer)

    encoder = tf.keras.layers.concatenate(motif_layers)

    # First dense layer
    encoder = tf.keras.layers.Dense(params['dense_shape'], name='Dense_a')(encoder)
    encoder = tf.keras.layers.BatchNormalization()(encoder)
    encoder = tf.keras.layers.Activation('relu')(encoder)
    encoder = tf.keras.layers.Dropout(params['dropout_prob'])(encoder)

    # Second dense layer
    encoder = tf.keras.layers.Dense(params['dense_shape'], name='Dense_b')(encoder)
    encoder = tf.keras.layers.BatchNormalization()(encoder)
    encoder = tf.keras.layers.Activation('relu')(encoder)
    encoder = tf.keras.layers.Dropout(params['dropout_prob'])(encoder)

    return input_shape, encoder

class TrainablePooling(	tf.keras.layers.Layer):  # learns continuiously between max and average pooling, from intrinsically interpretable
	def __init__(self, seqL, filterN, initial_alpha=1.0, trainable=True, **kwargs):
		super(TrainablePooling, self).__init__(**kwargs)
		self.fn = filterN
		self.sl = seqL
		self.ia = initial_alpha
		self.tr = trainable

	def build(self, input_shape):
		self.alpha = self.add_weight("alpha", shape=(1, self.fn),
									 initializer=tf.keras.initializers.RandomNormal(stddev=0.01),
									 constraint=tf.keras.constraints.NonNeg(),
									 trainable=self.tr)

	def call(self, inputs):
		A = tf.repeat(self.alpha, self.sl, axis=0)
		# print ("A:",np.shape(A))
		W = tf.nn.softmax(A * inputs, axis=1)
		# print("W:",np.shape(W)," inputs",np.shape(inputs)," out:",np.shape(tf.reduce_sum(W*inputs,axis=1)) )
		return tf.reduce_sum(W * inputs, axis=1)

	def get_config(self):  ###doesn't seem to need this to save to h5...
		config = super(TrainablePooling, self).get_config()
		#print(config)
		config.update({"seqL": self.sl})
		config.update({"filterN": self.fn})
		config.update({"initial_alpha": self.ia})
		config.update({"trainable": self.tr})
		return config


class TrainableScaling(tf.keras.layers.Layer):  # scales and subtracts from intrinsically interpretable
	def __init__(self, seqL, filterN, trainable=True, initial_center=0.0, initial_scale=1.0, **kwargs):
		super(TrainableScaling, self).__init__(**kwargs)
		self.fn = filterN
		self.sl = seqL
		self.ic = initial_center
		self.isc = initial_scale
		self.tr = trainable

	def build(self, input_shape):
		self.center = self.add_weight("center", shape=(1, self.fn), initializer=tf.keras.initializers.Constant(self.ic),
									  trainable=self.tr)
		self.scale = self.add_weight("scale", shape=(1, self.fn),
									 initializer=tf.keras.initializers.Constant(self.isc),
									 constraint=tf.keras.constraints.NonNeg(),
									 trainable=self.tr)

	def call(self, inputs):
		C = tf.repeat(self.center, self.sl, axis=0)
		S = tf.repeat(self.scale, self.sl, axis=0)
		# print ("A:",np.shape(A))
		out = S * inputs
		out = out - C
		# out = S*out
		# print("W:",np.shape(W)," inputs",np.shape(inputs)," out:",np.shape(tf.reduce_sum(W*inputs,axis=1)) )
		return out
	 
	def get_config(self):
		config = super(TrainableScaling, self).get_config()
		#print(config)
		config.update({"seqL": self.sl})
		config.update({"filterN": self.fn})
		config.update({"initial_center": self.ic})
		config.update({"initial_scale": self.isc})
		config.update({"trainable": self.tr})
		return config


def MotifDBInterpretableModel(sequence_size):
    """
    Motif DB with interpretable layers
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_shape': 2,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout_prob': 0.4,
        'W': 10
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Load the motif DB
    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create initial motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        # Create forward and reverse filter (Set weights later)(700, 2)
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id + '_scan')(input_shape)

        #print(motif_layer.shape)
        motif_layers.append(motif_layer)

    # Combine into larger layer
    motif_scan = tf.keras.layers.Concatenate(axis=2)(motif_layers) # (seq_len, fwd/rev*num motifs) (700, 6)
    #print(motif_scan.shape)

    # Get max score between strands
    # (700, 3)
    motif_scan = tf.keras.layers.MaxPooling1D(pool_size=2, strides=None, padding="valid", data_format="channels_first")(motif_scan)
    #print(motif_scan.shape)

    # Reduce sequence length
    # (70, 3)
    motif_scan = tf.keras.layers.MaxPooling1D(pool_size=params['W'])(motif_scan)
    #print(motif_scan.shape)

    # Trainable scaling (seq length, number of motifs)
    motif_scan = TrainableScaling(motif_scan.get_shape()[1], motif_scan.get_shape()[2], initial_center=0.0, initial_scale=1.0, name="motif_scaling", trainable=True)(motif_scan)
    #print(motif_scan.shape)
    motif_scan = tf.keras.layers.Activation("sigmoid")(motif_scan)
    #print(motif_scan.shape)

    # Trainable pooling (seq length, number of motifs)
    motif_scan = TrainablePooling(motif_scan.get_shape()[1], motif_scan.get_shape()[2], initial_alpha=2.0, name="match_pooling", trainable=True)(motif_scan)

    # Weight matrix of motifs
    weights = tf.keras.layers.Dense(len(motif_db.motif_db.keys()), use_bias=False, activation=None, trainable=True, name="motif_interactions")(motif_scan)
    weights = tf.keras.layers.Activation('sigmoid')(weights)

    # Apply weight matrix to motifs
    encoder = weights * motif_scan
    encoder = tf.keras.layers.BatchNormalization()(encoder)

    return input_shape, encoder

def alan_model(sequence_size):
    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    filterN = 256
    filterL = 15
    layer1 = tf.keras.layers.Conv1D(filterN, filterL,
												 trainable=False,
												 padding="same",
												 use_bias=False,
												 name="matrix_scan")

    forward_scan = layer1(input_shape)
    layer2 = tf.keras.layers.MaxPooling1D(pool_size=2, strides=None, padding="valid",
												  data_format="channels_first")
    # this layer takes the max of the forward and rc matrices (because we loaded them one after the other)
    matches = layer2(forward_scan)
    matches = tf.keras.layers.MaxPooling1D(10)(
        matches)  ##max pool over W to ensure overlapping motifs are not counted
    # matches = TrainableScaling(seq_len//W,self.filterN//2,initial_center=math.log(float(seq_len)),name="motif_scaling")(matches)
    matches = TrainableScaling(matches.get_shape()[1], filterN // 2, initial_center=0.0, trainable=True,
									   name="motif_scaling")(
    matches)  ##very hard to learn the center/cutoff parameter. needs a good initialization.
    matches = tf.keras.layers.Activation('sigmoid')(matches) ##seems to need this to make the trainable pooling interpretable
    # matches = tf.keras.layers.GlobalMaxPooling1D(data_format='channels_last')(matches)
    matches = TrainablePooling(matches.get_shape()[1], filterN // 2, initial_alpha=2.0, name="match_pooling")(
				matches)  ##with initialization of 3.0 rh8 on yeast promoters can get to 10% with gelu, without learning interactions
    weights = tf.keras.layers.Dense(filterN // 2,
											##create a trainable weight matrix of TF x TF interactions
											use_bias=False,
											activation=None,
											kernel_initializer=tf.keras.initializers.Identity(gain=1.0),
											trainable=True,
											name="motif_interactions")(matches)

    weights = tf.keras.layers.Activation('sigmoid')(weights)
    out = weights * matches
    out = tf.keras.layers.BatchNormalization()(out)

    return input_shape, out

def MotifDBInterpretableModel_wrong(sequence_size):
    """
    Motif DB with interpretable layers
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_shape': 2,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout_prob': 0.4,
        'W': 10
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Load the motif DB
    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create initial motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        # Create forward and reverse filter (Set weights later)(700, 2)
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id + '_scan')(input_shape)

        print(motif_layer.shape)
        # IDEA: Instead of this, I should be merging to make (700, 6) and then I can just use Alan's code
        motif_layer = tf.expand_dims(motif_layer, axis=1) # (1, 700, 2)
        print(motif_layer.shape)
        motif_layers.append(motif_layer)

    # Combine into larger layer
    motif_scan = tf.keras.layers.Concatenate(axis=1)(motif_layers) # (num_motifs, seq_len, fwd/rev) (3, 700, 2)
    print(motif_scan.shape)

    # Get max score between strands
    # (3, 700, 1)
    motif_scan = tf.keras.layers.MaxPooling2D(pool_size=(1,2), strides=None, padding="valid", data_format="channels_first")(motif_scan)
    print(motif_scan.shape)

    # Reduce sequence length
    # (3, 70, 1)
    motif_scan = tf.keras.layers.MaxPooling2D(pool_size=(params['W'], 1), data_format="channels_first")(motif_scan)
    print(motif_scan.shape)
    #motif_scan = tf.keras.layers.Reshape((motif_scan.get_shape()[2], motif_scan.get_shape()[1]))(motif_scan)
    motif_scan = tf.keras.layers.Reshape((motif_scan.get_shape()[1], motif_scan.get_shape()[2]))(motif_scan)
    motif_scan = tf.keras.layers.Permute((2,1))(motif_scan)
    print(motif_scan.shape)

    # Trainable scaling (seq length, number of motifs)
    motif_scan = TrainableScaling(motif_scan.get_shape()[1], motif_scan.get_shape()[2], initial_center=0.0, initial_scale=1.0, name=motif_id + "_motif_scaling", trainable=True)(motif_scan)
    print(motif_scan.shape)
    motif_scan = tf.keras.layers.Activation("sigmoid")(motif_scan)
    print(motif_scan.shape)

    # Trainable pooling (seq length, number of motifs)
    motif_scan = TrainablePooling(motif_scan.get_shape()[1], motif_scan.get_shape()[2], initial_alpha=2.0, name=motif_id + "_match_pooling", trainable=True)(motif_scan)
    print(motif_scan.shape)

    # Weight matrix of motifs
    weights = tf.keras.layers.Dense(len(motif_db.motif_db.keys()), use_bias=False, activation=None, kernel_initializer=tf.keras.initializers.Identity(gain=1.0), trainable=True, name="motif_interactions")(motif_scan)
    weights = tf.keras.layers.Activation('sigmoid')(weights)

    # Apply weight matrix to motifs
    encoder = weights * motif_scan
    encoder = tf.keras.layers.BatchNormalization()(encoder)

    return input_shape, encoder

def MotifDBInterpretableModel_foo(sequence_size):
    """
    Motif DB with interpretable layers
    """

    # Define parameters for the encoder
    params = {
        'padding': 'valid',
        'conv1_shape': 2,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout_prob': 0.4,
        'W': 10
    }

    # Input shape
    input_shape = tf.keras.layers.Input(shape=(sequence_size, len(ALPHABET)))

    # Load the motif DB
    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        # Create forward and reverse filter (Set weights later)
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id + '_scan')(input_shape)
        
        # Determine highest score at each position across forward and reverse
        motif_layer = tf.expand_dims(motif_layer, axis=1) # Needed for pooling
        motif_scan = tf.keras.layers.MaxPooling2D(pool_size=(1,2), strides=None, padding="valid", data_format="channels_first")(motif_layer)

        # Summarize highest score in windows of size W
        motif_scan = tf.squeeze(motif_scan, axis=1) # Needed for pooling
        motif_scan = tf.keras.layers.MaxPooling1D(params['W'])(motif_scan)

        # Trainable scaling
        motif_scan = TrainableScaling(motif_scan.get_shape()[1], 1, initial_center=0.0, initial_scale=1.0, name=motif_id + "_motif_scaling", trainable=True)(motif_scan)
        motif_scan = tf.keras.layers.Activation("sigmoid")(motif_scan)

        # Trainable pooling
        motif_scan = TrainablePooling(motif_scan.get_shape()[1], 1, initial_alpha=2.0, name=motif_id + "_match_pooling", trainable=True)(motif_scan)
        motif_layers.append(motif_scan)

    # Weight matrix of motifs
    motif_matches = tf.keras.layers.concatenate(motif_layers)
    weights = tf.keras.layers.Dense(len(motif_db.motif_db.keys()), use_bias=False, activation=None, kernel_initializer=tf.keras.initializers.Identity(gain=1.0), trainable=True, name="motif_interactions")(motif_matches)
    weights = tf.keras.layers.Activation('sigmoid')(weights)

    # Apply weight matrix to motifs
    encoder = weights * motif_matches

    return input_shape, encoder

# ====================================================================================================================
# Models decoders
# ====================================================================================================================


def n_regression_head(input_shape, encoder, tasks):
    """
    Regression head that supports an arbitrary number of tasks
    """
    lr = 0.002

    # Create prediction head per task
    outputs = []
    for task in tasks:
        outputs.append(tf.keras.layers.Dense(1, activation='linear',
                       name=str('Dense_' + task))(encoder))

    # Compile the model
    model = tf.keras.models.Model([input_shape], outputs)
    model.compile(tf.keras.optimizers.Adam(learning_rate=lr),
                  loss=['mse'] * len(tasks),
                  loss_weights=[1] * len(tasks),
                  metrics=[Pearson])

    return model

def n_regression_head_motif_db(input_shape, encoder, tasks):
    """
    Regression head that supports an arbitrary number of tasks
    """
    lr = 0.002

    motif_db = utils.motif_db(MOTIF_DB_PATH)

    # Create prediction head per task
    outputs = []
    for task in tasks:
        outputs.append(tf.keras.layers.Dense(1, activation='linear',
                       name=str('Dense_' + task))(encoder))

    # Create the model
    model = tf.keras.models.Model([input_shape], outputs)

    # Set motif weights
    for motif_id in motif_db.motif_db:
        fwd_filter = utils.convert_pwms_to_filter(motif_db.motif_db[motif_id])
        rc_filter = utils.convert_pwms_to_filter(motif_db.motif_db[motif_id].reverse_complement())
        layer_params = np.expand_dims(np.dstack([fwd_filter, rc_filter]), axis=0)
        model.get_layer(motif_id + '_scan').set_weights(layer_params)

    # Compile the model
    model.compile(tf.keras.optimizers.Adam(learning_rate=lr),
                  loss=['mse'] * len(tasks),
                  loss_weights=[1] * len(tasks),
                  metrics=[Pearson])

    return model

def n_classification_head(input_shape, encoder, tasks):
    """
    Classification head that supports an arbitrary number of labels
    """
    lr = 0.002

    # Create prediction head per task
    outputs = []
    outputs.append(tf.keras.layers.Dense(len(tasks), activation='sigmoid',
                                         name=str('Dense_classification'))(encoder))

    # Compile the model
    model = tf.keras.models.Model([input_shape], outputs)
    model.compile(tf.keras.optimizers.Adam(learning_rate=lr),
                  loss=tf.keras.losses.BinaryCrossentropy(),
                  metrics=['Accuracy', tf.keras.metrics.AUC(multi_label=True, curve="PR", num_labels=len(tasks))])

    return model


def basset_head(input_shape, encoder, tasks):
    """
    Basset head that supports 164 binary predictions
    """
    lr = 0.002

    # Create prediction head per task
    output = tf.keras.layers.Dense(
        len(tasks), activation='sigmoid', name=str('Dense_binary'))(encoder)

    # Compile the model
    model = tf.keras.models.Model([input_shape], output)
    model.compile(tf.keras.optimizers.Adam(learning_rate=lr),
                  loss=['binary_crossentropy'],
                  metrics=[tf.keras.metrics.AUC(curve='PR', name="auc_pr"), tf.keras.metrics.AUC(name="auc_roc")])

    return model

# ====================================================================================================================
# Helpers
# ====================================================================================================================


def reset_keras(model):
    sess = tf.compat.v1.keras.backend.get_session()
    tf.compat.v1.keras.backend.clear_session()
    sess.close()
    sess = tf.compat.v1.keras.backend.get_session()

    try:
        del model
    except:
        pass

    # use the same config as you used to create the session
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.per_process_gpu_memory_fraction = 1
    config.gpu_options.visible_device_list = "0"
    tf.compat.v1.keras.backend.set_session(tf.compat.v1.Session(config=config))


def clear_keras(model):
    """
    Clear Keras variables to allow multiple models to be trained in one script
    """
    del(model)
    tf.keras.backend.clear_session()


def save_model(model_name, model, history, model_output_folder):
    """
    Saves a model and its history to a file
    """
    #model_name_extended = model_output_folder + 'Model_' + model_name
    #model_json = model.to_json()
    #with open(model_name_extended + '.json', "w") as file:
    #    file.write(model_json)

    #model.save_weights(model_name_extended + '.h5')

    #with open(model_name_extended + '_history', 'wb') as file:
    #    pickle.dump(history.history, file)

    model.save(model_output_folder + 'Model_' + model_name + '_new_format', save_format='tf')
    model.save(model_output_folder + 'Model_' + model_name + '_new_format.h5', save_format='h5')
