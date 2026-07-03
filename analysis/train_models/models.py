# ####################################################################################################################
# models.py
#
# Class to train Keras models on mESC STARR-seq data
# ####################################################################################################################

# ====================================================================================================================
# Imports
# ====================================================================================================================
from keras import backend as K
import pandas as pd
import numpy as np
import tensorflow as tf
import keras
import keras.layers as kl
from tensorflow.keras.layers import MaxPooling1D, BatchNormalization, GlobalMaxPooling1D, Dropout, Activation, Flatten
from keras.callbacks import EarlyStopping, History
#from keras.layers.convolutional import MaxPooling1D
#from keras.layers.core import Dropout, Activation, Flatten
#from keras.layers import BatchNormalization, GlobalMaxPooling1D
#from keras.callbacks import EarlyStopping, History
import math
import pickle
import os
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnchoredText
from scipy import stats
import os.path
import utils
import seaborn as sns

# ====================================================================================================================
# Global settings and parameters
# ====================================================================================================================
# tf.debugging.set_log_device_placement(False)
file_folder = "../process_data/output/filtered_N/"
output_folder = "./output/2il_vs_sl_plot_100_epochs/"
correlation_file_path = output_folder + 'model_correlation.tsv'
#motif_db_path = "./input/JASPAR2022_CORE_non-redundant_pfms_jaspar.txt"
motif_db_path = "./input/sampled.motifs.txt"

# Constants
SEQUENCE_SIZE = 700
ALPHABET_SIZE = 4
BATCH_SIZE = 256
EPOCHS = 100
EARLY_STOP = 10
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# ====================================================================================================================
# Common model code
# ====================================================================================================================


def get_batch(fasta_obj, Measurements, indices, batch_size):
    """
    Creates a batch of the input and one-hot encodes the sequences
    """
    #sequence_length = len(fasta_obj.fasta_dict[fasta_obj.fasta_names[0]][0])
    sequence_length = len(fasta_obj.fasta_seqs[1])

    # One-hot encode a batch of sequences
    seqs = fasta_obj.one_hot_encode_batch(
        indices, sequence_length)
    X = np.nan_to_num(seqs)
    X_reshaped = X.reshape((X.shape[0], X.shape[1], X.shape[2]))

    # Retrieve batch of measurements
    activity_2il = Measurements['log2foldchange_2il'][indices]
    activity_sl = Measurements['log2foldchange_sl'][indices]

    Y = [activity_2il.to_numpy(), activity_sl.to_numpy()]

    return X_reshaped, Y


def data_gen(fasta_file, activity_file, batch_size, shuffle_epoch_end=True, order=False):
    """
    Generator function for loading input data in batches
    """
    # Read FASTA file
    fasta_obj = utils.fasta(fasta_file)

    # Read the measurement file
    Measurements = pd.read_table(activity_file)

    # Create the batch indices
    n_data = len(fasta_obj.fasta_names)
    if not order:
        indices = np.random.choice(list(range(n_data)), n_data, replace=False)
    else:
        indices = list(range(n_data))
    ii = 0

    while True:
        yield get_batch(fasta_obj, Measurements, indices[ii:ii + batch_size], batch_size)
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


def MotifDBLinearModel():
    """
    Linear combination of motifs from DB (No deep learning)
    """

    # Define parameters for the encoder
    params = {
        'padding': 'valid',
        'conv1_shape': 1,
        'conv1_pool_size': 10,
        'lr': 0.002
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Load the motif DB
    motif_db = utils.motif_db(motif_db_path)

    # Create motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id)(input)
        motif_layer = GlobalMaxPooling1D()(motif_layer)

        motif_layers.append(motif_layer)

    motif_layers = kl.concatenate(motif_layers)

    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear',
                       name=str('Dense_' + task))(motif_layers))

    model = keras.models.Model([input], outputs)

    # Set motif weights
    for motif_id in motif_db.motif_db:
        fwd_filter = utils.convert_pwms_to_filter(motif_db.motif_db[motif_id])
        layer_params = np.expand_dims(np.dstack([fwd_filter]), axis=0)
        model.get_layer(motif_id).set_weights(layer_params)

    model.compile(keras.optimizers.Adam(learning_rate=params['lr']),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Pearson])

    #print(model.summary())

    return model


def MotifLearnedLinearModel():
    """
    Linear combination of learned motifs
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_kernel_size': 19,
        'conv1_shape': 128,
        'conv1_pool_size': 10,
        'motif_activation': 'exponential',
        'lr': 0.002,
        'dropout_prob': 0.4
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Motif layer
    x = kl.Conv1D(params['conv1_shape'], kernel_size=params['conv1_kernel_size'],
                  padding=params['padding'],
                  name='Conv1D')(input)
    x = BatchNormalization()(x)
    x = Activation(params['motif_activation'])(x)
    x = GlobalMaxPooling1D()(x)

    bottleneck = x

    # heads per task (2iL and SL enhancer activities)
    tasks = ['2iL', 'SL']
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


def MotifDeepSTARRLearnedLinearModel():
    """
    DeepSTARR architecture from de Almeida et al, 2022, without FC layers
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

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))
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

    bottleneck = Flatten()(x)

    tasks = ['2iL', 'SL']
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


def MotifDeepSTARRLearnedLinearModel():
    """
    Linear combination of learned motifs
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_kernel_size': 19,
        'conv1_shape': 128,
        'conv1_pool_size': 10,
        'motif_activation': 'exponential',
        'lr': 0.002,
        'dropout_prob': 0.4
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Motif layer
    x = kl.Conv1D(params['conv1_shape'], kernel_size=params['conv1_kernel_size'],
                  padding=params['padding'],
                  name='Conv1D')(input)
    x = BatchNormalization()(x)
    x = Activation(params['motif_activation'])(x)
    x = GlobalMaxPooling1D()(x)

    bottleneck = x

    # heads per task (2iL and SL enhancer activities)
    tasks = ['2iL', 'SL']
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


def MotifDBDeepSTARR():
    """
    DeepSTARR with motif layer from DB
    """

    # Define parameters for the encoder
    params = {
        'padding': 'valid',
        'conv1_shape': 1,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'dropout_prob': 0.4,
        'motif_activation': 'exponential',
        'dense_activation': 'relu',
        'lr': 0.002
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Load the motif DB
    motif_db = utils.motif_db(motif_db_path)
    print(motif_db)

    # Create motif layers
    motif_layers = []

    for motif_id in motif_db.motif_db:
        motif_layer = tf.keras.layers.Conv1D(
            filters=params['conv1_shape'],
            trainable=False,
            kernel_size=motif_db.motif_db[motif_id].length,
            padding=params['padding'],
            use_bias=False,
            name=motif_id)(input)

        motif_layer = BatchNormalization()(motif_layer)
        motif_layer = Activation(params['motif_activation'])(motif_layer)
        motif_layer = MaxPooling1D(params['conv1_pool_size'])(motif_layer)
        motif_layer = Flatten()(motif_layer)

        motif_layers.append(motif_layer)

    motif_layers = kl.concatenate(motif_layers)

    # First dense layer
    x = kl.Dense(params['dense_shape'], name='Dense_a')(motif_layers)
    x = BatchNormalization()(x)
    x = Activation(params['dense_activation'])(x)
    x = Dropout(params['dropout_prob'])(x)

    # Second dense layer
    x = kl.Dense(params['dense_shape'], name='Dense_b')(x)
    x = BatchNormalization()(x)
    x = Activation(params['dense_activation'])(x)
    x = Dropout(params['dropout_prob'])(x)

    bottleneck = x

    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear',
                       name=str('Dense_' + task))(bottleneck))

    model = keras.models.Model([input], outputs)

    # Set motif weights
    for motif_id in motif_db.motif_db:
        fwd_filter = utils.convert_pwms_to_filter(motif_db.motif_db[motif_id])
        layer_params = np.expand_dims(np.dstack([fwd_filter]), axis=0)
        model.get_layer(motif_id).set_weights(layer_params)

    model.compile(keras.optimizers.Adam(learning_rate=params['lr']),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Pearson])

    #print(model.summary())

    return model


def MotifLearnedDeepSTARR():
    """
    Adapted DeepSTARR with interpretable motif layer
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_kernel_size': 19,
        'conv1_shape': 128,
        'conv1_pool_size': 10,
        'dense_shape': 256,
        'lr': 0.002,
        'motif_activation': 'exponential',
        'dense_activation': 'relu',
        'dropout_prob': 0.4
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Motif layer
    x = kl.Conv1D(params['conv1_shape'], kernel_size=params['conv1_kernel_size'],
                  padding=params['padding'],
                  name='Conv1D')(input)
    x = BatchNormalization()(x)
    x = Activation(params['motif_activation'])(x)
    x = MaxPooling1D(params['conv1_pool_size'])(x)

    x = Flatten()(x)

    # First dense layer
    x = kl.Dense(params['dense_shape'], name='Dense_a')(x)
    x = BatchNormalization()(x)
    x = Activation(params['dense_activation'])(x)
    x = Dropout(params['dropout_prob'])(x)

    # Second dense layer
    x = kl.Dense(params['dense_shape'], name='Dense_b')(x)
    x = BatchNormalization()(x)
    x = Activation(params['dense_activation'])(x)
    x = Dropout(params['dropout_prob'])(x)

    bottleneck = x

    # heads per task (2iL and SL enhancer activities)
    tasks = ['2iL', 'SL']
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


def ExplaiNN():
    """
    ExplaiNN architecture from Novakosky et al, 2022
    """

    # Define parameters for the encoder
    params = {
        'padding': 'same',
        'conv1_kernel_size': 19,
        'conv1_shape': 1,
        'conv1_pool_size': 10,
        'num_of_motifs': 100,
        'motif_activation': 'exponential',
        'dense_activation': 'relu',
        'lr': 0.002
    }

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))

    # Each CNN unit represents a motif
    cnns = []

    for i in range(params['num_of_motifs']):
        # 1st convolutional layer
        cnn_x = kl.Conv1D(params['conv1_shape'], kernel_size=params['conv1_kernel_size'],
                          padding=params['padding'], name=str('cnn_' + str(i)))(input)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation(params['motif_activation'])(cnn_x)
        cnn_x = MaxPooling1D(pool_size=7, strides=7)(cnn_x)
        cnn_x = Flatten()(cnn_x)

        # 1st FC layer
        cnn_x = kl.Dense(20, name=str('FC_' + str(i) + '_a'))(cnn_x)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation(params['dense_activation'])(cnn_x)
        cnn_x = Dropout(0.3)(cnn_x)

        # 2nd FC layer
        cnn_x = kl.Dense(1, name=str('FC_' + str(i) + '_b'))(cnn_x)
        cnn_x = BatchNormalization()(cnn_x)
        cnn_x = Activation(params['dense_activation'])(cnn_x)
        cnn_x = Flatten()(cnn_x)

        cnns.append(cnn_x)

    cnns = kl.concatenate(cnns)

    tasks = ['2iL', 'SL']
    outputs = []
    for task in tasks:
        outputs.append(kl.Dense(1, activation='linear',
                       name=str('Dense_' + task))(cnns))

    model = keras.models.Model([input], outputs)
    model.compile(keras.optimizers.Adam(learning_rate=params['lr']),
                  loss=['mse', 'mse'],
                  loss_weights=[1, 1],
                  metrics=[Pearson])

    return model


def DeepSTARR():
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

    input = kl.Input(shape=(SEQUENCE_SIZE, ALPHABET_SIZE))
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

    tasks = ['2iL', 'SL']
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


def train(model, model_type, replicate):
    # Create a unique identifier
    model_id = model_type + "_rep" + str(replicate)

    # Create folder for output
    model_output_folder = output_folder + model_id + "/"
    os.makedirs(model_output_folder, exist_ok=True)

    # Determine the number of sequences in training and validation (For generator)
    num_samples_train = utils.count_lines_in_file(
        file_folder + "Sequences_activity_Train.txt") - 1
    num_samples_val = utils.count_lines_in_file(
        file_folder + "Sequences_activity_Val.txt") - 1
    num_samples_test = utils.count_lines_in_file(
        file_folder + "Sequences_activity_Test.txt") - 1

    # Data for train and validation sets
    datagen_train = data_gen(file_folder + "Sequences_Train.fa",
                             file_folder + "Sequences_activity_Train.txt", BATCH_SIZE)
    datagen_val = data_gen(file_folder + "Sequences_Val.fa",
                           file_folder + "Sequences_activity_Val.txt", BATCH_SIZE)

    # Fit model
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
    print(history.history)

    # Save plots for performance and loss
    plot_scatterplot(history, 'Dense_2iL_Pearson', 'val_Dense_2iL_Pearson', 'PCC', 'epoch',
                     'Model performance 2iL (Pearson)', model_output_folder + 'Model_' + model_id + '_2iL_pearson.png')
    plot_scatterplot(history, 'Dense_SL_Pearson', 'val_Dense_SL_Pearson', 'PCC', 'epoch',
                     'Model performance SL (Pearson)', model_output_folder + 'Model_' + model_id + '_SL_pearson.png')

    plot_scatterplot(history, 'Dense_2iL_loss', 'val_Dense_2iL_loss', 'loss', 'epoch',
                     'Model loss 2iL', model_output_folder + 'Model_' + model_id + '_2iL_loss.png')
    plot_scatterplot(history, 'Dense_SL_loss', 'val_Dense_SL_loss', 'Dense_2iL_loss', 'epoch',
                     'Model loss SL', model_output_folder + 'Model_' + model_id + '_SL_loss.png')

    # Create correlation plots
    val_correlation_2il, val_correlation_sl = plot_prediction_vs_actual(
        model, file_folder + "Sequences_Val.fa", file_folder + "Sequences_activity_Val.txt", model_output_folder + 'Model_' + model_id + "_Val", num_samples_val)
    train_correlation_2il, train_correlation_sl = plot_prediction_vs_actual(
        model, file_folder + "Sequences_Train.fa", file_folder + "Sequences_activity_Train.txt", model_output_folder + 'Model_' + model_id + "_Train", num_samples_train)
    test_correlation_2il, test_correlation_sl = plot_prediction_vs_actual(
        model, file_folder + "Sequences_Test.fa", file_folder + "Sequences_activity_Test.txt", model_output_folder + 'Model_' + model_id + "_Test", num_samples_test)
    
    # Save correlation information to file
    print("write to file")
    epochs_total = len(history.history['val_Dense_2iL_Pearson'])
    write_to_file(model_id + "\t" + model_type + "\t" + str(replicate) + "\t" + str(history.history['Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(history.history['Dense_SL_Pearson'][epochs_total-1]) + "\t" + str(
        history.history['val_Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(history.history['val_Dense_SL_Pearson'][epochs_total-1]) + "\t" + str(test_correlation_2il) + "\t" + str(test_correlation_sl) + "\n")
    write_to_file(model_id + "\t" + model_type + "\t" + str(replicate) + "\t" + str(history.history['Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(
        history.history['val_Dense_2iL_Pearson'][epochs_total-1]) + "\t" + str(test_correlation_sl) + "\n")


def train_motif_db_linear_model(replicate, model_type="MotifDBLinearModel"):
    model = MotifDBLinearModel()
    train(model, model_type, replicate)


def train_motif_learned_linear_model(replicate, model_type="MotifLearnedLinearModel"):
    model = MotifLearnedLinearModel()
    train(model, model_type, replicate)


def train_motif_db_deepstarr(replicate, model_type="MotifDBDeepSTARR"):
    model = MotifDBDeepSTARR()
    train(model, model_type, replicate)


def train_motif_learned_deepstarr(replicate, model_type="MotifDeepSTARR"):
    model = MotifLearnedDeepSTARR()
    train(model, model_type, replicate)


def train_explainn(replicate, model_type="ExplaiNN"):
    model = ExplaiNN()
    train(model, model_type, replicate)


def train_deepstarr(replicate, model_type="DeepSTARR"):
    model = DeepSTARR()
    train(model, model_type, replicate)


def train_deepstarr_linear_model(replicate, model_type="MotifDeepSTARRNoFC"):
    model = MotifDeepSTARRLearnedLinearModel()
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
    for x, y in data_gen(fasta_file, activity_file, BATCH_SIZE, order=True):
        Y_0 = np.concatenate((Y_0, y[0]), axis=0)
        Y_1 = np.concatenate((Y_1, y[1]), axis=0)
        count += 1
        if count > (num_samples / BATCH_SIZE):
            break

    Y = [Y_0, Y_1]

    # Get model predictions
    data_generator = data_gen(
        fasta_file, activity_file, BATCH_SIZE, order=True)
    Y_pred = model.predict(
        data_generator, steps=math.ceil(num_samples / BATCH_SIZE))

    # Calculate PCC
    correlation_2il = stats.pearsonr(Y[0], Y_pred[0].squeeze())[0]
    correlation_sl = stats.pearsonr(Y[1], Y_pred[1].squeeze())[0]

    # Plot 2iL correlation (density)
    df_2il = pd.DataFrame({'measured': Y[0], 'predicted': Y_pred[0].squeeze()})
    values = np.vstack([df_2il['measured'], df_2il['predicted']])
    kernel = stats.gaussian_kde(values)(values)
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(
        data=df_2il,
        x="measured",
        y="predicted",
        c=kernel,
        cmap="viridis",
        ax=ax)
    plt.savefig(output_file_prefix + '_2iL_correlation_depth.png')
    plt.clf()

    # Plot SL correlation (density)
    df_sl = pd.DataFrame({'measured': Y[1], 'predicted': Y_pred[1].squeeze()})
    values = np.vstack([df_sl['measured'], df_sl['predicted']])
    kernel = stats.gaussian_kde(values)(values)
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.scatterplot(
        data=df_sl,
        x="measured",
        y="predicted",
        c=kernel,
        cmap="viridis",
        ax=ax)
    plt.savefig(output_file_prefix + '_SL_correlation_depth.png')
    plt.clf()
    
    # Plot correlation between predictions
    correlation_2il_sl = stats.pearsonr(Y_pred[0].squeeze(), Y_pred[1].squeeze())[0]
    fig, ax = plt.subplots()
    ax.scatter(Y_pred[0].squeeze(), Y_pred[1].squeeze(), s=1)
    ax.set_title("2iL vs SL Predictions")
    ax.set_xlabel('Predicted (2iL)')
    ax.set_ylabel('Predicted (SL)')
    at = AnchoredText("PCC:" + str(correlation_2il_sl),
                      prop=dict(size=15), frameon=True, loc='upper left')
    at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    ax.add_artist(at)
    plt.savefig(output_file_prefix + '_2iL_vs_SL_predictions.png')
    plt.clf()

    # Plot correlation between measurements
    correlation_2il_sl = stats.pearsonr(Y[0], Y[1])[0]
    fig, ax = plt.subplots()
    ax.scatter(Y[0], Y[1], s=1)
    ax.set_title("2iL vs SL Measurements")
    ax.set_xlabel('Measured (2iL)')
    ax.set_ylabel('Measured (SL)')
    at = AnchoredText("PCC:" + str(correlation_2il_sl),
                      prop=dict(size=15), frameon=True, loc='upper left')
    at.patch.set_boxstyle("round,pad=0.,rounding_size=0.2")
    ax.add_artist(at)
    plt.savefig(output_file_prefix + '_2iL_vs_SL_measurements.png')
    plt.clf()


    # Plot 2iL correlation
    fig, ax = plt.subplots()
    ax.scatter(Y[0], Y_pred[0].squeeze())
    ax.set_title("2iL Correlation")
    ax.set_xlabel('Measured')
    ax.set_ylabel('Predicted')
    at = AnchoredText("PCC:" + str(correlation_2il),
                      prop=dict(size=15), frameon=True, loc='upper left')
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
    at = AnchoredText("PCC:" + str(correlation_sl),
                      prop=dict(size=15), frameon=True, loc='upper left')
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
