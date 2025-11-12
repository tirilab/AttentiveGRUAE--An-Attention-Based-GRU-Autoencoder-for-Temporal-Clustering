import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, GRU, Dropout, LayerNormalization,
                                     TimeDistributed, RepeatVector, MultiHeadAttention, BatchNormalization)
from tensorflow.keras import Model, regularizers

def build_attentive_gru_ae(timesteps=28, feature_dim=6, latent_dim=32):
    inputs = Input(shape=(timesteps, feature_dim))
    x = BatchNormalization()(inputs)
    gru1 = GRU(64, return_sequences=True, kernel_regularizer=regularizers.l2(1e-4))(x)
    gru1 = LayerNormalization()(gru1); gru1 = Dropout(0.3)(gru1)
    gru2 = GRU(64, return_sequences=True, kernel_regularizer=regularizers.l2(1e-4))(gru1)
    gru2 = LayerNormalization()(gru1 + gru2); gru2 = Dropout(0.3)(gru2)
    attn_output, attn_weights = MultiHeadAttention(num_heads=2, key_dim=16, name='attention_layer')(gru2, gru2, return_attention_scores=True)
    attn_output = LayerNormalization()(gru2 + attn_output); attn_output = Dropout(0.5)(attn_output)
    latent = GRU(latent_dim, return_sequences=False)(attn_output)
    latent = Dense(latent_dim, activation='relu', name='latent')(latent)
    pred = Dense(32, activation='relu')(latent); pred = Dropout(0.4)(pred)
    dep_pred = Dense(1, activation='sigmoid', name='dep_pred')(pred)
    decoder_input = RepeatVector(timesteps)(latent)
    dec = GRU(64, return_sequences=True)(decoder_input); dec = LayerNormalization()(dec)
    recon = TimeDistributed(Dense(feature_dim), name='recon')(dec)
    model = Model(inputs, [recon, dep_pred])
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0)
    model.compile(optimizer=optimizer,
                  loss={'recon':'mse','dep_pred':'binary_crossentropy'},
                  metrics={'dep_pred':['accuracy', tf.keras.metrics.AUC(name='auc')]},
                  loss_weights={'recon':0.7,'dep_pred':1.0})
    return model

def build_no_attention_gru_autoencoder(timesteps=28, feature_dim=6, latent_dim=32):
    inputs = Input(shape=(timesteps, feature_dim))
    x = BatchNormalization()(inputs)
    gru1 = GRU(64, return_sequences=True, kernel_regularizer=regularizers.l2(1e-4))(x)
    gru1 = LayerNormalization()(gru1); gru1 = Dropout(0.3)(gru1)
    gru2 = GRU(64, return_sequences=True, kernel_regularizer=regularizers.l2(1e-4))(gru1)
    gru2 = LayerNormalization()(gru1 + gru2); gru2 = Dropout(0.3)(gru2)
    latent = GRU(latent_dim, return_sequences=False)(gru2)
    latent = Dense(latent_dim, activation='relu', name='latent')(latent)
    pred = Dense(32, activation='relu')(latent); pred = Dropout(0.4)(pred)
    dep_pred = Dense(1, activation='sigmoid', name='dep_pred')(pred)
    decoder_input = RepeatVector(timesteps)(latent)
    dec = GRU(64, return_sequences=True)(decoder_input); dec = LayerNormalization()(dec)
    recon = TimeDistributed(Dense(feature_dim), name='recon')(dec)
    model = Model(inputs, [recon, dep_pred])
    opt = tf.keras.optimizers.Adam(learning_rate=1e-5, clipnorm=1.0)
    model.compile(opt, loss={'recon':'mse','dep_pred':'binary_crossentropy'},
                  metrics={'dep_pred':['accuracy', tf.keras.metrics.AUC(name='auc')]},
                  loss_weights={'recon':0.7,'dep_pred':1.0})
    return model

def build_ae_only(timesteps=28, feature_dim=6, latent_dim=32):
    inputs = Input(shape=(timesteps, feature_dim))
    x = GRU(64, return_sequences=True)(inputs); x = LayerNormalization()(x)
    x = GRU(64, return_sequences=False)(x)
    latent = Dense(latent_dim, name='latent')(x)
    x = RepeatVector(timesteps)(latent); x = GRU(64, return_sequences=True)(x)
    outputs = TimeDistributed(Dense(feature_dim))(x)
    model = Model(inputs, outputs); model.compile(optimizer='adam', loss='mse')
    return model

def build_ae_phase(timesteps=28, feature_dim=6, latent_dim=32):
    inputs = Input(shape=(timesteps, feature_dim))
    x = GRU(64, return_sequences=True)(inputs); x = LayerNormalization()(x)
    x = GRU(64, return_sequences=False)(x)
    latent = Dense(latent_dim, name='latent')(x)
    x = RepeatVector(timesteps)(latent); x = GRU(64, return_sequences=True)(x)
    outputs = TimeDistributed(Dense(feature_dim))(x)
    model = Model(inputs, outputs); model.compile(optimizer='adam', loss='mse'); return model

def build_classifier_on_latent(latent_dim=32):
    inputs = Input(shape=(latent_dim,))
    pred = Dense(32, activation='relu')(inputs); pred = Dropout(0.4)(pred)
    dep_pred = Dense(1, activation='sigmoid', name='dep_pred')(pred)
    model = Model(inputs, dep_pred)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model
