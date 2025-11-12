import tensorflow as tf
from tensorflow.keras import Model, layers
from dataclasses import dataclass

@dataclass
class TSTCCConfig:
    timesteps: int = 28
    feature_dim: int = 6
    enc_units: int = 64
    proj_dim: int = 64
    dropout: float = 0.2
    temperature: float = 0.1

class TSTCCEncoder(Model):
    def __init__(self, cfg: TSTCCConfig):
        super().__init__()
        self.cfg = cfg
        self.net = tf.keras.Sequential([
            layers.GRU(cfg.enc_units, return_sequences=True),
            layers.Dropout(cfg.dropout),
            layers.GRU(cfg.enc_units, return_sequences=False),
            layers.Dense(cfg.proj_dim, activation=None)
        ])

    def call(self, x, training=None):
        z = self.net(x, training=training)
        z = tf.math.l2_normalize(z, axis=-1)
        return z

def augment_jitter(x, sigma=0.01):
    noise = tf.random.normal(tf.shape(x), stddev=sigma)
    return x + noise

def augment_scaling(x, sigma=0.1):
    factor = tf.random.normal([tf.shape(x)[0], 1, tf.shape(x)[2]], mean=1.0, stddev=sigma)
    return x * factor

def info_nce(z1, z2, temperature=0.1):
    logits = tf.matmul(z1, z2, transpose_b=True) / temperature
    labels = tf.range(tf.shape(z1)[0])
    return tf.reduce_mean(tf.keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True))

def temporal_context_contrastive_loss(z1, z2, temperature=0.1):
    return info_nce(z1, z2, temperature)

def pretrain_tstcc(encoder: TSTCCEncoder, ds, epochs=20, temperature=0.1, lr=1e-3, verbose=1):
    opt = tf.keras.optimizers.Adam(lr)
    for ep in range(1, epochs+1):
        losses = []
        for xb in ds:
            with tf.GradientTape() as tape:
                x1 = augment_jitter(augment_scaling(xb))
                x2 = augment_jitter(augment_scaling(xb))
                z1 = encoder(x1, training=True)
                z2 = encoder(x2, training=True)
                loss = temporal_context_contrastive_loss(z1, z2, temperature)
            grads = tape.gradient(loss, encoder.trainable_variables)
            opt.apply_gradients(zip(grads, encoder.trainable_variables))
            losses.append(loss.numpy())
        if verbose:
            print(f"[TSTCC] epoch {ep:03d} loss={sum(losses)/max(1,len(losses)):.4f}")
    return encoder

def build_linear_eval_head(input_dim):
    inp = layers.Input(shape=(input_dim,))
    x = layers.Dense(64, activation='relu')(inp)
    out = layers.Dense(1, activation='sigmoid')(x)
    m = Model(inp, out)
    m.compile(optimizer='adam', loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC(name='auc')])
    return m
