"""
All model architectures used in the comparative study.

1. Simple LSTM
2. BiLSTM
3. TextCNN     (Kim 2014 style)
4. CNN-LSTM
5. CNN-BiLSTM
6. HybridSentinet   (proposed)

Author: Kartik
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers
import config


# ---------- 1. Simple LSTM ----------

def build_simple_lstm(vocab_size=config.MAX_VOCAB_SIZE,
                      embedding_dim=config.EMBEDDING_DIM,
                      max_length=config.MAX_SEQUENCE_LENGTH):
    return tf.keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                         name="embedding"),
        layers.LSTM(config.LSTM_UNITS, dropout=config.DROPOUT_RATE,
                    recurrent_dropout=0.2, name="lstm"),
        layers.Dropout(config.DROPOUT_RATE, name="dropout"),
        layers.Dense(64, activation="relu", name="dense_hidden"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="Simple_LSTM")


# ---------- 2. BiLSTM ----------

def build_bilstm(vocab_size=config.MAX_VOCAB_SIZE,
                 embedding_dim=config.EMBEDDING_DIM,
                 max_length=config.MAX_SEQUENCE_LENGTH):
    return tf.keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                         name="embedding"),
        layers.Bidirectional(
            layers.LSTM(config.BILSTM_UNITS, dropout=config.DROPOUT_RATE,
                        recurrent_dropout=0.2),
            name="bilstm"),
        layers.Dropout(config.DROPOUT_RATE, name="dropout"),
        layers.Dense(64, activation="relu", name="dense_hidden"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="BiLSTM")


# ---------- 3. TextCNN ----------

def build_textcnn(vocab_size=config.MAX_VOCAB_SIZE,
                  embedding_dim=config.EMBEDDING_DIM,
                  max_length=config.MAX_SEQUENCE_LENGTH):
    inp = layers.Input(shape=(max_length,), name="input")
    emb = layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                           name="embedding")(inp)

    # parallel convolutions with different kernel sizes
    branches = []
    for k in config.CNN_KERNEL_SIZES:
        c = layers.Conv1D(config.CNN_FILTERS, k, activation="relu",
                          padding="valid", name=f"conv_k{k}")(emb)
        p = layers.GlobalMaxPooling1D(name=f"pool_k{k}")(c)
        branches.append(p)

    merged = layers.Concatenate(name="concat")(branches) if len(branches) > 1 else branches[0]
    x = layers.Dropout(config.DROPOUT_RATE, name="dropout")(merged)
    x = layers.Dense(64, activation="relu", name="dense_hidden")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)
    return Model(inp, out, name="TextCNN")


# ---------- 4. CNN-LSTM ----------

def build_cnn_lstm(vocab_size=config.MAX_VOCAB_SIZE,
                   embedding_dim=config.EMBEDDING_DIM,
                   max_length=config.MAX_SEQUENCE_LENGTH):
    return tf.keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                         name="embedding"),
        layers.Conv1D(config.CNN_FILTERS, 3, activation="relu", padding="same",
                      name="conv1d"),
        layers.MaxPooling1D(config.POOL_SIZE, name="maxpool"),
        layers.LSTM(config.LSTM_UNITS, dropout=config.DROPOUT_RATE,
                    recurrent_dropout=0.2, name="lstm"),
        layers.Dropout(config.DROPOUT_RATE, name="dropout"),
        layers.Dense(64, activation="relu", name="dense_hidden"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="CNN_LSTM")


# ---------- 5. CNN-BiLSTM ----------

def build_cnn_bilstm(vocab_size=config.MAX_VOCAB_SIZE,
                     embedding_dim=config.EMBEDDING_DIM,
                     max_length=config.MAX_SEQUENCE_LENGTH):
    return tf.keras.Sequential([
        layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                         name="embedding"),
        layers.Conv1D(config.CNN_FILTERS, 3, activation="relu", padding="same",
                      name="conv1d"),
        layers.MaxPooling1D(config.POOL_SIZE, name="maxpool"),
        layers.Bidirectional(
            layers.LSTM(config.BILSTM_UNITS, dropout=config.DROPOUT_RATE,
                        recurrent_dropout=0.2),
            name="bilstm"),
        layers.Dropout(config.DROPOUT_RATE, name="dropout"),
        layers.Dense(64, activation="relu", name="dense_hidden"),
        layers.Dense(1, activation="sigmoid", name="output"),
    ], name="CNN_BiLSTM")


# ---------- 6. HybridSentinet (proposed) ----------

class MultiHeadSelfAttention(layers.Layer):
    """Scaled dot-product multi-head self-attention."""

    def __init__(self, num_heads, d_model, **kwargs):
        super().__init__(**kwargs)
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads

        self.wq = layers.Dense(d_model)
        self.wk = layers.Dense(d_model)
        self.wv = layers.Dense(d_model)
        self.out_proj = layers.Dense(d_model)

    def _split_heads(self, x, batch):
        x = tf.reshape(x, (batch, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])

    def call(self, x, training=False):
        batch = tf.shape(x)[0]
        q = self._split_heads(self.wq(x), batch)
        k = self._split_heads(self.wk(x), batch)
        v = self._split_heads(self.wv(x), batch)

        scale = tf.math.sqrt(tf.cast(self.depth, tf.float32))
        scores = tf.matmul(q, k, transpose_b=True) / scale
        weights = tf.nn.softmax(scores, axis=-1)
        attended = tf.matmul(weights, v)

        attended = tf.transpose(attended, perm=[0, 2, 1, 3])
        concat = tf.reshape(attended, (batch, -1, self.d_model))
        return self.out_proj(concat)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_heads": self.num_heads, "d_model": self.d_model})
        return cfg


def build_hybrid_sentinet(vocab_size=config.MAX_VOCAB_SIZE,
                          embedding_dim=config.EMBEDDING_DIM,
                          max_length=config.MAX_SEQUENCE_LENGTH):
    """
    Proposed architecture:
      Embedding + SpatialDropout
        -> multi-scale CNN (k=3, k=5) with BN
        -> BiLSTM (return_sequences)
        -> multi-head self-attention + residual + LayerNorm
        -> dual pooling (avg + max)
        -> dense head -> sigmoid
    """
    inp = layers.Input(shape=(max_length,), name="input")

    # embedding
    emb = layers.Embedding(vocab_size, embedding_dim, input_length=max_length,
                           name="embedding")(inp)
    emb = layers.SpatialDropout1D(0.2, name="spatial_drop")(emb)

    # multi-scale cnn
    c3 = layers.Conv1D(config.HYBRID_CNN_FILTERS, 3, padding="same",
                       kernel_regularizer=regularizers.l2(1e-4), name="conv_k3")(emb)
    c3 = layers.BatchNormalization(name="bn_k3")(c3)
    c3 = layers.Activation("relu", name="relu_k3")(c3)

    c5 = layers.Conv1D(config.HYBRID_CNN_FILTERS, 5, padding="same",
                       kernel_regularizer=regularizers.l2(1e-4), name="conv_k5")(emb)
    c5 = layers.BatchNormalization(name="bn_k5")(c5)
    c5 = layers.Activation("relu", name="relu_k5")(c5)

    cnn_out = layers.Concatenate(name="cnn_concat")([c3, c5])

    # bilstm
    bi = layers.Bidirectional(
        layers.LSTM(config.HYBRID_BILSTM_UNITS, return_sequences=True,
                    dropout=config.DROPOUT_RATE, recurrent_dropout=0.2,
                    kernel_regularizer=regularizers.l2(1e-4)),
        name="bilstm")(cnn_out)

    # attention + residual
    att_dim = config.HYBRID_BILSTM_UNITS * 2
    att = MultiHeadSelfAttention(config.HYBRID_ATTENTION_HEADS, att_dim,
                                 name="mhsa")(bi)
    res = layers.Add(name="residual")([bi, att])
    res = layers.LayerNormalization(name="ln")(res)

    # dual pooling
    avg_p = layers.GlobalAveragePooling1D(name="avg_pool")(res)
    max_p = layers.GlobalMaxPooling1D(name="max_pool")(res)
    pooled = layers.Concatenate(name="pool_concat")([avg_p, max_p])

    # classifier head
    x = layers.Dense(config.HYBRID_DENSE_UNITS, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4), name="fc1")(pooled)
    x = layers.BatchNormalization(name="bn_fc1")(x)
    x = layers.Dropout(config.DROPOUT_RATE, name="drop1")(x)
    x = layers.Dense(64, activation="relu", name="fc2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    return Model(inp, out, name="HybridSentinet")


# ---------- factory ----------

_BUILDERS = {
    "Simple LSTM": build_simple_lstm,
    "BiLSTM": build_bilstm,
    "TextCNN": build_textcnn,
    "CNN-LSTM": build_cnn_lstm,
    "CNN-BiLSTM": build_cnn_bilstm,
    "HybridSentinet (Proposed)": build_hybrid_sentinet,
}


def get_model(name, vocab_size=config.MAX_VOCAB_SIZE):
    if name not in _BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(_BUILDERS)}")
    return _BUILDERS[name](vocab_size=vocab_size)


def compile_model(model, lr=config.LEARNING_RATE):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    for name in config.MODEL_NAMES:
        m = compile_model(get_model(name))
        print(f"\n{'='*60}\n{name}  ({m.count_params():,} params)\n{'='*60}")
        m.summary()
