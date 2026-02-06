"""
Config for HybridSentinet project.
Author: Kartik
"""

import os

# paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

for d in [DATA_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# dataset
DATASET_NAME = "imdb"
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 300
EMBEDDING_DIM = 128
TEST_SPLIT = 0.2
VALIDATION_SPLIT = 0.1

# preprocessing flags
REMOVE_STOPWORDS = True
LEMMATIZE = True
REMOVE_HTML = True
REMOVE_SPECIAL_CHARS = True
MIN_WORD_FREQUENCY = 2

# training
BATCH_SIZE = 64
EPOCHS = 8
LEARNING_RATE = 0.001
DROPOUT_RATE = 0.3
RANDOM_SEED = 42

# LSTM / BiLSTM
LSTM_UNITS = 128
BILSTM_UNITS = 64   # per direction, so total = 128

# CNN
CNN_FILTERS = 128
CNN_KERNEL_SIZES = [3, 4, 5]
POOL_SIZE = 2

# attention
ATTENTION_HEADS = 4
ATTENTION_DIM = 64

# proposed model specifics
HYBRID_CNN_FILTERS = 64
HYBRID_BILSTM_UNITS = 64
HYBRID_ATTENTION_HEADS = 4
HYBRID_DENSE_UNITS = 128

# callbacks
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
MIN_LR = 1e-6

# visualisation
FIGURE_DPI = 150
FIGURE_FORMAT = "png"
COLOR_PALETTE = [
    "#2196F3",
    "#FF5722",
    "#4CAF50",
    "#9C27B0",
    "#FF9800",
    "#00BCD4",
    "#E91E63",
]

MODEL_NAMES = [
    "Simple LSTM",
    "BiLSTM",
    "TextCNN",
    "CNN-LSTM",
    "CNN-BiLSTM",
    "HybridSentinet (Proposed)",
]

PROPOSED_MODEL = "HybridSentinet (Proposed)"
