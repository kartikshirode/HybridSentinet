"""
Data loading, cleaning and preprocessing for the IMDB dataset.
Author: Kartik
"""

import re
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from tqdm import tqdm

import config

# make sure nltk data is available
for _res in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{_res}")
    except LookupError:
        nltk.download(_res, quiet=True)


# --- text cleaning helpers ---

def remove_html_tags(text):
    if config.REMOVE_HTML:
        return BeautifulSoup(text, "html.parser").get_text(separator=" ")
    return text


def remove_special_characters(text):
    if not config.REMOVE_SPECIAL_CHARS:
        return text
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords_from_text(text, stop_words):
    if not config.REMOVE_STOPWORDS:
        return text
    return " ".join(w for w in text.split() if w.lower() not in stop_words)


def lemmatize_text(text, lemmatizer):
    if not config.LEMMATIZE:
        return text
    return " ".join(lemmatizer.lemmatize(w) for w in text.split())


def clean_text(text, stop_words, lemmatizer):
    """Full cleaning pipeline: lowercase -> html -> special chars -> stopwords -> lemma."""
    text = text.lower()
    text = remove_html_tags(text)
    text = remove_special_characters(text)
    text = remove_stopwords_from_text(text, stop_words)
    text = lemmatize_text(text, lemmatizer)
    return text


# --- loading ---

def load_imdb_dataset():
    """Load IMDB from Keras, decode integer sequences back to readable text."""
    print("=" * 60)
    print("LOADING IMDB DATASET")
    print("=" * 60)

    (train_data, train_labels), (test_data, test_labels) = tf.keras.datasets.imdb.load_data(
        num_words=config.MAX_VOCAB_SIZE
    )

    word_index = tf.keras.datasets.imdb.get_word_index()
    reverse_index = {v + 3: k for k, v in word_index.items()}
    reverse_index.update({0: "<PAD>", 1: "<START>", 2: "<UNK>", 3: "<UNUSED>"})

    def decode(seq):
        return " ".join(reverse_index.get(i, "<UNK>") for i in seq)

    train_texts = [decode(r) for r in tqdm(train_data, desc="Decoding train")]
    test_texts = [decode(r) for r in tqdm(test_data, desc="Decoding test")]

    print(f"\nTraining samples : {len(train_texts)}")
    print(f"Test samples     : {len(test_texts)}")
    print(f"Positive (train) : {int(sum(train_labels))}")
    print(f"Negative (train) : {len(train_labels) - int(sum(train_labels))}")

    return train_texts, np.array(train_labels), test_texts, np.array(test_labels)


def preprocess_texts(texts, desc="Processing"):
    """Apply clean_text to every element."""
    sw = set(stopwords.words("english"))
    lem = WordNetLemmatizer()
    return [clean_text(t, sw, lem) for t in tqdm(texts, desc=desc)]


def tokenize_and_pad(train_texts, test_texts):
    """Tokenize on train, transform both, pad to MAX_SEQUENCE_LENGTH."""
    print("\nTokenizing...")

    tok = Tokenizer(num_words=config.MAX_VOCAB_SIZE, oov_token="<OOV>")
    tok.fit_on_texts(train_texts)

    X_train = pad_sequences(tok.texts_to_sequences(train_texts),
                            maxlen=config.MAX_SEQUENCE_LENGTH,
                            padding="post", truncating="post")
    X_test = pad_sequences(tok.texts_to_sequences(test_texts),
                           maxlen=config.MAX_SEQUENCE_LENGTH,
                           padding="post", truncating="post")

    vocab = min(len(tok.word_index) + 1, config.MAX_VOCAB_SIZE)
    print(f"Vocabulary size : {vocab}")
    print(f"Train shape     : {X_train.shape}")
    print(f"Test shape      : {X_test.shape}")

    return X_train, X_test, tok


def prepare_data():
    """
    End-to-end pipeline: load -> clean -> tokenize -> split.
    Returns a dict with every artefact downstream code needs.
    """
    train_raw, train_labels, test_raw, test_labels = load_imdb_dataset()

    print("\n" + "=" * 60)
    print("PREPROCESSING TEXTS")
    print("=" * 60)
    train_clean = preprocess_texts(train_raw, desc="Cleaning train")
    test_clean = preprocess_texts(test_raw, desc="Cleaning test")

    print(f"\nSample (raw)   : {train_raw[0][:200]}...")
    print(f"Sample (clean) : {train_clean[0][:200]}...")

    print("\n" + "=" * 60)
    print("TOKENIZING AND PADDING")
    print("=" * 60)
    X_train_full, X_test, tokenizer = tokenize_and_pad(train_clean, test_clean)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, train_labels,
        test_size=config.VALIDATION_SPLIT,
        random_state=config.RANDOM_SEED,
        stratify=train_labels,
    )

    print(f"\nFinal split -> Train: {X_train.shape[0]}  "
          f"Val: {X_val.shape[0]}  Test: {X_test.shape[0]}")

    return {
        "X_train": X_train,   "X_val": X_val,   "X_test": X_test,
        "y_train": y_train,   "y_val": y_val,   "y_test": test_labels,
        "tokenizer": tokenizer,
        "train_texts_clean": train_clean,
        "test_texts_clean": test_clean,
        "train_texts_raw": train_raw,
        "test_texts_raw": test_raw,
    }


def get_sequence_length_stats(texts):
    """Quick stats on word-count distribution."""
    lengths = [len(t.split()) for t in texts]
    return {
        "mean": np.mean(lengths), "median": np.median(lengths),
        "std": np.std(lengths),   "min": np.min(lengths),
        "max": np.max(lengths),   "p95": np.percentile(lengths, 95),
    }


if __name__ == "__main__":
    data = prepare_data()
    print("\nDone! Keys:", list(data.keys()))
