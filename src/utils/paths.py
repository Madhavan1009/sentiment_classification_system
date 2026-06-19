# Lifecycle stage 1 - Business Understanding (project paths + hyperparameters)
"""
Central path + config helper. Every module resolves files through here, so the
code runs no matter which folder you launch it from. PROJECT_ROOT is computed
from this file's own location, never hard-coded.
"""

import os

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
SAMPLE_DIR = os.path.join(DATA_DIR, "sample")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Data files
SAMPLE_CSV = os.path.join(SAMPLE_DIR, "sample_reviews.csv")
# Real Stanford IMDB (optional): unpack aclImdb into data/raw/aclImdb/
ACLIMDB_DIR = os.path.join(RAW_DIR, "aclImdb")

# Saved artifacts - the two files the serve side loads (the "model store")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.keras")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pkl")

# Hyperparameters (kept in one place so the guide and code never disagree)
VOCAB_SIZE = 10000     # keep the 10k most frequent words
MAXLEN = 200           # pad / truncate every review to 200 tokens
EMBEDDING_DIM = 64     # size of the learned word vectors
RNN_UNITS = 64         # LSTM / GRU hidden units
EPOCHS = 5
BATCH_SIZE = 64
TEST_SIZE = 0.2
RANDOM_STATE = 42


def ensure_dirs():
    for folder in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODELS_DIR):
        os.makedirs(folder, exist_ok=True)
