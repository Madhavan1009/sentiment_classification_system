# Lifecycle stage 4 - Data Preparation (tokenization + padding)
"""
Turn raw review text into the fixed-length integer sequences a Keras model needs.

This is the Chapter 3 way of preparing text:
  1. A Tokenizer learns a vocabulary and maps each word to an integer id.
  2. texts_to_sequences turns each review into a list of those ids (a sequence).
  3. pad_sequences makes every sequence the same length (MAXLEN) by padding short
     ones and truncating long ones, so they stack into one rectangular array.

The fitted Tokenizer is SAVED (tokenizer.pkl) and reused at serve time, so a
review typed into the API is encoded with the exact same word->id mapping the
model trained on. Without that, the model would see different numbers than it
learned from and predictions would be meaningless.
"""

import pickle

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.utils import paths


def build_tokenizer(texts):
    """Fit a Tokenizer on training texts only (so the test set stays unseen)."""
    tokenizer = Tokenizer(num_words=paths.VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    return tokenizer


def to_padded(tokenizer, texts):
    """Convert texts to padded integer sequences of length MAXLEN."""
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences, maxlen=paths.MAXLEN, padding="post", truncating="post"
    )


def save_tokenizer(tokenizer, path=None):
    path = path or paths.TOKENIZER_PATH
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f)


def load_tokenizer(path=None):
    path = path or paths.TOKENIZER_PATH
    with open(path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    sample = ["this movie was fantastic", "a terrible and boring film"]
    tok = build_tokenizer(sample)
    print("Word index (first few):", dict(list(tok.word_index.items())[:6]))
    print("Padded shape:", to_padded(tok, sample).shape)
