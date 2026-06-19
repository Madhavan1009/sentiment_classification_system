# Lifecycle stage 6 - Model Training
"""
Train the sentiment model end to end and save the two artifacts the serve side
needs: sentiment_model.keras and tokenizer.pkl.

Steps: load reviews -> split into train/test -> fit the Tokenizer on TRAIN only
(so the test set stays truly unseen) -> pad both -> build the LSTM -> train with
the test set as validation -> report test accuracy -> save model + tokenizer.

This is the heavy step that benefits from a GPU; run it on Google Colab for the
full IMDB dataset, or locally on the bundled sample.
"""

import numpy as np
from sklearn.model_selection import train_test_split

from src.utils import paths
from src.data.load_data import load_data
from src.data.preprocess import build_tokenizer, to_padded, save_tokenizer
from src.model.build_model import build_lstm, build_gru


def _prepare():
    df = load_data()
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=paths.TEST_SIZE, random_state=paths.RANDOM_STATE, stratify=y
    )

    # Fit the tokenizer on the TRAINING text only - never show it the test set.
    tokenizer = build_tokenizer(X_train)
    X_train_pad = to_padded(tokenizer, X_train)
    X_test_pad = to_padded(tokenizer, X_test)
    return tokenizer, X_train_pad, np.array(y_train), X_test_pad, np.array(y_test)


def train():
    paths.ensure_dirs()
    tokenizer, X_train, y_train, X_test, y_test = _prepare()

    print("Building and training the LSTM model...")
    model = build_lstm()
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=paths.EPOCHS,
        batch_size=paths.BATCH_SIZE,
        verbose=2,
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print("LSTM test accuracy: %.4f" % acc)

    model.save(paths.MODEL_PATH)
    save_tokenizer(tokenizer)
    print("Saved: %s" % paths.MODEL_PATH)
    print("Saved: %s" % paths.TOKENIZER_PATH)
    return acc


def compare_gru():
    """Train a GRU on the same data and compare its accuracy with the LSTM."""
    tokenizer, X_train, y_train, X_test, y_test = _prepare()
    print("Training the GRU comparison model...")
    gru = build_gru()
    gru.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=paths.EPOCHS,
        batch_size=paths.BATCH_SIZE,
        verbose=0,
    )
    _, gru_acc = gru.evaluate(X_test, y_test, verbose=0)
    print("GRU test accuracy: %.4f" % gru_acc)
    return gru_acc


if __name__ == "__main__":
    train()
