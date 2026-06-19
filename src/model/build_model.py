# Lifecycle stage 5 - Model Building (Embedding + LSTM / GRU)
"""
Define the neural networks. Both share the same shape:

    Embedding -> recurrent layer (LSTM or GRU) -> Dense(1, sigmoid)

  - Embedding: a LEARNED lookup table that turns each word id into a dense vector.
    Unlike Chapter 2's pre-trained Word2Vec/FastText, this embedding is trained
    from scratch as part of the model, specifically for sentiment.
  - LSTM / GRU: read the sequence one token at a time, carrying a memory of what
    came before. This is why they understand word ORDER - "not good" is read
    differently from "good". Plain RNNs forget long-range context because of the
    vanishing gradient problem; LSTM and GRU use gates to keep useful signal.
  - Dense(1, sigmoid): outputs a probability between 0 (negative) and 1 (positive).
"""

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, LSTM, GRU, Dense, Dropout

from src.utils import paths


def _compile(model):
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_lstm():
    """Embedding -> LSTM -> Dense sentiment classifier (the primary model)."""
    model = Sequential([
        # mask_zero=True tells the LSTM to ignore padding (id 0) timesteps, so the
        # sequence model reads only the real words - essential with post-padding.
        Embedding(input_dim=paths.VOCAB_SIZE, output_dim=paths.EMBEDDING_DIM, mask_zero=True),
        LSTM(paths.RNN_UNITS),
        Dropout(0.3),                      # reduce overfitting
        Dense(1, activation="sigmoid"),
    ])
    return _compile(model)


def build_gru():
    """Embedding -> GRU -> Dense classifier (the comparison model)."""
    model = Sequential([
        Embedding(input_dim=paths.VOCAB_SIZE, output_dim=paths.EMBEDDING_DIM, mask_zero=True),
        GRU(paths.RNN_UNITS),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    return _compile(model)


if __name__ == "__main__":
    m = build_lstm()
    m.summary()
