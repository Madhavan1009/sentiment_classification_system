# Lifecycle stage 7/9 - Inference (shared predictor)
"""
A small Predictor that loads the saved model + tokenizer ONCE and scores raw text.
Both the interactive CLI and the FastAPI service use it, so inference behaves
identically everywhere - and the SAME tokenizer used in training is reused here,
which is what keeps predictions valid.
"""

from tensorflow.keras.models import load_model

from src.utils import paths
from src.data.preprocess import to_padded, load_tokenizer


class Predictor:
    def __init__(self):
        self.model = load_model(paths.MODEL_PATH)
        self.tokenizer = load_tokenizer()

    def predict(self, text):
        """Return sentiment label and confidence for one piece of text."""
        padded = to_padded(self.tokenizer, [str(text)])
        prob = float(self.model.predict(padded, verbose=0).ravel()[0])
        sentiment = "positive" if prob >= 0.5 else "negative"
        # Confidence: how far the probability is from the 0.5 decision boundary.
        confidence = prob if sentiment == "positive" else 1.0 - prob
        return {"sentiment": sentiment, "confidence": round(confidence, 4),
                "probability": round(prob, 4)}


if __name__ == "__main__":
    p = Predictor()
    for t in ["an absolutely brilliant and moving film",
              "this movie was not good and i did not enjoy it"]:
        print(t, "->", p.predict(t))
