# Lifecycle stage 8 - Model Evaluation
"""
Load the saved model + tokenizer and measure performance on the held-out test set
(recreated with the same split as training). Reports overall accuracy, a
precision/recall/F1 breakdown per class, and the confusion matrix.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.models import load_model

from src.utils import paths
from src.data.load_data import load_data
from src.data.preprocess import to_padded, load_tokenizer


def evaluate():
    df = load_data().dropna(subset=["text", "label"]).reset_index(drop=True)
    X = df["text"].astype(str).tolist()
    y = df["label"].astype(int).values

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=paths.TEST_SIZE, random_state=paths.RANDOM_STATE, stratify=y
    )

    model = load_model(paths.MODEL_PATH)
    tokenizer = load_tokenizer()

    probs = model.predict(to_padded(tokenizer, X_test), verbose=0).ravel()
    preds = (probs >= 0.5).astype(int)

    print("Classification report:")
    print(classification_report(y_test, preds, target_names=["negative", "positive"]))

    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    cm_table = pd.DataFrame(
        cm,
        index=["actual_negative", "actual_positive"],
        columns=["pred_negative", "pred_positive"],
    )
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(cm_table)


if __name__ == "__main__":
    evaluate()
