# Lifecycle stage 3 - Data Understanding
"""
Load the labeled review corpus into a pandas DataFrame with columns text, label
(label: 1 = positive, 0 = negative).

Two sources, in priority order:
  1. The real Stanford IMDB dataset, if unpacked into data/raw/aclImdb/ (folders
     train/pos, train/neg, test/pos, test/neg, each a set of .txt files).
  2. The bundled synthetic sample data/sample/sample_reviews.csv, so the project
     runs out of the box with no download.

Note: in Google Colab we instead load full IMDB directly with TensorFlow
Datasets (see the notebook) - the saved artifacts come out identical, so the API
and this loader stay compatible.
"""

import os
import glob
import pandas as pd

from src.utils import paths


def _load_aclimdb(base_dir):
    """Read the Stanford aclImdb folder layout into a DataFrame."""
    records = []
    for split in ("train", "test"):
        for label_name, label in (("pos", 1), ("neg", 0)):
            folder = os.path.join(base_dir, split, label_name)
            if not os.path.isdir(folder):
                continue
            for txt_path in glob.glob(os.path.join(folder, "*.txt")):
                with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read().strip()
                if text:
                    records.append({"text": text, "label": label})
    return pd.DataFrame(records)


def load_data():
    """Load the review corpus, preferring real IMDB over the bundled sample."""
    if os.path.isdir(paths.ACLIMDB_DIR):
        df = _load_aclimdb(paths.ACLIMDB_DIR)
        if len(df) > 0:
            print("Loaded %d IMDB reviews from %s" % (len(df), paths.ACLIMDB_DIR))
            return df

    if not os.path.exists(paths.SAMPLE_CSV):
        raise FileNotFoundError(
            "No data found. Either unpack IMDB into data/raw/aclImdb/ or run: "
            "python data/sample/generate_sample_data.py"
        )

    df = pd.read_csv(paths.SAMPLE_CSV)
    print("Loaded %d sample reviews from %s" % (len(df), paths.SAMPLE_CSV))
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print("Label balance:\n", df["label"].value_counts())
