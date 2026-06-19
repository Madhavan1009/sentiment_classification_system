# -*- coding: utf-8 -*-
"""
Generate a bundled synthetic movie-review sentiment dataset so the project runs
end to end with zero downloads.

Writes data/sample/sample_reviews.csv with columns: text, label
    label = 1  -> positive
    label = 0  -> negative

Design notes:
  - Reviews are assembled from positive / negative phrase pools that reuse
    sentiment vocabulary, so a small LSTM has enough signal to learn.
  - Some reviews include NEGATION ("not good", "never boring") on purpose, so the
    sequence model can show it understands word order - the whole point of using
    an LSTM over a bag-of-words approach.
  - ~1,000 balanced reviews is enough to train a small LSTM to a clear,
    above-baseline accuracy in a minute or two on CPU.

Regenerate with:
    python data/sample/generate_sample_data.py
"""
import csv
import os
import random

random.seed(42)

POSITIVE = [
    "this movie was absolutely fantastic and i loved every minute",
    "a brilliant film with a wonderful and moving story",
    "the acting was superb and the plot kept me hooked",
    "an amazing experience that i would happily watch again",
    "beautifully made with excellent performances throughout",
    "a delightful and heartwarming film that truly shines",
    "the direction was masterful and the soundtrack was gorgeous",
    "one of the best films i have seen this year",
    "genuinely funny clever and deeply satisfying from start to finish",
    "a stunning and powerful story with unforgettable characters",
    "the cast was incredible and every scene was a joy to watch",
    "highly recommended it exceeded all of my expectations",
]
# Positive reviews that rely on negation - order matters here
POSITIVE_NEGATION = [
    "this film was never boring and i enjoyed it completely",
    "not a single dull moment the whole way through",
    "i was not disappointed at all it was wonderful",
    "you will not regret watching this brilliant movie",
]

NEGATIVE = [
    "this movie was terrible and a complete waste of time",
    "a boring film with a weak and predictable plot",
    "the acting was awful and the story made no sense",
    "a disappointing experience that i would never watch again",
    "poorly made with dull performances throughout",
    "a dreadful and forgettable film that bored me to tears",
    "the direction was sloppy and the dialogue was painful",
    "one of the worst films i have ever sat through",
    "slow confusing and deeply frustrating from start to finish",
    "a messy and lifeless story with annoying characters",
    "the cast was wooden and every scene dragged on forever",
    "avoid this it failed to meet even my low expectations",
]
# Negative reviews that rely on negation
NEGATIVE_NEGATION = [
    "this film was not good and i did not enjoy it",
    "not worth the money or the time at all",
    "i can not recommend this disappointing movie",
    "it was never funny and never interesting",
]

CONNECTORS = ["", "honestly ", "overall ", "in the end ", "to be fair "]


def build_review(pool, neg_pool):
    parts = [random.choice(pool)]
    # ~40% of reviews mix in a negation phrase to teach word order
    if random.random() < 0.4:
        parts.append(random.choice(neg_pool))
    random.shuffle(parts)
    return (random.choice(CONNECTORS) + " ".join(parts)).strip()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = []
    for _ in range(500):
        rows.append({"text": build_review(POSITIVE, POSITIVE_NEGATION), "label": 1})
        rows.append({"text": build_review(NEGATIVE, NEGATIVE_NEGATION), "label": 0})
    random.shuffle(rows)

    out_path = os.path.join(here, "sample_reviews.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "label"])
        w.writeheader()
        w.writerows(rows)
    print("Wrote %d reviews to %s" % (len(rows), out_path))


if __name__ == "__main__":
    main()
