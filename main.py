# Lifecycle orchestration - train, compare, evaluate, and demo in one command.
"""
Run the full offline build pipeline:

  1. Train the LSTM      (load -> tokenize -> train -> save model + tokenizer)
  2. Compare a GRU       (same data, reports both accuracies)
  3. Evaluate            (classification report + confusion matrix)
  4. Demo predictions    (including a negation example to show order matters)

Run from the project root:
    python main.py

Then serve with:
    uvicorn src.api.app:app --reload
"""

from src.model.train import train, compare_gru
from src.model.evaluate import evaluate
from src.serve.predictor import Predictor


def main():
    print("\n=== STEP 1/4: Train the LSTM ===")
    train()

    print("\n=== STEP 2/4: Compare a GRU ===")
    compare_gru()

    print("\n=== STEP 3/4: Evaluate ===")
    evaluate()

    print("\n=== STEP 4/4: Demo predictions ===")
    predictor = Predictor()
    for text in [
        "an absolutely brilliant and moving film i loved it",
        "this movie was terrible and a complete waste of time",
        "this movie was not good and i did not enjoy it",
    ]:
        r = predictor.predict(text)
        print("  [%s  %.2f]  %s" % (r["sentiment"], r["confidence"], text))

    print("\nBuild complete. Start the API with: uvicorn src.api.app:app --reload")


if __name__ == "__main__":
    main()
