# Lifecycle stage 7 - Model Testing (interactive predictions)
"""
Interactive command-line sentiment tester. Type a review and instantly see the
predicted sentiment and confidence. Loads the saved model + tokenizer once.
"""

from src.serve.predictor import Predictor


def main():
    predictor = Predictor()
    print("Sentiment model ready. Type a review (or 'q' to quit).")
    while True:
        text = input("\nReview: ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            print("Goodbye.")
            break
        if not text:
            print("Please type a review.")
            continue
        result = predictor.predict(text)
        print("Prediction: %s (confidence %.2f)" % (result["sentiment"], result["confidence"]))


if __name__ == "__main__":
    main()
