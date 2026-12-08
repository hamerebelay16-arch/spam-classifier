"""
Interactive CLI and helper function for classifying text messages as spam or ham.

Run from the project root (after running `python src/train.py`):
    python src/predict.py
"""

from functools import lru_cache
from pathlib import Path

import joblib

try:
    from src.train import clean_text
except ImportError:
    from train import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"
LABEL_NAMES = {0: "ham", 1: "spam"}


@lru_cache(maxsize=1)
def _load_artifacts(
    model_path: Path = MODEL_PATH,
    vectorizer_path: Path = VECTORIZER_PATH,
) -> tuple[object, object]:
    """Load the saved classifier and TF-IDF vectorizer once and cache them in memory."""
    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python src/train.py` first to generate "
            f"'{model_path.name}' and '{vectorizer_path.name}'."
        )
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_message(text: str) -> tuple[str, float]:
    """Classify a text message and return (label, confidence_score).

    Args:
        text: Raw SMS or text message to classify.

    Returns:
        A tuple of ("spam" | "ham", confidence) where confidence is between 0.0 and 1.0.
    """
    model, vectorizer = _load_artifacts()
    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])

    probabilities = model.predict_proba(features)[0]
    predicted_idx = int(probabilities.argmax())
    label = LABEL_NAMES[predicted_idx]
    confidence = float(probabilities[predicted_idx])
    return label, confidence


def main() -> None:
    """Run a simple command-line loop to classify user-entered messages."""
    # Load artifacts upfront so missing-file errors surface immediately
    _load_artifacts()
    print("SMS Spam Classifier — type a message to test it (type 'quit' to exit).\n")

    while True:
        try:
            user_text = input("Enter message: ")
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_text.strip().lower() == "quit":
            print("Goodbye!")
            break

        if not user_text.strip():
            print("Please enter a non-empty message (or type 'quit' to exit).\n")
            continue

        label, confidence = predict_message(user_text)
        print(f"Prediction: {label.upper()} (confidence: {confidence:.1%})\n")


if __name__ == "__main__":
    main()
