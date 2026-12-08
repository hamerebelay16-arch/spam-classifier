"""
Training and evaluation pipeline for the SMS Spam Classifier.

Run from the project root:
    python src/train.py

This script:
1. Loads data/spam.csv and removes exact duplicate messages.
2. Encodes labels (ham = 0, spam = 1) and cleans text with clean_text().
3. Splits data into stratified 80/20 train and test sets (random_state=42).
4. Fits a TfidfVectorizer strictly on training messages to prevent data leakage.
5. Trains and evaluates Multinomial Naive Bayes and Logistic Regression.
6. Selects the highest-F1 model and saves model.pkl and vectorizer.pkl with joblib.
"""

import contextlib
from functools import lru_cache
import io
from pathlib import Path
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

# Built-in fallback stopwords so preprocessing still works offline if NLTK data is missing
FALLBACK_STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don",
    "should", "now", "d", "ll", "m", "o", "re", "ve", "y", "ain", "aren", "couldn", "didn",
    "doesn", "hadn", "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan",
    "shouldn", "wasn", "weren", "won", "wouldn",
}


@lru_cache(maxsize=1)
def get_stopwords() -> set[str]:
    """Return English stopwords from NLTK when available, otherwise use the built-in set."""
    try:
        import nltk
        from nltk.corpus import stopwords

        try:
            return set(stopwords.words("english"))
        except LookupError:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
    except Exception:
        return FALLBACK_STOPWORDS


def clean_text(text: str) -> str:
    """Lowercase text, strip punctuation/numbers, and remove stopwords."""
    stop_words = get_stopwords()
    normalized = str(text).lower()
    # Replace non-letter characters with spaces so adjacent words never merge together
    normalized = re.sub(r"[^a-z\s]", " ", normalized)
    tokens = [word for word in normalized.split() if word not in stop_words and len(word) > 1]
    return " ".join(tokens)


def load_and_prepare_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the SMS dataset, standardize column names, deduplicate, and preprocess text."""
    try:
        df = pd.read_csv(data_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(data_path, encoding="latin-1")

    df = df.iloc[:, :2].copy()
    df.columns = ["label", "message"]
    df = df.drop_duplicates().reset_index(drop=True)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    df["clean_message"] = df["message"].apply(clean_text)
    return df


def evaluate_model(name: str, model, X_train_vec, y_train, X_test_vec, y_test) -> tuple[object, dict]:
    """Fit a classifier on TF-IDF training features and compute test-set metrics."""
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
    }

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["ham (0)", "spam (1)"], digits=4))
    return model, metrics


def main() -> None:
    """Run the full training, evaluation, comparison, and artifact-saving pipeline."""
    print(f"Loading dataset from: {DATA_PATH}")
    df = load_and_prepare_data(DATA_PATH)
    print(f"Unique messages: {len(df)} (ham: {(df['label_num'] == 0).sum()}, spam: {(df['label_num'] == 1).sum()})")

    # Split 80/20 with stratification so train and test preserve the ~12.6% spam ratio
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    # Fit TF-IDF strictly on training data to avoid data leakage
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"TF-IDF vocabulary size: {len(vectorizer.vocabulary_):,} words")

    candidates = [
        ("Multinomial Naive Bayes", MultinomialNB()),
        ("Logistic Regression", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]

    trained_models = {}
    metrics_rows = []
    for name, estimator in candidates:
        fitted_model, metrics = evaluate_model(name, estimator, X_train_tfidf, y_train, X_test_tfidf, y_test)
        trained_models[name] = fitted_model
        metrics_rows.append(metrics)

    comparison_df = pd.DataFrame(metrics_rows).set_index("Model").sort_values(by="F1-Score", ascending=False)
    print("=== Model Comparison (Sorted by F1-Score) ===")
    print(comparison_df.round(4))

    best_model_name = comparison_df.index[0]
    best_model = trained_models[best_model_name]
    print(f"\nWinning model: {best_model_name} (F1-Score = {comparison_df.loc[best_model_name, 'F1-Score']:.4f})")

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved model to     : {MODEL_PATH}")
    print(f"Saved vectorizer to: {VECTORIZER_PATH}")


if __name__ == "__main__":
    main()
