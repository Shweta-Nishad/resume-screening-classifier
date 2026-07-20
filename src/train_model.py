"""
train_model.py
Trains a TF-IDF + Logistic Regression classifier on the resume dataset
and saves the trained model + vectorizer to the models/ folder.

Run:
    python src/train_model.py
"""

import os
import re
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    data_path = os.path.join("data", "resumes.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            "resumes.csv not found. Run 'python src/generate_dataset.py' first."
        )

    df = pd.read_csv(data_path)
    df["clean_text"] = df["resume_text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"],
        test_size=0.2, random_state=42, stratify=df["category"]
    )

    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    print(f"Test Accuracy: {acc:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, os.path.join("models", "resume_classifier.pkl"))
    joblib.dump(vectorizer, os.path.join("models", "tfidf_vectorizer.pkl"))
    print("\nModel and vectorizer saved to models/ folder.")


if __name__ == "__main__":
    main()
