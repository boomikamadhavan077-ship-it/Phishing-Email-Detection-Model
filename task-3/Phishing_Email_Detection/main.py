import re
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)

DATASET_PATH = "emails_dataset.csv"


def extract_email_features(text):
    """Extract simple URL and writing-pattern indicators."""
    text = str(text)
    urls = re.findall(r"https?://\S+|www\.\S+", text, flags=re.IGNORECASE)

    keywords = [
        "urgent", "verify", "password", "suspended", "blocked",
        "claim", "prize", "payment", "immediately", "account",
        "click", "refund", "winner", "confirm", "limited time",
        "one-time code", "processing fee"
    ]
    lower_text = text.lower()
    keyword_count = sum(lower_text.count(word) for word in keywords)

    ip_url = int(bool(re.search(
        r"https?://(?:\d{1,3}\.){3}\d{1,3}", text, re.IGNORECASE
    )))
    shortener = int(bool(re.search(
        r"(bit\.ly|tinyurl\.com|t\.co|goo\.gl)", text, re.IGNORECASE
    )))
    uppercase = sum(char.isupper() for char in text)
    letters = sum(char.isalpha() for char in text)

    return [
        len(urls), keyword_count, ip_url, shortener,
        text.count("!"), uppercase / max(letters, 1)
    ]


def build_features(texts, vectorizer, fit=False):
    if fit:
        text_matrix = vectorizer.fit_transform(texts)
    else:
        text_matrix = vectorizer.transform(texts)

    numeric_matrix = csr_matrix([
        extract_email_features(text) for text in texts
    ])
    return hstack([text_matrix, numeric_matrix])


def load_dataset():
    data = pd.read_csv(DATASET_PATH)
    required = {"email_text", "label"}

    if not required.issubset(data.columns):
        raise ValueError("CSV must contain email_text and label columns.")

    data = data.dropna(subset=["email_text", "label"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.title()

    if set(data["label"].unique()) != {"Phishing", "Safe"}:
        raise ValueError("Dataset must contain both Phishing and Safe labels.")

    return data


def main():
    print("=" * 58)
    print("          PHISHING EMAIL DETECTION MODEL")
    print("=" * 58)

    try:
        data = load_dataset()
    except FileNotFoundError:
        print("Dataset not found. Run: python create_dataset.py")
        return
    except ValueError as error:
        print(f"Dataset error: {error}")
        return

    print(f"Loaded {len(data)} email samples.")
    print("\nClass distribution:")
    print(data["label"].value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        data["email_text"], data["label"],
        test_size=0.25, random_state=42, stratify=data["label"]
    )

    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english",
        ngram_range=(1, 2), max_features=3000
    )

    train_features = build_features(X_train, vectorizer, fit=True)
    test_features = build_features(X_test, vectorizer)

    model = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    )
    model.fit(train_features, y_train)

    predictions = model.predict(test_features)
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "-" * 58)
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(
        y_test, predictions,
        labels=["Phishing", "Safe"], zero_division=0
    ))

    matrix = confusion_matrix(
        y_test, predictions, labels=["Phishing", "Safe"]
    )
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Phishing", "Safe"]
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Phishing Email Detection - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.show()
    print("Confusion matrix saved as confusion_matrix.png")

    print("\nTest a new email. Type 'exit' to stop.")
    while True:
        email = input("\nEmail text: ").strip()
        if email.lower() == "exit":
            print("Program closed.")
            break
        if not email:
            print("Please enter an email message.")
            continue

        features = build_features([email], vectorizer)
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = max(probabilities) * 100

        print(f"Result: {prediction}")
        print(f"Model confidence: {confidence:.2f}%")
        if prediction == "Phishing":
            print("Warning: Treat this email with caution.")
        else:
            print("No phishing pattern detected by this model.")
        print("This model is a learning tool, not a guarantee of safety.")


if __name__ == "__main__":
    main()
