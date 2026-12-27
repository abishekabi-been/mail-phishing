#!/usr/bin/env python3
"""
Simple Phishing Email Detector (Task 3 Mini Project)
Inspired by Asim Code's "Phishing Email Detection Code using Machine Learning in Python".

Requirements:
    pip install pandas scikit-learn
"""

from __future__ import annotations

import re

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

SUSPICIOUS_KEYWORDS = [
    "urgent",
    "verify",
    "suspended",
    "password",
    "click",
    "login",
    "bank",
    "account",
    "winner",
    "prize",
    "claim",
    "limited",
    "confirm",
    "security alert",
    "immediately",
    "locked",
    "refund",
    "otp",
]

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)

# Built-in sample dataset (1 = Phishing, 0 = Safe)
SAMPLE_DATA = [
    # Phishing emails
    ("URGENT: Your bank account has been suspended! Click http://fake-bank-login.com to verify your password immediately.", 1),
    ("Congratulations! You are our lucky winner of a $1000 prize. Claim now at http://free-gift-claim.net", 1),
    ("Security alert: Unusual login detected. Confirm your account details here: https://secure-update-login.xyz", 1),
    ("Your PayPal account is locked. Verify your identity immediately via www.paypal-check-now.info", 1),
    ("Action required: Update your password within 24 hours or your account will be closed. http://reset-pass-now.com", 1),
    ("You have a pending tax refund of $450. Click this link to claim immediately: http://irs-refund-portal.co", 1),
    ("Dear user, your mailbox is full. Login at http://webmail-verify-quota.net to keep your account active.", 1),
    ("Limited time offer! Verify your card details now and get instant cash back at http://bonus-rewards.click", 1),
    ("Urgent invoice overdue. Download the receipt and confirm payment at https://pay-invoice-fast.biz", 1),
    ("Your OTP verification failed. Re-enter your bank PIN and password at http://bank-otp-fix.com!", 1),
    ("Final warning: Your streaming subscription payment failed. Click www.stream-billing-update.net to avoid suspension.", 1),
    ("Claim your free iPhone prize today! Only 3 winners left. Visit http://win-phone-today.org immediately!", 1),
    # Safe (legitimate) emails
    ("Hi team, please find the meeting notes from today's sprint review attached. Let me know if anything is missing.", 0),
    ("Reminder: Our project presentation is scheduled for Friday at 10 AM in Room 204.", 0),
    ("Thanks for your order. Your books have shipped and will arrive by Tuesday.", 0),
    ("Hey, are we still on for lunch tomorrow around 1 PM near the campus cafeteria?", 0),
    ("Here is the monthly newsletter with upcoming tech workshops and community events.", 0),
    ("Please review the pull request for the login layout fix when you have a free moment.", 0),
    ("Your library book is due in three days. You can renew it at the front desk.", 0),
    ("Good morning everyone, tomorrow's lecture slides have been uploaded to the course portal.", 0),
    ("Hi Mom, I reached the hostel safely. I will call you this evening after class.", 0),
    ("Your dentist appointment is confirmed for Monday at 4:30 PM. Reply if you need to reschedule.", 0),
    ("Great work on the hackathon demo! Let's sync next week to plan the documentation.", 0),
    ("The server maintenance window is planned for Sunday from 2 AM to 4 AM IST.", 0),
]


def extract_features(texts: pd.Series) -> pd.DataFrame:
    """Extract simple numeric features (URLs, keywords, exclamations, length)."""
    rows = []
    for text in texts:
        lower = text.lower()
        url_count = len(URL_PATTERN.findall(text))
        keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower)
        exclamation_count = text.count("!")
        length = len(text)
        rows.append(
            {
                "url_count": url_count,
                "keyword_count": keyword_count,
                "exclamation_count": exclamation_count,
                "length": length,
            }
        )
    return pd.DataFrame(rows)


def combine_features(vectorizer: CountVectorizer, texts: pd.Series, fit: bool = False):
    """Combine bag-of-words text counts with extracted URL/keyword features."""
    text_matrix = vectorizer.fit_transform(texts) if fit else vectorizer.transform(texts)
    meta_df = extract_features(texts)
    meta_matrix = csr_matrix(meta_df.values)
    return hstack([text_matrix, meta_matrix]), meta_df


def train_model(df: pd.DataFrame):
    """Train a Multinomial Naive Bayes classifier and print evaluation metrics."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.25,
        random_state=42,
        stratify=df["label"],
    )

    vectorizer = CountVectorizer(stop_words="english")
    X_train_combined, _ = combine_features(vectorizer, X_train, fit=True)
    X_test_combined, _ = combine_features(vectorizer, X_test, fit=False)

    model = MultinomialNB()
    model.fit(X_train_combined, y_train)

    y_pred = model.predict(X_test_combined)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("=== Model Evaluation ===")
    print(f"Dataset size: {len(df)} emails ({len(X_train)} train / {len(X_test)} test)")
    print(f"Accuracy:     {accuracy * 100:.2f}%\n")

    print("Confusion Matrix (rows = Actual, cols = Predicted):")
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Safe", "Actual Phishing"],
        columns=["Pred Safe", "Pred Phishing"],
    )
    print(cm_df)
    print()

    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Safe", "Phishing"],
            zero_division=0,
        )
    )

    return model, vectorizer


def predict_email(model: MultinomialNB, vectorizer: CountVectorizer, email_text: str) -> None:
    """Classify a single email and print its extracted features."""
    combined, meta_df = combine_features(vectorizer, pd.Series([email_text]), fit=False)
    prediction = model.predict(combined)[0]
    label = "Phishing" if prediction == 1 else "Safe"
    feats = meta_df.iloc[0]

    print(f"\nPrediction: {label}")
    print(
        f"Features:   URLs={feats['url_count']}, "
        f"Suspicious Keywords={feats['keyword_count']}, "
        f"Exclamations={feats['exclamation_count']}, "
        f"Length={feats['length']} chars"
    )


def main() -> None:
    print("Simple Phishing Email Detector")
    print("------------------------------\n")

    df = pd.DataFrame(SAMPLE_DATA, columns=["text", "label"])
    model, vectorizer = train_model(df)

    print("--- Try Custom Emails (press Enter on empty line to quit) ---")
    while True:
        try:
            user_email = input("\nPaste email text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_email:
            print("Done.")
            break
        predict_email(model, vectorizer, user_email)


if __name__ == "__main__":
    main()
