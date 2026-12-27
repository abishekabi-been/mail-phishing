# Simple Phishing Email Detector

A lightweight Python machine learning script for Task 3 (Thiranex Mini Project), inspired by Asim Code's *Phishing Email Detection Code using Machine Learning in Python* tutorial.

## Features

- **Built-in Balanced Dataset**: 24 sample emails (12 Phishing, 12 Safe) stored in a `pandas.DataFrame`—no external CSV required.
- **Feature Extraction**: Analyzes URL count (`http://`, `https://`, `www.`), suspicious phishing keywords, exclamation marks, and email length.
- **ML Classification (`MultinomialNB`)**: Combines `CountVectorizer` bag-of-words features with the extracted numeric features.
- **Evaluation Output**: Prints test accuracy, a labeled confusion matrix, and a full classification report (`precision`, `recall`, `f1-score`).
- **Interactive Mode**: Lets you paste custom email text to classify it as **Phishing** or **Safe** with its extracted feature breakdown.

## Setup & Usage

```bash
pip install pandas scikit-learn
python3 phishing_detector.py
```

When prompted, paste any email text to inspect its prediction and extracted features, or press Enter on an empty line to exit.
