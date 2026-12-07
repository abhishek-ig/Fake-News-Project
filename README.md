# Fake News Detection System

An end-to-end Natural Language Processing (NLP) and Machine Learning web application that classifies news headlines and articles as **Potentially Real** or **Potentially Fake** along with a confidence score.

## Overview

Manual fact-checking cannot keep pace with the volume of unverified content published across social media and online news portals. This project implements a complete supervised text-classification pipeline—from NLTK text preprocessing and TF-IDF feature extraction to controlled classifier benchmarking and real-time deployment using Flask.

### Key Features
* **NLP Preprocessing Pipeline:** Lower-casing, URL and HTML tag removal, punctuation/digit stripping, English stop-word filtering, and WordNet lemmatisation (`preprocess.py`).
* **TF-IDF Feature Representation:** Unigram and bigram extraction (`ngram_range=(1, 2)`) with sublinear term-frequency scaling and a 50,000-feature vocabulary cap.
* **Multi-Classifier Benchmarking:** Systematic evaluation of six Scikit-learn classifiers on an 80/20 stratified split using Accuracy, Precision, Recall, F1-score, ROC-AUC, and execution time (`train_models.py`).
* **Interactive Web Interface:** Lightweight Flask web server (`app.py`) serving predictions and confidence percentages in real time.

---

## Dataset

The models were trained and evaluated on the **ISOT Fake News Dataset** (*Fake and Real News Dataset*):
* **Real News (`True.csv`):** 21,197 cleaned articles (`label = 0`)
* **Fake News (`Fake.csv`):** 17,902 cleaned articles (`label = 1`)
* **Total Cleaned Articles:** 39,099 (after deduplication and filtering short entries)
* **Train / Test Split:** 80% training (31,279 articles) / 20% testing (7,820 articles), stratified with `random_state = 42`

> **Note:** Due to GitHub file size limits, the raw CSV files are excluded via `.gitignore`. Download `True.csv` and `Fake.csv` from Kaggle and place them inside the `data/` directory before running `train_models.py`.

---

## Experimental Results

All six classifiers were evaluated on the identical 7,820-article held-out test set:

| Classifier | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) | ROC-AUC (%) | Train Time (s) | Predict Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Passive Aggressive** | **99.59** | **99.55** | **99.55** | **99.55** | **99.99** | 39.05 | **3.80** |
| Linear SVM | 99.55 | 99.55 | 99.47 | 99.51 | 99.98 | 39.13 | 4.45 |
| Decision Tree | 99.54 | 99.47 | 99.53 | 99.50 | 99.54 | 57.87 | 3.83 |
| Logistic Regression | 99.42 | 99.39 | 99.36 | 99.37 | 99.98 | 39.81 | 3.85 |
| Random Forest | 99.34 | 99.63 | 98.91 | 99.27 | 99.98 | 56.16 | 4.49 |
| Multinomial Naive Bayes | 96.32 | 95.57 | 96.42 | 96.00 | 99.25 | **33.86** | 4.38 |

* **Best Model:** **Passive Aggressive Classifier** (`99.59%` Accuracy, `99.55%` F1-score, `16` False Positives, `16` False Negatives).

---

## Project Structure

```text
fake_news_detection/
├── data/                        # Place True.csv and Fake.csv here (ignored by Git)
├── model/                       # Saved pipeline (.joblib), results.csv, and evaluation plots
├── templates/
│   └── index.html               # Front-end interface
├── app.py                       # Flask web server and /predict API route
├── preprocess.py                # Shared NLTK text cleaning module
├── train_models.py              # Model training, benchmarking, and chart generation
├── requirements.txt             # Python dependencies
└── README.md
```

---

## Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/abhishek-ig/fake_news_detection.git
cd fake_news_detection
```

### 2. Create a virtual environment and install dependencies
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Train the models (optional if `model/fake_news_model.joblib` is already present)
Place `True.csv` and `Fake.csv` in `data/` and run:
```bash
python train_models.py
```

### 4. Start the Flask web application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser, paste a news headline or full article (minimum 5 words), and click **Analyse**.

---

## Limitations & Disclaimer
* **Style-Based Detection:** The classifier evaluates linguistic and stylistic patterns learned from the training corpus rather than verifying claims against external fact-checking databases. Outputs represent a probabilistic indicator (*Potentially Real* or *Potentially Fake*) rather than definitive proof.
* **Language & Domain Scope:** Trained exclusively on English-language news articles from the ISOT dataset; performance may vary on short headlines without body context, non-English text, or out-of-domain news sources.
##THIS IS MY COLLEGE PROJECT FOR THIS SEMESTER
