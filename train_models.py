"""train_models.py - compare classifiers for fake news detection."""

import os
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocess import clean_text

RANDOM_STATE = 42
os.makedirs("model", exist_ok=True)

# ---------------------------------------------------------------- data
real = pd.read_csv("data/True.csv").assign(label=0)
fake = pd.read_csv("data/Fake.csv").assign(label=1)
df = pd.concat([real, fake], ignore_index=True)
df = df.drop_duplicates(subset=["title", "text"]).dropna(subset=["text"])
df["content"] = (df["title"].fillna("") + " " + df["text"]).map(clean_text)
df = df[df["content"].str.split().str.len() > 3]

X_train, X_test, y_train, y_test = train_test_split(
    df["content"],
    df["label"],
    test_size=0.20,
    stratify=df["label"],
    random_state=RANDOM_STATE,
)

# ------------------------------------------------------------- models
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(C=10, max_iter=1000),
    "Linear SVM": LinearSVC(C=1.0),
    "Passive Aggressive": PassiveAggressiveClassifier(
        C=0.5, max_iter=1000, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
}


def make_pipeline(clf):
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=50000,
        sublinear_tf=True,
    )
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def positive_scores(pipe, X):
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return pipe.predict_proba(X)[:, 1]
    return pipe.decision_function(X)


# ------------------------------------------------------ train/evaluate
rows, fitted = [], {}
for name, clf in models.items():
    pipe = make_pipeline(clf)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_time = time.time() - t0
    t0 = time.time()
    y_pred = pipe.predict(X_test)
    pred_time = time.time() - t0
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    rows.append(
        {
            "Classifier": name,
            "Accuracy": accuracy_score(y_test, y_pred) * 100,
            "Precision": precision_score(y_test, y_pred) * 100,
            "Recall": recall_score(y_test, y_pred) * 100,
            "F1-score": f1_score(y_test, y_pred) * 100,
            "ROC-AUC": roc_auc_score(y_test, positive_scores(pipe, X_test)) * 100,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Train time (s)": fit_time,
            "Predict time (s)": pred_time,
        }
    )
    fitted[name] = pipe
    print(f"{name:25s} acc={rows[-1]['Accuracy']:.2f}  f1={rows[-1]['F1-score']:.2f}")

results = pd.DataFrame(rows).round(2)
results.to_csv("model/results.csv", index=False)
print(results.to_string(index=False))

# ----------------------------------------- save best model for Flask
best_name = results.sort_values("F1-score", ascending=False).iloc[0]["Classifier"]
joblib.dump(fitted[best_name], "model/fake_news_model.joblib")
print("Saved best model:", best_name)

# ----------------------------------------- summary counts and charts
print(
    f"\nDataset Summary -> Total clean: {len(df)} | "
    f"Real: {(df['label'] == 0).sum()} | Fake: {(df['label'] == 1).sum()}"
)
print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

results.plot(
    x="Classifier",
    y=["Accuracy", "F1-score"],
    kind="bar",
    figsize=(9, 5),
    ylim=(80, 100),
)
plt.title("Accuracy and F1-score Comparison of Classifiers")
plt.ylabel("Score (%)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("model/fig_5_1_comparison.png", dpi=300)
plt.close()

best_pipe = fitted[best_name]
ConfusionMatrixDisplay.from_predictions(
    y_test, best_pipe.predict(X_test), display_labels=["Real", "Fake"], cmap="Blues"
)
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("model/fig_5_2_confusion_matrix.png", dpi=300)
plt.close()
print(
    "Saved charts to model/fig_5_1_comparison.png and model/fig_5_2_confusion_matrix.png"
)
