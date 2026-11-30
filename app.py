"""app.py - Flask web application for fake news detection."""

import math

import joblib
from flask import Flask, jsonify, render_template, request

from preprocess import clean_text

app = Flask(__name__)
model = joblib.load("model/fake_news_model.joblib")
MIN_WORDS = 5


def fake_probability(text: str) -> float:
    """Return P(fake) in [0, 1]; use a logistic squash for margin models."""
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        return float(model.predict_proba([text])[0][1])
    score = float(model.decision_function([text])[0])
    return 1.0 / (1.0 + math.exp(-score))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    raw = (request.form.get("news") or "").strip()
    if len(raw.split()) < MIN_WORDS:
        return jsonify(error=f"Please enter at least {MIN_WORDS} words."), 400
    cleaned = clean_text(raw)
    if not cleaned:
        return jsonify(error="No usable text found in the input."), 400
    p_fake = fake_probability(cleaned)
    label = "Potentially Fake" if p_fake >= 0.5 else "Potentially Real"
    confidence = p_fake if p_fake >= 0.5 else 1.0 - p_fake
    return jsonify(label=label, confidence=round(confidence * 100, 1))


if __name__ == "__main__":
    app.run(debug=True)
