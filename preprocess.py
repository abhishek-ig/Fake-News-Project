"""preprocess.py - text cleaning shared by training script and Flask app."""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<.*?>")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Lower-case, strip URLs/HTML/punctuation/numbers, remove stop
    words and lemmatise. Returns a single space-separated string."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = [
        LEMMATIZER.lemmatize(t)
        for t in text.split()
        if t not in STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)
