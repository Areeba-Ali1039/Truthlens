# Roll No. 62 - Task 3: engineered features from a (reference, response) pair.
# Each function is small on purpose so you can explain it in the viva.
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

WORD = re.compile(r"[a-z0-9']+")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
NEGATIONS = {"not", "no", "never", "none", "n't", "cannot", "without", "neither", "nor"}


def words(text):
    return WORD.findall(text.lower())


def numbers(text):
    # "1,200" and "1200" are treated as the same number
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def count_negations(tokens):
    return sum(t in NEGATIONS or t.endswith("n't") for t in tokens)


def pair_features(ref, resp, tfidf):
    """Return a dict of numeric features for one (reference, response) pair."""
    rw, sw = words(ref), words(resp)
    ref_set, resp_set = set(rw), set(sw)
    ref_nums, resp_nums = numbers(ref), numbers(resp)
    ref_years, resp_years = set(YEAR.findall(ref)), set(YEAR.findall(resp))

    # cosine similarity of TF-IDF vectors (rows are L2-normalised -> dot product)
    v = tfidf.transform([ref, resp])
    cosine = float(v[0].multiply(v[1]).sum())

    union = len(ref_set | resp_set) or 1
    return {
        "ref_words": len(rw),
        "resp_words": len(sw),
        "resp_sentences": max(1, len(re.findall(r"[.!?]+", resp))),
        "avg_word_len": float(np.mean([len(w) for w in sw])) if sw else 0.0,
        "tfidf_cosine": cosine,
        "jaccard": len(ref_set & resp_set) / union,
        # share of response words that never appear in the reference
        "unsupported_ratio": len(resp_set - ref_set) / (len(resp_set) or 1),
        "len_ratio": len(sw) / (len(rw) or 1),
        "ref_numbers": len(ref_nums),
        "resp_numbers": len(resp_nums),
        # numbers the response states that the reference never states
        "number_mismatch": len(resp_nums - ref_nums),
        "year_mismatch": len(resp_years - ref_years),
        # difference in negation words (possible reversed meaning)
        "negation_mismatch": abs(count_negations(sw) - count_negations(rw)),
    }


def build_feature_frame(df, tfidf):
    import pandas as pd
    rows = [pair_features(r, s, tfidf) for r, s in zip(df["reference"], df["response"])]
    return pd.DataFrame(rows, index=df.index)


def fit_tfidf(train_df):
    """Fit TF-IDF on TRAINING text only (fitting on val/test would be leakage)."""
    tfidf = TfidfVectorizer(lowercase=True, stop_words="english",
                            max_features=20000, sublinear_tf=True)
    tfidf.fit(list(train_df["reference"]) + list(train_df["response"]))
    return tfidf
