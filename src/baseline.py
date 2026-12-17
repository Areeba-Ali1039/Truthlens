# Roll No. 62 - Tasks 3-5: dummy baseline + classical TF-IDF/feature model.
# Evaluated on VALIDATION only. The sealed test file is never opened here.
# NOTE: swap LogisticRegression for the model your instructor assigns you.
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import *
from features import build_feature_frame, fit_tfidf

train = pd.read_csv(TRAIN_CSV)
val = pd.read_csv(VAL_CSV)
y_tr, y_va = train["label"].values, val["label"].values

# ---- features --------------------------------------------------------------
tfidf = fit_tfidf(train)
Ftr = build_feature_frame(train, tfidf)[NUM_FEATURES]
Fva = build_feature_frame(val, tfidf)[NUM_FEATURES]
scaler = StandardScaler().fit(Ftr)           # fitted on train only

# response TF-IDF words + scaled numeric features, side by side
Xtr = hstack([tfidf.transform(train["response"]), csr_matrix(scaler.transform(Ftr))]).tocsr()
Xva = hstack([tfidf.transform(val["response"]), csr_matrix(scaler.transform(Fva))]).tocsr()


def report(name, y_true, prob, pred, seconds):
    cm = confusion_matrix(y_true, pred)
    out = {
        "model": name,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob) if len(set(prob)) > 1 else 0.5,
        "tn_fp_fn_tp": cm.ravel().tolist(),
        "train_seconds": round(seconds, 2),
    }
    print(json.dumps(out, indent=2))
    return out


results = {}

# ---- Version 1: dummy (most frequent class) ---------------------------------
t = time.time()
dummy = DummyClassifier(strategy="most_frequent").fit(Xtr, y_tr)
results["dummy"] = report("dummy_most_frequent", y_va, dummy.predict_proba(Xva)[:, 1],
                          dummy.predict(Xva), time.time() - t)

# ---- Version 3: scikit-learn logistic regression ----------------------------
t = time.time()
clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced",
                         random_state=SEED).fit(Xtr, y_tr)
prob = clf.predict_proba(Xva)[:, 1]
results["logreg"] = report("logreg_tfidf_features", y_va, prob,
                           (prob >= 0.5).astype(int), time.time() - t)

# ---- feature importance (largest coefficients) ------------------------------
names = list(tfidf.get_feature_names_out()) + NUM_FEATURES
coef = clf.coef_[0]
top = np.argsort(-np.abs(coef))[:15]
print("\nTop 15 features by |coefficient|:")
for i in top:
    print(f"  {names[i]:25s} {coef[i]:+.3f}")

joblib.dump({"tfidf": tfidf, "scaler": scaler, "clf": clf}, MODELS / "baseline_logreg.joblib")
json.dump(results, open(RESULTS / "baseline_val_metrics.json", "w"), indent=2)
