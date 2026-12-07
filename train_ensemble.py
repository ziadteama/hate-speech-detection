"""Stacked ensemble for hate speech detection (no pretrained weights).

Base models (each produces 3-class probabilities):
  1. TF-IDF word+char  -> logistic regression
  2. TF-IDF word+char  -> calibrated linear SVM
  3. NB-SVM (naive-Bayes log-count-ratio features -> logistic regression, one-vs-rest)
  4. BiGRU + char-CNN neural net (from train_neural.py), several seeds

Out-of-fold (5-fold) predictions on the training set train a logistic-regression stacker,
and per-class decision offsets are tuned on those same OOF predictions to maximise macro F1.
The test set (same 80/20 split as the other scripts) is touched exactly once, at the end.
"""
import sys
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from train_baseline import clean, LABELS
from train_neural import Vocab, Net, tensors, predict

torch.set_num_threads(2)
N_SEEDS = 3


def tfidf():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=200_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
    ])


def fit_lr(Xtr, ytr, Xte):
    m = LogisticRegression(max_iter=3000, C=4, class_weight="balanced")
    return m.fit(Xtr, ytr).predict_proba(Xte)


def fit_svm(Xtr, ytr, Xte):
    m = CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3)
    return m.fit(Xtr, ytr).predict_proba(Xte)


class NBSVM:
    def fit(self, X, ytr):
        Xb = (X > 0).astype(np.float32)
        self.parts = []
        for k in range(3):
            y = (ytr == k).astype(int)
            p = np.asarray(Xb[y == 1].sum(0) + 1).ravel()
            q = np.asarray(Xb[y == 0].sum(0) + 1).ravel()
            r = sparse.diags(np.log((p / p.sum()) / (q / q.sum())))
            m = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(Xb @ r, y)
            self.parts.append((r, m))
        return self

    def predict_proba(self, X):
        Xb = (X > 0).astype(np.float32)
        out = np.column_stack([m.predict_proba(Xb @ r)[:, 1] for r, m in self.parts])
        return out / out.sum(1, keepdims=True)


def fit_nbsvm(Xtr, ytr, Xte):
    return NBSVM().fit(Xtr, ytr).predict_proba(Xte)


def fit_neural(tr_text, ytr, te_text, seed, epochs=4):
    torch.manual_seed(seed); np.random.seed(seed)
    wv = Vocab([t.split() for t in tr_text], 2)
    cv = Vocab([list(t) for t in tr_text], 5)
    W, C = tensors(tr_text, wv, cv); Y = torch.tensor(np.asarray(ytr))
    Wt, Ct = tensors(te_text, wv, cv)
    model = Net(len(wv.itos), len(cv.itos))
    counts = np.bincount(ytr, minlength=3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor((counts.sum() / (3 * counts)) ** 0.5, dtype=torch.float))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(epochs):   # 3-4 epochs was best on validation in train_neural.py
        model.train()
        perm = torch.randperm(len(W))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss_fn(model(W[idx], C[idx]), Y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return predict(model, Wt, Ct).numpy()


def base_predictions(tr_text, ytr, te_text):
    vec = tfidf()
    Xtr, Xte = vec.fit_transform(tr_text), vec.transform(te_text)
    preds = {"lr": fit_lr(Xtr, ytr, Xte), "svm": fit_svm(Xtr, ytr, Xte), "nbsvm": fit_nbsvm(Xtr, ytr, Xte)}
    preds["neural"] = np.mean([fit_neural(tr_text, ytr, te_text, s) for s in range(N_SEEDS)], 0)
    return preds


def tune_offsets(logp, y):
    """Grid-search additive log-prob offsets for hate and neither (offensive fixed at 0)."""
    best = (f1_score(y, logp.argmax(1), average="macro"), np.zeros(3))
    for a in np.arange(-1.5, 1.51, 0.1):
        for b in np.arange(-1.5, 1.51, 0.1):
            off = np.array([a, 0, b])
            f = f1_score(y, (logp + off).argmax(1), average="macro")
            if f > best[0]:
                best = (f, off)
    return best


def report(name, y, pred):
    m = {"macro_f1": f1_score(y, pred, average="macro"),
         "weighted_f1": f1_score(y, pred, average="weighted"),
         "accuracy": float((y == pred).mean()),
         "hate_f1": f1_score(y, pred, labels=[0], average="macro")}
    print(f"{name:<28} macro {m['macro_f1']:.3f}  weighted {m['weighted_f1']:.3f}  "
          f"acc {m['accuracy']:.3f}  hate {m['hate_f1']:.3f}", flush=True)
    return m


def main(path):
    t0 = time.time()
    df = pd.read_csv(path)
    df["text"] = df["tweet"].astype(str).map(clean)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["class"], test_size=0.2, stratify=df["class"], random_state=42)
    X_tr, X_te = X_tr.to_numpy(), X_te.to_numpy()
    y_tr, y_te = y_tr.to_numpy(), y_te.to_numpy()

    # 1) out-of-fold predictions on the training set
    names = ["lr", "svm", "nbsvm", "neural"]
    oof = {n: np.zeros((len(X_tr), 3)) for n in names}
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X_tr, y_tr)):
        p = base_predictions(X_tr[a], y_tr[a], X_tr[b])
        for n in names:
            oof[n][b] = p[n]
        print(f"fold {f + 1}/5 done  ({time.time() - t0:.0f}s)", flush=True)

    print("\nOut-of-fold (training set) scores:")
    for n in names:
        report(n, y_tr, oof[n].argmax(1))

    # 2) stacker + threshold tuning on OOF only
    S_tr = np.log(np.hstack([oof[n] for n in names]) + 1e-6)
    stacker = LogisticRegression(max_iter=2000, C=0.5).fit(S_tr, y_tr)
    oof_stack = np.zeros((len(X_tr), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(S_tr, y_tr):
        oof_stack[b] = LogisticRegression(max_iter=2000, C=0.5).fit(S_tr[a], y_tr[a]).predict_proba(S_tr[b])
    best_f1, offsets = tune_offsets(np.log(oof_stack + 1e-9), y_tr)
    print(f"stacker OOF macro F1 after tuning: {best_f1:.3f}  offsets {offsets.round(2).tolist()}")

    # 3) refit base models on full training set, evaluate on test once
    test = base_predictions(X_tr, y_tr, X_te)
    print("\nTEST set scores (4,957 tweets):")
    results = {n: report(n, y_te, test[n].argmax(1)) for n in names}
    avg = np.mean([test[n] for n in names], 0)
    results["average_ensemble"] = report("average ensemble", y_te, avg.argmax(1))
    S_te = np.log(np.hstack([test[n] for n in names]) + 1e-6)
    p_stack = stacker.predict_proba(S_te)
    results["stacked"] = report("stacked", y_te, p_stack.argmax(1))
    final = (np.log(p_stack + 1e-9) + offsets).argmax(1)
    results["stacked_tuned"] = report("stacked + tuned thresholds", y_te, final)

    print("\nFinal model:")
    print(classification_report(y_te, final, target_names=LABELS, digits=3))
    print(pd.DataFrame(confusion_matrix(y_te, final), index=LABELS, columns=LABELS))
    with open("results_ensemble.json", "w") as fh:
        json.dump({"test": results, "offsets": offsets.tolist()}, fh, indent=2)
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labeled_data.csv")
