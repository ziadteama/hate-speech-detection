"""Two-class version: ABUSIVE (hate + offensive) vs CLEAN (neither).

Same stacked-ensemble recipe as train_ensemble.py, retrained directly on the 2-class labels:
TF-IDF logistic regression, calibrated linear SVM, NB-SVM and BiGRU + char-CNN (3 seeds),
combined by a logistic-regression stacker on 5-fold out-of-fold predictions, with the decision
threshold tuned on out-of-fold data. Same 80/20 split (random_state=42) as every other script.
Saves the model to final_model_binary/ and the scores to results_binary.json.
"""
import os
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

from train_baseline import clean
from train_neural import Vocab, Net, tensors, predict
from train_ensemble import tfidf

torch.set_num_threads(2)
LABELS2 = ["clean", "abusive"]
N_SEEDS, OUT = 3, "final_model_binary"


class NBSVM2:
    def fit(self, X, y):
        Xb = (X > 0).astype(np.float32)
        p = np.asarray(Xb[y == 1].sum(0) + 1).ravel()
        q = np.asarray(Xb[y == 0].sum(0) + 1).ravel()
        self.r = sparse.diags(np.log((p / p.sum()) / (q / q.sum())))
        self.m = LogisticRegression(max_iter=3000, C=2, class_weight="balanced").fit(Xb @ self.r, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba((X > 0).astype(np.float32) @ self.r)[:, 1]


def train_net(texts, y, seed, epochs=4):
    torch.manual_seed(seed); np.random.seed(seed)
    wv, cv = Vocab([t.split() for t in texts], 2), Vocab([list(t) for t in texts], 5)
    W, C = tensors(texts, wv, cv); Y = torch.tensor(y)
    model = Net(len(wv.itos), len(cv.itos), n_classes=2)
    counts = np.bincount(y, minlength=2)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor((counts.sum() / (2 * counts)) ** 0.5, dtype=torch.float))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(W))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss_fn(model(W[idx], C[idx]), Y[idx]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model, wv, cv


def fit_all(texts, y):
    vec = tfidf()
    X = vec.fit_transform(texts)
    return {"vectorizer": vec,
            "lr": LogisticRegression(max_iter=3000, C=4, class_weight="balanced").fit(X, y),
            "svm": CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3).fit(X, y),
            "nbsvm": NBSVM2().fit(X, y),
            "nets": [train_net(texts, y, s) for s in range(N_SEEDS)]}


def base_probs(models, texts):
    """Abusive-class probability from each base model -> array (n, 4)."""
    X = models["vectorizer"].transform(texts)
    neural = np.mean([predict(m, *tensors(texts, wv, cv)).numpy()[:, 1] for m, wv, cv in models["nets"]], 0)
    return np.column_stack([models["lr"].predict_proba(X)[:, 1], models["svm"].predict_proba(X)[:, 1],
                            models["nbsvm"].predict_proba(X), neural])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def scores(y, pred, prob=None):
    m = {"accuracy": accuracy_score(y, pred), "f1_abusive": f1_score(y, pred),
         "precision_abusive": precision_score(y, pred), "recall_abusive": recall_score(y, pred),
         "macro_f1": f1_score(y, pred, average="macro"), "weighted_f1": f1_score(y, pred, average="weighted")}
    if prob is not None:
        m["roc_auc"] = roc_auc_score(y, prob)
    return {k: round(float(v), 4) for k, v in m.items()}


def main(path):
    t0 = time.time()
    df = pd.read_csv(path)
    df["text"] = df["tweet"].astype(str).map(clean)
    # identical split to the 3-class experiments, then collapse labels
    X_tr, X_te, y3_tr, y3_te = train_test_split(
        df["text"], df["class"], test_size=0.2, stratify=df["class"], random_state=42)
    X_tr, X_te = X_tr.to_numpy(), X_te.to_numpy()
    y_tr, y_te = (y3_tr.to_numpy() != 2).astype(int), (y3_te.to_numpy() != 2).astype(int)

    oof = np.zeros((len(X_tr), 4))
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X_tr, y_tr)):
        oof[b] = base_probs(fit_all(X_tr[a], y_tr[a]), X_tr[b])
        print(f"fold {f + 1}/5 done  ({time.time() - t0:.0f}s)", flush=True)

    S = logit(oof)
    stacker = LogisticRegression(max_iter=2000, C=0.5).fit(S, y_tr)
    oof_stack = np.zeros(len(X_tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(S, y_tr):
        oof_stack[b] = LogisticRegression(max_iter=2000, C=0.5).fit(S[a], y_tr[a]).predict_proba(S[b])[:, 1]
    grid = np.arange(0.20, 0.81, 0.01)
    threshold = float(grid[np.argmax([accuracy_score(y_tr, oof_stack >= t) for t in grid])])
    print(f"tuned threshold (max OOF accuracy): {threshold:.2f}")

    models = fit_all(X_tr, y_tr)
    P = base_probs(models, X_te)
    p_final = stacker.predict_proba(logit(P))[:, 1]
    names = ["lr", "svm", "nbsvm", "neural"]
    results = {n: scores(y_te, P[:, i] >= 0.5, P[:, i]) for i, n in enumerate(names)}
    results["average_ensemble"] = scores(y_te, P.mean(1) >= 0.5, P.mean(1))
    results["stacked_tuned (final)"] = scores(y_te, p_final >= threshold, p_final)

    print("\nTEST set (4,957 tweets):")
    for n, m in results.items():
        print(f"{n:<24} acc {m['accuracy']:.4f}  F1(abusive) {m['f1_abusive']:.4f}  "
              f"macro {m['macro_f1']:.4f}  AUC {m['roc_auc']:.4f}")
    pred = (p_final >= threshold).astype(int)
    print("\n" + classification_report(y_te, pred, target_names=LABELS2, digits=4))
    print(pd.DataFrame(confusion_matrix(y_te, pred), index=LABELS2, columns=LABELS2))

    os.makedirs(OUT, exist_ok=True)
    nets = [{"state": m.state_dict(), "words": wv.itos, "chars": cv.itos} for m, wv, cv in models.pop("nets")]
    joblib.dump({**models, "stacker": stacker, "threshold": threshold}, f"{OUT}/linear_and_stacker.joblib", compress=3)
    torch.save(nets, f"{OUT}/neural_nets.pt")
    json.dump({"test": results, "threshold": threshold}, open("results_binary.json", "w"), indent=2)
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labeled_data.csv")
