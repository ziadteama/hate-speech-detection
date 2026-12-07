"""Rebuild the final stacked ensemble (same procedure and seeds as train_ensemble.py)
and save every component to final_model/ so predict.py can use it.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.svm import LinearSVC

from train_baseline import clean
from train_neural import Vocab, Net, tensors, predict
from train_ensemble import tfidf, NBSVM, base_predictions, tune_offsets, report, N_SEEDS

torch.set_num_threads(2)
OUT = "final_model"


def train_neural_full(texts, y, seed, epochs=4):
    torch.manual_seed(seed); np.random.seed(seed)
    wv, cv = Vocab([t.split() for t in texts], 2), Vocab([list(t) for t in texts], 5)
    W, C = tensors(texts, wv, cv); Y = torch.tensor(y)
    model = Net(len(wv.itos), len(cv.itos))
    counts = np.bincount(y, minlength=3)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor((counts.sum() / (3 * counts)) ** 0.5, dtype=torch.float))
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
    return {"state": model.state_dict(), "words": wv.itos, "chars": cv.itos}


def main(path):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(path)
    df["text"] = df["tweet"].astype(str).map(clean)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["class"], test_size=0.2, stratify=df["class"], random_state=42)
    X_tr, X_te, y_tr, y_te = X_tr.to_numpy(), X_te.to_numpy(), y_tr.to_numpy(), y_te.to_numpy()
    names = ["lr", "svm", "nbsvm", "neural"]

    # stacker inputs: out-of-fold predictions (identical procedure to train_ensemble.py)
    oof = {n: np.zeros((len(X_tr), 3)) for n in names}
    for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X_tr, y_tr)):
        p = base_predictions(X_tr[a], y_tr[a], X_tr[b])
        for n in names:
            oof[n][b] = p[n]
        print(f"fold {f + 1}/5 done  ({time.time() - t0:.0f}s)", flush=True)
    S_tr = np.log(np.hstack([oof[n] for n in names]) + 1e-6)
    stacker = LogisticRegression(max_iter=2000, C=0.5).fit(S_tr, y_tr)
    oof_stack = np.zeros((len(X_tr), 3))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(S_tr, y_tr):
        oof_stack[b] = LogisticRegression(max_iter=2000, C=0.5).fit(S_tr[a], y_tr[a]).predict_proba(S_tr[b])
    _, offsets = tune_offsets(np.log(oof_stack + 1e-9), y_tr)

    # base models on the full training set, saved
    vec = tfidf()
    Xs = vec.fit_transform(X_tr)
    lr = LogisticRegression(max_iter=3000, C=4, class_weight="balanced").fit(Xs, y_tr)
    svm = CalibratedClassifierCV(LinearSVC(C=0.3, class_weight="balanced"), cv=3).fit(Xs, y_tr)
    nb = NBSVM().fit(Xs, y_tr)
    nets = [train_neural_full(X_tr, y_tr, s) for s in range(N_SEEDS)]
    joblib.dump({"vectorizer": vec, "lr": lr, "svm": svm, "nbsvm": nb,
                 "stacker": stacker, "offsets": offsets}, f"{OUT}/linear_and_stacker.joblib", compress=3)
    torch.save(nets, f"{OUT}/neural_nets.pt")

    # verify the saved model reproduces the test score
    from predict import FinalModel
    pred = FinalModel(OUT).predict_proba(list(X_te), already_clean=True).argmax(1)
    m = report("saved final model (test)", y_te, pred)
    json.dump(m, open(f"{OUT}/test_metrics.json", "w"), indent=2)
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labeled_data.csv")
