"""Classify text with the trained ensembles.

Usage:
    python predict.py "some tweet text" ["another one" ...]          # 2-class: abusive vs clean (default)
    python predict.py --three-class "some tweet text" [...]           # 3-class: hate / offensive / neither
"""
import os
import sys

import joblib
import numpy as np
import torch

from train_baseline import clean, LABELS
from train_neural import Vocab, Net, tensors, predict

LABELS2 = ["clean", "abusive"]


def _load_nets(path, n_classes):
    nets = []
    for n in torch.load(path, weights_only=False):
        wv, cv = Vocab([], 1), Vocab([], 1)
        wv.itos, cv.itos = n["words"], n["chars"]
        wv.stoi = {t: i for i, t in enumerate(wv.itos)}
        cv.stoi = {t: i for i, t in enumerate(cv.itos)}
        net = Net(len(wv.itos), len(cv.itos), n_classes=n_classes)
        net.load_state_dict(n["state"])
        nets.append((net, wv, cv))
    return nets


class FinalModel:
    """3-class stacked ensemble (hate / offensive / neither)."""

    def __init__(self, folder="final_model"):
        self.__dict__.update(joblib.load(os.path.join(folder, "linear_and_stacker.joblib")))
        self.nets = _load_nets(os.path.join(folder, "neural_nets.pt"), 3)

    def predict_proba(self, texts, already_clean=False):
        texts = list(texts) if already_clean else [clean(t) for t in texts]
        X = self.vectorizer.transform(texts)
        neural = np.mean([predict(net, *tensors(texts, wv, cv)).numpy() for net, wv, cv in self.nets], 0)
        base = [self.lr.predict_proba(X), self.svm.predict_proba(X), self.nbsvm.predict_proba(X), neural]
        p = self.stacker.predict_proba(np.log(np.hstack(base) + 1e-6))
        z = np.exp(np.log(p + 1e-9) + self.offsets)   # tuned decision offsets
        return z / z.sum(1, keepdims=True)


class BinaryModel:
    """2-class stacked ensemble (abusive vs clean). Returns P(abusive) and the tuned threshold."""

    def __init__(self, folder="final_model_binary"):
        self.__dict__.update(joblib.load(os.path.join(folder, "linear_and_stacker.joblib")))
        self.nets = _load_nets(os.path.join(folder, "neural_nets.pt"), 2)

    def predict_abusive(self, texts, already_clean=False):
        texts = list(texts) if already_clean else [clean(t) for t in texts]
        X = self.vectorizer.transform(texts)
        neural = np.mean([predict(net, *tensors(texts, wv, cv)).numpy()[:, 1] for net, wv, cv in self.nets], 0)
        P = np.column_stack([self.lr.predict_proba(X)[:, 1], self.svm.predict_proba(X)[:, 1],
                             self.nbsvm.predict_proba(X), neural])
        P = np.clip(P, 1e-6, 1 - 1e-6)
        return self.stacker.predict_proba(np.log(P / (1 - P)))[:, 1]


if __name__ == "__main__":
    args = sys.argv[1:]
    three = "--three-class" in args or not os.path.exists("final_model_binary/linear_and_stacker.joblib")
    texts = [a for a in args if a != "--three-class"] or ["have a lovely day everyone"]
    if three:
        for text, p in zip(texts, FinalModel().predict_proba(texts)):
            scores = ", ".join(f"{l} {s:.2f}" for l, s in zip(LABELS, p))
            print(f"{LABELS[p.argmax()].upper():>9}  [{scores}]  <- {text}")
    else:
        model = BinaryModel()
        for text, p in zip(texts, model.predict_abusive(texts)):
            label = LABELS2[int(p >= model.threshold)]
            print(f"{label.upper():>8}  [abusive {p:.2f}, threshold {model.threshold:.2f}]  <- {text}")
