"""Classify text with the final stacked ensemble (falls back to the baseline if it isn't built).

Usage:  python predict.py "some tweet text" ["another one" ...]
"""
import os
import sys

import joblib
import numpy as np
import torch

from train_baseline import clean, LABELS
from train_neural import Vocab, Net, predict


class FinalModel:
    def __init__(self, folder="final_model"):
        parts = joblib.load(os.path.join(folder, "linear_and_stacker.joblib"))
        self.__dict__.update(parts)
        self.nets = []
        for n in torch.load(os.path.join(folder, "neural_nets.pt"), weights_only=False):
            wv, cv = Vocab([], 1), Vocab([], 1)
            wv.itos, cv.itos = n["words"], n["chars"]
            wv.stoi = {t: i for i, t in enumerate(wv.itos)}
            cv.stoi = {t: i for i, t in enumerate(cv.itos)}
            net = Net(len(wv.itos), len(cv.itos))
            net.load_state_dict(n["state"])
            self.nets.append((net, wv, cv))

    def predict_proba(self, texts, already_clean=False):
        from train_neural import tensors
        texts = list(texts) if already_clean else [clean(t) for t in texts]
        X = self.vectorizer.transform(texts)
        neural = np.mean([predict(net, *tensors(texts, wv, cv)).numpy()
                          for net, wv, cv in self.nets], 0)
        base = [self.lr.predict_proba(X), self.svm.predict_proba(X), self.nbsvm.predict_proba(X), neural]
        p = self.stacker.predict_proba(np.log(np.hstack(base) + 1e-6))
        # tuned decision offsets are applied, then renormalised to give scores that sum to 1
        z = np.exp(np.log(p + 1e-9) + self.offsets)
        return z / z.sum(1, keepdims=True)


if __name__ == "__main__":
    texts = sys.argv[1:] or ["have a lovely day everyone"]
    if os.path.exists("final_model/linear_and_stacker.joblib"):
        probs = FinalModel().predict_proba(texts)
    else:
        probs = joblib.load("model_baseline.joblib").predict_proba([clean(t) for t in texts])
    for text, p in zip(texts, probs):
        scores = ", ".join(f"{l} {s:.2f}" for l, s in zip(LABELS, p))
        print(f"{LABELS[p.argmax()].upper():>9}  [{scores}]  <- {text}")
