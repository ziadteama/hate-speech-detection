"""Neural hate speech classifier trained from scratch (no pretrained weights).

Bidirectional GRU over word embeddings + a character-level CNN, max/mean pooled,
with class-weighted loss. Uses the same 80/20 split (random_state=42) as the baseline.
"""
import sys
import json
import random
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from train_baseline import clean, LABELS

torch.manual_seed(0); random.seed(0); np.random.seed(0)
torch.set_num_threads(2)
MAX_WORDS, MAX_CHARS = 40, 160


class Vocab:
    def __init__(self, seqs, min_count):
        c = Counter(t for s in seqs for t in s)
        self.itos = ["<pad>", "<unk>"] + [t for t, n in c.most_common() if n >= min_count]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, seq, max_len):
        ids = [self.stoi.get(t, 1) for t in seq][:max_len]
        return ids + [0] * (max_len - len(ids))


class Net(nn.Module):
    def __init__(self, n_words, n_chars, n_classes=3):
        super().__init__()
        self.wemb = nn.Embedding(n_words, 200, padding_idx=0)
        self.gru = nn.GRU(200, 128, batch_first=True, bidirectional=True)
        self.cemb = nn.Embedding(n_chars, 32, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(32, 96, k, padding=k // 2) for k in (3, 5, 7)])
        self.drop = nn.Dropout(0.4)
        self.out = nn.Linear(256 * 2 + 96 * 3, n_classes)

    def forward(self, w, c):
        mask = (w != 0).unsqueeze(-1).float()
        h, _ = self.gru(self.drop(self.wemb(w)))
        hmax = (h - (1 - mask) * 1e4).max(1).values
        hmean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        ce = self.cemb(c).transpose(1, 2)
        cfeat = torch.cat([torch.relu(conv(ce)).max(-1).values for conv in self.convs], 1)
        return self.out(self.drop(torch.cat([hmax, hmean, cfeat], 1)))


def tensors(texts, wv, cv):
    w = torch.tensor([wv.encode(t.split(), MAX_WORDS) for t in texts])
    c = torch.tensor([cv.encode(list(t), MAX_CHARS) for t in texts])
    return w, c


def predict(model, w, c, bs=512):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.softmax(model(w[i:i + bs], c[i:i + bs]), -1)
                          for i in range(0, len(w), bs)])


def main(path):
    df = pd.read_csv(path)
    df["text"] = df["tweet"].astype(str).map(clean)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["class"], test_size=0.2, stratify=df["class"], random_state=42)
    # carve a validation set out of training data for early stopping
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=0)

    wv = Vocab([t.split() for t in X_tr], min_count=2)
    cv = Vocab([list(t) for t in X_tr], min_count=5)
    Wtr, Ctr = tensors(X_tr, wv, cv); Ytr = torch.tensor(y_tr.values)
    Wva, Cva = tensors(X_va, wv, cv)
    Wte, Cte = tensors(X_te, wv, cv)

    model = Net(len(wv.itos), len(cv.itos))
    counts = np.bincount(y_tr, minlength=3)
    weights = torch.tensor((counts.sum() / (3 * counts)) ** 0.5, dtype=torch.float)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    best, best_state, patience = -1, None, 0
    for epoch in range(1, 16):
        model.train()
        perm = torch.randperm(len(Wtr))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Wtr[idx], Ctr[idx]), Ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        va_f1 = f1_score(y_va, predict(model, Wva, Cva).argmax(1).numpy(), average="macro")
        print(f"epoch {epoch:2d}  loss {loss.item():.3f}  val macro-F1 {va_f1:.3f}", flush=True)
        if va_f1 > best:
            best, patience = va_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 3:
                break

    model.load_state_dict(best_state)
    pred = predict(model, Wte, Cte).argmax(1).numpy()
    print(classification_report(y_te, pred, target_names=LABELS, digits=3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(y_te, pred), index=LABELS, columns=LABELS))
    metrics = {"macro_f1": f1_score(y_te, pred, average="macro"),
               "hate_f1": f1_score(y_te, pred, labels=[0], average="macro")}
    print(json.dumps(metrics, indent=2))
    torch.save({"state": best_state, "words": wv.itos, "chars": cv.itos}, "model_neural.pt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labeled_data.csv")
