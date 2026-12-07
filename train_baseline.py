"""Hate speech detection baseline: TF-IDF + Logistic Regression.

Dataset: Davidson et al. (2017), ~25k tweets labelled
0 = hate speech, 1 = offensive language, 2 = neither.
"""
import re
import sys
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABELS = ["hate", "offensive", "neither"]


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"https?://\S+", " URL ", text)
    text = re.sub(r"@\w+", " USER ", text)
    text = re.sub(r"\brt\b", " ", text)
    text = re.sub(r"&#\d+;", " ", text)          # html-encoded emojis
    text = re.sub(r"[^a-z0-9#!?' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main(path):
    df = pd.read_csv(path)
    df["text"] = df["tweet"].astype(str).map(clean)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["text"], df["class"], test_size=0.2, stratify=df["class"], random_state=42)

    model = Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=2000, C=4, class_weight="balanced")),
    ])
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    print(f"Rows: {len(df)}  |  class counts: {df['class'].value_counts().sort_index().tolist()}")
    print(classification_report(y_te, pred, target_names=LABELS, digits=3))
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(confusion_matrix(y_te, pred), index=LABELS, columns=LABELS))

    metrics = {
        "macro_f1": f1_score(y_te, pred, average="macro"),
        "hate_f1": f1_score(y_te, pred, labels=[0], average="macro"),
    }
    print(json.dumps(metrics, indent=2))
    joblib.dump(model, "model_baseline.joblib")

    for s in ["I love spending time with my friends",
              "you are such an idiot lol",
              "all of those people should be wiped out, they are vermin"]:
        p = model.predict_proba([clean(s)])[0]
        print(f"{LABELS[p.argmax()]:>9} ({p.max():.2f})  <- {s}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/labeled_data.csv")
