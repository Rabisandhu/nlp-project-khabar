"""
split.py  -  Phase 3 aur 4 (shared)
cleaned.csv ko EK hi dafa train / validation / test mein baant-ta hai (70 / 15 / 15),
taake paanchon models (ANN, RNN, LSTM, Transformer, BERT) bilkul same articles par
train aur test hon.

- stratified : har hisse mein charon categories barabar
- seed = 42  : har laptop par same split
- duplicates : same text wale articles pehle hata dete hain, warna ek hi article
               train aur test dono mein aa sakta hai (data leakage)

Document ID = cleaned.csv / sample_raw.csv mein article ka row number (dono files ki
tarteeb same hai). Assignment 3 ke split ki IDs data/splits.json mein save hain, aur
Phase 4 se yahi file istemal hoti hai.

Run (split check karne ke liye):
    python src/split.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "cleaned.csv"
RAW_FILE = ROOT / "data" / "processed" / "sample_raw.csv"
SPLIT_FILE = ROOT / "data" / "splits.json"
SEED = 42

# label -> number. Order fixed hai taake har model ki confusion matrix same ho.
LABELS = ["Business & Economics", "Entertainment", "Science & Technology", "Sports"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def _load_clean():
    df = pd.read_csv(CLEAN_FILE, encoding="utf-8").dropna(subset=["clean_text"])
    df = df.drop_duplicates(subset="clean_text")
    df["y"] = df["label"].map(LABEL_TO_ID)
    return df


def _make_splits(df):
    """Assignment 3 wala asli split (seed se)."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["y"], random_state=SEED)
    return train, val, test


def load_splits(sample=None):
    """
    Return: (train, val, test) DataFrames, index = document ID, columns: clean_text, label, y
    sample=5000 -> sirf 5,000 articles (jaldi test karne ke liye).
    """
    df = _load_clean()
    if sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df["y"], random_state=SEED)
        return _make_splits(df)
    ids = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    return tuple(df.loc[ids[name]] for name in ("train", "val", "test"))


def add_raw_text(parts):
    """Transformer aur BERT ke liye: same documents ka ASLI text (raw_text column)."""
    raw = pd.read_csv(RAW_FILE, encoding="utf-8")
    text = raw["Headline"].fillna("") + " " + raw["News Text"].fillna("")
    out = []
    for part in parts:
        if not (raw.loc[part.index, "Category"] == part["label"]).all():
            raise ValueError("sample_raw.csv aur cleaned.csv ki rows match nahi kartin")
        out.append(part.assign(raw_text=text.loc[part.index]))
    return tuple(out)


if __name__ == "__main__":
    parts = dict(zip(("train", "val", "test"), load_splits()))
    for name, part in parts.items():
        print(f"{name:5s} {len(part):,}  {part['label'].value_counts().to_dict()}")
    ids = {name: set(part.index) for name, part in parts.items()}
    print("overlap:", len(ids["train"] & ids["val"]), len(ids["train"] & ids["test"]), len(ids["val"] & ids["test"]))
    again = _make_splits(_load_clean())
    print("seed 42 se dobara banane par same:", all(list(a.index) == list(b.index) for a, b in zip(again, parts.values())))
