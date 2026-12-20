"""
split.py  -  Phase 3 (shared)
cleaned.csv ko EK hi dafa train / validation / test mein baant-ta hai (70 / 15 / 15),
taake ANN, RNN aur LSTM teeno bilkul same articles par train aur test hon.

- stratified : har hisse mein charon categories barabar
- seed = 42  : har laptop par same split
- duplicates : same text wale articles pehle hata dete hain, warna ek hi article
               train aur test dono mein aa sakta hai (data leakage)

Run (sirf check ke liye, file save nahi hoti):
    python src/split.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CLEAN_FILE = ROOT / "data" / "processed" / "cleaned.csv"
SEED = 42

# label -> number. Order fixed hai taake har model ki confusion matrix same ho.
LABELS = ["Business & Economics", "Entertainment", "Science & Technology", "Sports"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def load_splits(sample=None):
    """
    Return: (train, val, test) DataFrames, columns: clean_text, label, y
    sample=5000 -> sirf 5,000 articles (jaldi test karne ke liye).
    """
    df = pd.read_csv(CLEAN_FILE, encoding="utf-8").dropna(subset=["clean_text"])
    df = df.drop_duplicates(subset="clean_text")
    df["y"] = df["label"].map(LABEL_TO_ID)
    if sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df["y"], random_state=SEED)
    train, rest = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["y"], random_state=SEED)
    return train, val, test


if __name__ == "__main__":
    for name, part in zip(("train", "val", "test"), load_splits()):
        print(f"{name:5s} {len(part):,}  {part['label'].value_counts().to_dict()}")
