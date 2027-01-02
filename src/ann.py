"""
ann.py  -  Phase 3, ANN (feed-forward neural network)
Poora article EK vector ban kar andar jata hai. ANN ko sirf ye pata hota hai ke
kaun se words aaye, unki TARTEEB nahi (RNN aur LSTM se yahi asal farq hai).

    article -> vector -> Linear -> ReLU -> Dropout -> Linear -> 4 scores

Vector do tareeqon se (--input):
    tfidf    : har word ka TF-IDF weight (sab se aam --features words).
               Vectorizer sirf TRAIN par fit hota hai, taake test ke words na dikhein.
    skipgram : Phase 2 ke word vectors ka average (100 numbers)

Run:
    python src/ann.py --sample 5000                  # jaldi check
    python src/ann.py --features 10000               # poora data
    python src/ann.py --input tfidf --test           # chuna hua model: test set + save

Settings sirf VALIDATION par chunte hain. --test sirf aakhri model ke liye.
"""
import argparse

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from count_vectors import build_tfidf
from evaluate import evaluate
from split import LABELS, ROOT, SEED, load_splits
from train_utils import fit, predict, set_seed
from vectorize import vectorize


class ANNClassifier(nn.Module):
    def __init__(self, n_inputs, hidden=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden),      # har hidden neuron = saare inputs ka weighted sum
            nn.ReLU(),                        # negative -> 0; is se model seedhi line se aage seekhta hai
            nn.Dropout(dropout),              # training mein kuch neurons band, taake ratta na lagaye
            nn.Linear(hidden, len(LABELS)))   # 4 categories ke scores

    def forward(self, x):
        return self.net(x)


def make_features(parts, method, max_features=20_000):
    """parts = (train, val, test). Return: teeno ke float32 matrices, aur vectorizer (ya None)."""
    if method == "tfidf":
        vec, _ = build_tfidf(parts[0]["clean_text"], min_df=2, max_features=max_features)
        return [vec.transform(p["clean_text"]).astype(np.float32).toarray() for p in parts], vec
    return [np.stack([vectorize(t, method, already_clean=True) for t in p["clean_text"]])
            .astype(np.float32) for p in parts], None


def make_loader(X, df, batch_size=64, shuffle=False):
    data = TensorDataset(torch.from_numpy(X), torch.tensor(df["y"].to_numpy(), dtype=torch.long))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="sirf itne articles (jaldi check)")
    ap.add_argument("--input", choices=["tfidf", "skipgram"], default="tfidf")
    ap.add_argument("--features", type=int, default=20_000, help="TF-IDF ke kitne words")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test", action="store_true", help="test set par evaluate aur save")
    args = ap.parse_args()

    set_seed(SEED)
    parts = train, val, test = load_splits(args.sample)
    (X_train, X_val, X_test), vectorizer = make_features(parts, args.input, args.features)
    model = ANNClassifier(X_train.shape[1], hidden=args.hidden)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"train={X_train.shape} val={X_val.shape} test={X_test.shape}  trainable parameters={n_params:,}")

    history = fit(model, make_loader(X_train, train, shuffle=True),
                  make_loader(X_val, val, batch_size=256), epochs=args.epochs, lr=args.lr)
    best = min(history, key=lambda h: h["val_loss"])
    print(f"best epoch {best['epoch']}: val_loss={best['val_loss']:.4f} val_acc={best['val_accuracy']:.4f}")

    if args.test:
        _, y_true, y_pred = predict(model, make_loader(X_test, test, batch_size=256))
        settings = dict(vars(args), n_inputs=X_train.shape[1], trainable_parameters=n_params, seed=SEED)
        name = f"ann_{args.input}" + (f"_sample{args.sample}" if args.sample else "")
        evaluate(name, y_true, y_pred, history, {"settings": settings})
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")
        if vectorizer is not None:                   # Phase 4 ka predict.py isay load karta hai
            joblib.dump(vectorizer, ROOT / "models" / f"{name}_vectorizer.joblib")


if __name__ == "__main__":
    main()
