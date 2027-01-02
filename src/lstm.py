"""
lstm.py  -  Phase 3, LSTM (Rabi)
Article ke words ek ek kar ke LSTM mein jate hain; aakhri hidden state poore
article ka khulasa hai, us se 4 categories mein se ek chunte hain.

    ids -> Embedding (Phase 2 Skip-gram) -> LSTM -> Dropout -> Linear -> 4 scores

Run:
    python src/lstm.py --sample 5000                 # jaldi check
    python src/lstm.py                               # poora data, trainable embeddings
    python src/lstm.py --freeze                      # embeddings frozen
    python src/lstm.py --freeze --test               # chuna hua model: test set + save

Settings sirf VALIDATION par chunte hain. --test sirf aakhri model ke liye.
"""
import argparse

import torch
from torch import nn

from evaluate import evaluate
from sequences import MAX_LEN, PAD, load_embeddings, make_loader
from split import LABELS, ROOT, SEED, load_splits
from train_utils import fit, predict, set_seed


class LSTMClassifier(nn.Module):
    def __init__(self, embeddings, hidden=128, dropout=0.3, freeze=False):
        super().__init__()
        # clone: har model ki apni copy, warna do models aik hi table badal dete hain
        self.embedding = nn.Embedding.from_pretrained(embeddings.clone(), freeze=freeze, padding_idx=PAD)
        self.lstm = nn.LSTM(embeddings.shape[1], hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, len(LABELS))

    def forward(self, ids, lengths):
        ids = ids[:, :int(lengths.max())]                        # faltu PAD columns hatao
        states, _ = self.lstm(self.embedding(ids))               # [batch, len, hidden]
        # Har article ke ASLI aakhri word ka state lo, PAD ke baad wala nahi.
        # (pack_padded_sequence ka bhi yahi jawab hai, lekin CPU par ~10x slow tha)
        last = states[torch.arange(len(ids)), lengths - 1]       # [batch, hidden]
        return self.out(self.dropout(last))                      # [batch, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="sirf itne articles (jaldi check)")
    ap.add_argument("--freeze", action="store_true", help="embeddings train na hon")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test", action="store_true", help="test set par evaluate aur save")
    args = ap.parse_args()

    set_seed(SEED)
    train, val, test = load_splits(args.sample)
    word_to_id, embeddings = load_embeddings("skipgram")
    train_loader = make_loader(train, word_to_id, shuffle=True)
    val_loader = make_loader(val, word_to_id, batch_size=256)

    model = LSTMClassifier(embeddings, hidden=args.hidden, freeze=args.freeze)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"train={len(train):,} val={len(val):,} test={len(test):,}  trainable parameters={n_params:,}")

    history = fit(model, train_loader, val_loader, epochs=args.epochs, lr=args.lr)
    best = min(history, key=lambda h: h["val_loss"])
    print(f"best epoch {best['epoch']}: val_loss={best['val_loss']:.4f} val_acc={best['val_accuracy']:.4f}")

    if args.test:
        _, y_true, y_pred = predict(model, make_loader(test, word_to_id, batch_size=256))
        settings = dict(vars(args), max_len=MAX_LEN, trainable_parameters=n_params, seed=SEED)
        name = "lstm" + (f"_sample{args.sample}" if args.sample else "")
        evaluate(name, y_true, y_pred, history, {"settings": settings})
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")


if __name__ == "__main__":
    main()
