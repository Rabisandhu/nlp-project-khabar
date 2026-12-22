"""
rnn.py  -  Phase 3, simple RNN (Omais)
Article ke words ek ek kar ke RNN mein jate hain. Har step par RNN purani
yaad-dasht (hidden state) aur naye word ko mila kar nayi yaad-dasht banata hai:

    h_t = tanh(W * word_t + U * h_(t-1) + b)

    ids -> Embedding (Phase 2 Skip-gram) -> RNN -> khulasa -> Dropout -> Linear -> 4 scores

Khulasa do tareeqon se (--pool):
    last : sirf aakhri word ka state (LSTM jaisa, seedha muqabla)
    mean : saare words ke states ka average (shuru ke words bhi seedha shamil)

Run:
    python src/rnn.py --sample 5000                    # jaldi check
    python src/rnn.py --freeze                         # poora data, embeddings frozen
    python src/rnn.py --pool mean --freeze --test      # chuna hua model: test set + save

Settings sirf VALIDATION par chunte hain. --test sirf aakhri model ke liye.
"""
import argparse

import torch
from torch import nn

from evaluate import evaluate
from sequences import MAX_LEN, PAD, load_embeddings, make_loader
from split import LABELS, ROOT, SEED, load_splits
from train_utils import fit, predict, set_seed


class RNNClassifier(nn.Module):
    def __init__(self, embeddings, hidden=128, dropout=0.3, freeze=False, pool="last"):
        super().__init__()
        self.pool = pool
        # clone: har model ki apni copy, warna do models aik hi table badal dete hain
        self.embedding = nn.Embedding.from_pretrained(embeddings.clone(), freeze=freeze, padding_idx=PAD)
        self.rnn = nn.RNN(embeddings.shape[1], hidden, batch_first=True)   # activation: tanh
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, len(LABELS))

    def forward(self, ids, lengths):
        ids = ids[:, :int(lengths.max())]                    # faltu PAD columns hatao
        states, _ = self.rnn(self.embedding(ids))            # [batch, len, hidden]
        if self.pool == "last":
            # har article ke ASLI aakhri word ka state, PAD ke baad wala nahi
            summary = states[torch.arange(len(ids)), lengths - 1]
        else:
            # average, lekin PAD wali jagahen ginti mein nahi aati
            mask = (torch.arange(ids.shape[1]) < lengths[:, None]).unsqueeze(-1)
            summary = (states * mask).sum(dim=1) / lengths[:, None]
        return self.out(self.dropout(summary))               # [batch, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, help="sirf itne articles (jaldi check)")
    ap.add_argument("--pool", choices=["last", "mean"], default="last")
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

    model = RNNClassifier(embeddings, hidden=args.hidden, freeze=args.freeze, pool=args.pool)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"train={len(train):,} val={len(val):,} test={len(test):,}  trainable parameters={n_params:,}")

    history = fit(model, train_loader, val_loader, epochs=args.epochs, lr=args.lr)
    best = min(history, key=lambda h: h["val_loss"])
    print(f"best epoch {best['epoch']}: val_loss={best['val_loss']:.4f} val_acc={best['val_accuracy']:.4f}")

    if args.test:
        _, y_true, y_pred = predict(model, make_loader(test, word_to_id, batch_size=256))
        settings = dict(vars(args), max_len=MAX_LEN, trainable_parameters=n_params, seed=SEED)
        name = f"rnn_{args.pool}" + (f"_sample{args.sample}" if args.sample else "")
        evaluate(name, y_true, y_pred, history, {"settings": settings})
        torch.save(model.state_dict(), ROOT / "models" / f"{name}.pt")


if __name__ == "__main__":
    main()
