"""
train_utils.py  -  Phase 3 (shared)
Teeno neural models ka EK hi training loop, taake farq sirf model ka ho.

Har batch ka aakhri item y hai, baqi sab model ke inputs hain:
    ANN      : (x, y)             -> model(x)
    RNN/LSTM : (ids, lengths, y)  -> model(ids, lengths)
"""
import copy
import random
import time

import numpy as np
import torch
from torch import nn

torch.set_flush_denormal(True)      # bohat chhote numbers = 0; CPU par training tez hoti hai


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, loader):
    """Return: (average loss, y_true, y_pred)."""
    model.eval()                                   # dropout band
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total, ys, preds = 0.0, [], []
    with torch.no_grad():
        for *inputs, y in loader:
            logits = model(*inputs)
            total += loss_fn(logits, y).item()
            ys.append(y)
            preds.append(logits.argmax(dim=1))
    y_true, y_pred = torch.cat(ys).numpy(), torch.cat(preds).numpy()
    return total / len(y_true), y_true, y_pred


def fit(model, train_loader, val_loader, epochs=10, lr=1e-3, patience=2, clip=1.0):
    """
    Adam + CrossEntropy. Early stopping: `patience` epochs tak validation loss
    behtar na ho to ruk jao, aur sab se achhe epoch ke weights wapas rakho.
    Test set yahan kabhi istemal nahi hota.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for *inputs, y in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(*inputs), y)
            loss.backward()
            nn.utils.clip_grad_norm_(params, clip)  # exploding gradients se bachao
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        val_loss, y_true, y_pred = predict(model, val_loader)
        row = {"epoch": epoch, "train_loss": total / n, "val_loss": val_loss,
               "val_accuracy": float((y_true == y_pred).mean()), "seconds": time.time() - t0}
        history.append(row)
        print("  epoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              "val_acc={val_accuracy:.4f} ({seconds:.0f}s)".format(**row), flush=True)
        if val_loss < best_loss:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return history
