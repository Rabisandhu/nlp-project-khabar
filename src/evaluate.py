"""
evaluate.py  -  Phase 3 (shared)
ANN, RNN aur LSTM teeno ISI function se check honge, taake comparison fair ho.

    from evaluate import evaluate
    evaluate("lstm", y_true, y_pred, history)

Banata hai:
    reports/phase3/<name>.json               (numbers)
    figures/phase3_<name>_confusion.png
    figures/phase3_<name>_loss.png           (agar history di ho)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from split import LABELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "phase3"
FIGURES = ROOT / "figures"


def evaluate(name, y_true, y_pred, history=None, extra=None):
    """history: [{"epoch", "train_loss", "val_loss", ...}, ...]; extra: settings waghera."""
    ids = list(range(len(LABELS)))
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    report = classification_report(y_true, y_pred, labels=ids, target_names=LABELS,
                                   output_dict=True, zero_division=0)
    result = {
        "model": name,
        "n_test": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=ids, zero_division=0),
        "f1_per_class": {c: report[c]["f1-score"] for c in LABELS},
        "confusion_matrix": cm.tolist(),
        "history": history or [],
        **(extra or {}),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}: confusion matrix (test)")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIGURES / f"phase3_{name}_confusion.png", dpi=150)
    plt.close(fig)

    if history:
        fig, ax = plt.subplots(figsize=(6, 4))
        epochs = [h["epoch"] for h in history]
        ax.plot(epochs, [h["train_loss"] for h in history], marker="o", label="train")
        ax.plot(epochs, [h["val_loss"] for h in history], marker="o", label="validation")
        ax.set(xlabel="epoch", ylabel="loss", title=f"{name}: loss curves")
        ax.set_xticks(epochs)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIGURES / f"phase3_{name}_loss.png", dpi=150)
        plt.close(fig)

    print(f"{name}: accuracy={result['accuracy']:.4f}  macro F1={result['macro_f1']:.4f}")
    return result
