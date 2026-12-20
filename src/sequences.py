"""
sequences.py  -  Phase 3 (shared: RNN aur LSTM)
Text -> word numbers (ids) -> barabar lambai ki sequences, aur Phase 2 ke
word vectors se embedding matrix.

Vocabulary Phase 2 ke embedding model wali hi hai. Do extra ids:
    0 = PAD (khali jagah bharne ke liye), 1 = UNK (jo word vocab mein nahi)
"""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from vectorize import _load

PAD, UNK = 0, 1
MAX_LEN = 250      # 40,000 articles mein se ~90% is se chhote hain; baqi ka shuru ka hissa lete hain


def load_embeddings(method="skipgram"):
    """Return: (word -> id dict, matrix [vocab + 2, 100])."""
    wv = _load(method)
    word_to_id = {w: i + 2 for i, w in enumerate(wv.index_to_key)}
    unk = wv.vectors.mean(axis=0, keepdims=True)          # UNK = sab vectors ka average
    matrix = np.vstack([np.zeros_like(unk), unk, wv.vectors]).astype(np.float32)
    return word_to_id, torch.from_numpy(matrix)


def encode(texts, word_to_id, max_len=MAX_LEN):
    """Return: ids [docs, max_len] (right padding) aur har doc ki asli length."""
    ids = np.full((len(texts), max_len), PAD, dtype=np.int64)
    lengths = np.zeros(len(texts), dtype=np.int64)
    for row, text in enumerate(texts):
        tokens = text.split()[:max_len]
        ids[row, :len(tokens)] = [word_to_id.get(t, UNK) for t in tokens]
        lengths[row] = len(tokens)
    return torch.from_numpy(ids), torch.from_numpy(lengths)


def make_loader(df, word_to_id, batch_size=64, shuffle=False, max_len=MAX_LEN):
    """Har batch: (ids, lengths, y)."""
    ids, lengths = encode(df["clean_text"].tolist(), word_to_id, max_len)
    data = TensorDataset(ids, lengths, torch.tensor(df["y"].to_numpy(), dtype=torch.long))
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle)
