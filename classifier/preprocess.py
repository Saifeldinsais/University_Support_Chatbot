"""Tokenizing, vocabulary and encoding for the classifier."""

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN_CSV = ROOT / "data" / "train.csv"
VOCAB_PATH = ROOT / "models" / "vocab.json"

PAD = "<pad>"
UNK = "<unk>"
MAX_LEN = 40
MIN_FREQ = 2


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


def build_vocab(texts, min_freq=MIN_FREQ):
    """Map each word that appears at least `min_freq` times to an integer ID."""
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {PAD: 0, UNK: 1}
    for word, count in counts.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode(text, vocab, max_len=MAX_LEN):
    """Turn one message into exactly `max_len` word IDs."""
    tokens = tokenize(text)
    ids = [vocab.get(t, vocab[UNK]) for t in tokens]
    ids = ids[:max_len]

    while len(ids) < max_len:
        ids.append(vocab[PAD])

    return ids


def save_vocab(vocab, path=VOCAB_PATH):
    with open(path, "w") as f:
        json.dump(vocab, f, indent=2)


def load_vocab(path=VOCAB_PATH):
    with open(path) as f:
        return json.load(f)


def main():
    train_texts = pd.read_csv(TRAIN_CSV)["text"].tolist()
    vocab = build_vocab(train_texts)
    save_vocab(vocab)
    print(f"Vocabulary: {len(vocab)} entries (incl. {PAD}, {UNK}) -> {VOCAB_PATH.relative_to(ROOT)}")

    example = train_texts[0]
    print(f"\nExample:  {example!r}")
    print(f"Tokens:   {tokenize(example)}")
    print(f"IDs:      {encode(example, vocab)}")


if __name__ == "__main__":
    main()
