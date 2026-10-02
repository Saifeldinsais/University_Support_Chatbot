"""Train the intent classifier."""

import json
import random

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from classifier.model import IntentClassifier
from classifier.preprocess import MAX_LEN, PAD, ROOT, UNK, build_vocab, encode, save_vocab

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
WORD_DROPOUT = 0.3

DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "classifier.pt"
HISTORY_PATH = ROOT / "results" / "history.json"


def load_split(name, vocab, label_map):
    """Read one CSV and return (inputs, labels) as tensors."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv")
    x = torch.tensor([encode(text, vocab) for text in df["text"]])
    y = torch.tensor([label_map[label] for label in df["label"]])
    return TensorDataset(x, y)


def word_dropout(x, pad_id, unk_id, rate=WORD_DROPOUT):
    """Replace a random share of the real words with <unk> (training only)."""
    hide = (torch.rand(x.shape) < rate) & (x != pad_id)
    return x.masked_fill(hide, unk_id)


def train_one_epoch(model, loader, criterion, optimizer, pad_id=0, unk_id=1):
    model.train()
    total_loss, correct, count = 0.0, 0, 0

    for x, y in loader:
        x = word_dropout(x, pad_id, unk_id)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += len(y)

    return total_loss / count, correct / count


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0

    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            count += len(y)

    return total_loss / count, correct / count


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    with open(DATA_DIR / "label_map.json") as f:
        label_map = json.load(f)

    train_texts = pd.read_csv(DATA_DIR / "train.csv")["text"].tolist()
    vocab = build_vocab(train_texts)
    save_vocab(vocab)

    train_loader = DataLoader(load_split("train", vocab, label_map),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(load_split("val", vocab, label_map),
                            batch_size=BATCH_SIZE)

    model = IntentClassifier(vocab_size=len(vocab), num_classes=len(label_map))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, vocab[PAD], vocab[UNK]
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

        saved = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "vocab_size": len(vocab),
                "embed_dim": model.embedding.embedding_dim,
                "hidden_dim": model.lstm.hidden_size,
                "num_classes": len(label_map),
                "max_len": MAX_LEN,
                "epoch": epoch,
                "val_acc": val_acc,
            }, MODEL_PATH)
            saved = "  <- saved"

        print(f"epoch {epoch:>2}  train loss {train_loss:.3f}  acc {train_acc:.3f}"
              f"  |  val loss {val_loss:.3f}  acc {val_acc:.3f}{saved}")

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nBest validation accuracy: {best_val_acc:.3f} -> {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
