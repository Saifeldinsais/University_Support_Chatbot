"""BiLSTM intent classifier."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=100,
                 hidden_dim=128, num_classes=5):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        # real length of each message, so the LSTM skips the padding
        lengths = (x != 0).sum(dim=1).clamp(min=1)

        x = self.embedding(x)

        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, _) = self.lstm(packed)

        h = torch.cat((hidden[-2], hidden[-1]), dim=1)
        h = self.dropout(h)

        return self.fc(h)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    from classifier.preprocess import MAX_LEN, load_vocab

    vocab = load_vocab()
    model = IntentClassifier(vocab_size=len(vocab))
    print(model)

    print("\nTrainable parameters:")
    for name, p in model.named_parameters():
        print(f"  {name:<28} {str(tuple(p.shape)):<14} {p.numel():>8,}")
    print(f"  {'total':<43} {count_parameters(model):>8,}")

    batch = torch.randint(0, len(vocab), (8, MAX_LEN))
    print(f"\nInput {tuple(batch.shape)} -> output {tuple(model(batch).shape)}")


if __name__ == "__main__":
    main()
