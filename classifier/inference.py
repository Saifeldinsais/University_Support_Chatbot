"""Classify a single message with the trained model."""

import json
import sys

import torch

from classifier.model import IntentClassifier
from classifier.preprocess import ROOT, encode, load_vocab, tokenize

MODEL_PATH = ROOT / "models" / "classifier.pt"
LABEL_MAP_PATH = ROOT / "data" / "label_map.json"

_model = None
_vocab = None
_labels = None


def load_model():
    """Rebuild the model from the saved checkpoint, ready for prediction."""
    ckpt = torch.load(MODEL_PATH)
    model = IntentClassifier(ckpt["vocab_size"], ckpt["embed_dim"],
                             ckpt["hidden_dim"], ckpt["num_classes"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def _load():
    global _model, _vocab, _labels
    if _model is None:
        _model = load_model()
        _vocab = load_vocab()
        with open(LABEL_MAP_PATH) as f:
            label_map = json.load(f)
        _labels = sorted(label_map, key=label_map.get)


def intent_probabilities(text):
    """Return {intent: probability} for all five intents (they add up to 1)."""
    _load()
    x = torch.tensor([encode(text, _vocab)])
    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1)[0]
    return {label: probs[i].item() for i, label in enumerate(_labels)}


def classify(text):
    """Return (intent, confidence) for one message."""
    if not tokenize(text):
        return "general", 0.0

    probs = intent_probabilities(text)
    intent = max(probs, key=probs.get)
    return intent, probs[intent]


def main():
    messages = sys.argv[1:] or [
        "Where are lecture 5 slides?",
        "What did I get on the midterm?",
        "When is assignment 2 due?",
        "I cannot upload my PDF",
        "Who teaches CSE321?",
    ]
    for message in messages:
        intent, confidence = classify(message)
        print(f"{message!r}\n  -> {intent}, {confidence:.2f}")


if __name__ == "__main__":
    main()
