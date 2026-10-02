"""Evaluate the trained classifier on the test set and save the metrics and plots."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from classifier.inference import load_model
from classifier.preprocess import ROOT, encode, load_vocab

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
TRAIN_COLOR, VAL_COLOR = "#2a78d6", "#eb6834"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"]
)


def predict(model, vocab, texts):
    """Return the predicted label ID and confidence for each message."""
    x = torch.tensor([encode(text, vocab) for text in texts])
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)
    confidence, pred = probs.max(dim=1)
    return pred.tolist(), confidence.tolist()


def baseline_accuracy(train, test):
    """A simple comparison model: count words (TF-IDF), then logistic regression."""
    vectorizer = TfidfVectorizer()
    clf = LogisticRegression(max_iter=2000)
    clf.fit(vectorizer.fit_transform(train["text"]), train["label"])
    return accuracy_score(test["label"], clf.predict(vectorizer.transform(test["text"])))


def probe_accuracy(model, vocab, labels, name):
    """Accuracy on a hand-written file of realistic messages (data/probes_<name>.csv)."""
    probes = pd.read_csv(DATA_DIR / f"probes_{name}.csv")
    predicted, _ = predict(model, vocab, probes["text"])
    correct = [labels[p] == label for p, label in zip(predicted, probes["label"])]
    return sum(correct) / len(correct)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_confusion_matrix(cm, labels, accuracy):
    fig, ax = plt.subplots(figsize=(7.2, 6.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.pcolormesh(cm, cmap=BLUES, vmin=0, vmax=cm.max(),
                  edgecolors=SURFACE, linewidth=2)

    for row in range(len(labels)):
        for col in range(len(labels)):
            value = cm[row, col]
            dark_cell = value > cm.max() * 0.5
            ax.text(col + 0.5, row + 0.5, str(value), ha="center", va="center",
                    fontsize=13, color="#ffffff" if dark_cell else (INK if value else MUTED),
                    fontweight="bold" if row == col else "normal")

    ticks = [i + 0.5 for i in range(len(labels))]
    ax.set_xticks(ticks, [label.replace("_", "_\n") for label in labels],
                  fontsize=10, color=INK_2)
    ax.set_yticks(ticks, labels, fontsize=10, color=INK_2)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Predicted intent", color=MUTED, fontsize=10, labelpad=10)
    ax.set_ylabel("True intent", color=MUTED, fontsize=10, labelpad=10)
    ax.set_aspect("equal")

    correct = int(cm.trace())
    fig.suptitle(f"Test set: {correct} of {cm.sum()} messages classified correctly ({accuracy:.1%})",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.02, f"Each row is {int(cm[0].sum())} test messages of one intent. "
             "The diagonal is correct; anything off it is a mistake.",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_training_curve(history):
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h["val_acc"])
    best = next(h for h in history if h["val_acc"] == best["val_acc"])

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)

    panels = [
        (ax_loss, "train_loss", "val_loss", "Loss (lower is better)"),
        (ax_acc, "train_acc", "val_acc", "Accuracy (higher is better)"),
    ]
    for ax, train_key, val_key, title in panels:
        style_axes(ax)
        ax.plot(epochs, [h[train_key] for h in history], color=TRAIN_COLOR,
                linewidth=2, solid_capstyle="round", label="Training")
        ax.plot(epochs, [h[val_key] for h in history], color=VAL_COLOR,
                linewidth=2, solid_capstyle="round", label="Validation")
        ax.set_title(title, loc="left", fontsize=11, color=INK_2, pad=10)
        ax.set_xlabel("Epoch", color=MUTED, fontsize=10)
        ax.set_xticks([1] + list(range(5, len(epochs) + 1, 5)))
        ax.set_xlim(0.5, len(epochs) + 0.5)

    ax_loss.set_ylim(0, None)
    ax_loss.legend(frameon=False, labelcolor=INK_2, fontsize=10, loc="upper right")

    ax_acc.set_ylim(0.2, 1.02)
    ax_acc.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_acc.legend(frameon=False, labelcolor=INK_2, fontsize=10, loc="lower right")
    ax_acc.scatter([best["epoch"]], [best["val_acc"]], s=70, color=VAL_COLOR,
                   edgecolors=SURFACE, linewidths=2, zorder=3)
    ax_acc.annotate(f"saved model: epoch {best['epoch']}, {best['val_acc']:.1%}",
                    xy=(best["epoch"], best["val_acc"]), xytext=(-12, -30),
                    textcoords="offset points", ha="right", fontsize=9.5, color=INK_2,
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=1))

    fig.suptitle(f"Training and validation improve together over {len(epochs)} epochs",
                 x=0.02, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(RESULTS_DIR / "training_curve.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    with open(DATA_DIR / "label_map.json") as f:
        label_map = json.load(f)
    labels = list(label_map)
    vocab = load_vocab()
    model = load_model()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y_true = [label_map[label] for label in test["label"]]
    y_pred, confidence = predict(model, vocab, test["text"])

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=labels,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    baseline = baseline_accuracy(train, test)

    print(classification_report(y_true, y_pred, target_names=labels,
                                digits=3, zero_division=0))
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Macro F1:  {report['macro avg']['f1-score']:.3f}")
    print(f"Baseline (TF-IDF + logistic regression) accuracy: {baseline:.3f}")

    probes = {name: probe_accuracy(model, vocab, labels, name) for name in ("dev", "heldout")}
    print(f"Hand-written messages: development set {probes['dev']:.3f}, "
          f"held-out set {probes['heldout']:.3f}")

    metrics = {
        "accuracy": accuracy,
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "baseline_accuracy": baseline,
        "probe_accuracy_dev": probes["dev"],
        "probe_accuracy_heldout": probes["heldout"],
        "per_intent": {label: report[label] for label in labels},
        "confusion_matrix": cm.tolist(),
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    test["predicted"] = [labels[i] for i in y_pred]
    test["confidence"] = [round(c, 3) for c in confidence]
    errors = test[test["label"] != test["predicted"]]
    errors.to_csv(RESULTS_DIR / "test_errors.csv", index=False)
    print(f"\n{len(errors)} mistakes saved to results/test_errors.csv")

    plot_confusion_matrix(cm, labels, accuracy)
    with open(RESULTS_DIR / "history.json") as f:
        plot_training_curve(json.load(f))
    print("Saved results/confusion_matrix.png and results/training_curve.png")


if __name__ == "__main__":
    main()
