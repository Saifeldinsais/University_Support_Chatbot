"""Check the routing threshold and the follow-up rule on validation data."""

import json

import pandas as pd

from classifier.inference import classify
from classifier.preprocess import ROOT
from router.router import CONFIDENCE_THRESHOLD, apply_threshold, choose_agent

VAL_CSV = ROOT / "data" / "val.csv"
RESULTS_PATH = ROOT / "results" / "threshold_tuning.json"

THRESHOLDS = [0.0, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

FOLLOW_UPS = [
    ("deadlines", "What about Assignment 2?"),
    ("deadlines", "and the midterm?"),
    ("deadlines", "what about CSE322?"),
    ("deadlines", "and for the project?"),
    ("deadlines", "is that at midnight?"),
    ("deadlines", "what if I submit it a day late?"),
    ("deadlines", "And the final?"),
    ("grading", "what about the midterm?"),
    ("grading", "and assignment 1?"),
    ("grading", "how about in CSE322?"),
    ("grading", "is that out of 10?"),
    ("grading", "and my total?"),
    ("course_materials", "and lecture 4?"),
    ("course_materials", "what about the labs?"),
    ("course_materials", "same for CSE323"),
    ("course_materials", "which chapter is that?"),
    ("technical", "I tried that, still not working"),
    ("technical", "it still fails"),
    ("technical", "what about error 404?"),
    ("technical", "who do I contact then?"),
    ("general", "and her office hours?"),
    ("general", "what about CSE322?"),
    ("general", "where is that?"),
    ("general", "what is his email?"),
]


def sweep(labels, predictions, thresholds=THRESHOLDS):
    """Return one row of routing results for each threshold."""
    rows = []
    for threshold in thresholds:
        correct = fallbacks = fixed = broken = 0
        for label, (intent, confidence) in zip(labels, predictions):
            selected = apply_threshold(intent, confidence, threshold)
            correct += selected == label
            fallbacks += confidence < threshold
            fixed += intent != label and selected == label
            broken += intent == label and selected != label
        rows.append({
            "threshold": threshold,
            "routing_accuracy": correct / len(labels),
            "fallbacks": fallbacks,
            "fixed": fixed,
            "broken": broken,
        })
    return rows


def other_agent(label):
    """Some agent that is not the right one, to stand for the previous turn."""
    return "general" if label != "general" else "grading"


def follow_up_sweep(texts, labels, predictions, follow_ups, thresholds=THRESHOLDS):
    """Return one row per threshold for the mid-conversation rule."""
    rows = []
    for threshold in thresholds:
        row = {"threshold": threshold}
        for name, use_openers in [("threshold_only", False), ("with_openers", True)]:
            def decide(text, intent, confidence, previous):
                if use_openers:
                    return choose_agent(text, intent, confidence, previous, threshold)
                return apply_threshold(intent, confidence, threshold, fallback=previous)

            kept = sum(decide(text, intent, confidence, previous) == previous
                       for previous, text, (intent, confidence) in follow_ups)
            switched = sum(decide(text, intent, confidence, other_agent(label)) == label
                           for text, label, (intent, confidence) in zip(texts, labels, predictions))
            row[name] = {"follow_ups_kept": kept, "switches_allowed": switched}
        rows.append(row)
    return rows


def main():
    val = pd.read_csv(VAL_CSV)
    labels = val["label"].tolist()
    predictions = [classify(text) for text in val["text"]]

    rows = sweep(labels, predictions)

    print("threshold  routing acc  fallbacks  fixed  broken")
    for row in rows:
        mark = "  <- in use" if row["threshold"] == CONFIDENCE_THRESHOLD else ""
        print(f"   {row['threshold']:.2f}       {row['routing_accuracy']:.3f}"
              f"       {row['fallbacks']:>3}     {row['fixed']:>2}      {row['broken']:>2}{mark}")

    follow_ups = [(previous, text, classify(text)) for previous, text in FOLLOW_UPS]
    follow_up_rows = follow_up_sweep(val["text"].tolist(), labels, predictions, follow_ups)

    print(f"\nLater messages: follow-ups kept (of {len(FOLLOW_UPS)}) / switches allowed (of {len(labels)})")
    print("threshold   threshold only    with continuation words")
    for row in follow_up_rows:
        mark = "  <- in use" if row["threshold"] == CONFIDENCE_THRESHOLD else ""
        only, with_openers = row["threshold_only"], row["with_openers"]
        print(f"   {row['threshold']:.2f}       {only['follow_ups_kept']:>2} / {only['switches_allowed']:>3}"
              f"          {with_openers['follow_ups_kept']:>2} / {with_openers['switches_allowed']:>3}{mark}")

    best = max(row["routing_accuracy"] for row in rows)
    result = {
        "split": "val",
        "messages": len(labels),
        "chosen_threshold": CONFIDENCE_THRESHOLD,
        "best_routing_accuracy": best,
        "sweep": rows,
        "follow_up_messages": len(FOLLOW_UPS),
        "follow_up_sweep": follow_up_rows,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
