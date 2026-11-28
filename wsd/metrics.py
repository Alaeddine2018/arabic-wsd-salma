import csv
import os

import numpy as np

SCORES = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
          "acc_seen_words", "acc_unseen_words", "pct_unseen_words", "n_test"]


def evaluate(test, preds, train_words, out_csv=None):
    """Accuracy and macro scores. Macro averages run over the senses that appear as
    gold or predicted labels in the test part, with zero_division=0."""
    from sklearn.metrics import precision_recall_fscore_support, f1_score

    gold = [i["gold"] for i in test]
    p, r, f1, _ = precision_recall_fscore_support(gold, preds, average="macro", zero_division=0)
    seen = np.array([i["word"] in train_words for i in test])
    ok = np.array([g == q for g, q in zip(gold, preds)])
    res = dict(
        accuracy=100 * ok.mean(),
        precision_macro=100 * p,
        recall_macro=100 * r,
        f1_macro=100 * f1,
        f1_weighted=100 * f1_score(gold, preds, average="weighted", zero_division=0),
        acc_seen_words=float(100 * ok[seen].mean()) if seen.any() else float("nan"),
        acc_unseen_words=float(100 * ok[~seen].mean()) if (~seen).any() else float("nan"),
        pct_unseen_words=float(100 * (~seen).mean()),
        n_test=len(test),
    )
    if out_csv:
        write_predictions(out_csv, test, preds, seen)
    return res


def write_predictions(path, test, preds, seen):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sent_id", "index", "word", "true", "pred", "n_candidates", "seen_in_train"])
        for inst, q, s in zip(test, preds, seen):
            w.writerow([inst["sent_id"], inst["index"], inst["word"], inst["gold"], q,
                        len(inst["candidates"]), int(s)])


def read_predictions(path, test):
    """Predictions saved by an earlier run, or None if the file is missing or
    belongs to another test part."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(test):
        return None
    if any(r["true"] != i["gold"] or r["sent_id"] != i["sent_id"] for r, i in zip(rows, test)):
        return None
    return [r["pred"] for r in rows]


def write_results(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed"] + SCORES)
        for name, seed, res in rows:
            w.writerow([name, seed] + [f"{res[k]:.4f}" for k in SCORES])


def print_summary(rows, log=print):
    log(f"\n{'model':<26}{'accuracy':>16}{'P-macro':>16}{'R-macro':>16}{'F1-macro':>16}")
    for name in dict.fromkeys(n for n, _, _ in rows):
        rs = [r for n, _, r in rows if n == name]
        cells = "".join(f"{np.mean([r[k] for r in rs]):9.2f} ±{np.std([r[k] for r in rs]):5.2f}"
                        for k in SCORES[:4])
        log(f"{name:<26}{cells}")
