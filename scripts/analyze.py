"""Everything reported in the paper, recomputed from the prediction files.

    python scripts/analyze.py --data data/salma.jsonl --pred results/predictions --out results

Writes:
    scores_per_seed.csv     accuracy, macro P/R/F1, seen/unseen words, per model and partition
    scores.csv              mean and standard deviation over the five partitions
    paired.csv              accuracy differences with 95% sentence-level bootstrap intervals
    by_frequency.csv        accuracy by number of training occurrences of the gold sense
    by_lemma.csv            word seen / word unseen but lemma seen / lemma unseen
    out_of_candidates.csv   share of predictions outside the candidate list
    by_pos.csv              nouns and verbs vs the rest
    near_duplicates.csv     word-trigram Jaccard between test and training sentences
"""
import argparse
import glob
import os
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wsd.config import SEEDS
from wsd.data import load_instances, load_annotations, sentence_split
from wsd.metrics import evaluate

PAIRS = [
    ("Lin-camelbert", "BiLSTM-camelbert"), ("Lin-camelbert", "CNNT-camelbert"), ("Lin-camelbert", "Backoff-autolemma"),
    ("Lin-camelbert", "MFS"), ("BiLSTM-camelbert", "MFS"), ("Backoff-autolemma", "MFS"),
    ("Lin-camelbert", "Lin-camelbert_frozen"), ("BiLSTM-camelbert", "BiLSTM-camelbert_frozen"),
    ("CNNT-camelbert_frozen", "CNN-camelbert_frozen"),
    ("Lin-camelbert-cand", "MFS-cand"), ("TSV-camelbert-cand", "MFS-cand"), ("TSV-camelbert-cand", "Lin-camelbert-cand"),
    ("BiLSTM-camelbert-cand", "MFS-cand"), ("Lin-camelbert-cand", "BiLSTM-camelbert-cand"),
    ("Lin-camelbert-cand", "Lin-camelbert"), ("ArabGlossBERT-pretrained-cand", "MFS-cand"),
]
FREQ_BINS = [-1, 0, 4, 19, 1e9]
FREQ_LABELS = ["0", "1-4", "5-19", ">=20"]
VERBS = {"PV", "IV", "PV_PASS", "IV_PASS"}


def trigrams(tokens):
    return {" ".join(tokens[k:k + 3]) for k in range(max(1, len(tokens) - 2))}


def lemma_groups(df, train_words, train_lemmas):
    ws = df.word.isin(train_words).values
    ls = df.lemma.isin(train_lemmas).values
    return {"word seen": ws, "word unseen, lemma seen": ~ws & ls, "lemma unseen": ~ws & ~ls}


def find_predictions(folder):
    files = {}
    for f in sorted(glob.glob(os.path.join(folder, "pred_*_seed*.csv"))):
        m = re.match(r"pred_(.+)_(flat|cand)_sent_seed(\d+)\.csv$", os.path.basename(f))
        if m:
            name = m.group(1) + ("-cand" if m.group(2) == "cand" else "")
            files[(name, int(m.group(3)))] = f
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pred", default="results/predictions")
    ap.add_argument("--out", default="results")
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()

    sentences, instances = load_instances(args.data)
    lemma = load_annotations(args.data, "lemma_id")
    pos = load_annotations(args.data, "pos")
    for i in instances:
        i["lemma"] = lemma[(i["sent_id"], i["index"])]
        i["pos"] = pos[(i["sent_id"], i["index"])]

    files = find_predictions(args.pred)
    models = sorted({m for m, _ in files})
    rng = np.random.default_rng(0)

    per_seed, paired, freq, lem, ooc, bypos, dups = [], [], [], [], [], [], []
    for seed in SEEDS:
        tr, _, te = sentence_split(instances, seed)
        train, test = [instances[i] for i in tr], [instances[i] for i in te]
        df = pd.DataFrame(test)
        sense_count = Counter(i["gold"] for i in train)
        train_words = {i["word"] for i in train}
        train_lemmas = {i["lemma"] for i in train}
        bins = pd.cut(df.gold.map(lambda g: sense_count.get(g, 0)), FREQ_BINS, labels=FREQ_LABELS)
        groups = lemma_groups(df, train_words, train_lemmas)
        noun_verb = df.pos.map(lambda p: p == "NOUN" or p in VERBS).values

        freq.append(dict(model="_share", seed=seed, **{b: 100 * (bins == b).mean() for b in FREQ_LABELS}))
        lem.append(dict(model="_share", seed=seed, **{g: 100 * m.mean() for g, m in groups.items()}))

        correct = {}
        for m in models:
            if (m, seed) not in files:
                continue
            p = pd.read_csv(files[(m, seed)], dtype=str)
            assert len(p) == len(df) and (p.true.values == df.gold.values).all(), (m, seed)
            ok = p.pred.values == df.gold.values
            correct[m] = ok
            res = evaluate(test, list(p.pred.values), train_words)
            per_seed.append(dict(model=m, seed=seed, **res))
            ooc.append(dict(model=m, seed=seed, share=100 * np.mean(
                [q not in i["candidates"] for q, i in zip(p.pred.values, test)])))
            freq.append(dict(model=m, seed=seed, **{b: 100 * ok[(bins == b).values].mean() for b in FREQ_LABELS}))
            lem.append(dict(model=m, seed=seed, **{g: 100 * ok[mask].mean() if mask.any() else np.nan
                                                   for g, mask in groups.items()}))
            bypos.append(dict(model=m, seed=seed, nouns_verbs=100 * ok[noun_verb].mean(),
                              other=100 * ok[~noun_verb].mean(), share_nouns_verbs=100 * noun_verb.mean()))

        # paired bootstrap over test sentences; the same resamples are used for every pair
        sid = df.sent_id.values
        sents = np.unique(sid)
        rows_of = {s: np.where(sid == s)[0] for s in sents}
        draws = [np.concatenate([rows_of[s] for s in rng.choice(sents, len(sents))]) for _ in range(args.resamples)]
        for a, b in PAIRS:
            if a in correct and b in correct:
                d = correct[a].astype(float) - correct[b].astype(float)
                boot = np.array([d[k].mean() for k in draws]) * 100
                lo, hi = np.percentile(boot, [2.5, 97.5])
                paired.append(dict(first=a, second=b, seed=seed, diff=100 * d.mean(), ci_low=lo, ci_high=hi, n=len(d)))

        # near duplicates between test and training sentences
        train_sents = sorted({i["sent_id"] for i in train})
        test_sents = sorted(set(sid))
        sh = {s: trigrams(sentences[s]) for s in train_sents + test_sents}
        best = {s: max(len(sh[s] & sh[t]) / len(sh[s] | sh[t]) for t in train_sents) for s in test_sents}
        near = {s for s, v in best.items() if v >= 0.5}
        mask = np.array([s in near for s in sid])
        row = dict(seed=seed, test_sentences=len(test_sents), near_duplicates=len(near),
                   max_jaccard=max(best.values()), test_instances_in_near=int(mask.sum()))
        for m in ("MFS", "Lin-camelbert", "Lin-camelbert-cand", "TSV-camelbert-cand"):
            if m in correct:
                row[f"acc_{m}_all"] = 100 * correct[m].mean()
                row[f"acc_{m}_without_near"] = 100 * correct[m][~mask].mean()
        dups.append(row)

    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)
    ps = pd.DataFrame(per_seed)
    ps.to_csv(out("scores_per_seed.csv"), index=False, float_format="%.4f")
    cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "acc_seen_words", "acc_unseen_words"]
    g = ps.groupby("model")[cols]
    summary = g.mean().round(2).join(g.std(ddof=0).round(2), rsuffix="_std").join(ps.groupby("model").seed.count().rename("seeds"))
    summary.to_csv(out("scores.csv"))
    pd.DataFrame(paired).to_csv(out("paired.csv"), index=False, float_format="%.4f")
    pd.DataFrame(freq).groupby("model").mean(numeric_only=True).drop(columns="seed").round(1).to_csv(out("by_frequency.csv"))
    pd.DataFrame(lem).groupby("model").mean(numeric_only=True).drop(columns="seed").round(1).to_csv(out("by_lemma.csv"))
    pd.DataFrame(ooc).groupby("model").share.mean().round(1).to_csv(out("out_of_candidates.csv"))
    pd.DataFrame(bypos).groupby("model").mean(numeric_only=True).drop(columns="seed").round(2).to_csv(out("by_pos.csv"))
    pd.DataFrame(dups).to_csv(out("near_duplicates.csv"), index=False, float_format="%.4f")

    pr = pd.DataFrame(paired)
    pr["excludes_zero"] = (pr.ci_low > 0) | (pr.ci_high < 0)
    print(summary[["accuracy", "accuracy_std", "f1_macro"]].sort_values("accuracy").to_string())
    print(pr.groupby(["first", "second"]).agg(diff=("diff", "mean"), reliable=("excludes_zero", "sum")).round(2).to_string())


if __name__ == "__main__":
    main()
