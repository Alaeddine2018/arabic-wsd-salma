"""Lexical baselines that use the training part only.

The word's most frequent sense when the word was seen as a target; otherwise back off to
a normalized form and/or a lemma. Lemmas come either from CAMeL Tools (automatic) or
from the SALMA lemma_id (oracle).

    python scripts/backoff.py data/salma.jsonl
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wsd.config import SEEDS
from wsd.data import load_instances, load_annotations, sentence_split
from wsd.baselines import backoff, normalize
from wsd.metrics import evaluate, write_results


def camel_lemmas(sentences):
    from camel_tools.disambig.mle import MLEDisambiguator
    from camel_tools.utils.dediac import dediac_ar
    mle = MLEDisambiguator.pretrained()     # calima-msa-r13
    lemmas = {}
    for sid, toks in sentences.items():
        for k, d in enumerate(mle.disambiguate(toks)):
            lex = d.analyses[0].analysis.get("lex", d.word) if d.analyses else d.word
            lemmas[(sid, k)] = dediac_ar(lex)
    return lemmas


def main(path):
    sentences, instances = load_instances(path)
    gold_lemma = load_annotations(path, "lemma_id")
    try:
        auto_lemma = camel_lemmas(sentences)
    except ImportError:
        print("CAMeL Tools not installed: skipping the automatic-lemma variants")
        auto_lemma = None

    key = {
        "norm": lambda i: normalize(i["word"]),
        "gold": lambda i: gold_lemma[(i["sent_id"], i["index"])],
        "auto": lambda i: auto_lemma.get((i["sent_id"], i["index"])),
    }
    variants = {"Backoff-norm": ["norm"], "Backoff-goldlemma": ["gold"]}
    if auto_lemma:
        variants["Backoff-autolemma"] = ["auto"]
        variants["Backoff-norm-autolemma"] = ["norm", "auto"]

    rows = []
    for seed in SEEDS:
        tr, _, te = sentence_split(instances, seed)
        train, test = [instances[i] for i in tr], [instances[i] for i in te]
        train_words = {i["word"] for i in train}
        for name, stages in variants.items():
            preds = backoff(train, test, [key[s] for s in stages])
            res = evaluate(test, preds, train_words, f"pred_{name}_flat_sent_seed{seed}.csv")
            rows.append((name, seed, res))
            print(f"{name:<24} seed {seed}: acc {res['accuracy']:.2f}  F1 {res['f1_macro']:.2f}  "
                  f"unseen {res['acc_unseen_words']:.2f}")

    write_results("results_lemma_backoff.csv", rows)
    for name in variants:
        acc = [r["accuracy"] for n, _, r in rows if n == name]
        print(f"{name:<24} {np.mean(acc):.2f} ± {np.std(acc):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
