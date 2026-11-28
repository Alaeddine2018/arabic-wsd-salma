import json
import random
from collections import defaultdict

from .config import WINDOW, CONTEXT, MAX_LEN


def load_instances(path):
    """Read the JSONL file written by scripts/prepare_salma.py.

    A token becomes an instance when it has at least two distinct candidate
    concepts and exactly one of them has the score 100.
    """
    sentences, instances = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            s = json.loads(line)
            sentences[s["sent_id"]] = s["tokens"]
            for a in s["annotations"]:
                cands = [c["concept_id"] for c in a["candidates"]]
                gold = [c["concept_id"] for c in a["candidates"] if c["score"] == 100]
                if len(set(cands)) >= 2 and len(gold) == 1:
                    instances.append(dict(
                        sent_id=s["sent_id"],
                        index=a["index"],
                        word=s["tokens"][a["index"]],
                        gold=gold[0],
                        candidates=list(dict.fromkeys(cands)),
                    ))
    return sentences, instances


def load_annotations(path, field):
    """(sent_id, token index) -> value of an annotation field, e.g. lemma_id or pos."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                for a in s["annotations"]:
                    out[(s["sent_id"], a["index"])] = a.get(field)
    return out


def sentence_split(instances, seed, val=0.10, test=0.10):
    """Assign whole sentences to test, validation and training (in that order)
    until each part holds its share of the instances. Returns index lists."""
    rng = random.Random(seed)
    by_sent = defaultdict(list)
    for i, inst in enumerate(instances):
        by_sent[inst["sent_id"]].append(i)
    sents = sorted(by_sent)
    rng.shuffle(sents)
    n = len(instances)
    tr, va, te = [], [], []
    for sid in sents:
        if len(te) < test * n:
            te += by_sent[sid]
        elif len(va) < val * n:
            va += by_sent[sid]
        else:
            tr += by_sent[sid]
    return sorted(tr), sorted(va), sorted(te)


def instance_split(instances, seed, val=0.10, test=0.20):
    # Split of the very first experiments, stratified by sense. It puts instances of the
    # same sentence in train and test, so it is kept only for comparison.
    rng = random.Random(seed)
    by_sense = defaultdict(list)
    for i, inst in enumerate(instances):
        by_sense[inst["gold"]].append(i)
    tr, va, te = [], [], []
    for sense in sorted(by_sense):
        idx = by_sense[sense]
        rng.shuffle(idx)
        if len(idx) < 3:
            tr += idx
            continue
        n_te = max(1, round(len(idx) * test))
        n_va = max(1, round(len(idx) * val))
        if n_te + n_va >= len(idx):
            n_te, n_va = 1, 1
        te += idx[:n_te]
        va += idx[n_te:n_te + n_va]
        tr += idx[n_te + n_va:]
    return tr, va, te


def sense_vocab(instances, with_candidates):
    # Flat protocol: the 2,450 gold senses of the corpus.
    # With candidates: gold senses plus every candidate concept (9,037).
    senses = set()
    for inst in instances:
        senses.add(inst["gold"])
        if with_candidates:
            senses.update(inst["candidates"])
    return {s: i for i, s in enumerate(sorted(senses))}


def window_positions(index, n_tokens):
    # -1 marks a position outside the sentence
    return [p if 0 <= p < n_tokens else -1 for p in range(index - WINDOW, index + WINDOW + 1)]


def encode_window(tok, tokens, t):
    """Sub-word ids of the target with CONTEXT words on each side, and the index of
    the first sub-word of each window word (-1 if outside the sentence or truncated)."""
    lo = max(0, t - CONTEXT)
    words = tokens[lo:t + CONTEXT + 1]
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=MAX_LEN)
    first = {}
    for sub, w in enumerate(enc.word_ids()):
        if w is not None and w not in first:
            first[w] = sub
    pos = [first.get(p - lo, -1) if p >= 0 else -1 for p in window_positions(t, len(tokens))]
    return enc["input_ids"], pos
