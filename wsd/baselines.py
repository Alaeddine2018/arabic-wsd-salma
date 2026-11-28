import re
from collections import Counter, defaultdict


def mfs(train, test):
    """Most frequent sense of the word in training, else the most frequent sense overall.
    Ties go to the sense seen first in training (Counter keeps insertion order)."""
    by_word, overall = defaultdict(Counter), Counter()
    for inst in train:
        by_word[inst["word"]][inst["gold"]] += 1
        overall[inst["gold"]] += 1
    top = overall.most_common(1)[0][0]
    return [by_word[i["word"]].most_common(1)[0][0] if i["word"] in by_word else top for i in test]


def mfs_candidates(train, test):
    """Same idea restricted to the candidate list of the target.

    Seen word: the candidate annotated most often for that word (ties: earlier in the list).
    Otherwise: the candidate most frequent in the whole training part.
    """
    by_word, overall = defaultdict(Counter), Counter()
    for inst in train:
        by_word[inst["word"]][inst["gold"]] += 1
        overall[inst["gold"]] += 1
    preds = []
    for inst in test:
        seen = by_word.get(inst["word"])
        cands = inst["candidates"]
        known = [(seen[c], -k, c) for k, c in enumerate(cands) if seen and seen[c] > 0]
        if known:
            preds.append(max(known)[2])
        else:
            preds.append(max(cands, key=lambda c: (overall[c], -cands.index(c))))
    return preds


_DIACRITICS = re.compile("[ً-ْـ]")   # harakat and tatweel


def normalize(word):
    w = _DIACRITICS.sub("", word)
    w = re.sub("[إأآٱ]", "ا", w)
    w = w.replace("ة", "ه").replace("ى", "ي")
    return re.sub("^ال", "", w)


def backoff(train, test, keys):
    """MFS of the word; if the word was never a target in training, try each key
    function in turn (normalized word, lemma, ...); finally the overall MFS."""
    by_word, overall = defaultdict(Counter), Counter()
    tables = [defaultdict(Counter) for _ in keys]
    for inst in train:
        by_word[inst["word"]][inst["gold"]] += 1
        overall[inst["gold"]] += 1
        for table, key in zip(tables, keys):
            table[key(inst)][inst["gold"]] += 1
    top = overall.most_common(1)[0][0]
    preds = []
    for inst in test:
        counts = by_word.get(inst["word"])
        for table, key in zip(tables, keys):
            if counts:
                break
            counts = table.get(key(inst))
        preds.append(counts.most_common(1)[0][0] if counts else top)
    return preds
