"""Write the sentence ids of every partition and the two sense vocabularies.

    python scripts/export_splits.py data/salma.jsonl splits/
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wsd.config import SEEDS
from wsd.data import load_instances, sentence_split, sense_vocab


def main(path, out):
    _, instances = load_instances(path)
    os.makedirs(out, exist_ok=True)
    for seed in SEEDS:
        parts = sentence_split(instances, seed)
        split = {}
        for name, idx in zip(("train", "val", "test"), parts):
            split[name] = {
                "sentences": sorted({instances[i]["sent_id"] for i in idx}, key=lambda s: (len(s), s)),
                "instances": [[instances[i]["sent_id"], instances[i]["index"]] for i in idx],
            }
        with open(os.path.join(out, f"seed{seed}.json"), "w", encoding="utf-8") as f:
            json.dump(split, f)
        print(seed, {k: (len(v["sentences"]), len(v["instances"])) for k, v in split.items()})
    for name, cand in (("senses_flat.txt", False), ("senses_candidates.txt", True)):
        vocab = sense_vocab(instances, cand)
        with open(os.path.join(out, name), "w") as f:
            f.write("\n".join(vocab) + "\n")
        print(name, len(vocab))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
