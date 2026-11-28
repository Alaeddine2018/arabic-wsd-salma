"""Evaluate the released ArabGlossBERT (SinaLab/ArabGlossBERT) on our splits, without training.

Every candidate of a test target is scored as a (context, gloss) pair and the best one
is predicted. The model card does not say how the target was marked during training,
nor which output label means "correct", so both are picked on the validation part of
each partition:
    plain    context [SEP] gloss
    quotes   context with 'target' [SEP] target: gloss
    unused0  context with [unused0] target [unused0] [SEP] target: gloss

    python scripts/arabglossbert.py --data data/salma.jsonl --glosses data/glosses.json
"""
import argparse
import csv
import html
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wsd.config import SEEDS
from wsd.data import load_instances, sentence_split
from wsd.metrics import evaluate, SCORES

MODEL = "SinaLab/ArabGlossBERT"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--glosses", default="data/glosses.json")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--max_len", type=int, default=192)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sentences, instances = load_instances(args.data)
    glosses = json.load(open(args.glosses, encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    if device.type == "cuda":
        model = model.half()

    vocab = tok.get_vocab()
    variants = ["plain", "quotes"]
    if "[unused0]" in vocab or "[UNUSED0]" in vocab:
        variants.append("unused0")
    mark = "[unused0]" if "[unused0]" in vocab else "[UNUSED0]"

    def context(inst, v):
        toks, t = sentences[inst["sent_id"]], inst["index"]
        w = toks[t]
        mid = {"plain": [w], "quotes": ["'" + w + "'"], "unused0": [mark, w, mark]}[v]
        return " ".join(toks[max(0, t - 20):t] + mid + toks[t + 1:t + 21])

    def gloss(inst, cid, v):
        g = html.unescape(glosses.get(cid, ""))
        return g if v == "plain" else f"{inst['word']}: {g}"

    idx_all = list(range(len(instances)))
    if args.smoke:
        tr0, va0, te0 = sentence_split(instances, 42)
        idx_all = sorted(tr0[:100] + va0[:150] + te0[:150])
    pairs = [(n, cid) for n in idx_all for cid in instances[n]["candidates"]]
    print(f"{len(idx_all)} instances, {len(pairs)} pairs, variants {variants}")

    scores = {}
    for v in variants:
        s, t0 = np.zeros(len(pairs), dtype=np.float32), time.time()
        for k in range(0, len(pairs), 256):
            chunk = pairs[k:k + 256]
            enc = tok([context(instances[n], v) for n, _ in chunk],
                      [gloss(instances[n], c, v) for n, c in chunk],
                      truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                z = model(**enc).logits.float()
            s[k:k + len(chunk)] = (z[:, 1] - z[:, 0]).cpu().numpy() if z.shape[1] > 1 else z[:, 0].cpu().numpy()
        scores[v] = s
        print(f"  {v}: {time.time() - t0:.0f}s")

    by_inst = {}
    for j, (n, c) in enumerate(pairs):
        by_inst.setdefault(n, []).append((j, c))

    def predict(idx, v, sign):
        s = scores[v] * sign
        return [max(by_inst[n], key=lambda jc: s[jc[0]])[1] for n in idx]

    rows = []
    keep = set(idx_all)
    for seed in ([42] if args.smoke else args.seeds):
        tr, va, te = [[x for x in part if x in keep] for part in sentence_split(instances, seed)]
        if not va or not te:
            continue
        val_acc = {}
        for v in variants:
            for sign in (1, -1):
                p = predict(va, v, sign)
                val_acc[(v, sign)] = np.mean([q == instances[n]["gold"] for q, n in zip(p, va)])
        (v, sign), best = max(val_acc.items(), key=lambda kv: kv[1])
        test = [instances[n] for n in te]
        res = evaluate(test, predict(te, v, sign), {instances[n]["word"] for n in tr},
                       f"pred_ArabGlossBERT-pretrained_cand_sent_seed{seed}.csv")
        res.update(variant=v, label_sign=sign, val_acc=100 * best)
        rows.append((seed, res))
        print(f"seed {seed}: {v} {sign:+d} (val {100 * best:.2f}) -> test acc {res['accuracy']:.2f}, "
              f"macro-F1 {res['f1_macro']:.2f}")

    with open("results_arabglossbert_pretrained_cand_sent.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed"] + SCORES + ["variant", "label_sign", "val_acc"])
        for seed, r in rows:
            w.writerow(["ArabGlossBERT-pretrained", seed] + [f"{r[k]:.4f}" for k in SCORES]
                       + [r["variant"], r["label_sign"], f"{r['val_acc']:.2f}"])


if __name__ == "__main__":
    main()
