"""Train and evaluate on the five sentence-grouped partitions.

Examples
    python scripts/run.py --data data/salma.jsonl --emb none                       # MFS only
    python scripts/run.py --data data/salma.jsonl --emb camelbert --heads Lin BiLSTM CNN CNNT --amp
    python scripts/run.py --data data/salma.jsonl --emb camelbert_frozen --heads Lin BiLSTM CNN CNNT
    python scripts/run.py --data data/salma.jsonl --emb glove --glove arabic_glove.txt
    python scripts/run.py --data data/salma.jsonl --emb elmo --elmo elmo136/
    python scripts/run.py --data data/salma.jsonl --emb camelbert --heads Lin BiLSTM --candidates
    python scripts/run.py --data data/salma.jsonl --emb gloss --glosses data/glosses.json
    python scripts/run.py --data data/salma.jsonl --emb glove --glove ... --heads CNN --epochs 60 --patience 10 --suffix=-e60

Each run writes pred_<model>_<protocol>_seed<k>.csv, curves_<model>_<protocol>_seed<k>.csv
and a results_*.csv table. Runs whose prediction file already exists are skipped,
so an interrupted session can simply be restarted.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wsd.config import ENCODER, SEEDS, MAX_LEN, WINDOW
from wsd.data import load_instances, sentence_split, instance_split, sense_vocab, window_positions, encode_window
from wsd.baselines import mfs, mfs_candidates
from wsd.metrics import evaluate, read_predictions, write_results, print_summary


def truncation_report(sentences, instances):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER)
    lens, lost_target, lost_words, words = [], 0, 0, 0
    for inst in instances:
        toks = sentences[inst["sent_id"]]
        ids, pos = encode_window(tok, toks, inst["index"])
        lens.append(len(ids))
        win = window_positions(inst["index"], len(toks))
        words += sum(p >= 0 for p in win)
        lost_words += sum(q < 0 <= p for p, q in zip(win, pos))
        lost_target += pos[WINDOW] < 0
    print(f"sub-words per input: mean {np.mean(lens):.1f}, max {max(lens)}, "
          f"at the {MAX_LEN} limit: {sum(n >= MAX_LEN for n in lens)}; "
          f"targets lost: {lost_target}; window words lost: {lost_words}/{words}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--emb", default="none", choices=["none", "glove", "elmo", "camelbert", "camelbert_frozen", "gloss"])
    ap.add_argument("--heads", nargs="+", default=["BiLSTM", "CNN"], choices=["Lin", "BiLSTM", "CNN", "CNNT"])
    ap.add_argument("--glove")
    ap.add_argument("--elmo")
    ap.add_argument("--glosses", default="data/glosses.json")
    ap.add_argument("--candidates", action="store_true", help="choose among the SALMA candidates only")
    ap.add_argument("--split", default="sentence", choices=["sentence", "instance"])
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--lr_fixed", type=float, default=0)
    ap.add_argument("--head_lr", type=float, default=0)
    ap.add_argument("--suffix", default="", help="added to the model name, e.g. --suffix=-e60")
    ap.add_argument("--amp", action="store_true", help="mixed precision when fine-tuning (T4: about twice as fast)")
    ap.add_argument("--truncation", action="store_true", help="only print the truncation statistics")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    args = ap.parse_args()

    sentences, instances = load_instances(args.data)
    print(f"{len(sentences)} sentences, {len(instances)} instances, "
          f"{len({i['gold'] for i in instances})} senses, {len({i['word'] for i in instances})} word types, "
          f"{np.mean([len(i['candidates']) for i in instances]):.2f} candidates per instance")
    if args.truncation:
        truncation_report(sentences, instances)
        return

    with_candidates = args.candidates or args.emb == "gloss"
    protocol = ("cand" if with_candidates else "flat") + ("_inst" if args.split == "instance" else "_sent")
    seeds = [42] if args.smoke else args.seeds
    epochs = 2 if args.smoke else args.epochs
    prefix = "smoke_" if args.smoke else ""
    sense2id = sense_vocab(instances, with_candidates)
    print(f"protocol {protocol}, {len(sense2id)} output senses, seeds {seeds}")

    # Representations that do not change during training are computed once.
    sent_vectors = inst_vectors = tok = None
    dim = 768
    if args.emb in ("glove", "elmo", "camelbert", "camelbert_frozen"):
        from wsd import features
        if args.emb == "glove":
            sent_vectors = features.glove_vectors(args.glove, sentences)
        elif args.emb == "elmo":
            sent_vectors = features.elmo_vectors(args.elmo, sentences)
        else:
            import torch
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ENCODER)
            if args.emb == "camelbert_frozen":
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                inst_vectors = features.frozen_camelbert(sentences, instances, tok, device)
        if sent_vectors is not None:
            dim = next(iter(sent_vectors.values())).shape[1]
    glosses = json.load(open(args.glosses, encoding="utf-8")) if args.emb == "gloss" else None

    rows = []
    for seed in seeds:
        split = instance_split if args.split == "instance" else sentence_split
        tr, va, te = split(instances, seed)
        if args.smoke:
            tr, va, te = tr[:800], va[:200], te[:300]
        train, test = [instances[i] for i in tr], [instances[i] for i in te]
        train_words = {i["word"] for i in train}
        print(f"seed {seed}: train {len(tr)}, val {len(va)}, test {len(te)}")

        base = mfs_candidates(train, test) if with_candidates else mfs(train, test)
        rows.append(("MFS", seed, evaluate(test, base, train_words, f"{prefix}pred_MFS_{protocol}_seed{seed}.csv")))
        if args.emb == "none":
            continue

        for head in (["TSV"] if args.emb == "gloss" else args.heads):
            name = "TSV-camelbert" if args.emb == "gloss" else f"{head}-{args.emb}{args.suffix}"
            pred_file = f"{prefix}pred_{name}_{protocol}_seed{seed}.csv"
            preds = None if args.smoke else read_predictions(pred_file, test)
            if preds is not None:
                print(f"  {name} seed {seed}: already done")
            else:
                if args.emb == "gloss":
                    from wsd import gloss
                    preds, curve = gloss.train_and_predict(sentences, instances, (tr, va, te), glosses, seed,
                                                           epochs=1 if args.smoke else gloss.GLOSS["epochs"])
                else:
                    from wsd.train import train_and_predict
                    preds, curve = train_and_predict(
                        head, sentences, instances, (tr, va, te), sense2id, with_candidates, seed,
                        sent_vectors=sent_vectors, inst_vectors=inst_vectors, tok=tok, dim=dim,
                        epochs=epochs, patience=args.patience, lr_fixed=args.lr_fixed,
                        lr_head=args.head_lr, amp=args.amp)
                with open(f"{prefix}curves_{name}_{protocol}_seed{seed}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["head", "seed", "epoch", "train_loss", "val_acc"])
                    w.writerows(curve)
            res = evaluate(test, preds, train_words, pred_file)
            rows.append((name, seed, res))
            print(f"  {name} seed {seed}: test acc {res['accuracy']:.2f}, macro-F1 {res['f1_macro']:.2f}")

    heads = "TSV" if args.emb == "gloss" else "-".join(args.heads)
    write_results(f"{prefix}results_{args.emb}{args.suffix}_{heads}_{protocol}_seeds{'-'.join(map(str, seeds))}.csv", rows)
    print_summary(rows)
    if args.smoke:
        print("\nsmoke run finished (these numbers mean nothing)")


if __name__ == "__main__":
    main()
