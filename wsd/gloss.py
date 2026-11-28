"""Context-gloss cross-encoder (target sense verification), trained on our splits.

Input: [CLS] context with the target between « » [SEP] gloss of a candidate [SEP].
A linear layer on [CLS] says whether the candidate is the right sense; the
prediction is the candidate with the highest score.
"""
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .config import ENCODER, TRAIN, GLOSS


class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(ENCODER)
        self.out = nn.Linear(768, 1)

    def forward(self, ids, att):
        cls = self.bert(input_ids=ids, attention_mask=att).last_hidden_state[:, 0]
        return self.out(cls).squeeze(-1)


def train_and_predict(sentences, instances, splits, glosses, seed,
                      epochs=GLOSS["epochs"], max_len=GLOSS["max_len"], log=print):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    tok = AutoTokenizer.from_pretrained(ENCODER)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    w = GLOSS["context"]

    def context(inst):
        toks, t = sentences[inst["sent_id"]], inst["index"]
        return " ".join(toks[max(0, t - w):t] + ["«", toks[t], "»"] + toks[t + 1:t + w + 1])

    def pairs(idx):
        out = []
        for n in idx:
            inst = instances[n]
            c = context(inst)
            for cid in inst["candidates"]:
                out.append((n, cid, c, glosses.get(cid, ""), float(cid == inst["gold"])))
        return out

    def batches(P, bs, shuffle):
        order = list(range(len(P)))
        if shuffle:
            random.shuffle(order)
        for k in range(0, len(order), bs):
            chunk = [P[j] for j in order[k:k + bs]]
            enc = tok([c[2] for c in chunk], [c[3] for c in chunk], truncation=True,
                      max_length=max_len, padding=True, return_tensors="pt")
            y = torch.tensor([c[4] for c in chunk], device=device)
            yield chunk, enc["input_ids"].to(device), enc["attention_mask"].to(device), y

    def predict(idx):
        model.eval()
        best = {}
        with torch.no_grad():
            for chunk, ids, att, _ in batches(pairs(idx), 128, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                    scores = model(ids, att).float().tolist()
                for c, s in zip(chunk, scores):
                    if c[0] not in best or s > best[c[0]][0]:
                        best[c[0]] = (s, c[1])
        preds = [best[n][1] for n in idx]
        return preds, float(np.mean([p == instances[n]["gold"] for p, n in zip(preds, idx)]))

    tr, va, te = splits
    model = CrossEncoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr_encoder"], weight_decay=TRAIN["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    train_pairs = pairs(tr)
    curve, best, best_state = [], -1.0, None
    for ep in range(epochs):
        model.train()
        total, nb, t0 = 0.0, 0, time.time()
        for _, ids, att, y in batches(train_pairs, GLOSS["batch"], True):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                loss = F.binary_cross_entropy_with_logits(model(ids, att).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip"])
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            nb += 1
        _, acc = predict(va)
        curve.append(("TSV", seed, ep + 1, total / max(nb, 1), 100 * acc))
        log(f"  TSV seed {seed} epoch {ep + 1}: val acc {100 * acc:.2f} ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    preds, _ = predict(te)
    return preds, curve
