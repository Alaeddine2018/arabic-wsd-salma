import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import WINDOW, TRAIN
from .data import window_positions, encode_window
from .models import WSDModel


class WindowDataset(Dataset):
    """One item per instance. Depending on the representation the item holds
    precomputed window vectors (x, pad) or sub-word ids for the encoder (ids, pos)."""

    def __init__(self, items, sentences, sense2id, with_candidates, sent_vectors=None, inst_vectors=None, tok=None):
        self.items = items
        self.sentences = sentences
        self.sense2id = sense2id
        self.with_candidates = with_candidates
        self.sent_vectors = sent_vectors
        self.inst_vectors = inst_vectors
        self.tok = tok

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        inst = self.items[k]
        toks = self.sentences[inst["sent_id"]]
        t = inst["index"]
        item = {"label": self.sense2id[inst["gold"]], "cands": None}
        if self.with_candidates:
            item["cands"] = sorted({self.sense2id[c] for c in inst["candidates"]} | {item["label"]})

        if self.inst_vectors is not None:
            v, pad = self.inst_vectors[(inst["sent_id"], t)]
            item["x"] = torch.from_numpy(v.astype(np.float32))
            item["pad"] = torch.tensor(pad)
        elif self.sent_vectors is not None:
            mat = self.sent_vectors[inst["sent_id"]]
            pos = window_positions(t, len(toks))
            x = np.zeros((2 * WINDOW + 1, mat.shape[1]), dtype=np.float32)
            for j, p in enumerate(pos):
                if p >= 0:
                    x[j] = mat[p]
            item["x"] = torch.from_numpy(x)
            item["pad"] = torch.tensor([p < 0 for p in pos])
        else:
            item["ids"], item["pos"] = encode_window(self.tok, toks, t)
        return item


def make_collate(n_senses, with_candidates, pad_id):
    def collate(samples):
        b = {"label": torch.tensor([s["label"] for s in samples])}
        if with_candidates:
            m = torch.zeros(len(samples), n_senses, dtype=torch.bool)
            for row, s in enumerate(samples):
                m[row, s["cands"]] = True
            b["cand_mask"] = m
        if "x" in samples[0]:
            b["x"] = torch.stack([s["x"] for s in samples])
            b["pad"] = torch.stack([s["pad"] for s in samples])
        else:
            L = max(len(s["ids"]) for s in samples)
            b["ids"] = torch.tensor([s["ids"] + [pad_id] * (L - len(s["ids"])) for s in samples])
            b["att"] = torch.tensor([[1] * len(s["ids"]) + [0] * (L - len(s["ids"])) for s in samples])
            b["pos"] = torch.tensor([s["pos"] for s in samples])
        return b
    return collate


def train_and_predict(head, sentences, instances, splits, sense2id, with_candidates, seed,
                      sent_vectors=None, inst_vectors=None, tok=None, dim=768,
                      epochs=None, patience=None, lr_fixed=None, lr_head=None, amp=False, log=print):
    """Train one head on one partition. Returns (test predictions, learning curve).

    The epoch with the best validation accuracy is kept. With candidates, the logits
    of senses outside the candidate list are masked in training and at test time.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id2sense = {i: s for s, i in sense2id.items()}
    n_senses = len(sense2id)
    finetune = sent_vectors is None and inst_vectors is None
    use_amp = amp and finetune and device.type == "cuda"
    epochs = epochs or TRAIN["epochs"]
    patience = patience or TRAIN["patience"]

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)

    tr, va, te = splits
    collate = make_collate(n_senses, with_candidates, tok.pad_token_id if tok is not None else 0)

    def loader(idx, bs, shuffle=False):
        ds = WindowDataset([instances[i] for i in idx], sentences, sense2id, with_candidates,
                           sent_vectors, inst_vectors, tok)
        if shuffle:
            return DataLoader(ds, bs, shuffle=True, collate_fn=collate, generator=g)
        return DataLoader(ds, bs, collate_fn=collate)

    dl_tr, dl_va, dl_te = loader(tr, TRAIN["batch"], True), loader(va, 64), loader(te, 64)

    model = WSDModel(head, dim, n_senses, finetune).to(device)
    if finetune:
        groups = [{"params": model.bert.parameters(), "lr": TRAIN["lr_encoder"]},
                  {"params": model.head.parameters(), "lr": lr_head or TRAIN["lr_head"]}]
    else:
        groups = [{"params": model.parameters(), "lr": lr_fixed or TRAIN["lr_fixed"]}]
    opt = torch.optim.AdamW(groups, weight_decay=TRAIN["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    def logits(b):
        b = {k: v.to(device) for k, v in b.items()}
        z = model(b).float()
        if with_candidates:
            z = z.masked_fill(~b["cand_mask"], -1e9)
        return z, b["label"]

    def predict(dl):
        model.eval()
        out, hits, n = [], 0, 0
        with torch.no_grad():
            for b in dl:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    z, y = logits(b)
                p = z.argmax(-1)
                hits += (p == y).sum().item()
                n += len(y)
                out += [id2sense[i] for i in p.tolist()]
        return out, hits / max(n, 1)

    curve = []
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        total, nb = 0.0, 0
        for b in dl_tr:
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                z, y = logits(b)
            loss = F.cross_entropy(z, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip"])
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            nb += 1
        _, acc = predict(dl_va)
        curve.append((head, seed, ep + 1, total / max(nb, 1), 100 * acc))
        sched.step(acc)
        log(f"  {head} seed {seed} epoch {ep + 1}: val acc {100 * acc:.2f} ({time.time() - t0:.0f}s)")
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    preds, _ = predict(dl_te)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return preds, curve
