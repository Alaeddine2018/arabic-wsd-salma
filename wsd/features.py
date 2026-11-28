"""Fixed input vectors: GloVe, ELMo and frozen CAMeLBERT.

GloVe and ELMo give one matrix per sentence. Frozen CAMeLBERT gives the nine
window vectors of each instance, computed with the same context, truncation and
first-sub-word pooling as the fine-tuned model.
"""
import os
import pickle
import sys
import types

import numpy as np

from .config import ENCODER
from .data import encode_window


def glove_vectors(path, sentences, log=print):
    needed = {t for toks in sentences.values() for t in toks}
    if path.endswith(".xz"):
        import lzma
        f = lzma.open(path, "rt", encoding="utf-8", errors="ignore")
    else:
        f = open(path, encoding="utf-8", errors="ignore")
    vec = {}
    log(f"reading {path} ...")
    with f:
        for line in f:
            word, _, rest = line.partition(" ")
            if word in needed:
                parts = rest.split()
                if len(parts) > 10:
                    vec[word] = np.asarray(parts, dtype=np.float32)
    dim = len(next(iter(vec.values())))
    zero = np.zeros(dim, dtype=np.float32)
    mats = {sid: np.stack([vec.get(t, zero) for t in toks]) for sid, toks in sentences.items()}
    # exact match on the SALMA token; the rate is over all corpus tokens, not only targets
    oov = np.mean([t not in vec for toks in sentences.values() for t in toks])
    log(f"GloVe: dim {dim}, {100 * oov:.1f}% of corpus tokens without a vector")
    return mats


def elmo_vectors(model_dir, sentences, log=print):
    """NLPL model 136 (ELMoForManyLangs), average of the three layers.
    Encoding 715 sentences on CPU takes a few minutes, so the result is cached."""
    import torch
    cache = os.path.join(os.path.dirname(os.path.abspath(model_dir)), "elmo_salma_cache.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)

    # elmoformanylangs imports an old 'overrides' decorator that breaks on recent Python
    stub = types.ModuleType("overrides")
    stub.overrides = lambda fn: fn
    sys.modules["overrides"] = stub
    from elmoformanylangs import Embedder

    real_load, real_cuda = torch.load, torch.cuda.is_available
    torch.load = lambda *a, **k: real_load(*a, **{**k, "weights_only": False})
    torch.cuda.is_available = lambda: False
    try:
        embedder = Embedder(model_dir, batch_size=16)
        sids = list(sentences)
        mats = {}
        for k in range(0, len(sids), 32):
            chunk = sids[k:k + 32]
            for sid, m in zip(chunk, embedder.sents2elmo([sentences[s] for s in chunk])):
                assert len(m) == len(sentences[sid])
                mats[sid] = np.asarray(m, dtype=np.float32)
            log(f"  ELMo: {min(k + 32, len(sids))}/{len(sids)} sentences")
    finally:
        torch.load, torch.cuda.is_available = real_load, real_cuda
    with open(cache, "wb") as f:
        pickle.dump(mats, f)
    return mats


def frozen_camelbert(sentences, instances, tok, device, log=print):
    import torch
    from transformers import AutoModel

    enc = AutoModel.from_pretrained(ENCODER).to(device).eval()
    out = {}
    with torch.no_grad():
        for k in range(0, len(instances), 64):
            chunk = instances[k:k + 64]
            feats = [encode_window(tok, sentences[i["sent_id"]], i["index"]) for i in chunk]
            L = max(len(ids) for ids, _ in feats)
            ids = torch.tensor([ids + [tok.pad_token_id] * (L - len(ids)) for ids, _ in feats], device=device)
            att = torch.tensor([[1] * len(ids) + [0] * (L - len(ids)) for ids, _ in feats], device=device)
            hid = enc(input_ids=ids, attention_mask=att).last_hidden_state
            for row, (inst, (_, pos)) in enumerate(zip(chunk, feats)):
                p = torch.tensor(pos, device=device)
                v = hid[row, p.clamp(min=0)].masked_fill((p < 0).unsqueeze(-1), 0.0)
                out[(inst["sent_id"], inst["index"])] = (v.half().cpu().numpy(), [q < 0 for q in pos])
            if k % 6400 == 0:
                log(f"  frozen CAMeLBERT: {k + len(chunk)}/{len(instances)} instances")
    return out
