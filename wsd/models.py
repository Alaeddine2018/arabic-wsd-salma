"""Classification heads applied to the 9 window vectors (target in the middle)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .config import ENCODER, WINDOW, HEADS as H


class Lin(nn.Module):
    """Linear classifier on the (layer-normalized) target vector."""

    def __init__(self, dim, n_senses):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(H["lstm_dropout"])
        self.out = nn.Linear(dim, n_senses)

    def forward(self, x, pad):
        return self.out(self.drop(self.norm(x[:, WINDOW])))


class BiLSTM(nn.Module):
    """Two BiLSTM layers with additive attention over the window."""

    def __init__(self, dim, n_senses):
        super().__init__()
        h = H["lstm_hidden"]
        self.lstm = nn.LSTM(dim, h, H["lstm_layers"], batch_first=True, bidirectional=True,
                            dropout=H["lstm_dropout"])
        self.score = nn.Linear(2 * h, 1)
        self.norm = nn.LayerNorm(2 * h)
        self.drop = nn.Dropout(H["lstm_dropout"])
        self.out = nn.Linear(2 * h, n_senses)

    def forward(self, x, pad):
        hs, _ = self.lstm(x)
        a = self.score(hs).squeeze(-1).masked_fill(pad, -1e9)
        v = (torch.softmax(a, dim=1).unsqueeze(-1) * hs).sum(1)
        return self.out(self.drop(self.norm(v)))


class CNN(nn.Module):
    """Filters of width 2-5 with max-over-time pooling. Pooling throws away the
    position, so this head does not know which word is the target."""

    def __init__(self, dim, n_senses):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(dim, H["cnn_maps"], k, padding=k // 2) for k in H["cnn_sizes"])
        self.bns = nn.ModuleList(nn.BatchNorm1d(H["cnn_maps"]) for _ in H["cnn_sizes"])
        self.drop = nn.Dropout(H["cnn_dropout"])
        self.out = nn.Linear(H["cnn_maps"] * len(H["cnn_sizes"]), n_senses)

    def pooled(self, x, pad):
        x = x.masked_fill(pad.unsqueeze(-1), 0.0).transpose(1, 2)
        return [F.relu(bn(conv(x))).max(dim=2).values for conv, bn in zip(self.convs, self.bns)]

    def forward(self, x, pad):
        return self.out(self.drop(torch.cat(self.pooled(x, pad), dim=1)))


class CNNT(CNN):
    """CNN plus the target vector, concatenated to the pooled features."""

    def __init__(self, dim, n_senses):
        super().__init__(dim, n_senses)
        self.tnorm = nn.LayerNorm(dim)
        self.out = nn.Linear(H["cnn_maps"] * len(H["cnn_sizes"]) + dim, n_senses)

    def forward(self, x, pad):
        tgt = self.tnorm(x[:, WINDOW])
        return self.out(self.drop(torch.cat(self.pooled(x, pad) + [tgt], dim=1)))


HEAD_CLASSES = {"Lin": Lin, "BiLSTM": BiLSTM, "CNN": CNN, "CNNT": CNNT}


class WSDModel(nn.Module):
    """A head, optionally on top of a CAMeLBERT encoder that is trained with it.
    Without the encoder the head reads precomputed vectors (GloVe, ELMo, frozen CAMeLBERT)."""

    def __init__(self, head, dim, n_senses, finetune):
        super().__init__()
        self.bert = AutoModel.from_pretrained(ENCODER) if finetune else None
        self.head = HEAD_CLASSES[head](dim, n_senses)

    def forward(self, batch):
        if self.bert is None:
            return self.head(batch["x"], batch["pad"])
        hid = self.bert(input_ids=batch["ids"], attention_mask=batch["att"]).last_hidden_state
        pad = batch["pos"] < 0
        idx = batch["pos"].clamp(min=0).unsqueeze(-1).expand(-1, -1, hid.size(-1))
        x = hid.gather(1, idx).masked_fill(pad.unsqueeze(-1), 0.0)
        return self.head(x, pad)
