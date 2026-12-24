"""The losses. Logits over 152k words don't fit in memory for a whole batch, so they are computed in chunks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

CHUNK = 512


def _chunked(fn, *tensors):
    """Sum of fn over chunks of rows. With gradients, each chunk is recomputed in the backward pass."""
    total = 0.0
    for parts in zip(*(t.split(CHUNK) for t in tensors), strict=True):
        if torch.is_grad_enabled():
            total = total + checkpoint(fn, *parts, use_reentrant=False)
        else:
            total = total + fn(*parts)
    return total


def distillation(student, teacher, hidden_s, hidden_t, temperature: float = 1.0):
    """Mean KL(teacher || student) per token. hidden_*: [batch, len, dim]."""
    def chunk(hs, ht):
        with torch.no_grad():
            target = F.log_softmax(teacher.logits(ht).float() / temperature, -1)
        guess = F.log_softmax(student.logits(hs).float() / temperature, -1)
        return F.kl_div(guess, target, reduction="sum", log_target=True)

    hs, ht = hidden_s.flatten(0, 1), hidden_t.flatten(0, 1)
    return _chunked(chunk, hs, ht) * temperature ** 2 / len(hs)


def next_token(model, hidden, ids):
    """Mean cross entropy of predicting ids[:, 1:]: ordinary language model training, without a teacher."""
    def chunk(h, target):
        return F.cross_entropy(model.logits(h).float(), target, reduction="sum")

    h, target = hidden[:, :-1].flatten(0, 1), ids[:, 1:].flatten()
    return _chunked(chunk, h, target) / len(target)


def features(states_s, states_t):
    """How far the student's layers are from the teacher layers they were copied from, relative to their size."""
    total = 0.0
    for s, t in zip(states_s, states_t, strict=True):
        s, t = s.float(), t.float()
        total = total + ((s - t).pow(2).sum(-1) / t.pow(2).sum(-1).clamp_min(1e-6)).mean()
    return total / len(states_s)


@torch.no_grad()
def compare(student, teacher, ids, skip: frozenset[int] = frozenset()) -> tuple[float, float]:
    """(mean KL to the teacher, share of positions with the same most likely token) on one batch."""
    hs = student(ids, skip=skip)[0].flatten(0, 1)
    ht = teacher(ids)[0].flatten(0, 1)
    kl, same = 0.0, 0
    for a, b in zip(hs.split(CHUNK), ht.split(CHUNK), strict=True):
        ls, lt = student.logits(a).float(), teacher.logits(b).float()
        same += int((ls.argmax(-1) == lt.argmax(-1)).sum())
        kl += float(F.kl_div(F.log_softmax(ls, -1), F.log_softmax(lt, -1), reduction="sum", log_target=True))
    return kl / len(hs), same / len(hs)
