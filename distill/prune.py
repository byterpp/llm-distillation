"""Which layers can go? Remove them one at a time, always the one whose absence changes the output least."""

from __future__ import annotations

from .losses import compare


def rank_layers(teacher, batches, count: int, log=print) -> list[dict]:
    """Greedy removal of `count` layers. Returns one entry per step: the layer, and KL/agreement afterwards.

    The first layer stays: it turns word embeddings into what the rest of the network expects.
    """
    dropped: set[int] = set()
    steps = []
    for n in range(count):
        scores = {}
        for i in range(1, len(teacher.layers)):
            if i in dropped:
                continue
            results = [compare(teacher, teacher, ids, skip=frozenset(dropped | {i})) for ids in batches]
            scores[i] = tuple(sum(r[k] for r in results) / len(results) for k in (0, 1))
        layer = min(scores, key=lambda i: scores[i][0])
        dropped.add(layer)
        steps.append({"layer": layer, "kl": scores[layer][0], "agreement": scores[layer][1]})
        log(f"removed {n + 1:2d}: layer {layer:2d}, KL {scores[layer][0]:.3f}, "
            f"same next token {scores[layer][1]:.1%}")
    return steps
