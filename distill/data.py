"""Training text written by a Qwen3 model on the tinfer engine, stored as shards of token ids."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import torch

from .prompts import jobs

PER_SHARD = 256  # requests


def generate(generator_dir, out_dir, name: str, tokens: int, held_out: bool = False, max_tokens: int = 384,
             temperature: float = 0.8, seed: int = 1, log=print) -> int:
    """Writes shards `name-0000.npy` ... until there are `tokens` tokens. Existing shards are kept (resume)."""
    from tinfer.chat import encode_chat
    from tinfer.engine import Engine, EngineConfig
    from tinfer.sampling import SamplingParams

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    have = sum(len(np.load(p, mmap_mode="r")) for p in out_dir.glob(f"{name}-*.npy"))
    if have >= tokens:
        return have
    engine = Engine.from_dir(generator_dir, EngineConfig(max_batch=48, prefill_budget=1024, speculative=False,
                                                         kv_tokens=48 * 432))
    eos = engine.tokenizer.added["<|endoftext|>"]
    stream = jobs(held_out, seed)
    start, made = time.perf_counter(), 0
    for shard in itertools.count():
        work = list(itertools.islice(stream, PER_SHARD))
        path = out_dir / f"{name}-{shard:04d}.npy"
        if path.exists():
            continue
        prompts = [encode_chat(engine.tokenizer, [{"role": "user", "content": text}], think=False) if kind == "chat"
                   else engine.tokenizer.encode(text) for kind, text in work]
        params = [SamplingParams(max_tokens=max_tokens, temperature=temperature, top_k=50, top_p=0.95,
                                 seed=seed * 1_000_000 + shard * PER_SHARD + i) for i in range(len(prompts))]
        ids: list[int] = []
        for request in engine.generate(prompts, params):
            ids += request.seq.tokens
            if ids[-1] not in engine.eos_ids:
                ids.append(eos)
        tmp = out_dir / f"{name}-{shard:04d}.tmp"
        with open(tmp, "wb") as f:
            np.save(f, np.asarray(ids, dtype=np.uint32))
        tmp.replace(path)
        have += len(ids)
        made += len(ids)
        rate = made / (time.perf_counter() - start)
        left = max(tokens - have, 0) / rate / 60
        log(f"{name}: {have:,} / {tokens:,} tokens, {rate:,.0f} tok/s, {left:.0f} min left")
        if have >= tokens:
            break
    engine.close()
    del engine
    torch.cuda.empty_cache()
    return have


class Tokens:
    """All shards of one split as one long stream, cut into random windows for training."""

    def __init__(self, out_dir, name: str):
        shards = sorted(Path(out_dir).glob(f"{name}-*.npy"))
        if not shards:
            raise FileNotFoundError(f"no {name}-*.npy in {out_dir}: run the data step first")
        self.ids = torch.from_numpy(np.concatenate([np.load(p) for p in shards]).astype(np.int64))

    def __len__(self):
        return len(self.ids)

    def batch(self, size: int, length: int, generator: torch.Generator):
        starts = torch.randint(0, len(self.ids) - length, (size,), generator=generator)
        return torch.stack([self.ids[s:s + length] for s in starts.tolist()])

    def fixed(self, count: int, length: int):
        """The same `count` windows every time, spread over the stream."""
        step = max((len(self.ids) - length) // count, 1)
        return torch.stack([self.ids[i * step:i * step + length] for i in range(count)])
