"""Measures every model the same way: how close to the teacher, how good on its own, how fast on the engine."""

from __future__ import annotations

import gc
import json
import time
from importlib import metadata
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import Tokens
from .losses import CHUNK, compare
from .model import Qwen3
from .quiz import ITEMS

SAMPLES = ["Wyjaśnij w dwóch zdaniach, dlaczego niebo jest niebieskie.", "Podaj trzy rady, jak lepiej spać.",
           "Napisz krótkie życzenia urodzinowe dla kolegi.", "Explain what a computer network is in two sentences.",
           "Give me three ideas for a cheap weekend trip.", "Write a Python function that reverses a string."]


def readme_text(limit: int = 60_000) -> str:
    """Long package descriptions of the installed libraries: real text that no Qwen wrote for this project."""
    parts, size = [], 0
    for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"] or ""):
        body = dist.metadata.get_payload() or ""
        if len(body) < 1000:
            continue
        parts.append(body[:3000])
        size += len(parts[-1])
        if size >= limit:
            break
    return "\n\n".join(parts)


@torch.no_grad()
def perplexity(model, ids: list[int], device: str, length: int = 256) -> float:
    total, count = 0.0, 0
    for start in range(0, len(ids) - length, length):
        window = torch.tensor(ids[start:start + length], device=device)[None]
        hidden = model(window)[0][0, :-1]
        for h, target in zip(hidden.split(CHUNK), window[0, 1:].split(CHUNK), strict=True):
            total += float(F.cross_entropy(model.logits(h).float(), target, reduction="sum"))
            count += len(target)
    return float(torch.tensor(total / count).exp())


@torch.no_grad()
def quiz(model, tokenizer, device: str) -> dict[str, float]:
    """Share of items where the right ending has the highest mean log probability per token."""
    right: dict[str, list[bool]] = {}
    for lang, beginning, *endings in ITEMS:
        head = tokenizer.encode(beginning)
        scores = []
        for ending in endings:
            tail = tokenizer.encode(ending)
            ids = torch.tensor(head + tail, device=device)[None]
            logp = F.log_softmax(model.logits(model(ids)[0][0, len(head) - 1:-1]).float(), -1)
            scores.append(float(logp[torch.arange(len(tail)), torch.tensor(tail, device=device)].mean()))
        right.setdefault(lang, []).append(scores[0] == max(scores))
    return {lang: sum(r) / len(r) for lang, r in right.items()}


def measure_speed(path, seed: int = 0) -> dict[str, float]:
    """Generated tokens per second on the tinfer engine, for 1 and for 16 users."""
    from tinfer.engine import Engine, EngineConfig
    from tinfer.sampling import SamplingParams

    engine = Engine.from_dir(path, EngineConfig(speculative=False, prefix_caching=False, kv_tokens=16 * 512))
    prompt = engine.tokenizer.encode("Write a long story about a lighthouse keeper.")
    params = SamplingParams(max_tokens=256, temperature=0.8, ignore_eos=True, seed=seed)
    out = {}
    for users in (1, 16):
        engine.generate([prompt] * users, params)  # warm up: graphs are recorded on first use
        rates = []
        for _ in range(3):
            start = time.perf_counter()
            done = engine.generate([prompt] * users, params)
            rates.append(sum(len(r.output) for r in done) / (time.perf_counter() - start))
        out[f"tok_s_{users}"] = sorted(rates)[1]
    engine.close()
    return out


def answers(path, max_tokens: int = 120) -> list[str]:
    from tinfer.chat import encode_chat
    from tinfer.engine import Engine, EngineConfig
    from tinfer.sampling import SamplingParams

    engine = Engine.from_dir(path, EngineConfig(speculative=False, kv_tokens=8 * 512))
    prompts = [encode_chat(engine.tokenizer, [{"role": "user", "content": q}], think=False) for q in SAMPLES]
    done = engine.generate(prompts, SamplingParams(max_tokens=max_tokens, temperature=0.0))
    engine.close()
    return [r.text.strip() for r in done]


def evaluate(teacher_dir, model_dirs, data_dir, results: Path, speed: bool = True, device: str = "cuda") -> None:
    from tinfer.tokenizer import Tokenizer

    results.mkdir(exist_ok=True)
    tokenizer = Tokenizer.from_dir(teacher_dir)
    val = Tokens(data_dir, "val").fixed(64, 384).split(4)
    real = tokenizer.encode(readme_text())
    teacher = Qwen3.from_dir(teacher_dir, device, torch.bfloat16).eval()
    store = results / "metrics.json"
    table = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}
    said = {"teacher": answers(teacher_dir)} if speed else {}

    for name, path in {"teacher": Path(teacher_dir), **{Path(p).name: Path(p) for p in model_dirs}}.items():
        model = teacher if name == "teacher" else Qwen3.from_dir(path, device, torch.bfloat16).eval()
        pairs = [compare(model, teacher, ids.to(device)) for ids in val]
        row = {"layers": len(model.layers), "weights_m": sum(p.numel() for p in model.parameters()) / 1e6,
               "file_mb": (path / "model.safetensors").stat().st_size / 2 ** 20,
               "kl": sum(p[0] for p in pairs) / len(pairs), "agreement": sum(p[1] for p in pairs) / len(pairs),
               "perplexity_real": perplexity(model, real, device),
               **{f"quiz_{lang}": share for lang, share in quiz(model, tokenizer, device).items()}}
        if model is not teacher:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        if speed:
            row |= measure_speed(path)
            if name != "teacher":
                said[name] = answers(path)
        table[name] = table.get(name, {}) | row
        store.write_text(json.dumps(table, indent=2), encoding="utf-8")
        print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)

    if speed:
        text = ["# Answers to the same questions (greedy, at most 120 tokens)\n"]
        for i, question in enumerate(SAMPLES):
            text.append(f"## {question}\n")
            text += [f"**{name}**\n\n```text\n{reply[i]}\n```\n" for name, reply in said.items()]
        (results / "samples.md").write_text("\n".join(text), encoding="utf-8")
