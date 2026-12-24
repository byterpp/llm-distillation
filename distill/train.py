"""Training the student. Two modes: "kd" imitates the teacher, "text" only predicts the next word (the control)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .data import Tokens
from .losses import compare, distillation, features, next_token
from .model import Qwen3


@dataclass
class TrainConfig:
    mode: str = "kd"  # kd | text
    steps: int = 3000
    batch: int = 16
    length: int = 384
    lr: float = 1e-4
    warmup: int = 100
    feature_weight: float = 1.0
    seed: int = 0
    eval_every: int = 250


def learning_rate(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then a cosine down to a tenth."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    done = (step - cfg.warmup) / max(cfg.steps - cfg.warmup, 1)
    return cfg.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * min(done, 1.0))))


def train(student_dir, teacher_dir, data_dir, out_dir, cfg: TrainConfig, device: str = "cuda", log=print) -> None:
    if cfg.mode not in ("kd", "text"):
        raise ValueError(f"unknown mode {cfg.mode!r}")
    torch.manual_seed(cfg.seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data, held_out = Tokens(data_dir, "train"), Tokens(data_dir, "val")
    val = held_out.fixed(16, cfg.length).split(4)

    teacher = Qwen3.from_dir(teacher_dir, device, torch.bfloat16).eval().requires_grad_(False)
    student = Qwen3.from_dir(student_dir, device, torch.float32)
    student.embed_tokens.requires_grad_(False)  # shared with the output layer and with the teacher
    student.gradient_checkpointing = True
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=0.01,
                                  fused=device == "cuda")
    generator = torch.Generator().manual_seed(cfg.seed)
    history = (out_dir / "log.jsonl").open("w", encoding="utf-8")

    def record(step: int, **values):
        history.write(json.dumps({"step": step, **values}) + "\n")
        history.flush()

    def evaluate(step: int):
        student.eval()
        with torch.autocast(device, torch.bfloat16):
            results = [compare(student, teacher, ids.to(device)) for ids in val]
        student.train()
        kl, agreement = (sum(r[k] for r in results) / len(results) for k in (0, 1))
        record(step, val_kl=kl, val_agreement=agreement)
        log(f"step {step:5d}  held-out: KL {kl:.3f}, same next token {agreement:.1%}")

    log(f"{cfg.mode}: {sum(p.numel() for p in params) / 1e6:.0f}M trainable weights, "
        f"{len(data) / 1e6:.1f}M tokens of text")
    evaluate(0)
    start = time.perf_counter()
    for step in range(cfg.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, cfg)
        ids = data.batch(cfg.batch, cfg.length, generator).to(device)
        with torch.autocast(device, torch.bfloat16):
            hidden, states = student(ids, collect=cfg.mode == "kd")
            if cfg.mode == "kd":
                with torch.no_grad():
                    hidden_t, states_t = teacher(ids, collect=True)
                main = distillation(student, teacher, hidden, hidden_t)
                loss = main + cfg.feature_weight * features(states, [states_t[i] for i in student.origins])
            else:
                main = loss = next_token(student, hidden, ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 25 == 0:
            speed = (step + 1) * cfg.batch * cfg.length / (time.perf_counter() - start)
            record(step + 1, loss=float(main.detach()), lr=learning_rate(step, cfg))
            log(f"step {step + 1:5d}  loss {float(main.detach()):.3f}  {speed:,.0f} tok/s  "
                f"{(cfg.steps - step - 1) * cfg.batch * cfg.length / speed / 60:.0f} min left")
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            evaluate(step + 1)
            student.save(out_dir, teacher_dir)
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    history.close()
