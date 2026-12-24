"""python -m distill data | prune | train | eval | charts. See the README for the order."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ENGINE = Path("..") / "llm-inference-engine" / "models"


def cmd_data(args) -> None:
    from .data import generate
    say = lambda line: print(line, flush=True)  # noqa: E731
    generate(args.generator, args.out, "val", args.val_tokens, held_out=True, seed=2, log=say)
    generate(args.generator, args.out, "train", args.tokens, seed=1, log=say)


def cmd_prune(args) -> None:
    import torch

    from .data import Tokens
    from .model import Qwen3
    from .prune import rank_layers

    teacher = Qwen3.from_dir(args.teacher, "cuda", torch.bfloat16).eval()
    batches = [b.cuda() for b in Tokens(args.data, "train").fixed(8, 256).split(4)]
    keep = sorted(args.keep, reverse=True)
    steps = rank_layers(teacher, batches, len(teacher.layers) - keep[-1], log=lambda s: print(s, flush=True))
    Path("results").mkdir(exist_ok=True)
    Path("results/layers.json").write_text(json.dumps(steps, indent=2), encoding="utf-8")
    for layers in keep:
        dropped = {s["layer"] for s in steps[:len(teacher.layers) - layers]}
        out = Path("models") / f"pruned-{layers}"
        teacher.without(dropped).save(out, args.teacher)
        print(f"saved {out} (without layers {sorted(dropped)})")


def cmd_train(args) -> None:
    from .train import TrainConfig, train

    cfg = TrainConfig(mode=args.mode, steps=args.steps, batch=args.batch, lr=args.lr)
    train(Path("models") / f"pruned-{args.layers}", args.teacher, args.data,
          Path("models") / f"{args.mode}-{args.layers}", cfg, log=lambda s: print(s, flush=True))


def cmd_eval(args) -> None:
    from .evaluate import evaluate
    evaluate(args.teacher, args.models, args.data, Path("results"), speed=not args.no_speed)


def cmd_charts(args) -> None:
    from .charts import draw
    draw(Path("results"), Path("models"), Path("docs"))


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="distill", description=__doc__)
    sub = parser.add_subparsers(required=True)

    def command(name, fn):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--teacher", default=str(ENGINE / "Qwen3-0.6B"))
        p.add_argument("--data", default="work/data")
        return p

    p = command("data", cmd_data)
    p.add_argument("--generator", default=str(ENGINE / "Qwen3-1.7B"), help="the model that writes the text")
    p.add_argument("--out", default="work/data")
    p.add_argument("--tokens", type=int, default=8_000_000)
    p.add_argument("--val-tokens", type=int, default=200_000)
    p = command("prune", cmd_prune)
    p.add_argument("--keep", type=int, nargs="+", default=[20, 14], help="layer counts of the students")
    p = command("train", cmd_train)
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--mode", choices=["kd", "text"], default="kd")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p = command("eval", cmd_eval)
    p.add_argument("models", nargs="+")
    p.add_argument("--no-speed", action="store_true")
    command("charts", cmd_charts)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
