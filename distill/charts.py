"""Charts for the README, drawn from the files in results/ (training logs are copied there first)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919"
METHODS = [("pruned", "layers removed, no training", ORANGE), ("text", "trained on text only", AQUA),
           ("kd", "distilled", BLUE)]


def _axes(title: str, ylabel: str, size=(7.5, 4)):
    fig, ax = plt.subplots(figsize=size, dpi=160)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=12)
    ax.set_ylabel(ylabel, color=GREY)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=GREY, length=0)
    return fig, ax


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def by_method(metrics: dict, key: str, scale: float, title: str, ylabel: str, fmt: str, path: Path):
    sizes = sorted({int(n.split("-")[1]) for n in metrics if "-" in n})
    methods = [m for m in METHODS if any(f"{m[0]}-{s}" in metrics for s in sizes)]
    fig, ax = _axes(title, ylabel)
    width = 0.8 / len(methods)
    for i, (prefix, label, color) in enumerate(methods):
        xs = [x + (i - (len(methods) - 1) / 2) * width for x, s in enumerate(sizes) if f"{prefix}-{s}" in metrics]
        ys = [metrics[f"{prefix}-{s}"][key] * scale for s in sizes if f"{prefix}-{s}" in metrics]
        bars = ax.bar(xs, ys, width * 0.94, color=color, label=label)
        ax.bar_label(bars, labels=[fmt.format(y) for y in ys], padding=2, color=INK, fontsize=8)
    teacher = metrics["teacher"][key] * scale
    ax.axhline(teacher, color=GREY, linestyle="--", linewidth=1, label=f"teacher, 28 layers: {fmt.format(teacher)}")
    ax.set_xticks(range(len(sizes)), [f"{s} layers" for s in sizes])
    ax.set_ylim(0, teacher * 1.35)
    ax.set_yticks([t for t in range(0, 101, 20) if t <= teacher])
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
    _save(fig, path)


def draw(results: Path, models: Path, docs: Path) -> None:
    docs.mkdir(exist_ok=True)
    for log in models.glob("*/log.jsonl"):
        shutil.copyfile(log, results / f"train-{log.parent.name}.jsonl")

    layers = results / "layers.json"
    if layers.exists():
        steps = json.loads(layers.read_text(encoding="utf-8"))
        fig, ax = _axes("Removing layers one by one, least important first", "same next token as the teacher, %")
        ys = [100] + [s["agreement"] * 100 for s in steps]
        ax.plot(range(len(ys)), ys, color=BLUE, linewidth=2, marker="o", markersize=4)
        ax.set_xlabel("layers removed (of 28), before any training", color=GREY)
        ax.set_ylim(0, 105)
        _save(fig, docs / "layers.png")

    curves = []
    for path in sorted(results.glob("train-*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows = [r for r in rows if "val_agreement" in r]
        curves.append((path.stem.removeprefix("train-"), rows))
    if curves:
        fig, ax = _axes("Recovery during training", "same next token as the teacher, %")
        for name, rows in curves:
            mode, size = name.split("-")
            color = BLUE if mode == "kd" else AQUA
            label = f"{'distilled' if mode == 'kd' else 'text only'}, {size} layers"
            ax.plot([r["step"] for r in rows], [r["val_agreement"] * 100 for r in rows], color=color,
                    linewidth=2, linestyle="-" if size != "20" else ":", label=label)
        ax.set_xlabel("training step", color=GREY)
        ax.set_ylim(0, 100)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        _save(fig, docs / "training.png")

    store = results / "metrics.json"
    if store.exists():
        metrics = json.loads(store.read_text(encoding="utf-8"))
        by_method(metrics, "agreement", 100, "Same next token as the teacher, held-out topics", "%", "{:.0f}",
                  docs / "quality.png")
        if "tok_s_16" in metrics["teacher"]:
            names = [n for n in ("teacher", "kd-20", "kd-14") if n in metrics]
            fig, ax = _axes("Speed on the tinfer engine, 16 users", "generated tokens per second", (6, 3.6))
            bars = ax.bar(range(len(names)), [metrics[n]["tok_s_16"] for n in names], 0.6,
                          color=[GREY if n == "teacher" else BLUE for n in names])
            ax.bar_label(bars, fmt="{:,.0f}", padding=2, color=INK, fontsize=9)
            ax.set_xticks(range(len(names)), [f"{metrics[n]['layers']} layers" for n in names])
            _save(fig, docs / "speed.png")
