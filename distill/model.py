"""A trainable Qwen3 for teacher and student.

The inference engine (tinfer) runs under `inference_mode` and is built around a KV cache, so it can't be trained.
This is the textbook version of the same network: rectangular batches, no cache, gradients. A test checks that both
give the same logits. Module names follow the Hugging Face checkpoint, so a saved student loads into tinfer as is.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from tinfer.config import ModelConfig
from tinfer.weights import load_dir, save_file
from torch import nn
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def rotate(x, cos, sin):
    """Rotary position embedding for x [batch, heads, len, dim]."""
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads, self.kv_heads, self.dim = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.dim, cfg.rms_norm_eps)

    def forward(self, x, cos, sin):
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, n, self.heads, self.dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, n, self.kv_heads, self.dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.kv_heads, self.dim).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)
        share = self.heads // self.kv_heads
        k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, self.heads * self.dim))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, cfg: ModelConfig, origins: list[int] | None = None):
        super().__init__()
        if not cfg.tie_embeddings:
            raise ValueError("only checkpoints with tied embeddings are supported")
        self.cfg = cfg
        self.origins = list(origins) if origins is not None else list(range(cfg.num_layers))
        if len(self.origins) != cfg.num_layers:
            raise ValueError("one origin per layer")
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gradient_checkpointing = False

    def rope(self, length: int, device):
        inv = self.cfg.rope_theta ** -(torch.arange(0, self.cfg.head_dim, 2, device=device).float() / self.cfg.head_dim)
        angles = torch.outer(torch.arange(length, device=device).float(), inv)
        angles = torch.cat([angles, angles], -1)
        return angles.cos(), angles.sin()

    def forward(self, ids, collect: bool = False, skip: frozenset[int] = frozenset()):
        """Returns the normed last hidden states and, with `collect`, the output of every layer."""
        x = self.embed_tokens(ids)
        cos, sin = self.rope(ids.shape[1], ids.device)
        states = []
        for i, layer in enumerate(self.layers):
            if i not in skip:
                if self.gradient_checkpointing and torch.is_grad_enabled():
                    x = checkpoint(layer, x, cos, sin, use_reentrant=False)
                else:
                    x = layer(x, cos, sin)
            if collect:
                states.append(x)
        return self.norm(x), states

    def logits(self, hidden):
        return F.linear(hidden, self.embed_tokens.weight.to(hidden.dtype))

    # -- files --------------------------------------------------------------------------------------------------------

    @classmethod
    def from_dir(cls, path: str | Path, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Qwen3:
        path = Path(path)
        cfg = ModelConfig.from_dir(path)
        raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
        with torch.device("meta"):
            model = cls(cfg, raw.get("distilled_from_layers"))
        state = {name.removeprefix("model."): t.to(device=device, dtype=dtype) for name, t in load_dir(path).items()
                 if name != "lm_head.weight"}
        model.load_state_dict(state, assign=True)
        return model

    def save(self, path: str | Path, source: str | Path) -> None:
        """Writes a directory that tinfer (or transformers) can load: weights, config and the tokenizer of `source`."""
        path, source = Path(path), Path(source)
        path.mkdir(parents=True, exist_ok=True)
        state = {"model." + name: t.detach().to("cpu", torch.bfloat16) for name, t in self.state_dict().items()}
        save_file(state, path / "model.safetensors.tmp")
        (path / "model.safetensors.tmp").replace(path / "model.safetensors")
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        config |= {"num_hidden_layers": len(self.layers), "max_window_layers": len(self.layers),
                   "distilled_from_layers": self.origins}
        config.pop("layer_types", None)
        (path / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "LICENSE"):
            if (source / name).exists() and source.resolve() != path.resolve():
                shutil.copyfile(source / name, path / name)

    def without(self, dropped: set[int]) -> Qwen3:
        """A copy of the model without these layers. The kept ones share no memory with the original."""
        kept = [i for i in range(len(self.layers)) if i not in dropped]
        cfg = ModelConfig(**{**self.cfg.__dict__, "num_layers": len(kept)})
        with torch.device("meta"):
            small = Qwen3(cfg, [self.origins[i] for i in kept])
        state = {}
        for name, t in self.state_dict().items():
            if not name.startswith("layers."):
                state[name] = t.clone()
                continue
            _, index, rest = name.split(".", 2)
            if int(index) in kept:
                state[f"layers.{kept.index(int(index))}.{rest}"] = t.clone()
        small.load_state_dict(state, assign=True)
        return small
