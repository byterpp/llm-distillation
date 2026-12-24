import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tinfer.config import ModelConfig
from tinfer.model import KVPool, Row, build_batch
from tinfer.model import Qwen3 as Engine

from distill import losses
from distill.data import Tokens
from distill.model import Qwen3
from distill.prune import rank_layers
from distill.train import TrainConfig, learning_rate

CFG = ModelConfig(vocab_size=97, hidden_size=32, intermediate_size=48, num_layers=4, num_heads=4, num_kv_heads=2,
                  head_dim=8, max_position=64)


def tiny(seed=0, origins=None) -> Qwen3:
    torch.manual_seed(seed)
    model = Qwen3(CFG, origins)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0, 0.3)
    return model.eval()


def source_dir(path):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "vocab_size": 97, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 64,
        "rope_theta": 1_000_000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True}))
    return path


def engine_logits(path, ids):
    model = Engine.from_dir(path, "cpu", torch.float32)
    pool = KVPool(model.cfg, 8, 16, model.device, model.dtype)
    row = Row(ids, 0, [0, 1], len(ids))
    return model.forward(build_batch([row], pool, 2), pool)


def test_same_logits_as_the_inference_engine(tmp_path):
    model = tiny()
    model.save(tmp_path / "m", source_dir(tmp_path / "src"))
    saved = Qwen3.from_dir(tmp_path / "m")  # the weights as stored: bfloat16 on disk
    ids = list(range(3, 23))
    with torch.no_grad():
        mine = saved.logits(saved(torch.tensor([ids]))[0])[0]
    assert torch.allclose(mine, engine_logits(tmp_path / "m", ids), atol=1e-4)


def test_pruned_student_loads_in_the_engine(tmp_path):
    small = tiny().without({1, 3})
    assert small.origins == [0, 2]
    small.save(tmp_path / "s", source_dir(tmp_path / "src"))
    loaded = Qwen3.from_dir(tmp_path / "s")
    assert loaded.cfg.num_layers == 2 and loaded.origins == [0, 2]
    assert engine_logits(tmp_path / "s", [1, 2, 3]).shape == (3, 97)


def test_without_equals_skipping():
    model = tiny()
    ids = torch.arange(20)[None]
    with torch.no_grad():
        assert torch.allclose(model.without({2})(ids)[0], model(ids, skip=frozenset({2}))[0])


def test_chunked_losses_match_the_plain_formulas(monkeypatch):
    monkeypatch.setattr(losses, "CHUNK", 7)
    a, b = tiny(0), tiny(1)
    ids = torch.arange(40).reshape(2, 20)
    hs, ht = a(ids)[0], b(ids)[0]
    want = F.kl_div(F.log_softmax(a.logits(hs), -1), F.log_softmax(b.logits(ht), -1), reduction="sum",
                    log_target=True) / 40
    assert torch.allclose(losses.distillation(a, b, hs, ht), want, rtol=1e-4)
    want = F.cross_entropy(a.logits(hs)[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    assert torch.allclose(losses.next_token(a, hs, ids), want, rtol=1e-4)


def test_a_model_agrees_with_itself():
    model = tiny()
    kl, agreement = losses.compare(model, model, torch.arange(16)[None])
    assert abs(kl) < 1e-6 and agreement == 1.0
    _, states = model(torch.arange(16)[None], collect=True)
    assert losses.features(states, states) == 0


def test_training_steps_bring_the_student_closer():
    teacher = tiny(0)
    student = teacher.without({2}).train()
    ids = torch.randint(0, 97, (4, 16))
    before = losses.compare(student, teacher, ids)[0]
    optimizer = torch.optim.Adam(student.parameters(), lr=3e-3)
    for _ in range(30):
        with torch.no_grad():
            target = teacher(ids)[0]
        losses.distillation(student, teacher, student(ids)[0], target).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert losses.compare(student, teacher, ids)[0] < before * 0.7


def test_layer_ranking_keeps_the_first_layer():
    steps = rank_layers(tiny(), [torch.arange(16)[None]], 3, log=lambda _: None)
    assert sorted(s["layer"] for s in steps) == [1, 2, 3]


def test_learning_rate_warms_up_and_decays():
    cfg = TrainConfig(steps=1000, warmup=100, lr=1.0)
    assert learning_rate(0, cfg) == pytest.approx(0.01)
    assert learning_rate(100, cfg) == pytest.approx(1.0)
    assert learning_rate(1000, cfg) == pytest.approx(0.1)


def test_token_shards_are_read_in_order(tmp_path):
    np.save(tmp_path / "train-0001.npy", np.arange(50, 100, dtype=np.uint32))
    np.save(tmp_path / "train-0000.npy", np.arange(0, 50, dtype=np.uint32))
    data = Tokens(tmp_path, "train")
    assert data.ids.tolist() == list(range(100))
    batch = data.batch(3, 10, torch.Generator().manual_seed(0))
    assert batch.shape == (3, 10) and bool((batch.diff() == 1).all())
    with pytest.raises(FileNotFoundError):
        Tokens(tmp_path, "val")
