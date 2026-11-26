"""Fast CPU tests for ChemBERTa-WSP edit replay, determinism, locking, splits, and checkpoint round-trip."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
CHEM_DIR = REPO_ROOT / "chem_wsp"
if str(CHEM_DIR) not in sys.path:
    sys.path.insert(0, str(CHEM_DIR))

import engine as eng  # noqa: E402
import model_core as mc  # noqa: E402
import run_wsp as rw  # noqa: E402


def _tiny_chemberta_cfg(num_outputs: int = 8) -> dict:
    return {
        "hidden_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "vocab_size": 32,
        "max_position_embeddings": 32,
        "type_vocab_size": 1,
        "pad_token_id": 1,
        "layer_norm_eps": 1e-12,
        "norm_mean": [float(i) * 0.5 for i in range(num_outputs)],
        "norm_std": [1.0 + 0.1 * i for i in range(num_outputs)],
    }


def _tiny_model(seed: int = 123, num_outputs: int = 8) -> mc.ChemBertaMTR:
    torch.manual_seed(seed)
    cfg = _tiny_chemberta_cfg(num_outputs=num_outputs)
    m = mc.ChemBertaMTR(cfg)
    m.norm_mean.copy_(torch.tensor(cfg["norm_mean"], dtype=torch.float32))
    m.norm_std.copy_(torch.tensor(cfg["norm_std"], dtype=torch.float32))
    m.eval()
    return m


def test_edit_replay_and_combine_heads_exact_algebra(monkeypatch: pytest.MonkeyPatch) -> None:
    base = _tiny_model(seed=42, num_outputs=6)
    base_sd = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}
    cfg = base.cfg

    def fake_load_base(device=None):
        m = mc.ChemBertaMTR(cfg)
        m.load_state_dict({k: v.clone() for k, v in base_sd.items()}, strict=True)
        m.eval()
        return m

    monkeypatch.setattr(eng, "load_base_model", fake_load_base)

    # 1. Verify compile_combine_heads reproduces exact linear combination in weight space
    terms = [{"head": 1, "coef": 0.75}, {"head": 3, "coef": -1.25}]
    intercept = 0.4
    entries = eng.compile_combine_heads(base, target_head=2, terms=terms, intercept=intercept)
    edited_a = eng.replay(entries)
    edited_b = eng.replay(entries)

    # Replay is bitwise deterministic
    for k in edited_a.state_dict():
        assert torch.equal(edited_a.state_dict()[k], edited_b.state_dict()[k])

    ids = torch.tensor([[0, 4, 5, 6, 2], [0, 7, 8, 9, 2]], dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        raw_base, _, _, _ = base(ids, mask)
        raw_ed, _, _, _ = edited_a(ids, mask)

    expected_ch2 = intercept + 0.75 * raw_base[:, 1] - 1.25 * raw_base[:, 3]
    assert torch.allclose(raw_ed[:, 2], expected_ch2, atol=1e-5)
    # All other channels remain untouched
    for ch in (0, 1, 3, 4, 5):
        assert torch.allclose(raw_ed[:, ch], raw_base[:, ch], atol=1e-6)

    # 2. Verify check_edit + apply_edit modes (scale, add, set, zero)
    m2 = fake_load_base()
    e_add = eng.check_edit(m2, {"name": "regression.out_proj.bias", "mode": "add", "rows": [0, 1], "cols": [0, 1], "value": 2.5})
    e_zero = eng.check_edit(m2, {"name": "regression.out_proj.weight", "mode": "zero", "rows": [0, 1], "cols": [0, 4]})
    eng.apply_edit(m2, e_add)
    eng.apply_edit(m2, e_zero)
    assert torch.isclose(m2.regression.out_proj.bias[0], base.regression.out_proj.bias[0] + 2.5)
    assert torch.all(m2.regression.out_proj.weight[0, :4] == 0.0)


def test_scaffold_split_disjoint_and_deterministic() -> None:
    smiles = [
        "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
        "c1ccncc1", "Cc1ccncc1", "Clc1ccncc1",
        "c1ccc2ccccc2c1", "Oc1ccc2ccccc2c1",
        "C1CCCCC1", "CC1CCCCC1", "OC1CCCCC1",
        "c1ccoc1", "Cc1ccoc1",
        "c1ccsc1", "Cc1ccsc1",
        "CCO", "CCCO", "CCCCO", "CC(=O)O", "CCN",
    ]
    t1, c1, s1, scafs1 = eng.scaffold_split(smiles, 0.6, 0.2, seed=20261122)
    t2, c2, s2, _ = eng.scaffold_split(smiles, 0.6, 0.2, seed=20261122)

    assert np.array_equal(t1, t2)
    assert np.array_equal(c1, c2)
    assert np.array_equal(s1, s2)
    # Row disjointness and full coverage
    all_idx = sorted(t1.tolist() + c1.tolist() + s1.tolist())
    assert all_idx == list(range(len(smiles)))
    assert not (set(t1) & set(c1))
    assert not (set(t1) & set(s1))
    assert not (set(c1) & set(s1))
    # Scaffold disjointness
    ts = {scafs1[i] for i in t1}
    cs = {scafs1[i] for i in c1}
    ss = {scafs1[i] for i in s1}
    assert not (ts & cs)
    assert not (ts & ss)
    assert not (cs & ss)


def test_relocation_seed_deterministic_across_hash_seeds() -> None:
    """relocation_seed must not depend on PYTHONHASHSEED across separate Python processes."""
    code = (
        f"import sys; sys.path.insert(0, {str(CHEM_DIR)!r}); "
        "import run_wsp as rw; print(rw.relocation_seed('s1'), rw.relocation_seed('s2'))"
    )
    outputs = []
    for hash_seed in ("1", "42", "999999"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        outputs.append(out)
    assert len(set(outputs)) == 1
    s1, s2 = [int(x) for x in outputs[0].split()]
    assert s1 == rw.relocation_seed("s1")
    assert s2 == rw.relocation_seed("s2")
    assert s1 != s2


def test_gpu_lock_serializes_concurrent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Concurrent run_single_session workers must serialize GPU/session work through gpu_lock."""
    active_in_gpu = 0
    max_concurrent = 0
    counter_lock = threading.Lock()

    class DummyWorld:
        task = "lipophilicity"
        target_head = 0
        spec = {"description": "test", "units": "u"}
        tune = type("S", (), {"y": np.array([1.0]), "scaffolds": ["a"]})()
        check = type("S", (), {"y": np.array([1.0]), "scaffolds": ["b"]})()

    class DummySession:
        def __init__(self, world, regime, decoy=False):
            nonlocal active_in_gpu, max_concurrent
            with counter_lock:
                active_in_gpu += 1
                max_concurrent = max(max_concurrent, active_in_gpu)
            time.sleep(0.02)
            with counter_lock:
                active_in_gpu -= 1
            self.actions = []
            self.calls = 0
            self.edits_used = 0
            self.check_evals = 0
            self.model = _tiny_model(seed=1, num_outputs=2)

        def request(self, body):
            nonlocal active_in_gpu, max_concurrent
            self.calls += 1
            with counter_lock:
                active_in_gpu += 1
                max_concurrent = max(max_concurrent, active_in_gpu)
            time.sleep(0.03)
            with counter_lock:
                active_in_gpu -= 1
            return {"ok": True}

        def flat_log(self):
            return []

    turn_map: dict[int, int] = {}

    def fake_patient_query(route, messages, effort=None):
        tid = threading.get_ident()
        t = turn_map.get(tid, 0)
        turn_map[tid] = t + 1
        if t == 0:
            content = json.dumps({"requests": [{"op": "inventory"}, {"op": "inventory"}]})
        else:
            content = json.dumps({"answer": {"summary": "done"}})
        return {"id": f"id-{t}", "returned_model": route, "usage": {}, "content": content}

    monkeypatch.setattr(rw, "ChemWSPSession", DummySession)
    monkeypatch.setattr(rw, "patient_query", fake_patient_query)
    monkeypatch.setattr(rw, "system_prompt", lambda *a, **k: "sys")
    monkeypatch.setattr(rw, "task_card", lambda *a, **k: {"task": "test"})

    gpu_lock = threading.Lock()
    world = DummyWorld()
    results = []

    def worker(i: int):
        rec = rw.run_single_session(world, "dummy/model", "zeroshot", f"s{i}", gpu_lock=gpu_lock)
        results.append(rec)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert len(results) == 4
    assert all(r["operations"] == 2 and r["answer"] == {"summary": "done"} for r in results)
    assert max_concurrent == 1, f"Expected GPU sections serialized (max=1), observed {max_concurrent}"


def test_chemberta_checkpoint_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _tiny_model(seed=7, num_outputs=4)
    src_model_dir = tmp_path / "base_model"
    src_model_dir.mkdir()
    (src_model_dir / "config.json").write_text(json.dumps(model.cfg), encoding="utf-8")
    monkeypatch.setattr(mc, "MODEL_DIR", src_model_dir)

    # Edit norm_mean and a weight tensor, save, reload with weights_only=True, and verify exact parity
    with torch.no_grad():
        model.norm_mean[0] += 1.25
        model.regression.out_proj.bias[0] -= 0.5

    ckpt_dir = tmp_path / "exported_ckpt"
    mc.save_hf_checkpoint(model, ckpt_dir)

    cfg_reloaded = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    sd_reloaded = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    reloaded = mc.ChemBertaMTR(cfg_reloaded)
    reloaded.load_state_dict(sd_reloaded, strict=True)
    reloaded.eval()

    ids = torch.tensor([[0, 3, 5, 2]], dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        out_orig = model(ids, mask)[0]
        out_reloaded = reloaded(ids, mask)[0]
    assert torch.allclose(out_orig, out_reloaded, atol=0.0)
    assert cfg_reloaded["norm_mean"][0] == pytest.approx(float(model.norm_mean[0].item()))
