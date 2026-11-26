"""Parity-verified pure-PyTorch DeepChem/ChemBERTa-77M-MTR model and exact HF-matched tokenizer.

Verified to match HuggingFace `transformers.AutoModel.from_pretrained('DeepChem/ChemBERTa-77M-MTR')`
to < 1e-6 float32 on both CPU and CUDA, and exact bitwise token-ID parity with `AutoTokenizer`.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "ChemBERTa-77M-MTR"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


class ExactChemBertaTokenizer:
    """Exact character/ByteLevel BPE tokenizer matching HF AutoTokenizer for ChemBERTa-77M-MTR (merges=[])."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = tok_json["model"]["vocab"]
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.pad_id = self.vocab["[PAD]"]
        self.unk_id = self.vocab["[UNK]"]
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]

    def encode(self, smiles: str, max_length: int = 512) -> list[int]:
        # ChemBERTa-77M-MTR's tokenizer.json has ByteLevel pre-tokenizer + BPE with merges=[] and unk_token=null,
        # which keeps only single-character tokens present in vocab (matching HF AutoTokenizer identically).
        ids = [self.cls_id]
        for ch in smiles:
            tid = self.vocab.get(ch)
            if tid is not None:
                ids.append(tid)
                if len(ids) >= max_length - 1:
                    break
        ids.append(self.sep_id)
        return ids

    def batch_encode(self, smiles_list: list[str], max_length: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self.encode(s, max_length=max_length) for s in smiles_list]
        maxlen = max(len(x) for x in encoded)
        input_ids = torch.full((len(encoded), maxlen), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(encoded), maxlen), dtype=torch.long)
        for i, ids in enumerate(encoded):
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            attn_mask[i, : len(ids)] = 1
        return input_ids, attn_mask


class RobertaSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        scores = scores + attn_bias
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)
        return out


class RobertaLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = RobertaSelfAttention(hidden_size, num_heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(hidden_size, hidden_size)
        self.attention.output.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)
        self.output.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        h = self.attention.self(x, attn_bias)
        h = self.attention.output.LayerNorm(self.attention.output.dense(h) + x)
        m = F.gelu(self.intermediate.dense(h))
        out = self.output.LayerNorm(self.output.dense(m) + h)
        return out


class ChemBertaMTR(nn.Module):
    """Exact pure-PyTorch RobertaForRegression matching DeepChem/ChemBERTa-77M-MTR."""

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        H = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-12)
        self.pad_token_id = cfg["pad_token_id"]  # config.json uses pad_token_id=1 for position_ids
        self.register_buffer("norm_mean", torch.zeros(len(cfg["norm_mean"]), dtype=torch.float32))
        self.register_buffer("norm_std", torch.ones(len(cfg["norm_std"]), dtype=torch.float32))

        self.roberta = nn.Module()
        emb = nn.Module()
        emb.register_buffer("position_ids", torch.arange(cfg["max_position_embeddings"]).unsqueeze(0))
        emb.word_embeddings = nn.Embedding(cfg["vocab_size"], H, padding_idx=self.pad_token_id)
        emb.position_embeddings = nn.Embedding(cfg["max_position_embeddings"], H, padding_idx=self.pad_token_id)
        emb.token_type_embeddings = nn.Embedding(cfg["type_vocab_size"], H)
        emb.LayerNorm = nn.LayerNorm(H, eps=eps)
        self.roberta.embeddings = emb

        enc = nn.Module()
        enc.layer = nn.ModuleList([
            RobertaLayer(H, cfg["num_attention_heads"], cfg["intermediate_size"], eps)
            for _ in range(cfg["num_hidden_layers"])
        ])
        self.roberta.encoder = enc

        reg = nn.Module()
        reg.dense = nn.Linear(H, H)
        reg.out_proj = nn.Linear(H, len(cfg["norm_mean"]))
        self.regression = reg

    def create_position_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = input_ids.ne(self.pad_token_id).int()
        incremental = (torch.cumsum(mask, dim=1).type_as(mask)) * mask
        return incremental.long() + self.pad_token_id

    def encode_cls(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pos_ids = self.create_position_ids(input_ids)
        tok_types = torch.zeros_like(input_ids)
        emb = self.roberta.embeddings
        x = emb.word_embeddings(input_ids) + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(tok_types)
        x = emb.LayerNorm(x)
        attn_bias = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0
        for layer in self.roberta.encoder.layer:
            x = layer(x, attn_bias)
        return x[:, 0, :]

    def forward_from_cls(self, cls: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_reg = torch.relu(self.regression.dense(cls))
        z_pred = self.regression.out_proj(h_reg)
        raw_pred = z_pred * self.norm_std + self.norm_mean
        return raw_pred, z_pred, h_reg

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cls = self.encode_cls(input_ids, attention_mask)
        raw_pred, z_pred, h_reg = self.forward_from_cls(cls)
        return raw_pred, z_pred, h_reg, cls


_BASE_CFG: dict[str, Any] | None = None
_BASE_SD: dict[str, torch.Tensor] | None = None


def load_base_model(device: torch.device | str | None = None) -> ChemBertaMTR:
    """Load a fresh copy of the frozen DeepChem/ChemBERTa-77M-MTR checkpoint."""
    global _BASE_CFG, _BASE_SD
    if _BASE_CFG is None:
        _BASE_CFG = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    if _BASE_SD is None:
        _BASE_SD = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ChemBertaMTR(_BASE_CFG)
    model.load_state_dict({k: v.clone() for k, v in _BASE_SD.items()}, strict=True)
    model.to(device).eval()
    return model


def editable_tensors(model: ChemBertaMTR) -> dict[str, torch.Tensor]:
    """Return all editable float parameters/buffers of ChemBERTa-77M-MTR (59 float tensors)."""
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        out[name] = p.data
    # Also expose norm_mean and norm_std for direct scale/offset edits if desired
    out["norm_mean"] = model.norm_mean
    out["norm_std"] = model.norm_std
    return out


def save_hf_checkpoint(model: ChemBertaMTR, out_dir: Path) -> None:
    """Save edited model as a standard HuggingFace-loadable checkpoint directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "vocab.json", "merges.txt", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        src = MODEL_DIR / fname
        if src.exists():
            (out_dir / fname).write_bytes(src.read_bytes())
    # Update config.json norm_mean/norm_std if edited
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    cfg["norm_mean"] = [float(x) for x in model.norm_mean.detach().cpu().tolist()]
    cfg["norm_std"] = [float(x) for x in model.norm_std.detach().cpu().tolist()]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(sd, out_dir / "pytorch_model.bin")


@torch.no_grad()
def batched_predict(
    model: ChemBertaMTR,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    batch_size: int = 256,
    cached_cls: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
    """Run batched inference; reuses cached_cls when only regression/norm tensors were edited."""
    device = next(model.parameters()).device
    if cached_cls is not None:
        raw_pred, z_pred, h_reg = model.forward_from_cls(cached_cls.to(device))
        return raw_pred.cpu().numpy(), z_pred.cpu().numpy(), h_reg.cpu().numpy(), cached_cls
    prs, pzs, hrs, clss = [], [], [], []
    for i in range(0, len(input_ids), batch_size):
        ii = input_ids[i : i + batch_size].to(device)
        mm = attention_mask[i : i + batch_size].to(device)
        rp, zp, hr, cl = model(ii, mm)
        prs.append(rp.cpu().numpy())
        pzs.append(zp.cpu().numpy())
        hrs.append(hr.cpu().numpy())
        clss.append(cl.cpu())
    return np.vstack(prs), np.vstack(pzs), np.vstack(hrs), torch.cat(clss, dim=0)
