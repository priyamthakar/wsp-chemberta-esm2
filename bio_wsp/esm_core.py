"""Pure-PyTorch ESM-2 (facebook/esm2_t6_8M_UR50D) core with exact HuggingFace EsmForMaskedLM parity.

Runs on local RTX 3050 GPU inside `D:\\envs\\wb-py` (no `transformers` dependency required)
and exports directly to HuggingFace `EsmForMaskedLM` checkpoints for independent verification.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BIO_ROOT = Path(__file__).resolve().parent
ESM_MODEL_DIR = BIO_ROOT / "models" / "esm2_t6_8M_UR50D"
BIO_DATA_DIR = BIO_ROOT / "data"
BIO_RESULTS_DIR = BIO_ROOT / "results"

VOCAB = {
    "<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3,
    "L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11,
    "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17, "F": 18,
    "Y": 19, "M": 20, "H": 21, "W": 22, "C": 23, "X": 24, "B": 25,
    "U": 26, "Z": 27, "O": 28, ".": 29, "-": 30, "<null_1>": 31, "<mask>": 32,
}
AA20_IDS = [VOCAB[a] for a in "LAGVSERTIDPKQNFYMHWC"]


def encode_sequence(seq: str) -> torch.Tensor:
    ids = [VOCAB["<cls>"]] + [VOCAB.get(ch, VOCAB["<unk>"]) for ch in seq.strip()] + [VOCAB["<eos>"]]
    return torch.tensor(ids, dtype=torch.long)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q: torch.Tensor, k: torch.Tensor, inv_freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, n_heads, T, head_dim]
    T = q.shape[2]
    t = torch.arange(T, device=q.device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]  # [1, 1, T, head_dim]
    cos = emb.cos().to(q.dtype)
    sin = emb.sin().to(q.dtype)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class EsmSelfAttn(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        q = q * (self.head_dim ** -0.5)
        q, k = apply_rotary(q, k, inv_freq)
        scores = torch.matmul(q, k.transpose(-1, -2)) + attn_bias
        probs = F.softmax(scores, dim=-1)
        return torch.matmul(probs, v).transpose(1, 2).contiguous().view(B, T, C)


class EsmLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float):
        super().__init__()
        self.attention = nn.Module()
        self.attention.self = EsmSelfAttn(hidden_size, num_heads)
        self.attention.output = nn.Module()
        self.attention.output.dense = nn.Linear(hidden_size, hidden_size)
        self.attention.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
        res = x
        x_ln = self.attention.LayerNorm(x)
        h = self.attention.self(x_ln, attn_bias, inv_freq)
        x = res + self.attention.output.dense(h)
        res = x
        x_ln = self.LayerNorm(x)
        m = F.gelu(self.intermediate.dense(x_ln))
        return res + self.output.dense(m)


class Esm2MLM(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        H = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-5)
        self.pad_token_id = cfg["pad_token_id"]
        self.mask_token_id = cfg["mask_token_id"]
        self.token_dropout = cfg.get("token_dropout", True)
        head_dim = H // cfg["num_attention_heads"]
        rope_theta = float(cfg.get("rope_theta", 10000.0))

        self.esm = nn.Module()
        emb = nn.Module()
        emb.word_embeddings = nn.Embedding(cfg["vocab_size"], H, padding_idx=self.pad_token_id)
        self.esm.embeddings = emb

        rot = nn.Module()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        rot.register_buffer("inv_freq", inv_freq)
        self.esm.rotary_embeddings = rot

        enc = nn.Module()
        enc.layer = nn.ModuleList([
            EsmLayer(H, cfg["num_attention_heads"], cfg["intermediate_size"], eps)
            for _ in range(cfg["num_hidden_layers"])
        ])
        enc.emb_layer_norm_after = nn.LayerNorm(H, eps=eps)
        self.esm.encoder = enc

        lm = nn.Module()
        lm.dense = nn.Linear(H, H)
        lm.layer_norm = nn.LayerNorm(H, eps=eps)
        lm.decoder = nn.Linear(H, cfg["vocab_size"], bias=False)
        lm.bias = nn.Parameter(torch.zeros(cfg["vocab_size"]))
        self.lm_head = lm

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id).long()
        x = self.esm.embeddings.word_embeddings(input_ids)
        if self.token_dropout:
            mask_loc = (input_ids == self.mask_token_id).unsqueeze(-1)
            x = x.masked_fill(mask_loc, 0.0)
            mask_ratio_train = 0.15 * 0.8
            src_lengths = attention_mask.sum(-1)
            mask_ratio_observed = (input_ids == self.mask_token_id).sum(-1).float() / src_lengths.float().clamp(min=1.0)
            scale = ((1.0 - mask_ratio_train) / (1.0 - mask_ratio_observed).clamp(min=1e-6))[:, None, None]
            x = x * scale.to(x.dtype)
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)

        attn_bias = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0
        inv_freq = self.esm.rotary_embeddings.inv_freq
        for layer in self.esm.encoder.layer:
            x = layer(x, attn_bias, inv_freq)
        h_last = self.esm.encoder.emb_layer_norm_after(x)
        h_lm = self.lm_head.layer_norm(F.gelu(self.lm_head.dense(h_last)))
        logits = self.lm_head.decoder(h_lm) + self.lm_head.bias
        return logits, h_lm, h_last


def load_esm2_state_dict(model_dir: Path = ESM_MODEL_DIR) -> tuple[dict, dict[str, torch.Tensor]]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pt_path = model_dir / "pytorch_model.bin"
    sf_path = model_dir / "model.safetensors"
    if pt_path.exists():
        raw_sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        from safetensors.torch import load_file
        raw_sd = load_file(str(sf_path), device="cpu")
    # Drop unused contact_head and per-layer duplicate rotary inv_freq buffers
    sd = {
        k: v.clone()
        for k, v in raw_sd.items()
        if not k.startswith("esm.contact_head.") and ".rotary_embeddings.inv_freq" not in k
    }
    if "lm_head.decoder.weight" not in sd:
        sd["lm_head.decoder.weight"] = sd["esm.embeddings.word_embeddings.weight"].clone()
    if "esm.rotary_embeddings.inv_freq" not in sd:
        stored_inv = next((v for k, v in raw_sd.items() if "inv_freq" in k), None)
        if stored_inv is not None:
            sd["esm.rotary_embeddings.inv_freq"] = stored_inv.clone()
        else:
            head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
            rope_theta = float(cfg.get("rope_theta", 10000.0))
            sd["esm.rotary_embeddings.inv_freq"] = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    return cfg, sd


def load_esm2_base(device: str | torch.device = "cpu", model_dir: Path = ESM_MODEL_DIR) -> Esm2MLM:
    cfg, sd = load_esm2_state_dict(model_dir)
    m = Esm2MLM(cfg)
    m.load_state_dict(sd, strict=True)
    m.to(device).eval()
    return m


@torch.no_grad()
def masked_marginal_position_logits(
    model: Esm2MLM,
    wt_ids: torch.Tensor,
    positions_1idx: list[int],
    device: torch.device,
    bs: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact masked-marginal log-probabilities & hidden states at each unique 1-indexed residue position.

    Returns:
      log_probs: [len(positions_1idx), 33] float32 log-softmax over vocab at each masked position
      h_lm     : [len(positions_1idx), H]  float32 post-lm_head.layer_norm hidden state at each masked position
      h_last   : [len(positions_1idx), H]  float32 encoder output hidden state at each masked position
    """
    # wt_ids has <cls> at 0, residue p (1-indexed) at index p, <eos> at L+1
    n = len(positions_1idx)
    L = wt_ids.shape[0]
    batch_ids = wt_ids.unsqueeze(0).repeat(n, 1)
    for row_i, pos in enumerate(positions_1idx):
        batch_ids[row_i, pos] = VOCAB["<mask>"]
    attn = torch.ones_like(batch_ids)

    lps, hlms, hlasts = [], [], []
    for i in range(0, n, bs):
        sub_ids = batch_ids[i : i + bs].to(device)
        sub_att = attn[i : i + bs].to(device)
        logits, h_lm, h_last = model(sub_ids, sub_att)
        pos_slice = torch.tensor(positions_1idx[i : i + bs], device=device, dtype=torch.long)
        row_idx = torch.arange(len(pos_slice), device=device)
        pos_logits = logits[row_idx, pos_slice, :]
        lps.append(F.log_softmax(pos_logits, dim=-1).cpu().numpy())
        hlms.append(h_lm[row_idx, pos_slice, :].cpu().numpy())
        hlasts.append(h_last[row_idx, pos_slice, :].cpu().numpy())
    return np.vstack(lps), np.vstack(hlms), np.vstack(hlasts)


def save_esm2_hf_checkpoint(model: Esm2MLM, dst_dir: Path, src_dir: Path = ESM_MODEL_DIR) -> None:
    """Export edited Esm2MLM to a standalone HuggingFace EsmForMaskedLM directory (with tie_word_embeddings=false)."""
    import shutil
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, dst_dir / fn)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["tie_word_embeddings"] = False
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(sd, dst_dir / "pytorch_model.bin")
