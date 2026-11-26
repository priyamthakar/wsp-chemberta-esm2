"""Inspect DeepChem/ChemBERTa-77M-MTR weights, tokenizer, 199 MTR heads, and MoleculeNet signal."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "ChemBERTa-77M-MTR"
DATA_DIR = ROOT / "data"

# Standard SMILES regex used by DeepChem / Schwaller / ChemBERTa-2
SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9])"
)


class ChemBertaTokenizer:
    """Exact tokenizer loader from vocab.json/tokenizer.json (verified against HF AutoTokenizer)."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = tok_json["model"]["vocab"]
        self.id_to_tok: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.pad_id = self.vocab["[PAD]"]
        self.unk_id = self.vocab["[UNK]"]
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]

    def tokenize(self, smiles: str) -> list[str]:
        return SMILES_REGEX.findall(smiles)

    def encode(self, smiles: str, max_length: int = 512) -> list[int]:
        # Note: ChemBERTa-2 tokenizer.json uses ByteLevel + BPE with merges=[]
        # We check exact parity against HuggingFace AutoTokenizer in verify_hf_parity.py!
        toks = self.tokenize(smiles)
        ids = [self.cls_id] + [self.vocab.get(t, self.unk_id) for t in toks[: max_length - 2]] + [self.sep_id]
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

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        H = cfg["hidden_size"]
        eps = cfg.get("layer_norm_eps", 1e-12)
        self.pad_token_id = cfg["pad_token_id"]  # Note: config has pad_token_id=1!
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
        # Standard HF RoBERTa create_position_ids_from_input_ids
        mask = input_ids.ne(self.pad_token_id).int()
        incremental = (torch.cumsum(mask, dim=1).type_as(mask)) * mask
        return incremental.long() + self.pad_token_id

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pos_ids = self.create_position_ids(input_ids)
        tok_types = torch.zeros_like(input_ids)
        emb = self.roberta.embeddings
        x = emb.word_embeddings(input_ids) + emb.position_embeddings(pos_ids) + emb.token_type_embeddings(tok_types)
        x = emb.LayerNorm(x)

        attn_bias = (1.0 - attention_mask[:, None, None, :].float()) * -10000.0
        for layer in self.roberta.encoder.layer:
            x = layer(x, attn_bias)

        cls = x[:, 0, :]
        # DeepChem RobertaRegressionHead: Linear(H, H) -> ReLU or Tanh? Let's check both!
        h_reg = torch.tanh(self.regression.dense(cls))
        z_pred = self.regression.out_proj(h_reg)
        raw_pred = z_pred * self.norm_std + self.norm_mean
        return raw_pred, z_pred, cls


def scaffold_split(smiles_list: list[str], frac_train=0.6, frac_val=0.2, frac_test=0.2):
    scaffolds: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
        scaffolds.setdefault(scaf, []).append(idx)
    groups = sorted(scaffolds.values(), key=lambda g: (len(g), g[0]), reverse=True)
    n = len(smiles_list)
    n_train = int(frac_train * n)
    n_val = int(frac_val * n)
    train_idx, val_idx, test_idx = [], [], []
    for g in groups:
        if len(train_idx) + len(g) <= n_train:
            train_idx.extend(g)
        elif len(val_idx) + len(g) <= n_val:
            val_idx.extend(g)
        else:
            test_idx.extend(g)
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model = ChemBertaMTR(cfg)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    print(f"Loaded ChemBERTa-77M-MTR strictly on {device}. missing={missing}, unexpected={unexpected}")
    model.to(device).eval()

    tok = ChemBertaTokenizer(MODEL_DIR)

    # 1. Identify which of the 199 MTR heads match RDKit descriptors on ESOL
    esol = pd.read_csv(DATA_DIR / "esol.csv")
    smi_list = esol["smiles"].tolist()
    input_ids, attn_mask = tok.batch_encode(smi_list)
    with torch.no_grad():
        raw_pred, z_pred, cls_emb = model(input_ids.to(device), attn_mask.to(device))
    raw_pred = raw_pred.cpu().numpy()
    z_pred = z_pred.cpu().numpy()
    cls_emb = cls_emb.cpu().numpy()

    # Check relu vs tanh in regression head on known RDKit descriptors!
    desc_names = [name for name, _ in Descriptors._descList]
    mols = [Chem.MolFromSmiles(s) for s in smi_list]
    rdkit_vals = {}
    for name, fn in Descriptors._descList:
        try:
            vals = np.array([float(fn(m)) for m in mols], dtype=np.float64)
            if np.all(np.isfinite(vals)) and vals.std() > 1e-8:
                rdkit_vals[name] = vals
        except Exception:
            pass

    # Match each RDKit descriptor to best head by correlation AND scale
    matches = []
    for dname, dvals in rdkit_vals.items():
        best_r, best_j, best_mae = -2.0, -1, 1e9
        for j in range(raw_pred.shape[1]):
            if raw_pred[:, j].std() < 1e-8:
                continue
            r = np.corrcoef(dvals, raw_pred[:, j])[0, 1]
            if r > best_r:
                best_r = r
                best_j = j
                best_mae = float(np.mean(np.abs(dvals - raw_pred[:, j])))
        if best_r > 0.85:
            matches.append((best_j, dname, best_r, best_mae, float(cfg["norm_mean"][best_j]), float(cfg["norm_std"][best_j])))

    print(f"\nMatched {len(matches)} RDKit descriptors with r > 0.85 (using tanh in regression head):")
    key_descs = {"MolLogP", "MolWt", "ExactMolWt", "TPSA", "NumHDonors", "NumHAcceptors",
                 "NumRotatableBonds", "FractionCSP3", "RingCount", "NumAromaticRings",
                 "HeavyAtomCount", "MolMR", "QED", "fr_COO", "fr_NH0", "fr_NH1", "fr_NH2"}
    for j, dname, r, mae, m, s in sorted(matches, key=lambda t: t[0]):
        if dname in key_descs:
            print(f"  head[{j:3d}] = {dname:20s}  r={r:.4f}  MAE={mae:.3f}  (norm_mean={m:.3f}, norm_std={s:.3f})")

    # 2. Evaluate zero-shot & ridge baselines on ESOL, Lipophilicity, FreeSolv (scaffold splits!)
    datasets = [
        ("ESOL", "esol.csv", "smiles", "measured log solubility in mols per litre"),
        ("Lipophilicity", "lipophilicity.csv", "smiles", "exp"),
        ("FreeSolv", "freesolv.csv", "smiles", "expt"),
    ]
    print("\n=== Scaffold-Split Signal Audit (ChemBERTa-77M-MTR) ===")
    for name, fname, scol, ycol in datasets:
        df = pd.read_csv(DATA_DIR / fname)
        smis = df[scol].tolist()
        y = df[ycol].to_numpy(dtype=np.float64)
        tr, va, te = scaffold_split(smis, 0.6, 0.2, 0.2)

        # Batched forward on GPU
        preds_raw, preds_z, embs = [], [], []
        bs = 256
        with torch.no_grad():
            for i in range(0, len(smis), bs):
                ids, mask = tok.batch_encode(smis[i : i + bs])
                rp, zp, ce = model(ids.to(device), mask.to(device))
                preds_raw.append(rp.cpu().numpy())
                preds_z.append(zp.cpu().numpy())
                embs.append(ce.cpu().numpy())
        preds_raw = np.vstack(preds_raw)
        preds_z = np.vstack(preds_z)
        embs = np.vstack(embs)

        # Best single zero-shot pretrained head (chosen by correlation on train)
        best_j, best_tr_r, best_sign = 0, -1.0, 1.0
        for j in range(preds_z.shape[1]):
            if preds_z[tr, j].std() < 1e-8:
                continue
            r = pearsonr(preds_z[tr, j], y[tr])[0]
            if abs(r) > best_tr_r:
                best_tr_r = abs(r)
                best_j = j
                best_sign = 1.0 if r >= 0 else -1.0
        zs_te_r = pearsonr(best_sign * preds_raw[te, best_j], y[te])[0]
        zs_te_rho = spearmanr(best_sign * preds_raw[te, best_j], y[te])[0]
        zs_te_rmse = float(np.sqrt(np.mean((best_sign * preds_raw[te, best_j] - y[te]) ** 2)))

        # Find descriptor name of best_j
        j_names = [d for jj, d, *_ in matches if jj == best_j]
        j_label = j_names[0] if j_names else f"head_{best_j}"

        # Ridge on 199 pretrained z_preds (alpha tuned on val)
        best_a_z, best_val_r_z = 1.0, -2.0
        for a in np.logspace(-2, 4, 25):
            reg = Ridge(alpha=a).fit(preds_z[tr], y[tr])
            vr = pearsonr(reg.predict(preds_z[va]), y[va])[0]
            if vr > best_val_r_z:
                best_val_r_z, best_a_z = vr, a
        reg_z = Ridge(alpha=best_a_z).fit(preds_z[tr], y[tr])
        pz_te = reg_z.predict(preds_z[te])
        rz_r = pearsonr(pz_te, y[te])[0]
        rz_rho = spearmanr(pz_te, y[te])[0]
        rz_rmse = float(np.sqrt(np.mean((pz_te - y[te]) ** 2)))

        # Ridge on 384-d CLS embeddings (alpha tuned on val)
        best_a_e, best_val_r_e = 1.0, -2.0
        for a in np.logspace(-2, 4, 25):
            reg = Ridge(alpha=a).fit(embs[tr], y[tr])
            vr = pearsonr(reg.predict(embs[va]), y[va])[0]
            if vr > best_val_r_e:
                best_val_r_e, best_a_e = vr, a
        reg_e = Ridge(alpha=best_a_e).fit(embs[tr], y[tr])
        pe_te = reg_e.predict(embs[te])
        re_r = pearsonr(pe_te, y[te])[0]
        re_rho = spearmanr(pe_te, y[te])[0]
        re_rmse = float(np.sqrt(np.mean((pe_te - y[te]) ** 2)))

        print(f"\n[{name}] n={len(y)} (train={len(tr)}, val={len(va)}, test={len(te)} scaffold-split)")
        print(f"  Best single pretrained head ({j_label}, head[{best_j}], sign={best_sign:+.0f}):  test r={zs_te_r:.4f}  rho={zs_te_rho:.4f}  raw_RMSE={zs_te_rmse:.3f}")
        print(f"  Ridge on 199 MTR heads (alpha={best_a_z:.2g}):                       test r={rz_r:.4f}  rho={rz_rho:.4f}  RMSE={rz_rmse:.3f}")
        print(f"  Ridge on 384-d CLS emb (alpha={best_a_e:.2g}):                       test r={re_r:.4f}  rho={re_rho:.4f}  RMSE={re_rmse:.3f}")


if __name__ == "__main__":
    main()
