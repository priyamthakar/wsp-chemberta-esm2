"""Independent HuggingFace EsmForMaskedLM reload parity verifier for edited Bio-WSP checkpoints."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import EsmForMaskedLM

ckpt_dir = Path(sys.argv[1])
ref = np.load(ckpt_dir / "parity_ref.npz")
m = EsmForMaskedLM.from_pretrained(str(ckpt_dir)).eval()
ids = torch.from_numpy(ref["wt_ids"])
pos = ref["positions"]
batch = ids.unsqueeze(0).repeat(len(pos), 1)
for i, p in enumerate(pos):
    batch[i, int(p)] = 32
with torch.no_grad():
    logits = m(input_ids=batch).logits
    lp = F.log_softmax(logits[torch.arange(len(pos)), torch.from_numpy(pos), :], dim=-1).numpy()
diff = float(np.max(np.abs(lp - ref["log_probs"])))
print(f"Bio HF EsmForMaskedLM Reload Parity [{ckpt_dir.parent.name}]: n_pos={len(pos)}, max_abs_diff={diff:.3e}")
assert diff < 5e-5, f"HF reload parity failed: {diff}"
