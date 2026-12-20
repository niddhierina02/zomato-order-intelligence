"""Small helpers shared by the scripts: markdown tables, hashing, seeds."""
import hashlib
import random

import numpy as np
import pandas as pd

SEED = 42


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(df, floatfmt="{:.4f}", index=False):
    """Render a DataFrame as a GitHub markdown table."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        cells = []
        for c, v in zip(cols, r.values):
            if c in ("orders", "test row", "epoch", "rank", "k", "rows", "actual", "class prediction", "support", "actual cancellations") and isinstance(v, (float, np.floating)) and not pd.isna(v):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
