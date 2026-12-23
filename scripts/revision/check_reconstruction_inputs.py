"""Independent replay of reconstruction from sequence order and raw checkpoint matrices."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from common import ROOT, OUT, RESULTS
from probe_checkpoint import atomic_json


def rows_from_chunks(model, sequences, sample, width):
    ids = list(sequences)
    edges = np.cumsum([0] + list(map(len, sequences.values())))
    wanted = {}
    for i, pid in enumerate(ids):
        lo, hi = np.searchsorted(sample, edges[i:i+2])
        wanted[pid] = (lo, hi, sample[lo:hi] - edges[i])
    hidden = np.empty((len(sample), width), dtype=np.float32)
    for file in sorted((RESULTS / "activations" / model / "residue_L33").glob("chunk*.h5")):
        with h5py.File(file) as f:
            names = f["ids"].asstr()[:]
            data = f["activations"]
            for pid, (_, start, n) in zip(names, f["offsets"][:], strict=True):
                if n != len(sequences[pid]) or pid not in wanted:
                    raise ValueError("Protein length or uniqueness error")
                lo, hi, relative = wanted.pop(pid)
                if hi > lo:
                    hidden[lo:hi] = data[start + relative]
    if wanted or not np.isfinite(hidden).all():
        raise ValueError("Missing proteins or nonfinite input")
    return hidden


@torch.no_grad()
def replay(model, sequences, sample):
    checkpoint = ROOT / f"models/sae_1.5M/{model}_residue_ef8_k64/best.pt"
    # Only use the trusted, hash-verified project checkpoints.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    params = state["model_state_dict"]
    k = state["sae_config"].k
    width, dim = params["encoder.weight"].shape
    inputs = rows_from_chunks(model, sequences, sample, dim)
    support, SSE, cosine = [], [], []
    center = params["pre_bias"]
    for batch in torch.from_numpy(inputs).split(256):
        values = F.linear(batch - center, params["encoder.weight"], params["encoder.bias"])
        top, idx = values.topk(k, dim=1)
        z = torch.zeros_like(values).scatter_(1, idx, top.clamp_min(0))
        decoded = F.linear(z, params["decoder.weight"], params["decoder.bias"]) + center
        support.extend((top > 0).sum(1).tolist())
        SSE.extend((decoded.double() - batch.double()).square().sum(1).tolist())
        cosine.extend(F.cosine_similarity(batch.double(), decoded.double(), dim=1).tolist())
    total = np.sum(inputs.var(axis=0, dtype=np.float64)) * len(inputs)
    return {"residues": len(sample), "width": width, "topk": k, "r2": float(1 - np.sum(SSE)/total),
            "mean_cosine": float(np.mean(cosine)), "min_positive": min(support),
            "max_positive": max(support), "n_below_k": int(np.sum(np.array(support) < k))}


def main():
    torch.set_num_threads(4)
    sequences = json.loads((ROOT / "data/eval_expanded/sequences.json").read_text())
    size = sum(map(len, sequences.values()))
    sample = np.sort(np.random.default_rng(2288).choice(size, 50000, replace=False))
    result = {}
    for model in ("esm3", "esm2"):
        result[model] = replay(model, sequences, sample)
        print(model, result[model], flush=True)
    atomic_json(OUT / "reconstruction_input_check.json", result)


if __name__ == "__main__":
    main()
