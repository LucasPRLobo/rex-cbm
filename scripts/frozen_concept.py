from torch import nn
import torch
import numpy as np
import torch
import torch.nn.functional as F
from scripts.run_cbm import load_image

def head_from_concepts(cbm, c):          # c: (N, 112) concept logits
    if cbm.name == "independent":   return cbm.net["head"](torch.sigmoid(c))
    if cbm.name == "sequential":    return cbm.net["head"](c)
    if cbm.name == "joint":         return cbm.net["joint"].sec_model(c)
    if cbm.name == "joint_sigmoid": return cbm.net["joint"].sec_model(torch.sigmoid(c))

class FrozenClassView(nn.Module):
    def __init__(self, cbm, frozen_idx, frozen_logits):
        super().__init__()
        self.cbm, self.idx, self.vals = cbm, frozen_idx, frozen_logits
    def forward(self, x):
        c = self.cbm.concept_logits(x).clone()
        c[:, self.idx] = self.vals          # pin the frozen concepts
        return head_from_concepts(self.cbm, c)   # (N, 200) class logits

@torch.no_grad()
def minimal_active_set(head_fn, c0, off, conf_frac=0.0, n_restarts=5, seed=0):
    """c0: (1, K) concept logits.  off: (K,) logit a removed concept is set to.

    A subset is "sufficient" if the predicted class is unchanged and its probability is
    at least conf_frac * (original probability).
    """
    logits0 = head_fn(c0)
    y = int(logits0.argmax(1))
    p0 = float(F.softmax(logits0, 1)[0, y])
    active = (c0[0] > 0).nonzero().flatten().tolist()      # logit > 0  <=>  p > 0.5
    dev = c0.device

    def passes(logits):
        p = F.softmax(logits, 1)[:, y]
        return (logits.argmax(1) == y) & (p >= conf_frac * p0), p

    def search(rng):
        cur, keep = c0.clone(), list(active)
        while keep:
            idx = torch.tensor(keep, dtype=torch.long, device=dev)
            V = cur.repeat(len(keep), 1)                    # one row per candidate removal
            V[torch.arange(len(keep), device=dev), idx] = off[idx]
            good, p = passes(head_fn(V))
            if not good.any():
                break                                       # irreducible
            if rng is None:                                 # remove the least harmful concept
                i = int(torch.where(good, p, torch.full_like(p, -1.0)).argmax())
            else:                                           # random removable concept
                i = int(rng.choice(good.nonzero().flatten().cpu().numpy()))
            j = keep.pop(i)
            cur[0, j] = off[j]
        return keep

    rng = np.random.default_rng(seed)
    runs = [search(None)] + [search(rng) for _ in range(n_restarts)]
    best = sorted(min(runs, key=len))

    final = c0.clone()
    removed = torch.tensor([j for j in active if j not in best], dtype=torch.long, device=dev)
    final[0, removed] = off[removed]
    return {
        "class": y,
        "conf": p0,
        "active": active,
        "minimal": best,
        "n_active": len(active),
        "n_minimal": len(best),
        "conf_minimal": float(F.softmax(head_fn(final), 1)[0, y]),
        "run_sizes": [len(r) for r in runs],     # spread shows how order-dependent the result is
    }


@torch.no_grad()
def inactive_mean_logits(cbm, records, device="cuda", n=500, seed=0, batch_size=64):
    """Per-concept mean logit over images where the concept is off: a data-driven 'off' value."""
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(records), min(n, len(records)), replace=False)
    sums = counts = None
    for s in range(0, len(sel), batch_size):
        x = torch.stack([load_image(records[i]) for i in sel[s:s + batch_size]]).to(device)
        c = cbm.concept_logits(x)
        m = (c <= 0).float()
        sums = (c * m).sum(0) if sums is None else sums + (c * m).sum(0)
        counts = m.sum(0) if counts is None else counts + m.sum(0)
    return sums / counts.clamp(min=1)


@torch.no_grad()
def minimal_concept_set(cbm, record, device="cuda", off=-5.0, **kwargs):
    """Minimal sufficient active concepts for one image. `off` is a float or a (K,) tensor."""
    x = load_image(record).unsqueeze(0).to(device)
    c0 = cbm.concept_logits(x)
    head_fn = lambda c: head_from_concepts(cbm, c)
    if not torch.allclose(head_fn(c0), cbm.class_logits(x), atol=1e-3):
        raise RuntimeError("head_from_concepts does not reproduce cbm.class_logits; "
                           "check the model's second stage")
    if not torch.is_tensor(off):
        off = torch.full((c0.shape[1],), float(off))
    return minimal_active_set(head_fn, c0, off.to(device), **kwargs)


def _selftest():
    """Synthetic check of the search itself (random linear head, no models needed)."""
    torch.manual_seed(0)
    K, C = 112, 200
    W, b = torch.randn(C, K), torch.randn(C) * 0.1
    head_fn = lambda c: torch.sigmoid(c) @ W.T + b
    c0 = torch.randn(1, K) * 3
    off = torch.full((K,), -5.0)

    r = minimal_active_set(head_fn, c0, off)
    only = c0.clone()
    drop = [j for j in r["active"] if j not in r["minimal"]]
    only[0, drop] = off[drop]
    assert int(head_fn(only).argmax(1)) == r["class"], "minimal set changed the prediction"
    for j in r["minimal"]:                       # irreducible: removing any one more fails
        t = only.clone()
        t[0, j] = off[j]
        assert int(head_fn(t).argmax(1)) != r["class"], f"concept {j} was removable"
    print(f"selftest OK: {r['n_active']} active -> {r['n_minimal']} minimal "
          f"(run sizes {r['run_sizes']})")


if __name__ == "__main__":
    _selftest()