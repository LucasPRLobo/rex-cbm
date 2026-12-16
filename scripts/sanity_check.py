"""Sufficiency sanity check for ReX explanation masks.

Keep ONLY the explanation pixels (everything else is set to the fill value), re-run the
model, and see whether concept k is still predicted on. As a control, repeat with shifted
copies of the same mask (same area and shape, wrong place). A faithful explanation should
keep the concept on far more often than the shifted controls.

    python -m scripts.sanity_check /mnt/data/results_minimal/independent independent --limit 5
"""
import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np
import torch

from scripts.run_cbm import CBM, load_image, load_test_records, concept_names


class MaskSufficiencyCheck:
    """Keep only the explanation pixels of one image and re-predict."""

    def __init__(self, cbm, record, device="cuda", fill=0.0, n_random=20, seed=0):
        """fill: value for hidden pixels in NORMALISED space. 0 is mid-grey, which is
        ReX's default mask value, so this matches how the explanation was found."""
        self.cbm, self.device, self.fill, self.n_random = cbm, device, fill, n_random
        self.rng = np.random.default_rng(seed)
        self.x = load_image(record).unsqueeze(0).to(device)         # (1, 3, 299, 299)
        with torch.no_grad():
            cls, con = cbm(self.x)
        self.p_full = torch.sigmoid(con)[0].cpu().numpy()           # (K,) clean concept probs
        self.cls_full = None if cls is None else int(cls.argmax(1))

    def _keep(self, mask):
        """Image with everything outside `mask` replaced by the fill value."""
        m = torch.as_tensor(mask, dtype=torch.bool, device=self.device)   # (H, W)
        return torch.where(m, self.x, torch.full_like(self.x, self.fill))

    def _shifted(self, mask):
        """Same mask moved elsewhere (wrap-around shift): same area and shape."""
        H, W = mask.shape
        dy = int(self.rng.integers(H // 4, 3 * H // 4))
        dx = int(self.rng.integers(W // 4, 3 * W // 4))
        return np.roll(mask, (dy, dx), axis=(0, 1))

    @torch.no_grad()
    def check(self, k, mask):
        """Is concept k still on when only `mask` is visible?"""
        mask = np.asarray(mask, dtype=bool)
        masks = [mask] + [self._shifted(mask) for _ in range(self.n_random)]
        batch = torch.cat([self._keep(m) for m in masks])           # one forward pass
        cls, con = self.cbm(batch)
        p = torch.sigmoid(con[:, k]).cpu().numpy()
        out = {
            "concept": k,
            "area": float(mask.mean()),
            "p_full": float(self.p_full[k]),
            "p_keep": float(p[0]),                      # only the explanation visible
            "still_on": bool(p[0] > 0.5),
            "p_shifted_mean": float(p[1:].mean()),      # control: same mask, wrong place
            "shifted_still_on": float((p[1:] > 0.5).mean()),
        }
        if cls is not None and self.cls_full is not None:   # models with a class head
            pred = cls.argmax(1).cpu().numpy()
            out["class_unchanged"] = bool(pred[0] == self.cls_full)
            out["shifted_class_unchanged"] = float((pred[1:] == self.cls_full).mean())
        return out

    def check_result(self, k, c, min_votes=None):
        """Check from a saved concept result. The mask is the seed-majority consensus by
        default; min_votes=1 uses the union over seeds (a larger, more lenient mask)."""
        votes = min_votes if min_votes is not None else c["n_seeds"] / 2
        return self.check(k, c["freq_count"] >= votes)

    def check_all(self, res, min_votes=None):
        return [self.check_result(k, c, min_votes) for k, c in res["concepts"].items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("model", help="the model these results came from, e.g. independent")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--min-votes", type=float, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cbm = CBM(args.model, device=device)
    records = {str(r["id"]): r for r in load_test_records()}
    names = concept_names()
    kept = shifted = total = 0
    for n, f in enumerate(sorted(Path(args.results_dir).glob("*.pkl.gz"))):
        if args.limit is not None and n >= args.limit:
            break
        with gzip.open(f, "rb") as fh:
            res = pickle.load(fh)
        chk = MaskSufficiencyCheck(cbm, records[res["id"]], device)
        rows = chk.check_all(res, args.min_votes)
        for r in rows:
            concept_name = names[r["concept"]]
            print(f"{res['id']} concept= {concept_name}  area={r['area']:5.1%}  "
                  f"p_full={r['p_full']:.2f}  p_keep={r['p_keep']:.2f}  "
                  f"still_on={r['still_on']!s:5}  shifted_on={r['shifted_still_on']:.2f}")
        kept += sum(r["still_on"] for r in rows)
        shifted += sum(r["shifted_still_on"] for r in rows)
        total += len(rows)

    if total:
        print(f"\n{total} concepts: still on with only the explanation visible = {kept / total:.0%}; "
              f"with a shifted copy of the mask = {shifted / total:.0%}")


if __name__ == "__main__":
    main()