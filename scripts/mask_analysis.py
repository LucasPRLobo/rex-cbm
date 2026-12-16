"""Spatial correlation of explanation masks across concept groups (one results folder = one model).

Do the explanation masks of different body-part groups (wing, head, belly, ...) overlap more
than chance? Chance is measured by pairing group A's mask in one image with group B's mask
in a DIFFERENT image, which removes the shared "birds are in the middle of the frame" effect.

    python -m scripts.mask_analysis /mnt/data/results_minimal/independent --limit 200
"""
import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np

from scripts.run_cbm import concept_names

GROUPS = {
    "bill":          ["bill_shape", "bill_length", "bill_color"],
    "head":          ["crown_color", "forehead_color", "nape_color", "eye_color", "head_pattern"],
    "breast_throat": ["breast_color", "breast_pattern", "throat_color"],
    "belly":         ["belly_color", "belly_pattern", "underparts_color"],
    "wing":          ["wing_color", "wing_shape", "wing_pattern"],
    "back":          ["back_color", "back_pattern", "upperparts_color"],
    "tail":          ["tail_shape", "tail_pattern", "upper_tail_color", "under_tail_color"],
    "legs":          ["leg_color"],
    "whole_bird":    ["size", "shape", "primary_color"],
}
ATTR_TO_GROUP = {a: g for g, attrs in GROUPS.items() for a in attrs}


def concept_groups():
    """Group name for each concept index (KeyError means an unmapped attribute)."""
    return [ATTR_TO_GROUP[n.split(":")[0].strip()] for n in concept_names()]


def consensus(c, min_votes=None):
    """Seed-majority explanation mask for one saved concept result."""
    votes = c["n_seeds"] / 2 if min_votes is None else min_votes
    return c["freq_count"] >= votes


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else np.nan


def group_masks(res, concept_group, min_votes):
    """Union of the concepts' consensus masks within each group, for one image."""
    out = {}
    for k, c in res["concepts"].items():
        m = consensus(c, min_votes)
        if m.any():
            g = concept_group[k]
            out[g] = (out[g] | m) if g in out else m.copy()
    return out


def concept_pair_ious(res, concept_group, min_votes):
    """Mean IoU between concept masks in the same group vs in different groups."""
    items = [(concept_group[k], consensus(c, min_votes)) for k, c in res["concepts"].items()]
    items = [(g, m) for g, m in items if m.any()]
    within, across = [], []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (within if items[i][0] == items[j][0] else across).append(
                iou(items[i][1], items[j][1]))
    mean = lambda v: float(np.nanmean(v)) if v else np.nan
    return mean(within), mean(across)


def analysis(images, n_shuffle=5, seed=0):
    """images: list of {group: bool mask}. Returns matrices over the GROUPS order."""
    rng = np.random.default_rng(seed)
    groups = list(GROUPS)
    G = len(groups)
    present = {g: [i for i, im in enumerate(images) if g in im] for g in groups}
    obs = [[[] for _ in range(G)] for _ in range(G)]
    shuf = [[[] for _ in range(G)] for _ in range(G)]

    for i, im in enumerate(images):
        for a in im:
            for b in im:
                if a == b:
                    continue
                others = [j for j in present[b] if j != i]
                if not others:
                    continue
                draw = rng.choice(others, min(n_shuffle, len(others)), replace=False)
                s = np.nanmean([iou(im[a], images[j][b]) for j in draw])
                ia, ib = groups.index(a), groups.index(b)
                obs[ia][ib].append(iou(im[a], im[b]))
                shuf[ia][ib].append(s)

    def stat(f):
        return np.array([[f(obs[a][b], shuf[a][b]) if obs[a][b] else np.nan
                          for b in range(G)] for a in range(G)])

    diffs = lambda o, s: np.array(o) - np.array(s)
    return {
        "groups": groups,
        "observed_iou": stat(lambda o, s: np.nanmean(o)),
        "shuffled_iou": stat(lambda o, s: np.nanmean(s)),
        "diff": stat(lambda o, s: np.nanmean(diffs(o, s))),
        "diff_se": stat(lambda o, s: np.nanstd(diffs(o, s)) / np.sqrt(len(o))),
        "n_images": stat(lambda o, s: float(len(o))),
    }


def print_matrix(M, groups, title, fmt="{:7.3f}"):
    print(f"\n{title}")
    print(" " * 14 + "".join(f"{g[:7]:>8s}" for g in groups))
    for g, row in zip(groups, M):
        print(f"{g:14s}" + "".join(("   --   " if np.isnan(v) else " " + fmt.format(v)) for v in row))


def plot_matrix(M, groups, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    v = np.nanmax(np.abs(M)) or 1.0
    im = ax.imshow(M, cmap="coolwarm", vmin=-v, vmax=v)
    ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--min-votes", type=float, default=None,
                   help="seeds needed to count a pixel (default: majority; 1 = union of seeds)")
    p.add_argument("--n-shuffle", type=int, default=5)
    p.add_argument("--save-dir", default="analysis")
    args = p.parse_args()

    save = Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    concept_group = concept_groups()

    images, within_v, across_v = [], [], []
    files = sorted(Path(args.results_dir).glob("*.pkl.gz"))[:args.limit]
    for n, f in enumerate(files):               # one pass, keeping only small summaries
        with gzip.open(f, "rb") as fh:
            res = pickle.load(fh)
        images.append(group_masks(res, concept_group, args.min_votes))
        w, a = concept_pair_ious(res, concept_group, args.min_votes)
        within_v.append(w)
        across_v.append(a)
        if (n + 1) % 25 == 0:
            print(f"read {n + 1}/{len(files)} result files", flush=True)
    print(f"{len(files)} result files read")

    out = analysis(images, args.n_shuffle)
    groups = out["groups"]
    print_matrix(out["observed_iou"], groups, "Observed IoU between group masks (same image)")
    print_matrix(out["shuffled_iou"], groups, "Control IoU (group B taken from a different image)")
    print_matrix(out["diff"], groups, "Observed - control (>0: overlap beyond the shared spatial prior)")
    print_matrix(out["diff_se"], groups, "Standard error of the difference")
    print_matrix(out["n_images"], groups, "Images contributing", fmt="{:7.0f}")
    w, a = np.nanmean(within_v), np.nanmean(across_v)
    print(f"\nconcept-level IoU: same group {w:.3f}, different groups {a:.3f}")

    plot_matrix(out["diff"], groups, "Observed - control IoU", save / "diff.png")
    np.savez(save / "group_similarity.npz", **{k: v for k, v in out.items() if k != "groups"},
             groups=np.array(groups))
    print(f"\nsaved to {save}/")


if __name__ == "__main__":
    main()