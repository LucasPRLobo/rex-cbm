"""Loop over saved ReX results (<results>/<model>/<id>.pkl.gz) and open each one
together with its cropped image and bird segmentation mask.

    python -m scripts.inspect_results --results-dir /mnt/data/results_minimal/independent
    python -m scripts.inspect_results --results-dir ... --save-dir figs --limit 5

Needs XAI_ROOT to point at the data (test images and segmentations) wherever it runs.
"""
import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.run_cbm import load_test_records, image_path, concept_names
from scripts.concept_experiment import crop_image, get_bird_mask


def iter_results(results_dir):
    """Yield (result dict, record, cropped PIL image, bird mask) for each .pkl.gz file."""
    records = {str(r["id"]): r for r in load_test_records()}
    for f in sorted(Path(results_dir).glob("*.pkl.gz")):
        with gzip.open(f, "rb") as fh:
            res = pickle.load(fh)
        record = records.get(res["id"])
        if record is None:
            print(f"{f.name}: id {res['id']} not in the test records, skipped")
            continue
        img = crop_image(Image.open(image_path(record)).convert("RGB"), 299)
        bird = get_bird_mask(record).numpy()               # (299, 299) bool
        yield res, record, img, bird


def consensus_mask(c):
    """Majority-vote explanation mask for one concept result."""
    return c["freq_count"] >= c["n_seeds"] / 2             # (299, 299) bool


def overlap(mask, region):
    inter = (mask & region).sum()
    return {
        "precision": inter / max(mask.sum(), 1),    # share of the explanation inside the region
        "recall": inter / max(region.sum(), 1),     # share of the region covered
        "chance": region.mean(),                    # precision expected from a random mask
    }


def plot_image(res, img, bird, names, out_path, max_concepts=11):
    """One figure per image: the image with the bird outline, then each concept's
    seed-frequency map overlaid."""
    import matplotlib
    matplotlib.use("Agg")                                  # headless pod
    import matplotlib.pyplot as plt

    items = list(res["concepts"].items())[:max_concepts]
    cols = 4
    rows = int(np.ceil((len(items) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).ravel()

    axes[0].imshow(img)
    axes[0].contour(bird.astype(float), levels=[0.5], colors="w", linewidths=1)
    axes[0].set_title("image + bird outline", fontsize=8)
    for ax, (k, c) in zip(axes[1:], items):
        ax.imshow(img)
        ax.imshow(c["freq_count"] / c["n_seeds"], cmap="jet", alpha=0.5, vmin=0, vmax=1)
        ax.set_title(f"{names[k][:30]}\np={c['prob']:.2f}", fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="/mnt/data/results_minimal/independent")
    p.add_argument("--save-dir", default=None, help="write one PNG per image here")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    names = concept_names()                                # index k -> concept name
    if args.save_dir:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    for n, (res, record, img, bird) in enumerate(iter_results(args.results_dir)):
        if args.limit is not None and n >= args.limit:
            break
        print(f"\nimage {res['id']}  model={res['model']}  {len(res['concepts'])} concepts")
        for k, c in res["concepts"].items():
            mask = consensus_mask(c)
            if mask.sum() == 0:
                print(f"  {names[k][:32]:32s} p={c['prob']:.2f}  empty consensus mask")
                continue
            o = overlap(mask, bird)
            print(f"  {names[k][:32]:32s} p={c['prob']:.2f}  area={mask.mean():5.1%}  "
                  f"in-bird={o['precision']:.2f} (chance {o['chance']:.2f})  "
                  f"seed_iou={c['pairwise_iou']:.2f}")
        if args.save_dir:
            plot_image(res, img, bird, names, Path(args.save_dir) / f"{res['id']}.png")


if __name__ == "__main__":
    main()