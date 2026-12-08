"""Figure of augmentation chains: one row per validation image, one column per recipe.

    python viz_augmentations.py --out figs/aug_examples.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config
from augmentations import Augment
from datamodule import TinyImageNetDataModule

RECIPES = ["none", "crop", "flip", "color", "gray", "blur", "crop,color", "crop,flip,color,gray,blur"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/aug_examples.png")
    ap.add_argument("--n_images", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0)
    dm = TinyImageNetDataModule(128, data_dir=config.DATA_DIR)
    dm.prepare_data()
    dm.setup()
    imgs = dm.val_images()[::2500][: a.n_images].float() / 255.0     # a few images of different classes
    fig, axes = plt.subplots(a.n_images, len(RECIPES), figsize=(1.6 * len(RECIPES), 1.6 * a.n_images))
    for j, r in enumerate(RECIPES):
        views = Augment(r)(imgs)
        for i in range(a.n_images):
            ax = axes[i, j]
            ax.imshow(views[i].permute(1, 2, 0).clamp(0, 1).numpy())
            ax.axis("off")
            if i == 0:
                ax.set_title(r.replace(",", "+") if r != "crop,flip,color,gray,blur" else "default (all)", fontsize=7)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
