"""Writes the JSON config files (one per run) into configs/.

    python make_configs.py tune                       # 13 runs: tau grid per loss (proxy, 30 epochs)
    python make_configs.py aug --tau 0.2              # augmentation ablation with NT-Xent: singles, pairs, default
    python make_configs.py batch --taus nt_xent=0.2,nt_logistic=0.2,dcl=0.2   # second batch size (64)
    python make_configs.py final --taus nt_xent=0.2,nt_logistic=0.2,dcl=0.2 --best_loss dcl --best_aug crop,color \
                                  --epochs 100                                  # full runs + all evaluations
"""
import argparse
import itertools
import json
import os

AUGS = ["crop", "flip", "color", "gray", "blur"]
DEFAULT_AUG = ",".join(AUGS)
LOSSES = ["nt_xent", "nt_logistic", "dcl"]


def write(subdir, name, **cfg):
    folder = os.path.join("configs", subdir)
    os.makedirs(folder, exist_ok=True)
    cfg["run_name"] = name
    with open(os.path.join(folder, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def parse_taus(text):
    return {kv.split("=")[0]: float(kv.split("=")[1]) for kv in text.split(",")}


def eval_configs(model, enc):
    """k-NN + linear probe on Tiny-ImageNet and on CIFAR-100 for one saved encoder."""
    write("eval", f"{model}_knn_tiny", mode="knn", encoder_path=enc)
    write("eval", f"{model}_lp_tiny", mode="linear_probe", encoder_path=enc)
    write("eval", f"{model}_knn_c100", mode="knn", transfer="CIFAR100", encoder_path=enc)
    write("eval", f"{model}_lp_c100", mode="linear_probe", transfer="CIFAR100", encoder_path=enc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "aug", "batch", "final"])
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--taus", type=str, default="nt_xent=0.2,nt_logistic=0.2,dcl=0.2")
    ap.add_argument("--best_loss", type=str, default="nt_xent")
    ap.add_argument("--best_aug", type=str, default="crop,color")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--proxy_epochs", type=int, default=30)
    a = ap.parse_args()

    if a.stage == "tune":
        # nt_xent and dcl kept improving at the edge of the grid, so their range was extended down to 0.02
        grid = {"nt_xent": [0.02, 0.05, 0.1, 0.2, 0.5], "dcl": [0.02, 0.05, 0.1, 0.2, 0.5],
                "nt_logistic": [0.1, 0.2, 0.5]}
        for loss, tau in [(l, t) for l in LOSSES for t in grid[l]]:
            n = f"tune_{loss}_t{tau}"
            write("tune", n, mode="pretrain", loss=loss, temperature=tau, aug=DEFAULT_AUG,
                  epochs=a.proxy_epochs, encoder_path=n + ".pt")

    elif a.stage == "aug":
        recipes = [[x] for x in AUGS] + [list(p) for p in itertools.combinations(AUGS, 2)]
        recipes.append(AUGS)   # SimCLR default (all five); also the reference for the heatmap
        for r in recipes:
            n = "aug_" + "+".join(r)
            write("aug", n, mode="pretrain", loss="nt_xent", temperature=a.tau, aug=",".join(r),
                  epochs=a.proxy_epochs, encoder_path=n + ".pt")
        write("aug", "aug_none", mode="pretrain", loss="nt_xent", temperature=a.tau, aug="none",
              epochs=a.proxy_epochs, encoder_path="aug_none.pt")

    elif a.stage == "batch":
        taus = parse_taus(a.taus)
        for loss in LOSSES:
            n = f"bs64_{loss}"
            write("batch", n, mode="pretrain", loss=loss, temperature=taus[loss], aug=DEFAULT_AUG,
                  batch_size=64, epochs=a.proxy_epochs, encoder_path=n + ".pt")
            # the reference at batch size 256 is the matching tune_<loss>_t<tau> run (same proxy length)

    elif a.stage == "final":
        taus = parse_taus(a.taus)
        for loss in LOSSES:     # B1: three losses, SimCLR default recipe, full setting
            n = f"final_{loss}"
            write("final", n, mode="pretrain", loss=loss, temperature=taus[loss], aug=DEFAULT_AUG,
                  epochs=a.epochs, eval_test=True, encoder_path=n + ".pt")
            eval_configs(n, n + ".pt")
        # B2: best loss with the best recipe (the default recipe is already covered by final_<best_loss>)
        n = f"final_{a.best_loss}_best_aug"
        write("final", n, mode="pretrain", loss=a.best_loss, temperature=taus[a.best_loss], aug=a.best_aug,
              epochs=a.epochs, eval_test=True, encoder_path=n + ".pt")
        eval_configs(n, n + ".pt")


if __name__ == "__main__":
    main()
