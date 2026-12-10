"""Reads outputs/results_partB.txt and prints/plots what the report needs.

    python analyze_results.py --results outputs/results_partB.txt --out figs
Produces: tuning table, augmentation heatmap (figs/aug_heatmap.png), batch-size table, final table,
and prints the best recipe / best temperature per loss.
"""
import argparse
import os
import re

import numpy as np

AUGS = ["crop", "flip", "color", "gray", "blur"]


def parse(path):
    rows = {}
    pat = re.compile(r"^RESULT \| (\S+) \| (.*?) \| Val k-NN: ([\d.]+) \| Test k-NN: (\S+) \| (.*)$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line.strip())
        if not m:
            continue
        name, kv, val, test, extra = m.groups()
        d = dict(tok.split("=", 1) for tok in kv.split() if "=" in tok)
        d.update(dict(tok.split("=", 1) for tok in extra.split() if "=" in tok))
        d["name"] = name
        d["val"] = float(val) * 100
        d["test"] = None if test == "n/a" else float(test) * 100
        rows[name] = d          # later lines overwrite earlier ones
    return rows


def table(rows, cols, title):
    print(f"\n== {title} ==")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) if not isinstance(r.get(c), float) else f"{r[c]:.3f}" for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results_partB.txt")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = parse(a.results)

    # 1) tuning of tau (validation k-NN, %)
    tune = [r for n, r in rows.items() if n.startswith("tune_")]
    tune.sort(key=lambda r: (r["loss"], float(r["tau"])))
    table(tune, ["name", "loss", "tau", "val", "align", "unif", "zstd_scaled"], "Tuning (val k-NN %)")
    for loss in sorted({r["loss"] for r in tune}):
        # selection rule: best validation k-NN among runs that pass the collapse check (zstd_scaled >= 0.9)
        ok = [r for r in tune if r["loss"] == loss and float(r["zstd_scaled"]) >= 0.9]
        best = max(ok, key=lambda r: r["val"])
        print(f"best tau for {loss}: {best['tau']} (val k-NN {best['val']:.2f}%, passes collapse check)")

    # 2) augmentation ablation heatmap
    aug = {n: r for n, r in rows.items() if n.startswith("aug_")}
    if aug:
        M = np.full((len(AUGS), len(AUGS)), np.nan)
        for i, x in enumerate(AUGS):
            for j, y in enumerate(AUGS):
                key = f"aug_{x}" if i == j else "aug_" + "+".join(sorted([x, y], key=AUGS.index))
                if key in aug:
                    M[i, j] = aug[key]["val"]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        im = ax.imshow(M, cmap="viridis")
        ax.set_xticks(range(len(AUGS)), AUGS)
        ax.set_yticks(range(len(AUGS)), AUGS)
        for i in range(len(AUGS)):
            for j in range(len(AUGS)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", color="w", fontsize=9)
        ax.set_title("Val k-NN (%): diagonal = single augmentation,\noff-diagonal = pair (NT-Xent)")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "aug_heatmap.png"), dpi=200)
        print(f"\nSaved {a.out}/aug_heatmap.png")
        ordered = sorted(aug.values(), key=lambda r: -r["val"])
        table(ordered, ["name", "aug", "val", "align", "unif", "zstd_scaled"], "Augmentation ablation, best first")
        print("best recipe:", ordered[0]["aug"])

    # 3) batch-size sensitivity: bs64_<loss> versus tune_<loss>_t<tau> (bs 256)
    bs = [r for n, r in rows.items() if n.startswith("bs64_")]
    if bs:
        print("\n== Batch size sensitivity (val k-NN %) ==")
        for r in sorted(bs, key=lambda r: r["loss"]):
            ref = rows.get(f"tune_{r['loss']}_t{r['tau']}")
            if ref:
                print(f"{r['loss']}: bs256 {ref['val']:.2f}  bs64 {r['val']:.2f}  change {r['val'] - ref['val']:+.2f}")

    # 4) final models
    fin = [r for n, r in rows.items() if n.startswith("final_")]
    table(sorted(fin, key=lambda r: r["name"]), ["name", "loss", "aug", "ep", "val", "test", "align", "unif", "zstd_scaled"],
          "Final models (k-NN %)")


if __name__ == "__main__":
    main()
