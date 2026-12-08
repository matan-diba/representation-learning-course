# Part B - Contrastive losses and augmentations in SimCLR (Tiny-ImageNet, transfer to CIFAR-100)

Self-contained folder in the style of the course repo. Every run is launched by `train.py` with its own JSON file in `configs/`.
Same data split, encoder and evaluation protocol as Part A (`../partA`).

| file | content |
|---|---|
| `config.py` | defaults |
| `datamodule.py` | `TinyImageNetDataModule`: 90k/10k/10k split; for SimCLR it makes two GPU-augmented views of every training batch |
| `augmentations.py` | batched GPU augmentations: crop, flip, colour jitter, grayscale, blur (`Augment("crop,color")`) |
| `losses.py` | NT-Xent, NT-Logistic, DCL (and margin triplet) |
| `model.py` | `SimCLR` LightningModule (encoder identical to Part A + projector), `EncoderClassifier` (linear probe) |
| `metrics.py` | alignment, uniformity, per-dimension std of z_hat (collapse check) |
| `eval_knn.py` | weighted k-NN (k=20, cosine, temperature 0.07) |
| `train.py` | entry point; modes `pretrain`, `knn`, `linear_probe`, `selftest` |
| `make_configs.py` | writes the JSON configs of each stage |
| `analyze_results.py`, `viz_augmentations.py` | tables, augmentation heat-map, augmentation examples |

## Quick start
```bash
cd partB
pip install -r requirements.txt
python train.py --mode selftest                                   # 10-second sanity check, no data needed
python train.py --config configs/tune/tune_nt_xent_t0.2.json --max_batches 5 --epochs 2 --out_dir /tmp/smoke
```
Outputs (encoders, TensorBoard logs, `results_partB.txt`) go to `--out_dir` (default `outputs/`). A run whose name is already
in `results_partB.txt` is skipped, so an interrupted sweep can simply be restarted (`--force` re-runs).

## Stages (what was run, in order)
```bash
python make_configs.py tune                                   # 3 losses x tau in {0.1, 0.2, 0.5}, 30 epochs (proxy), selection by val k-NN
for f in configs/tune/*.json; do python train.py --config $f; done
python make_configs.py aug --tau <best NT-Xent tau>            # singles, all pairs, default recipe, none
for f in configs/aug/*.json; do python train.py --config $f; done
python make_configs.py batch --taus nt_xent=..,nt_logistic=..,dcl=..    # second batch size (64)
python make_configs.py final --taus ... --best_loss ... --best_aug ... --epochs 100   # full runs + evaluations
python analyze_results.py --results outputs/results_partB.txt --out figs
```
Seeds are fixed (`--seed`, default 42). Datasets and checkpoints are not committed.
