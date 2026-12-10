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
All commands are run from `partB/`; `$OUT` is the output folder (encoders, TensorBoard logs, `results_partB.txt`).
```bash
# 1) temperature tuning, 30-epoch proxy runs, selection by validation k-NN + collapse check
python make_configs.py tune          # NT-Xent, DCL: tau in {0.02,0.05,0.1,0.2,0.5}; NT-Logistic: {0.1,0.2,0.5}
for f in configs/tune/*.json; do python train.py --config $f --out_dir $OUT; done

# 2) augmentation ablation with NT-Xent (tau = 0.05): 5 singles, 10 pairs, all five, none
python make_configs.py aug --tau 0.05
for f in configs/aug/*.json; do python train.py --config $f --out_dir $OUT; done

# 3) second batch size (64) for each loss
python make_configs.py batch --taus nt_xent=0.05,nt_logistic=0.2,dcl=0.02
for f in configs/batch/*.json; do python train.py --config $f --out_dir $OUT; done

# 4) final models (100 epochs) + k-NN and linear probe on Tiny-ImageNet and CIFAR-100
python make_configs.py final --taus nt_xent=0.05,nt_logistic=0.2,dcl=0.02 --best_loss nt_xent --best_aug crop,color --epochs 100
for f in configs/final/*.json configs/eval/*.json; do python train.py --config $f --out_dir $OUT; done

# tables and figures
python viz_augmentations.py --out $OUT/figs/aug_examples.png
python analyze_results.py --results $OUT/results_partB.txt --out $OUT/figs
```
The generated configs of every stage are committed in `configs/`. `results/results_partB.txt` holds one line per run
(validation/test k-NN, alignment, uniformity, collapse check, linear probe). `notebooks/colab_launcher_partB.ipynb` is a thin Colab
launcher that runs the same commands in the background.

## Selected settings
NT-Xent tau 0.05, DCL tau 0.02, NT-Logistic tau 0.2 (NT-Xent tau 0.02 has a higher k-NN but fails the collapse check); best augmentation
recipe `crop,color`. Seeds are fixed (`--seed`, default 42). Datasets and checkpoints are not committed.
