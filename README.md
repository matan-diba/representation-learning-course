# Part A – Denoising Autoencoder representations on Tiny-ImageNet (+ transfer to CIFAR-100)

Self-contained folder in the style of the course repo (`lec3`–`lec6`): `config.py`, `datamodule.py`, `model.py`, `train.py` plus `eval_knn.py`.
Every experiment is launched by `train.py` with its own JSON file in `configs/`.

## Files
| file | content |
|---|---|
| `config.py` | default hyper-parameters, paths |
| `datamodule.py` | `TinyImageNetDataModule` (LightningDataModule): 90k train / 10k val (50 per class, seed 42) / official `valid` = test; label fractions 1/10/100%; CIFAR-100 resized to 64x64 |
| `model.py` | `DenoisingAutoEncoder` (σ = noise_std, p = mask_ratio; σ=p=0 gives the vanilla AE) and `EncoderClassifier` (linear probe / fine-tune / supervised) |
| `eval_knn.py` | weighted k-NN (k=20, cosine, temperature 0.07) |
| `train.py` | entry point. Modes: `pretrain`, `knn`, `random_knn`, `linear_probe`, `finetune`, `supervised` |
| `configs/*.json` | one file per run |
| `run_all.sh` | runs everything in the order used for the report |
| `notebooks/colab_launcher.ipynb` | thin Colab launcher (clone, install, run) |

## Quick start
```bash
cd partA
pip install -r requirements.txt
python train.py --config configs/dae_s42.json            # train the final DAE (seed 42)
python train.py --config configs/dae_s42_knn_tiny.json   # k-NN of the saved encoder
tensorboard --logdir tb_logs
```
A flag on the command line overrides the config file, e.g. `--max_batches 5` for a fast sanity check.
Seeds are fixed through `--seed` (42/43/44). The data are downloaded automatically (Tiny-ImageNet from Hugging Face, CIFAR-100 from torchvision).
Datasets and checkpoints are not committed. Logs: `results_partA.txt` (all printed results) and `logs/` (TensorBoard).

## Reproducing the report
`bash run_all.sh` (several hours on a free Colab T4; the three pre-training seeds dominate the time).
Run names in the logs match the names of the files in `configs/`.
