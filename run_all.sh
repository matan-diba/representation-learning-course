#!/usr/bin/env bash
# Reproduces every number in the Part A report. Run from inside partA/.
# Full run takes several hours on a free Colab T4. Every run = one JSON file in configs/.
set -e
export PYTHONPATH=.
run() { python -u train.py --config "configs/$1.json" | tee -a results_partA.txt; }

# 1) Tuning trials (20-epoch proxy), selected by validation k-NN
for c in tune_vanilla tune_dae_n010 tune_dae_n020 tune_dae_n015_d128 tune_dae_hybrid; do run $c; done

# 2) Final pre-training, 3 seeds
for s in 42 43 44; do run dae_s$s; run vanilla_s$s; done

# 3) Random-init encoder (baseline 1)
python -c "import torch; from model import build_backbone; torch.manual_seed(42); torch.save(build_backbone(256).state_dict(), 'random.pt')"

# 4) Evaluation on Tiny-ImageNet and transfer to CIFAR-100
for E in random dae_s42 vanilla_s42; do
  run ${E}_knn_tiny; run ${E}_lp_tiny
  for F in 0.01 0.10 1.00; do run ${E}_ft${F}_tiny; done
  run ${E}_knn_c100; run ${E}_lp_c100; run ${E}_ft_c100
done

# 5) Supervised-from-scratch baseline
for F in 0.01 0.10 1.00; do run sup_lr3e4_${F}; done
run sup_c100
