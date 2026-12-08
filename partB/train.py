# train.py - entry point of Part B. Every run is launched with its own JSON config:
#     python train.py --config configs/tune/tune_nt_xent_t0.2.json
# Modes: pretrain (SimCLR), knn, linear_probe, selftest. Flags on the command line override the file.

import argparse
import json
import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import EarlyStopping

import config
from augmentations import Augment, parse_recipe
from datamodule import TinyImageNetDataModule
from eval_knn import evaluate_knn
from losses import LOSS_NAMES
from metrics import ssl_metrics
from model import SimCLR, EncoderClassifier, build_backbone

torch.set_float32_matmul_precision("medium")


def parse_args():
    # First pass: only look for --config, so its JSON values can become the defaults.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None, help="JSON file with the arguments of one run")
    known, _ = pre.parse_known_args()

    p = argparse.ArgumentParser(description="Part B: SimCLR losses and augmentations on Tiny-ImageNet", parents=[pre])
    p.add_argument("--mode", type=str, default=None, choices=["pretrain", "knn", "linear_probe", "selftest"])
    p.add_argument("--run_name", type=str, default="default_run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_batches", type=int, default=None, help="quick sanity check: limit batches per epoch")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=config.WEIGHT_DECAY)
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--latent_dim", type=int, default=config.LATENT_DIM)
    p.add_argument("--projector_dim", type=int, default=config.PROJECTOR_DIM)
    p.add_argument("--loss", type=str, default=config.CONTRASTIVE_LOSS, choices=list(LOSS_NAMES))
    p.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    p.add_argument("--margin", type=float, default=config.TRIPLET_MARGIN)
    p.add_argument("--aug", type=str, default=config.AUGMENTATIONS, help="e.g. crop,flip,color,gray,blur | none")
    p.add_argument("--transfer", type=str, default=config.TRANSFER_DATASET)
    p.add_argument("--encoder_path", type=str, default=config.ENCODER_PATH)
    p.add_argument("--out_dir", type=str, default=config.OUT_DIR)
    p.add_argument("--eval_test", action="store_true", help="also report test k-NN (final models only)")
    p.add_argument("--force", action="store_true", help="re-run even if the result is already in results_partB.txt")

    if known.config:
        with open(known.config, encoding="utf-8") as f:
            cfg = json.load(f)
        valid = {a.dest for a in p._actions}
        bad = set(cfg) - valid
        if bad:
            p.error(f"unknown keys in {known.config}: {sorted(bad)}")
        p.set_defaults(**cfg)  # command-line flags still override the file

    args = p.parse_args()
    if args.mode is None:
        p.error("--mode is required (give it on the command line or in the --config file)")
    return args


def already_done(results_path, run_name):
    if not os.path.exists(results_path):
        return False
    with open(results_path, encoding="utf-8") as f:
        return any(f"| {run_name} |" in line or f"| {run_name} (" in line for line in f)


def write_result(results_path, line):
    print(line, flush=True)
    with open(results_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    if args.mode == "selftest":
        import selftest
        selftest.run()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, "results_partB.txt")
    if not args.force and already_done(results_path, args.run_name):
        print(f"[skip] {args.run_name} is already in {results_path} (use --force to re-run)")
        return

    enc_path = args.encoder_path if os.path.isabs(args.encoder_path) else os.path.join(args.out_dir, args.encoder_path)
    num_classes = 100 if args.transfer == "CIFAR100" else config.NUM_CLASSES
    logger = TensorBoardLogger(os.path.join(args.out_dir, "tb_logs"), name=args.run_name, version=args.mode)
    limit_kwargs = {}
    if args.max_batches is not None:
        limit_kwargs = {"limit_train_batches": args.max_batches, "limit_val_batches": args.max_batches,
                        "limit_test_batches": args.max_batches}

    # ------------------------------------------------------------------ SimCLR pre-training
    if args.mode == "pretrain":
        epochs = args.epochs or config.NUM_EPOCHS
        lr = args.lr or config.LEARNING_RATE
        aug = Augment(args.aug)
        dm = TinyImageNetDataModule(args.batch_size, config.NUM_WORKERS, two_view=True, augment=aug,
                                    data_dir=config.DATA_DIR)
        model = SimCLR(learning_rate=lr, latent_dim=args.latent_dim, projector_dim=args.projector_dim,
                       loss_name=args.loss, temperature=args.temperature, margin=args.margin,
                       weight_decay=args.weight_decay)
        trainer = pl.Trainer(
            logger=logger, accelerator=config.ACCELERATOR, devices=config.DEVICES, max_epochs=epochs,
            precision=config.PRECISION, enable_checkpointing=False, num_sanity_val_steps=0,
            limit_val_batches=0, log_every_n_steps=10,
            limit_train_batches=args.max_batches if args.max_batches is not None else 1.0,
        )
        trainer.fit(model, dm)
        torch.save(model.encoder.state_dict(), enc_path)
        torch.save(model.projector.state_dict(), enc_path.replace(".pt", "_proj.pt"))

        dm.setup()
        knn_val = evaluate_knn(model.encoder, dm.bank_dataloader(), dm.val_dataloader(), num_classes=config.NUM_CLASSES)
        knn_test = (evaluate_knn(model.encoder, dm.bank_dataloader(), dm.test_dataloader(), num_classes=config.NUM_CLASSES)
                    if args.eval_test else None)
        try:
            m = ssl_metrics(model, dm.val_images(), aug)
        except Exception as e:      # never lose the k-NN result because of a metrics problem
            import traceback
            traceback.print_exc()
            print(f"[warning] ssl_metrics failed: {e}")
            m = {"alignment": float("nan"), "uniformity": float("nan"), "z_std": float("nan"), "z_std_scaled": float("nan")}
        aug_str = ",".join(parse_recipe(args.aug)) or "none"
        extra = f" margin={args.margin}" if args.loss == "triplet" else ""
        test_str = f"{knn_test:.4f}" if knn_test is not None else "n/a"
        write_result(results_path,
                     f"RESULT | {args.run_name} | loss={args.loss} tau={args.temperature}{extra} aug={aug_str} "
                     f"bs={args.batch_size} ep={epochs} seed={args.seed} | Val k-NN: {knn_val:.4f} | Test k-NN: {test_str} | "
                     f"align={m['alignment']:.4f} unif={m['uniformity']:.4f} zstd={m['z_std']:.4f} "
                     f"zstd_scaled={m['z_std_scaled']:.3f}")
        print(f"Saved encoder weights to {enc_path}")
        return

    # ------------------------------------------------------------------ k-NN of a saved encoder
    if args.mode == "knn":
        dm = TinyImageNetDataModule(config.EVAL_BATCH_SIZE, config.NUM_WORKERS, transfer_dataset=args.transfer,
                                    data_dir=config.DATA_DIR)
        dm.prepare_data()
        dm.setup()
        enc = build_backbone(args.latent_dim)
        enc.load_state_dict(torch.load(enc_path, map_location="cpu", weights_only=True))
        kv = evaluate_knn(enc, dm.bank_dataloader(), dm.val_dataloader(), num_classes=num_classes)
        kt = evaluate_knn(enc, dm.bank_dataloader(), dm.test_dataloader(), num_classes=num_classes)
        write_result(results_path, f"KNN | {args.run_name} | transfer={args.transfer} | Val: {kv:.4f} | Test: {kt:.4f}")
        return

    # ------------------------------------------------------------------ linear probe (frozen encoder)
    if args.mode == "linear_probe":
        epochs = args.epochs or config.EVAL_EPOCHS
        lr = args.lr or config.PROBE_LR
        dm = TinyImageNetDataModule(config.EVAL_BATCH_SIZE, config.NUM_WORKERS, transfer_dataset=args.transfer,
                                    data_dir=config.DATA_DIR)
        model = EncoderClassifier(lr, num_classes, args.latent_dim, encoder_path=enc_path, freeze_encoder=True)
        trainer = pl.Trainer(
            logger=logger, accelerator=config.ACCELERATOR, devices=config.DEVICES, max_epochs=epochs,
            precision=config.PRECISION, enable_checkpointing=False,
            callbacks=[EarlyStopping(monitor="val_loss", patience=5)], **limit_kwargs,
        )
        trainer.fit(model, dm)
        res = trainer.test(model, dm)
        write_result(results_path,
                     f"DOWNSTREAM | {args.run_name} (linear_probe, transfer={args.transfer}) | "
                     f"Top-1: {res[0]['test_acc_top1']:.4f} | Top-5: {res[0]['test_acc_top5']:.4f}")
        return


if __name__ == "__main__":
    main()
