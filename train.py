# train.py — סקריפט ההרצה הראשי לניהול כל שלבי האימון וההערכה

import argparse
import json
import os
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

import config
from datamodule import TinyImageNetDataModule
from model import DenoisingAutoEncoder, EncoderClassifier, build_backbone
from eval_knn import evaluate_knn

torch.set_float32_matmul_precision("medium")


def parse_args():
    # First pass: only look for --config, so its JSON values can become the defaults.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None, help="JSON file with the arguments of one run")
    known, _ = pre.parse_known_args()

    parser = argparse.ArgumentParser(description="Part A: Autoencoder Representations on Tiny-ImageNet", parents=[pre])
    parser.add_argument("--mode", type=str, default=None,
                        choices=["pretrain", "knn", "random_knn", "linear_probe", "finetune", "supervised"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None, help="quick sanity check: limit batches per epoch")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--latent_dim", type=int, default=config.LATENT_DIM)
    parser.add_argument("--noise_std", type=float, default=config.NOISE_STD)
    parser.add_argument("--mask_ratio", type=float, default=config.MASK_RATIO)
    parser.add_argument("--label_fraction", type=float, default=config.LABEL_FRACTION)
    parser.add_argument("--transfer", type=str, default=config.TRANSFER_DATASET)
    parser.add_argument("--encoder_path", type=str, default=config.ENCODER_PATH)
    parser.add_argument("--run_name", type=str, default="default_run")
    parser.add_argument("--seed", type=int, default=42)

    if known.config:
        with open(known.config, encoding="utf-8") as f:
            cfg = json.load(f)
        valid = {a.dest for a in parser._actions}
        bad = set(cfg) - valid
        if bad:
            parser.error(f"unknown keys in {known.config}: {sorted(bad)}")
        parser.set_defaults(**cfg)  # command-line flags still override the file

    args = parser.parse_args()
    if args.mode is None:
        parser.error("--mode is required (give it on the command line or in the --config file)")
    return args


def main():
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)

    num_classes = 100 if args.transfer == "CIFAR100" else config.NUM_CLASSES
    logger = TensorBoardLogger("tb_logs", name=args.run_name, version=args.mode)

    limit_kwargs = {}
    if args.max_batches is not None:
        limit_kwargs = {
            "limit_train_batches": args.max_batches,
            "limit_val_batches": args.max_batches,
            "limit_test_batches": args.max_batches,
        }

    if args.mode == "knn":
        dm = TinyImageNetDataModule(config.EVAL_BATCH_SIZE, config.NUM_WORKERS, transfer_dataset=args.transfer)
        dm.prepare_data()
        dm.setup()
        enc = build_backbone(args.latent_dim)
        enc.load_state_dict(torch.load(args.encoder_path, map_location="cpu", weights_only=True))
        kv = evaluate_knn(enc, dm.train_dataloader(), dm.val_dataloader(), num_classes=num_classes)
        kt = evaluate_knn(enc, dm.train_dataloader(), dm.test_dataloader(), num_classes=num_classes)
        print(f"KNN | {args.run_name} | transfer={args.transfer} | Val: {kv:.4f} | Test: {kt:.4f}")
        return

    if args.mode == "random_knn":
        dm = TinyImageNetDataModule(config.EVAL_BATCH_SIZE, config.NUM_WORKERS, transfer_dataset=args.transfer)
        dm.prepare_data()
        dm.setup()
        random_encoder = build_backbone(args.latent_dim)
        knn_val = evaluate_knn(random_encoder, dm.train_dataloader(), dm.val_dataloader(), num_classes=num_classes)
        knn_test = evaluate_knn(random_encoder, dm.train_dataloader(), dm.test_dataloader(), num_classes=num_classes)
        print(f"[Random Init Encoder] Val k-NN: {knn_val:.4f} | Test k-NN: {knn_test:.4f}")
        return

    if args.mode == "pretrain":
        epochs = args.epochs or config.NUM_EPOCHS
        lr = args.lr or config.LEARNING_RATE
        dm = TinyImageNetDataModule(config.BATCH_SIZE, config.NUM_WORKERS)
        model = DenoisingAutoEncoder(
            learning_rate=lr,
            latent_dim=args.latent_dim,
            noise_std=args.noise_std,
            mask_ratio=args.mask_ratio,
        )
        ckpt_cb = ModelCheckpoint(dirpath=f"checkpoints/{args.run_name}", save_last=True, monitor="val_loss", mode="min")
        trainer = pl.Trainer(
            logger=logger,
            accelerator=config.ACCELERATOR,
            devices=config.DEVICES,
            max_epochs=epochs,
            precision=config.PRECISION,
            callbacks=[ckpt_cb, EarlyStopping(monitor="val_loss", patience=5)],
            **limit_kwargs,
        )
        trainer.fit(model, dm)
        if ckpt_cb.best_model_path:
            model = DenoisingAutoEncoder.load_from_checkpoint(ckpt_cb.best_model_path)
        val_res = trainer.validate(model, dm)
        val_mse = val_res[0]["val_loss"]

        knn_val = evaluate_knn(model.encoder, dm.train_dataloader(), dm.val_dataloader(), num_classes=config.NUM_CLASSES)
        knn_test = evaluate_knn(model.encoder, dm.train_dataloader(), dm.test_dataloader(), num_classes=config.NUM_CLASSES)
        print(f"RESULT | {args.run_name} | noise={args.noise_std} mask={args.mask_ratio} dim={args.latent_dim} lr={lr} | Val MSE: {val_mse:.5f} | Val k-NN: {knn_val:.4f} | Test k-NN: {knn_test:.4f}")

        torch.save(model.encoder.state_dict(), args.encoder_path)
        print(f"Saved encoder weights to {args.encoder_path}")
        return

    # מצבי הערכה Downstream: linear_probe, finetune, supervised
    epochs = args.epochs or config.EVAL_EPOCHS
    dm = TinyImageNetDataModule(
        config.EVAL_BATCH_SIZE,
        config.NUM_WORKERS,
        label_fraction=args.label_fraction,
        transfer_dataset=args.transfer,
    )

    if args.mode == "linear_probe":
        lr = args.lr or config.PROBE_LR
        model = EncoderClassifier(lr, num_classes, args.latent_dim, encoder_path=args.encoder_path, freeze_encoder=True)
    elif args.mode == "finetune":
        lr = args.lr or config.FINETUNE_LR
        model = EncoderClassifier(lr, num_classes, args.latent_dim, encoder_path=args.encoder_path, freeze_encoder=False)
    elif args.mode == "supervised":
        lr = args.lr or config.PROBE_LR
        model = EncoderClassifier(lr, num_classes, args.latent_dim, encoder_path=None, freeze_encoder=False)

    trainer = pl.Trainer(
        logger=logger,
        accelerator=config.ACCELERATOR,
        devices=config.DEVICES,
        max_epochs=epochs,
        precision=config.PRECISION,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5)],
        **limit_kwargs,
    )
    trainer.fit(model, dm)
    test_res = trainer.test(model, dm)
    print(f"DOWNSTREAM | {args.run_name} ({args.mode}, frac={args.label_fraction}, transfer={args.transfer}) | Top-1: {test_res[0]['test_acc_top1']:.4f} | Top-5: {test_res[0]['test_acc_top5']:.4f}")


if __name__ == "__main__":
    main()