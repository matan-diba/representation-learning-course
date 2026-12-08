# model.py - backbone (identical to Part A), SimCLR LightningModule and the downstream classifier

import torch
import torch.nn.functional as F
from torch import nn, optim
import pytorch_lightning as pl
import torchmetrics
from losses import compute_loss


def to_float_img(x):
    return x.float() / 255.0 if x.dtype == torch.uint8 else x


def build_backbone(latent_dim):
    """Compact CNN encoder for 64x64 RGB images (same encoder as Part A). Output = h."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(128 * 8 * 8, latent_dim),
    )


class SimCLR(pl.LightningModule):
    """SimCLR: two augmented views per image -> encoder f -> h -> projector g -> z -> contrastive loss.

    The encoder is exactly the Part A backbone, so a saved encoder loads in EncoderClassifier.
    The projector (Linear -> ReLU -> Linear, hidden layer 4x wider) is only used for the loss.
    The two views go through the encoder in ONE forward pass, so BatchNorm sees both of them.
    """

    def __init__(self, learning_rate, latent_dim, projector_dim, loss_name, temperature, margin,
                 weight_decay=1e-6):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.weight_decay = weight_decay
        self.loss_name = loss_name
        self.temperature = temperature
        self.margin = margin
        self.encoder = build_backbone(latent_dim)
        self.projector = nn.Sequential(
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )

    def project(self, x):
        """x in [0, 1] -> z (used by the metrics and the self-test)."""
        return self.projector(self.encoder(to_float_img(x)))

    def training_step(self, batch, batch_idx):
        (x1, x2), _ = batch                        # two augmented views, labels unused
        z = self.projector(self.encoder(torch.cat([x1, x2], dim=0)))
        z1, z2 = z.float().chunk(2, dim=0)
        loss = compute_loss(self.loss_name, z1, z2, self.temperature, self.margin)
        with torch.no_grad():
            z1n, z2n = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
            self.log("train_pos_sim", (z1n * z2n).sum(dim=1).mean(), on_step=False, on_epoch=True)
            self.log("train_z_std", torch.cat([z1n, z2n]).std(dim=0).mean(), on_step=False, on_epoch=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.trainer.max_epochs))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}


class EncoderClassifier(pl.LightningModule):
    """Pre-trained (or random) encoder + linear head; top-1 and top-5 accuracy."""

    def __init__(self, learning_rate, num_classes, latent_dim, encoder_path=None, freeze_encoder=False):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.freeze_encoder = freeze_encoder

        self.encoder = build_backbone(latent_dim)
        if encoder_path is not None:
            state_dict = torch.load(encoder_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state_dict)

        self.head = nn.Linear(latent_dim, num_classes)

        if self.freeze_encoder:
            self.encoder.eval()
            for p in self.encoder.parameters():
                p.requires_grad = False

        self.loss_fn = nn.CrossEntropyLoss()
        self.acc_top1 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=1)
        self.acc_top5 = torchmetrics.Accuracy(task="multiclass", num_classes=num_classes, top_k=5)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, x):
        x = to_float_img(x)
        h = self.encoder(x)
        return self.head(h)

    def training_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc_top1", self.acc_top1(scores, y), on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc_top1", self.acc_top1(scores, y), on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc_top5", self.acc_top5(scores, y), on_step=False, on_epoch=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss, scores, y = self._common_step(batch)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_acc_top1", self.acc_top1(scores, y), on_step=False, on_epoch=True)
        self.log("test_acc_top5", self.acc_top5(scores, y), on_step=False, on_epoch=True)
        return loss

    def _common_step(self, batch):
        x, y = batch
        scores = self.forward(x)
        loss = self.loss_fn(scores, y)
        return loss, scores, y

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        return optim.Adam(params, lr=self.lr)
