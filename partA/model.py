# model.py — ארכיטקטורת Backbone, מודל Denoising Autoencoder ומסווג Downstream

import torch
import torch.nn.functional as F
from torch import nn, optim
import pytorch_lightning as pl
import torchmetrics
import torchvision


def to_float_img(x):
    return x.float() / 255.0 if x.dtype == torch.uint8 else x


def build_backbone(latent_dim):
    """מקודד CNN קומפקטי מותאם לרזולוציית 64x64 RGB."""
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


class DenoisingAutoEncoder(pl.LightningModule):
    """Denoising Autoencoder (הופך ל-Vanilla AE כאשר noise_std=0 ו-mask_ratio=0)."""

    def __init__(self, learning_rate, latent_dim, noise_std=0.1, mask_ratio=0.0):
        super().__init__()
        self.save_hyperparameters()
        self.lr = learning_rate
        self.noise_std = noise_std
        self.mask_ratio = mask_ratio

        self.encoder = build_backbone(latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
        self.loss_fn = nn.MSELoss()

    def corrupt(self, x):
        x_noisy = x
        if self.noise_std > 0:
            x_noisy = x_noisy + torch.randn_like(x_noisy) * self.noise_std
        if self.mask_ratio > 0:
            mask = (torch.rand_like(x_noisy[:, :1, :, :]) > self.mask_ratio).float()
            x_noisy = x_noisy * mask
        return torch.clamp(x_noisy, 0.0, 1.0)

    def forward(self, x):
        x = to_float_img(x)
        h = self.encoder(x)
        return self.decoder(h)

    def training_step(self, batch, batch_idx):
        loss, recon, x, x_in = self._common_step(batch, apply_corruption=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        if batch_idx == 0:
            self._log_reconstructions(x_in, recon, "train_reconstructions")
        return loss

    def validation_step(self, batch, batch_idx):
        loss, recon, x, _ = self._common_step(batch, apply_corruption=False)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        if batch_idx == 0 and not self.trainer.sanity_checking:
            self._log_reconstructions(x, recon, "val_reconstructions")
        return loss

    def test_step(self, batch, batch_idx):
        loss, recon, x, _ = self._common_step(batch, apply_corruption=False)
        self.log("test_loss", loss, on_step=False, on_epoch=True)
        return loss

    def _common_step(self, batch, apply_corruption=True):
        x, _ = batch
        x = to_float_img(x)
        x_in = self.corrupt(x) if apply_corruption else x
        recon = self.decoder(self.encoder(x_in))
        loss = self.loss_fn(recon, x)
        return loss, recon, x, x_in

    def _log_reconstructions(self, x, recon, tag):
        if self.logger is None:
            return
        n = min(8, x.size(0))
        images = torch.cat([x[:n], recon[:n]]).detach().float().cpu()
        grid = torchvision.utils.make_grid(images, nrow=n)
        self.logger.experiment.add_image(tag, grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.lr)


class EncoderClassifier(pl.LightningModule):
    """מקודד מאומן מראש (או אקראי) + ראש סיווג לינארי (Top-1 ו-Top-5)."""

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
