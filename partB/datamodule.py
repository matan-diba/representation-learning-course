# datamodule.py - Tiny-ImageNet (and CIFAR-100 for transfer) as a LightningDataModule.
# Same split as Part A: 90k train / 10k validation (50 per class, seed 42) / official `valid` = test.
# For SimCLR the module also turns every training batch into two augmented views, on the GPU.

import os
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader, Subset
import torchvision.transforms as T
import torchvision.datasets as datasets
import pytorch_lightning as pl
from datasets import load_dataset


def hf_to_tensors(hf_split):
    """All images as one uint8 tensor [N, 3, 64, 64] (about 1.1 GB for 100k images) plus labels."""
    n = len(hf_split)
    imgs = torch.empty((n, 3, 64, 64), dtype=torch.uint8)
    labels = torch.tensor(hf_split["label"], dtype=torch.long)
    for i, item in enumerate(hf_split):
        arr = np.array(item["image"].convert("RGB"), dtype=np.uint8)
        imgs[i] = torch.from_numpy(arr).permute(2, 0, 1)
    return imgs, labels


class TinyImageNetDataModule(pl.LightningDataModule):
    def __init__(self, batch_size, num_workers=0, label_fraction=1.0, transfer_dataset=None,
                 data_dir="dataset/", two_view=False, augment=None):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = 0
        self.label_fraction = label_fraction
        self.transfer_dataset = transfer_dataset
        self.data_dir = data_dir
        self.two_view = two_view      # True: training batches become ((view1, view2), label)
        self.augment = augment        # callable: float images in [0,1] -> augmented float images
        self._cached_tiny = None

    # ---- data loading -------------------------------------------------------------------
    def _load_tiny(self):
        """Decode the images once and cache them as a .pt file, so later runs start in seconds."""
        cache = os.path.join(self.data_dir, "tiny_imagenet_uint8.pt")
        if os.path.exists(cache):
            return torch.load(cache, map_location="cpu")
        ds = load_dataset("zh-plus/tiny-imagenet")
        train_imgs, train_labels = hf_to_tensors(ds["train"])
        test_imgs, test_labels = hf_to_tensors(ds["valid"])
        out = (train_imgs, train_labels, test_imgs, test_labels)
        os.makedirs(self.data_dir, exist_ok=True)
        torch.save(out, cache)
        return out

    def prepare_data(self):
        if self.transfer_dataset is None:
            load_dataset("zh-plus/tiny-imagenet")
        elif self.transfer_dataset == "CIFAR100":
            os.makedirs(self.data_dir, exist_ok=True)
            datasets.CIFAR100(self.data_dir, train=True, download=True)
            datasets.CIFAR100(self.data_dir, train=False, download=True)

    def setup(self, stage=None):
        if self.transfer_dataset is not None:
            self._setup_transfer()
            return
        if self._cached_tiny is None:
            self._cached_tiny = self._load_tiny()
        train_imgs, train_labels, test_imgs, test_labels = self._cached_tiny

        # balanced, deterministic split: 50 validation images per class
        generator = torch.Generator().manual_seed(42)
        class_indices = {c: [] for c in range(200)}
        for idx, y in enumerate(train_labels.tolist()):
            class_indices[y].append(idx)
        train_indices, val_indices = [], []
        for c in range(200):
            perm = torch.randperm(len(class_indices[c]), generator=generator).tolist()
            shuffled = [class_indices[c][i] for i in perm]
            val_indices.extend(shuffled[:50])
            train_indices.extend(shuffled[50:])

        if self.label_fraction < 1.0:
            sub_train = []
            n_per_class = max(1, int(450 * self.label_fraction))
            labels_list = train_labels.tolist()
            for c in range(200):
                c_train = [idx for idx in train_indices if labels_list[idx] == c]
                sub_train.extend(c_train[:n_per_class])
            train_indices = sub_train

        full_train_ds = TensorDataset(train_imgs, train_labels)
        self.train_ds = Subset(full_train_ds, train_indices)
        self.val_ds = Subset(full_train_ds, val_indices)
        self.test_ds = TensorDataset(test_imgs, test_labels)

    def _setup_transfer(self):
        transform = T.Compose([T.Resize((64, 64)), T.ToTensor()])
        if self.transfer_dataset == "CIFAR100":
            full_train = datasets.CIFAR100(self.data_dir, train=True, transform=transform, download=False)
            self.test_ds = datasets.CIFAR100(self.data_dir, train=False, transform=transform, download=False)
            generator = torch.Generator().manual_seed(42)
            self.train_ds, self.val_ds = torch.utils.data.random_split(full_train, [45000, 5000], generator=generator)
        else:
            raise ValueError(f"Unsupported transfer dataset: {self.transfer_dataset}")

    def val_images(self):
        """The 10k validation images as a uint8 tensor (for alignment / uniformity)."""
        base = self.val_ds.dataset.tensors[0]
        return base[torch.tensor(self.val_ds.indices)]

    # ---- two augmented views, on the GPU, only while training ----------------------------
    def on_after_batch_transfer(self, batch, dataloader_idx):
        trainer = getattr(self, "trainer", None)
        if self.two_view and trainer is not None and trainer.training:
            x, y = batch
            x = x.float() / 255.0
            return (self.augment(x), self.augment(x)), y
        return batch

    # ---- loaders --------------------------------------------------------------------------
    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True,
                          pin_memory=True, drop_last=self.two_view)

    def bank_dataloader(self):
        """The training images in a fixed order, no dropped batch (memory bank for k-NN)."""
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True)
