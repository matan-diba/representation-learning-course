# datamodule.py — טעינה מהירה לזיכרון וחלוקה דטרמיניסטית של הנתונים

import torch
from torch.utils.data import TensorDataset, DataLoader, Subset
import torchvision.transforms as T
import torchvision.datasets as datasets
import pytorch_lightning as pl
from datasets import load_dataset
import numpy as np


def hf_to_tensors(hf_split):
    """טוען את כל התמונות לטנזור uint8 קומפקטי ב-RAM (~1.1GB עבור 100 אלף תמונות)."""
    n = len(hf_split)
    imgs = torch.empty((n, 3, 64, 64), dtype=torch.uint8)
    labels = torch.tensor(hf_split["label"], dtype=torch.long)
    for i, item in enumerate(hf_split):
        arr = np.asarray(item["image"].convert("RGB"), dtype=np.uint8)
        imgs[i] = torch.from_numpy(arr).permute(2, 0, 1)
    return imgs, labels


class TinyImageNetDataModule(pl.LightningDataModule):
    """DataModule מהיר מבוסס-RAM עבור Tiny-ImageNet ו-CIFAR-100."""

    def __init__(self, batch_size, num_workers=0, label_fraction=1.0, transfer_dataset=None, data_dir="dataset/"):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = 0  # הנתונים כבר ב-RAM; 0 מונע תקורת ריבוי-תהליכים
        self.label_fraction = label_fraction
        self.transfer_dataset = transfer_dataset
        self.data_dir = data_dir
        self._cached_tiny = None

    def prepare_data(self):
        if self.transfer_dataset is None:
            load_dataset("zh-plus/tiny-imagenet")
        elif self.transfer_dataset == "CIFAR100":
            datasets.CIFAR100(self.data_dir, train=True, download=True)
            datasets.CIFAR100(self.data_dir, train=False, download=True)

    def setup(self, stage=None):
        if self.transfer_dataset is not None:
            self._setup_transfer()
            return

        if self._cached_tiny is None:
            ds = load_dataset("zh-plus/tiny-imagenet")
            train_imgs, train_labels = hf_to_tensors(ds["train"])
            test_imgs, test_labels = hf_to_tensors(ds["valid"])
            self._cached_tiny = (train_imgs, train_labels, test_imgs, test_labels)

        train_imgs, train_labels, test_imgs, test_labels = self._cached_tiny

        # פיצול מאוזן ודטרמיניסטי: 50 תמונות ולידציה לכל מחלקה (10,000 סה"כ)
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

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_ds, batch_size=self.batch_size, shuffle=False, pin_memory=True)
