#!/usr/bin/env python
"""
Train a 2D CNN (U-Net style) to predict full facies cross-sections from synthetic wells.

Input dataset: produced by run_05_buildxsdata.py
    ./data_xs/xs_train.npz
    ./data_xs/xs_test.npz

Each .npz contains:
    X: [N, C, nz, H] float32
    y: [N, nz, H]    int64 (facies IDs, with -1 as ignore/NA)
    n_classes: int32 (max valid facies ID + 1, excluding NA)

The network:
    - U-Net style fully-convolutional network
    - keeps same (nz, H) resolution
    - outputs [N, n_classes, nz, H]
    - trained with per-cell cross-entropy
      * ignore_index = -1 (NA / outside grid and wells)
      * wells are masked from the loss/metrics (between-well accuracy)
"""

import os
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------- Dataset wrappers ---------------- #

class CrossSectionDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X: [N, C, nz, H], float32
        y: [N, nz, H],    int64 (facies IDs, -1 = ignore)
        """
        assert X.ndim == 4, f"X should be [N,C,nz,H], got {X.shape}"
        assert y.ndim == 3, f"y should be [N,nz,H], got {y.shape}"
        assert X.shape[0] == y.shape[0], "X and y must have same N"

        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ---------------- U-Net style model ---------------- #

class ConvBlock(nn.Module):
    """Two 3×3 convs with ReLU."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetSegNet(nn.Module):
    """
    2D U-Net for segmentation with pooling only in the horizontal direction.

    Input  : [N, C_in, nz, H]
    Output : [N, n_classes, nz, H]
    """

    def __init__(self, in_channels: int, n_classes: int, base_channels: int = 32):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_channels)          # -> [B, 32, nz, H]
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # halve H

        self.enc2 = ConvBlock(base_channels, base_channels * 2)    # -> [B, 64, nz, H/2]
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)  # -> [B, 128, nz, H/4]
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        # Bottleneck
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)  # [B, 256, nz, H/8]

        # Decoder
        self.up3 = nn.ConvTranspose2d(
            base_channels * 8, base_channels * 4, kernel_size=(1, 2), stride=(1, 2)
        )
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, kernel_size=(1, 2), stride=(1, 2)
        )
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, kernel_size=(1, 2), stride=(1, 2)
        )
        self.dec1 = ConvBlock(base_channels * 2, base_channels)

        self.out_conv = nn.Conv2d(base_channels, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)          # [B, 32, nz, H]
        p1 = self.pool1(e1)        # [B, 32, nz, H/2]

        e2 = self.enc2(p1)         # [B, 64, nz, H/2]
        p2 = self.pool2(e2)        # [B, 64, nz, H/4]

        e3 = self.enc3(p2)         # [B, 128, nz, H/4]
        p3 = self.pool3(e3)        # [B, 128, nz, H/8]

        # Bottleneck
        b = self.bottleneck(p3)    # [B, 256, nz, H/8]

        # Decoder
        u3 = self.up3(b)           # [B, 128, nz, H/4]
        # concatenate with e3 along channels
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # [B, 128, nz, H/4]

        u2 = self.up2(d3)          # [B, 64, nz, H/2]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 64, nz, H/2]

        u1 = self.up1(d2)          # [B, 32, nz, H]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 32, nz, H]

        out = self.out_conv(d1)    # [B, n_classes, nz, H]
        return out


# ---------------- Training utilities ---------------- #

@dataclass
class TrainConfig:
    batch_size: int = 4   # smaller batch, model is bigger now
    n_epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    num_workers: int = 0  # set >0 if you want dataloader workers


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for Xb, yb in loader:
        Xb = Xb.to(device)  # [B,C,nz,H]
        yb = yb.to(device)  # [B,nz,H]

        # channel index 2 is well_mask from buildxsdata (z, x, well_mask, obs_facies)
        well_mask = (Xb[:, 2] > 0.5)                # [B,nz,H], bool
        valid_mask = (yb != -1) & (~well_mask)      # only between-well, non-NA cells
        num_valid = valid_mask.sum().item()
        if num_valid == 0:
            continue

        # For the loss, mark wells & NA as ignore_index (-1)
        yb_for_loss = yb.clone()
        yb_for_loss[~valid_mask] = -1

        optimizer.zero_grad()
        logits = model(Xb)  # [B, C, nz, H]

        loss = criterion(logits, yb_for_loss)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * num_valid

        preds = logits.argmax(dim=1)  # [B, nz, H]
        correct = ((preds == yb) & valid_mask).sum().item()
        running_correct += correct
        running_total += num_valid

    if running_total == 0:
        return float("nan"), float("nan")

    avg_loss = running_loss / running_total
    acc = running_correct / running_total
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for Xb, yb in loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        well_mask = (Xb[:, 2] > 0.5)
        valid_mask = (yb != -1) & (~well_mask)
        num_valid = valid_mask.sum().item()
        if num_valid == 0:
            continue

        yb_for_loss = yb.clone()
        yb_for_loss[~valid_mask] = -1

        logits = model(Xb)
        loss = criterion(logits, yb_for_loss)

        running_loss += loss.item() * num_valid

        preds = logits.argmax(dim=1)
        correct = ((preds == yb) & valid_mask).sum().item()
        running_correct += correct
        running_total += num_valid

    if running_total == 0:
        return float("nan"), float("nan")

    avg_loss = running_loss / running_total
    acc = running_correct / running_total
    return avg_loss, acc


def main():
    data_root = os.path.join(HERE, "..", "data_xs")
    train_path = os.path.join(data_root, "xs_train.npz")
    test_path = os.path.join(data_root, "xs_test.npz")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise RuntimeError(
            "xs_train.npz or xs_test.npz not found. "
            "Make sure you've run run_05_buildxsdata.py."
        )

    train_npz = np.load(train_path)
    test_npz = np.load(test_path)

    X_train, y_train = train_npz["X"], train_npz["y"]
    X_test, y_test = test_npz["X"], test_npz["y"]
    n_classes_train = int(train_npz["n_classes"])
    n_classes_test = int(test_npz["n_classes"])
    n_classes = max(n_classes_train, n_classes_test)

    print(f"Train X: {X_train.shape}, y: {y_train.shape}, n_classes: {n_classes_train}")
    print(f"Test  X: {X_test.shape},  y: {y_test.shape},  n_classes: {n_classes_test}")
    print(f"Using n_classes = {n_classes}")

    in_channels = X_train.shape[1]

    # ---------- compute class weights from training facies ---------- #
    valid = y_train[y_train >= 0].ravel()
    counts = np.bincount(valid, minlength=n_classes)
    freq = counts / counts.sum()
    print("Class frequencies (train, facies ID -> fraction):")
    for cid, f in enumerate(freq):
        print(f"  {cid}: {f:.4f}")
    eps = 1e-6
    raw_weights = 1.0 / (freq + eps)
    raw_weights[freq == 0] = 0.0
    class_weights = raw_weights / raw_weights.mean()
    print("Class weights used in loss (facies ID -> weight):")
    for cid, w in enumerate(class_weights):
        print(f"  {cid}: {w:.3f}")

    # Datasets & loaders
    train_ds = CrossSectionDataset(X_train, y_train)
    test_ds = CrossSectionDataset(X_test, y_test)

    cfg = TrainConfig()
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = UNetSegNet(in_channels=in_channels, n_classes=n_classes).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    class_weights_t = torch.from_numpy(class_weights.astype(np.float32)).to(device)
    criterion = nn.CrossEntropyLoss(
        ignore_index=-1,
        weight=class_weights_t,
    )

    best_test_acc = 0.0
    model_dir = os.path.join(HERE, "..", "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "cnn_from_wells.pt")

    for epoch in range(1, cfg.n_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(
            f"Epoch {epoch:03d} "
            f"| train loss {train_loss:.4f}, acc {train_acc:.4f} "
            f"| test loss {test_loss:.4f}, acc {test_acc:.4f}"
        )

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "in_channels": in_channels,
                    "n_classes": n_classes,
                },
                model_path,
            )
            print(f"  -> New best test acc, model saved to {model_path}")

    print(f"Best test accuracy over {cfg.n_epochs} epochs: {best_test_acc:.4f}")


if __name__ == "__main__":
    main()
