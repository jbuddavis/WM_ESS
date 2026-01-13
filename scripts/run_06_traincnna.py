#!/usr/bin/env python
"""
Train a 2D CNN (U-Net style) to predict full facies cross-sections from synthetic wells.

Input dataset: produced by UPDATED run_05_buildxsdata.py
    ./data_xs/xs_base_train.npz
    ./data_xs/xs_base_test.npz

Each base .npz contains:
    X_base: [N, 2, nz, H] float32  (z_norm, x_norm)
    y:      [N, nz, H]    int16    (train labels {0..3}, -1 ignore)
    n_classes: 4
    ignore_index: -1

This script injects wells ON THE FLY per sample:
    X = [z_norm, x_norm, well_mask, obs_onehot(4 channels)]
    => in_channels = 2 + 1 + 4 = 7
"""

import os
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pyess.datasets_xs_2d import load_xs_base_npz, XsWellsOnTheFlyDataset
from pyess.wells_2d import WellSpec2D

HERE = os.path.dirname(os.path.abspath(__file__))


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

    Input  : [B, C_in, nz, H]
    Output : [B, n_classes, nz, H]
    """
    def __init__(self, in_channels: int, n_classes: int, base_channels: int = 32):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        # Bottleneck
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)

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
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        # Bottleneck
        b = self.bottleneck(p3)

        # Decoder
        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        out = self.out_conv(d1)
        return out


# ---------------- Training utilities ---------------- #

@dataclass
class TrainConfig:
    batch_size: int = 4
    n_epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-5
    num_workers: int = 0  # keep 0 on Windows for deterministic RNG behavior
    seed: int = 1234


def set_seed(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(y_train: np.ndarray, n_classes: int, ignore_index: int) -> np.ndarray:
    """
    Compute inverse-frequency weights over classes 0..n_classes-1 using y_train (base labels).
    """
    valid = y_train[y_train != ignore_index].ravel()
    if valid.size == 0:
        raise ValueError("No valid labels found in y_train to compute class weights.")

    counts = np.bincount(valid.astype(np.int64), minlength=n_classes).astype(np.float64)
    freq = counts / counts.sum()

    print("Class frequencies (train label -> fraction):")
    for cid, f in enumerate(freq):
        print(f"  {cid}: {f:.4f}")

    eps = 1e-6
    raw_weights = 1.0 / (freq + eps)
    raw_weights[freq == 0] = 0.0
    weights = raw_weights / raw_weights.mean()

    print("Class weights used in loss (train label -> weight):")
    for cid, w in enumerate(weights):
        print(f"  {cid}: {w:.3f}")

    return weights.astype(np.float32)


def train_one_epoch(model, loader, optimizer, criterion, device, ignore_index: int):
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for Xb, yb in loader:
        Xb = Xb.to(device)  # [B,C,nz,H]
        yb = yb.to(device)  # [B,nz,H]

        # Channel 2 is well_mask by construction: [z_norm, x_norm, well_mask, obs_onehot...]
        well_mask = (Xb[:, 2] > 0.5)                 # [B,nz,H]
        valid_mask = (yb != ignore_index) & (~well_mask)
        num_valid = valid_mask.sum().item()
        if num_valid == 0:
            continue

        yb_for_loss = yb.clone()
        yb_for_loss[~valid_mask] = ignore_index

        optimizer.zero_grad()
        logits = model(Xb)  # [B,n_classes,nz,H]
        loss = criterion(logits, yb_for_loss)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * num_valid

        preds = logits.argmax(dim=1)  # [B,nz,H]
        correct = ((preds == yb) & valid_mask).sum().item()
        running_correct += correct
        running_total += num_valid

    if running_total == 0:
        return float("nan"), float("nan")

    return running_loss / running_total, running_correct / running_total


@torch.no_grad()
def evaluate(model, loader, criterion, device, ignore_index: int):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    for Xb, yb in loader:
        Xb = Xb.to(device)
        yb = yb.to(device)

        well_mask = (Xb[:, 2] > 0.5)
        valid_mask = (yb != ignore_index) & (~well_mask)
        num_valid = valid_mask.sum().item()
        if num_valid == 0:
            continue

        yb_for_loss = yb.clone()
        yb_for_loss[~valid_mask] = ignore_index

        logits = model(Xb)
        loss = criterion(logits, yb_for_loss)

        running_loss += loss.item() * num_valid

        preds = logits.argmax(dim=1)
        correct = ((preds == yb) & valid_mask).sum().item()
        running_correct += correct
        running_total += num_valid

    if running_total == 0:
        return float("nan"), float("nan")

    return running_loss / running_total, running_correct / running_total


def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    data_root = os.path.join(HERE, "..", "data_xs")
    train_path = os.path.join(data_root, "xs_base_train.npz")
    test_path = os.path.join(data_root, "xs_base_test.npz")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise RuntimeError(
            "xs_base_train.npz or xs_base_test.npz not found. "
            "Make sure you've run the UPDATED run_05_buildxsdata.py."
        )

    base_train = load_xs_base_npz(train_path)
    base_test = load_xs_base_npz(test_path)

    n_classes = int(base_train.n_classes)
    ignore_index = int(base_train.ignore_index)
    assert n_classes == int(base_test.n_classes), "Train/test n_classes mismatch."
    assert ignore_index == int(base_test.ignore_index), "Train/test ignore_index mismatch."

    print(f"Base train X_base: {base_train.X_base.shape}, y: {base_train.y.shape}, n_classes={n_classes}")
    print(f"Base test  X_base: {base_test.X_base.shape},  y: {base_test.y.shape},  n_classes={n_classes}")

    # Well sampling settings (you can tweak margin/jitter later)
    well_spec = WellSpec2D(
        well_counts=(6, 8, 10, 12),
        margin=0,
        jitter=0,
    )

    train_ds = XsWellsOnTheFlyDataset(base_train, well_spec=well_spec, seed=cfg.seed)
    test_ds = XsWellsOnTheFlyDataset(base_test, well_spec=well_spec, seed=cfg.seed + 1)

    in_channels = train_ds.in_channels  # 2 + 1 + 4 = 7 with one-hot obs
    print(f"Training with in_channels={in_channels} (coords + well_mask + obs_onehot), n_classes={n_classes}")

    # Compute class weights from BASE labels (not from well-injected X)
    class_weights = compute_class_weights(base_train.y, n_classes=n_classes, ignore_index=ignore_index)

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

    class_weights_t = torch.from_numpy(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(
        ignore_index=ignore_index,
        weight=class_weights_t,
    )

    best_test_acc = 0.0
    model_dir = os.path.join(HERE, "..", "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "cnn_from_wells.pt")

    for epoch in range(1, cfg.n_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, ignore_index=ignore_index
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device, ignore_index=ignore_index
        )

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
                    "ignore_index": ignore_index,
                    "well_counts": list(well_spec.well_counts),
                    "well_margin": well_spec.margin,
                    "well_jitter": well_spec.jitter,
                    "seed": cfg.seed,
                },
                model_path,
            )
            print(f"  -> New best test acc, model saved to {model_path}")

    print(f"Best test accuracy over {cfg.n_epochs} epochs: {best_test_acc:.4f}")


if __name__ == "__main__":
    main()
