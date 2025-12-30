#!/usr/bin/env python
"""
Make qualitative plots of CNN (U-Net) predictions for cross-sections:
 - wells-only input
 - ground-truth facies
 - predicted facies (most likely class)

Assumes:
  - Dataset built by run_05_buildxsdata.py:
      ./data_xs/xs_train.npz, xs_train_meta.json
      ./data_xs/xs_test.npz,  xs_test_meta.json
  - Model trained & saved by run_06_traincnna.py (U-Net):
      ./models/cnn_from_wells.pt
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))


# ---- U-Net definition (must match training script) ---- #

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
        self.enc1 = ConvBlock(in_channels, base_channels)          # [B, 32, nz, H]
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))  # halve H

        self.enc2 = ConvBlock(base_channels, base_channels * 2)    # [B, 64, nz, H/2]
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)  # [B, 128, nz, H/4]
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
        d3 = self.dec3(torch.cat([u3, e3], dim=1))  # [B, 128, nz, H/4]

        u2 = self.up2(d3)          # [B, 64, nz, H/2]
        d2 = self.dec2(torch.cat([u2, e2], dim=1))  # [B, 64, nz, H/2]

        u1 = self.up1(d2)          # [B, 32, nz, H]
        d1 = self.dec1(torch.cat([u1, e1], dim=1))  # [B, 32, nz, H]

        out = self.out_conv(d1)    # [B, n_classes, nz, H]
        return out


# ---- Dataset & plotting helpers ---- #

def load_dataset_and_meta(split: str = "test"):
    """
    split: "train" or "test"
    Returns:
      X: [N,C,nz,H]
      y: [N,nz,H]
      meta: dict loaded from JSON
    """
    data_root = os.path.join(HERE, "..", "data_xs")
    npz_path = os.path.join(data_root, f"xs_{split}.npz")
    meta_path = os.path.join(data_root, f"xs_{split}_meta.json")

    if not os.path.exists(npz_path) or not os.path.exists(meta_path):
        raise RuntimeError(f"Missing {npz_path} or {meta_path}")

    data = np.load(npz_path)
    X = data["X"]
    y = data["y"]

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return X, y, meta, npz_path, meta_path


def load_model(model_path: str, in_channels: int, n_classes: int, device):
    # FutureWarning you saw is just about pickle safety; fine for your own models.
    ckpt = torch.load(model_path, map_location=device)
    # If you saved these in the checkpoint, you could read from ckpt;
    # here we'll use the args passed in.
    model = UNetSegNet(in_channels=in_channels, n_classes=n_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def find_example_index(meta: dict, volume_file: str, orientation_preference: str = "x"):
    """
    Find index of first section for given volume_file, preferring a given orientation.
    Returns index (int) or None.
    """
    sections = meta["sections"]
    idx_candidate = None
    for i, sec in enumerate(sections):
        if sec["volume_file"] == volume_file:
            if sec["orientation"] == orientation_preference:
                return i
            if idx_candidate is None:
                idx_candidate = i
    return idx_candidate


def plot_prediction_triplet(
    X: np.ndarray,
    y: np.ndarray,
    meta: dict,
    idx: int,
    preds: np.ndarray,
    dataset_label: str,
):
    """
    Make a 3-panel plot:
      - wells-only input (obs facies at wells)
      - ground-truth facies
      - predicted facies (most likely class)
    X      : [N,C,nz,H]
    y      : [N,nz,H]
    preds  : [N,nz,H] predicted classes
    idx    : sample index
    """
    Xi = X[idx]          # [C,nz,H]
    yi = y[idx]          # [nz,H]
    pi = preds[idx]      # [nz,H]
    sec = meta["sections"][idx]

    # Channels: [0]=z, [1]=x, [2]=well_mask, [3]=obs_facies
    well_mask = Xi[2]
    obs_facies = Xi[3]

    nz, H = yi.shape

    # Wells-only display (same idea as in buildxsdata)
    wells_display = np.full((nz, H), np.nan, dtype=np.float32)
    valid_wells = (well_mask > 0.5) & (obs_facies >= 0)
    wells_display[valid_wells] = obs_facies[valid_wells]

    # Ground truth: mask out NA cells (-1)
    gt_display = yi.astype(float)
    gt_display[gt_display < 0] = np.nan

    # Prediction: mask out where ground truth is NA, if you want
    pred_display = pi.astype(float)
    pred_display[yi < 0] = np.nan

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

    cmap = plt.get_cmap("tab20")
    cmap.set_bad(color="white")

    # Panel 1: input wells
    ax = axes[0]
    ax.imshow(
        np.ma.masked_invalid(wells_display),
        origin="lower",
        aspect="auto",
        cmap=cmap,
    )
    ax.set_title("Input wells (obs facies only)")
    ax.set_xlabel("Horizontal index")
    ax.set_ylabel("Vertical index (z)")

    # Panel 2: ground truth
    ax = axes[1]
    ax.imshow(
        np.ma.masked_invalid(gt_display),
        origin="lower",
        aspect="auto",
        cmap=cmap,
    )
    ax.set_title("Ground-truth facies")
    ax.set_xlabel("Horizontal index")

    # Panel 3: prediction
    ax = axes[2]
    im2 = ax.imshow(
        np.ma.masked_invalid(pred_display),
        origin="lower",
        aspect="auto",
        cmap=cmap,
    )
    ax.set_title("CNN prediction (argmax)")
    ax.set_xlabel("Horizontal index")

    title = (
        f"{dataset_label} example: {sec['volume_file']} | "
        f"orientation={sec['orientation']} | index={sec['index']} | "
        f"n_wells={sec['n_wells']}"
    )
    fig.suptitle(title)

    # One colorbar for the whole figure (facies codes)
    # cbar = fig.colorbar(im2, ax=axes.ravel().tolist(), shrink=0.8)
    # cbar.set_label("Facies code")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


def main():
    # ---- Load data ----
    X_test, y_test, meta_test, npz_test, meta_path_test = load_dataset_and_meta("test")
    in_channels = X_test.shape[1]
    n_classes = int(np.load(npz_test)["n_classes"])

    # ---- Load model ----
    model_path = os.path.join(HERE, "..", "models", "cnn_from_wells.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    model = load_model(model_path, in_channels=in_channels, n_classes=n_classes, device=device)

    # ---- Make predictions on the test set ----
    X_test_torch = torch.from_numpy(X_test.astype(np.float32)).to(device)
    with torch.no_grad():
        logits = model(X_test_torch)           # [N,C,nz,H]
        preds = logits.argmax(dim=1).cpu().numpy()  # [N,nz,H]

    # ---- Example: plot test volume_041.npz ----
    idx = find_example_index(meta_test, volume_file="volume_041.npz", orientation_preference="x")
    if idx is None:
        print("Could not find volume_041.npz in test meta; plotting idx=0 instead.")
        idx = 0

    plot_prediction_triplet(
        X_test,
        y_test,
        meta_test,
        idx=idx,
        preds=preds,
        dataset_label="TEST",
    )

    # Train example too:
    X_train, y_train, meta_train, npz_train, meta_path_train = load_dataset_and_meta("train")
    X_train_torch = torch.from_numpy(X_train.astype(np.float32)).to(device)
    with torch.no_grad():
        logits_train = model(X_train_torch)
        preds_train = logits_train.argmax(dim=1).cpu().numpy()

    idx_tr = find_example_index(meta_train, volume_file="volume_010.npz", orientation_preference="x")
    if idx_tr is None:
        print("Could not find volume_010.npz in train meta; plotting idx=0 instead.")
        idx_tr = 0

    plot_prediction_triplet(
        X_train,
        y_train,
        meta_train,
        idx=idx_tr,
        preds=preds_train,
        dataset_label="TRAIN",
    )


if __name__ == "__main__":
    main()
