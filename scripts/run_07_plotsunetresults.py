#!/usr/bin/env python
"""
Qualitative plots for 2D U-Net predictions under different well counts.

Assumes:
  - Base (wells-free) datasets from updated run_05_buildxsdata.py:
      ./data_xs/xs_base_train.npz, xs_base_train_meta.json
      ./data_xs/xs_base_test.npz,  xs_base_test_meta.json
  - Model checkpoint from updated run_06_traincnna.py:
      ./models/cnn_from_wells.pt

For a selected cross-section, plots a grid for n_wells in {6,8,10,12}:
  col 1: wells-only (observations)
  col 2: ground truth
  col 3: prediction
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

from pyess.wells_2d import make_well_channels_from_base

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
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)
        p3 = self.pool3(e3)

        b = self.bottleneck(p3)

        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return self.out_conv(d1)


# ---- I/O helpers ---- #

def load_base_dataset_and_meta(split: str):
    """
    split: "train" or "test"
    Returns:
      X_base: [N,2,nz,H]
      y:      [N,nz,H]
      meta: dict
    """
    data_root = os.path.join(HERE, "..", "data_xs")
    npz_path = os.path.join(data_root, f"xs_base_{split}.npz")
    meta_path = os.path.join(data_root, f"xs_base_{split}_meta.json")

    if not os.path.exists(npz_path) or not os.path.exists(meta_path):
        raise RuntimeError(f"Missing {npz_path} or {meta_path}")

    d = np.load(npz_path)
    X_base = d["X_base"].astype(np.float32, copy=False)
    y = d["y"].astype(np.int16, copy=False)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return X_base, y, meta


def find_example_index(meta: dict, volume_file: str, orientation_preference: str = "x"):
    sections = meta["sections"]
    idx_candidate = None
    for i, sec in enumerate(sections):
        if sec["volume_file"] == volume_file:
            if sec["orientation"] == orientation_preference:
                return i
            if idx_candidate is None:
                idx_candidate = i
    return idx_candidate


def load_model(model_path: str, device):
    ckpt = torch.load(model_path, map_location=device)

    # Prefer checkpoint metadata (we saved these in updated training script)
    in_channels = int(ckpt.get("in_channels", 7))
    n_classes = int(ckpt.get("n_classes", 4))
    ignore_index = int(ckpt.get("ignore_index", -1))

    model = UNetSegNet(in_channels=in_channels, n_classes=n_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, in_channels, n_classes, ignore_index


def wells_display_from_onehot(X: np.ndarray, n_classes: int):
    """
    X: [C,nz,H] where:
      ch2 = well_mask
      ch3:ch3+n_classes = obs_onehot
    Returns display array [nz,H] with NaN outside observed wells.
    """
    well_mask = X[2] > 0.5  # [nz,H]
    obs = X[3:3 + n_classes]  # [n_classes,nz,H]
    obs_sum = obs.sum(axis=0)  # [nz,H]

    display = np.full(well_mask.shape, np.nan, dtype=np.float32)

    # Where there's an actual observation (onehot sum > 0), show the observed class id
    has_obs = well_mask & (obs_sum > 0.5)
    if np.any(has_obs):
        obs_id = obs.argmax(axis=0).astype(np.float32)
        display[has_obs] = obs_id[has_obs]

    return display


@torch.no_grad()
def predict_one(model, X: np.ndarray, device) -> np.ndarray:
    """
    X: [C,nz,H] float32
    returns pred: [nz,H] int64
    """
    Xt = torch.from_numpy(X[None, :, :, :]).to(device)  # [1,C,nz,H]
    logits = model(Xt)                                   # [1,n_classes,nz,H]
    pred = logits.argmax(dim=1).cpu().numpy()[0]         # [nz,H]
    return pred


def plot_wellcount_grid(
    X_base: np.ndarray,
    y: np.ndarray,
    sec_meta: dict,
    model,
    device,
    n_classes: int,
    ignore_index: int,
    *,
    dataset_label: str,
    n_wells_list=(6, 8, 10, 12),
    rng_seed: int = 1234,
):
    """
    For one cross-section (X_base[2,nz,H], y[nz,H]), plot rows = well counts, cols = (wells, truth, pred).
    """
    rng = np.random.default_rng(rng_seed)

    nz, H = y.shape

    # Prepare truth display
    gt = y.astype(np.float32)
    gt[gt == ignore_index] = np.nan

    cmap = plt.get_cmap("tab10")
    cmap.set_bad(color="white")

    fig, axes = plt.subplots(
        nrows=len(n_wells_list),
        ncols=3,
        figsize=(16, 3.4 * len(n_wells_list)),
        sharex=True,
        sharey=True,
    )

    if len(n_wells_list) == 1:
        axes = np.array([axes])

    for r, n_wells in enumerate(n_wells_list):
        # Build X with wells+obs onehot for this scenario
        X, well_cols = make_well_channels_from_base(
            X_base,
            y,
            rng,
            n_wells=int(n_wells),
            n_classes=n_classes,
            ignore_index=ignore_index,
            margin=0,
            jitter=0,
        )

        pred = predict_one(model, X, device=device).astype(np.float32)
        pred[y == ignore_index] = np.nan

        wells_disp = wells_display_from_onehot(X, n_classes=n_classes)

        ax0, ax1, ax2 = axes[r, 0], axes[r, 1], axes[r, 2]

        ax0.imshow(np.ma.masked_invalid(wells_disp), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=n_classes - 1)
        ax0.set_title(f"Wells-only (n={n_wells})")

        ax1.imshow(np.ma.masked_invalid(gt), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=n_classes - 1)
        ax1.set_title("Ground truth")

        ax2.imshow(np.ma.masked_invalid(pred), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=n_classes - 1)
        ax2.set_title("Prediction")

        ax0.set_ylabel("z index")

    for c, label in enumerate(["Wells", "Truth", "Pred"]):
        axes[-1, c].set_xlabel("section axis index")

    ng_val = sec_meta.get("ng_pct", sec_meta.get("ng"))
    isbx_val = sec_meta.get("isbx")
    title = (
        f"{dataset_label}: {sec_meta['volume_file']} | orientation={sec_meta['orientation']} | index={sec_meta['index']} | "
        f"ng_pct={ng_val} isbx={isbx_val} | combo={sec_meta.get('combo_id')}"
    )

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_path = os.path.join(HERE, "..", "models", "cnn_from_wells.pt")
    model, in_channels, n_classes, ignore_index = load_model(model_path, device=device)
    print(f"Loaded model: in_channels={in_channels}, n_classes={n_classes}, ignore_index={ignore_index}")

    # ---- TEST example ----
    Xb_test, y_test, meta_test = load_base_dataset_and_meta("test")
    idx = find_example_index(meta_test, volume_file="volume_041.npz", orientation_preference="x")
    if idx is None:
        print("Could not find volume_041.npz in test meta; using idx=0.")
        idx = 0

    sec_meta = meta_test["sections"][idx]
    plot_wellcount_grid(
        X_base=Xb_test[idx],
        y=y_test[idx].astype(np.int16),
        sec_meta=sec_meta,
        model=model,
        device=device,
        n_classes=n_classes,
        ignore_index=ignore_index,
        dataset_label="TEST",
        n_wells_list=(6, 8, 10, 12),
        rng_seed=1001,
    )

    # ---- TRAIN example ----
    Xb_train, y_train, meta_train = load_base_dataset_and_meta("train")
    idx_tr = find_example_index(meta_train, volume_file="volume_010.npz", orientation_preference="x")
    if idx_tr is None:
        print("Could not find volume_010.npz in train meta; using idx=0.")
        idx_tr = 0

    sec_meta_tr = meta_train["sections"][idx_tr]
    plot_wellcount_grid(
        X_base=Xb_train[idx_tr],
        y=y_train[idx_tr].astype(np.int16),
        sec_meta=sec_meta_tr,
        model=model,
        device=device,
        n_classes=n_classes,
        ignore_index=ignore_index,
        dataset_label="TRAIN",
        n_wells_list=(6, 8, 10, 12),
        rng_seed=2002,
    )


if __name__ == "__main__":
    main()
