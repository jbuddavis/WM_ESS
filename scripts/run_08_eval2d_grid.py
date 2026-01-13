#!/usr/bin/env python
"""
Evaluate 2D U-Net performance on test cross-sections with variable well counts.

Reads:
  data_xs/xs_base_test.npz
  data_xs/xs_base_test_meta.json
  models/cnn_from_wells.pt

Writes:
  results/metrics_long.csv
  results/metrics_summary.csv
  results/run_manifest.json

Caps:
  --max_sections_total (0 = all)
  --max_sections_per_combo (0 = all)
"""

import os
import json
import csv
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from pyess.wells_2d import make_well_channels_from_base


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))


# ---------------- Model (must match training) ---------------- #

class ConvBlock(nn.Module):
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
    Pool only in horizontal direction.
    Input : [B, C, nz, H]
    Output: [B, n_classes, nz, H]
    """
    def __init__(self, in_channels: int, n_classes: int, base_channels: int = 32):
        super().__init__()

        self.enc1 = ConvBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))

        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)

        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=(1, 2), stride=(1, 2))
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=(1, 2), stride=(1, 2))
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=(1, 2), stride=(1, 2))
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


# ---------------- Evaluation helpers ---------------- #

@dataclass(frozen=True)
class DistBin:
    lo: int
    hi: int  # inclusive upper bound; use -1 to mean "infinity"


def lateral_distance_to_wells(H: int, well_cols: np.ndarray) -> np.ndarray:
    """
    Compute per-column distance (in grid cells) to nearest well column.
    Returns dist_x: [H] int
    """
    x = np.arange(H, dtype=np.int32)
    wc = np.asarray(well_cols, dtype=np.int32)
    # [H, n_wells] -> min
    dist = np.min(np.abs(x[:, None] - wc[None, :]), axis=1)
    return dist.astype(np.int32)


def bin_mask_from_dist(dist_grid: np.ndarray, bin_: DistBin) -> np.ndarray:
    """
    dist_grid: [nz,H] int distances
    """
    if bin_.hi < 0:
        return dist_grid >= bin_.lo
    return (dist_grid >= bin_.lo) & (dist_grid <= bin_.hi)


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    """
    X: [C,nz,H] float32
    Returns logits: [n_classes,nz,H] float32 (CPU)
    """
    Xt = torch.from_numpy(X[None, :, :, :]).to(device)  # [1,C,nz,H]
    logits = model(Xt)[0].detach().cpu().numpy()         # [n_classes,nz,H]
    return logits


def load_test_base() -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    data_root = os.path.join(REPO_ROOT, "data_xs")
    npz_path = os.path.join(data_root, "xs_base_test.npz")
    meta_path = os.path.join(data_root, "xs_base_test_meta.json")

    if not os.path.exists(npz_path) or not os.path.exists(meta_path):
        raise RuntimeError("Missing xs_base_test.npz or xs_base_test_meta.json. Run buildxsdata first.")

    d = np.load(npz_path)
    X_base = d["X_base"].astype(np.float32, copy=False)  # [N,2,nz,H]
    y = d["y"].astype(np.int16, copy=False)              # [N,nz,H]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    return X_base, y, meta


def load_model(model_path: str, device: torch.device):
    ckpt = torch.load(model_path, map_location=device)
    in_channels = int(ckpt.get("in_channels", 7))
    n_classes = int(ckpt.get("n_classes", 4))
    ignore_index = int(ckpt.get("ignore_index", -1))

    model = UNetSegNet(in_channels=in_channels, n_classes=n_classes).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, in_channels, n_classes, ignore_index, ckpt


def choose_section_indices(
    meta_sections: List[Dict[str, Any]],
    *,
    seed: int,
    max_total: int,
    max_per_combo: int,
    shuffle: bool = True,
) -> List[int]:
    """
    Return a list of selected indices into X_base/y arrays (same order as meta_sections).
    Caps can be 0 meaning "no cap".
    """
    rng = np.random.default_rng(seed)

    # group indices by combo_id
    by_combo: Dict[str, List[int]] = defaultdict(list)
    for i, sec in enumerate(meta_sections):
        by_combo[sec.get("combo_id", "UNKNOWN")].append(i)

    selected: List[int] = []

    combo_ids = sorted(by_combo.keys())
    if shuffle:
        rng.shuffle(combo_ids)

    for cid in combo_ids:
        idxs = by_combo[cid]
        if shuffle:
            rng.shuffle(idxs)

        if max_per_combo and max_per_combo > 0:
            idxs = idxs[:max_per_combo]

        selected.extend(idxs)

    if shuffle:
        rng.shuffle(selected)

    if max_total and max_total > 0:
        selected = selected[:max_total]

    return selected


def ensure_results_dir() -> str:
    out_dir = os.path.join(REPO_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join("models", "cnn_from_wells.pt"), help="Path to checkpoint (repo-relative).")
    ap.add_argument("--well_counts", default="6,8,10,12", help="Comma-separated well counts.")
    ap.add_argument("--seed", type=int, default=1234, help="Seed for section sampling + (optional) jitter.")
    ap.add_argument("--max_sections_total", type=int, default=0, help="Cap total test sections (0 = all).")
    ap.add_argument("--max_sections_per_combo", type=int, default=0, help="Cap per combo_id (0 = all).")
    ap.add_argument("--no_shuffle", action="store_true", help="Do not shuffle; take sections in stored order.")
    ap.add_argument("--dist_bins", default="0-0,1-1,2-2,3-5,6-10,11-20,21+",
                    help="Distance bins in cells, e.g. '0-0,1-1,2-2,3-5,6-10,11-20,21+'")
    args = ap.parse_args()

    # Determinism
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    well_counts = [int(x.strip()) for x in args.well_counts.split(",") if x.strip()]
    if not well_counts:
        raise ValueError("No well_counts parsed.")

    # Parse distance bins
    dist_bins: List[DistBin] = []
    for token in args.dist_bins.split(","):
        t = token.strip()
        if not t:
            continue
        if t.endswith("+"):
            lo = int(t[:-1])
            dist_bins.append(DistBin(lo=lo, hi=-1))
        else:
            lo_s, hi_s = t.split("-")
            dist_bins.append(DistBin(lo=int(lo_s), hi=int(hi_s)))

    X_base, y, meta = load_test_base()
    sections = meta["sections"]
    assert len(sections) == X_base.shape[0] == y.shape[0], "Meta/array length mismatch."

    selected = choose_section_indices(
        sections,
        seed=args.seed,
        max_total=args.max_sections_total,
        max_per_combo=args.max_sections_per_combo,
        shuffle=(not args.no_shuffle),
    )

    out_dir = ensure_results_dir()
    long_path = os.path.join(out_dir, "metrics_long.csv")
    summary_path = os.path.join(out_dir, "metrics_summary.csv")
    manifest_path = os.path.join(out_dir, "run_manifest.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join(REPO_ROOT, args.model)
    model, in_channels, n_classes, ignore_index, ckpt = load_model(model_path, device=device)

    print(f"Device: {device}")
    print(f"Loaded model: {model_path}")
    print(f"in_channels={in_channels}, n_classes={n_classes}, ignore_index={ignore_index}")
    print(f"Test sections available: {X_base.shape[0]}; selected: {len(selected)}")
    print(f"Well counts: {well_counts}")
    print("Dist bins:", [(b.lo, b.hi) for b in dist_bins])

    # Aggregators for summary (sums of counts)
    # Keys: (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells, metric, class_id, dist_lo, dist_hi)
    agg_overall = defaultdict(lambda: {"correct": 0, "total": 0})
    agg_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "total_true": 0, "correct": 0})
    agg_dist = defaultdict(lambda: {"correct": 0, "total": 0})

    # Write long CSV streaming
    fieldnames = [
        "section_idx",
        "combo_id", "ng_level", "isbx_level", "ng_pct", "isbx",
        "volume_file", "relpath", "orientation", "section_index",
        "n_wells",
        "metric",
        "class_id",
        "dist_lo", "dist_hi",
        "correct", "total",
        "tp", "fp", "fn",
        "accuracy", "iou",
    ]

    with open(long_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for t, idx in enumerate(selected, start=1):
            sec = sections[idx]
            Xb = X_base[idx]              # [2,nz,H]
            yt = y[idx].astype(np.int16)  # [nz,H]
            nz, H = yt.shape

            combo_id = sec.get("combo_id", "UNKNOWN")
            ng_level = sec.get("ng_level")
            isbx_level = sec.get("isbx_level")
            ng_pct = sec.get("ng_pct")
            isbx = sec.get("isbx")

            for n_wells in well_counts:
                # Deterministic RNG per (section, n_wells) even if jitter later enabled
                rng = np.random.default_rng(args.seed + idx * 1000 + n_wells)

                Xw, well_cols = make_well_channels_from_base(
                    Xb,
                    yt,
                    rng,
                    n_wells=int(n_wells),
                    n_classes=n_classes,
                    ignore_index=ignore_index,
                    margin=0,
                    jitter=0,
                )

                logits = predict_logits(model, Xw, device=device)
                pred = logits.argmax(axis=0).astype(np.int16)  # [nz,H]

                well_mask = (Xw[2] > 0.5)  # [nz,H] bool
                valid_mask = (yt != ignore_index) & (~well_mask)
                total = int(valid_mask.sum())
                correct = int(((pred == yt) & valid_mask).sum())

                # ---- overall ----
                key_o = (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells)
                agg_overall[key_o]["correct"] += correct
                agg_overall[key_o]["total"] += total

                w.writerow({
                    "section_idx": idx,
                    "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                    "volume_file": sec.get("volume_file"),
                    "relpath": sec.get("relpath"),
                    "orientation": sec.get("orientation"),
                    "section_index": sec.get("index"),
                    "n_wells": n_wells,
                    "metric": "overall",
                    "class_id": "",
                    "dist_lo": "", "dist_hi": "",
                    "correct": correct, "total": total,
                    "tp": "", "fp": "", "fn": "",
                    "accuracy": safe_div(correct, total),
                    "iou": "",
                })

                # ---- per-class ----
                for k in range(n_classes):
                    m_true_k = valid_mask & (yt == k)
                    total_true_k = int(m_true_k.sum())
                    if total_true_k == 0:
                        tp = fp = fn = 0
                        correct_k = 0
                        iou = float("nan")
                        acc_k = float("nan")
                    else:
                        tp = int(((pred == k) & (yt == k) & valid_mask).sum())
                        fp = int(((pred == k) & (yt != k) & valid_mask).sum())
                        fn = int(((pred != k) & (yt == k) & valid_mask).sum())
                        correct_k = tp
                        acc_k = safe_div(correct_k, total_true_k)
                        iou = safe_div(tp, (tp + fp + fn))

                    key_c = (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells, k)
                    agg_class[key_c]["tp"] += tp
                    agg_class[key_c]["fp"] += fp
                    agg_class[key_c]["fn"] += fn
                    agg_class[key_c]["total_true"] += total_true_k
                    agg_class[key_c]["correct"] += correct_k

                    w.writerow({
                        "section_idx": idx,
                        "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                        "volume_file": sec.get("volume_file"),
                        "relpath": sec.get("relpath"),
                        "orientation": sec.get("orientation"),
                        "section_index": sec.get("index"),
                        "n_wells": n_wells,
                        "metric": "class",
                        "class_id": k,
                        "dist_lo": "", "dist_hi": "",
                        "correct": correct_k, "total": total_true_k,
                        "tp": tp, "fp": fp, "fn": fn,
                        "accuracy": acc_k,
                        "iou": iou,
                    })

                # ---- distance bins (lateral distance only) ----
                dist_x = lateral_distance_to_wells(H, well_cols)      # [H]
                dist_grid = np.broadcast_to(dist_x[None, :], (nz, H))  # [nz,H]

                for b in dist_bins:
                    m_bin = valid_mask & bin_mask_from_dist(dist_grid, b)
                    tot_b = int(m_bin.sum())
                    cor_b = int(((pred == yt) & m_bin).sum())

                    key_d = (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells, b.lo, b.hi)
                    agg_dist[key_d]["correct"] += cor_b
                    agg_dist[key_d]["total"] += tot_b

                    w.writerow({
                        "section_idx": idx,
                        "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                        "volume_file": sec.get("volume_file"),
                        "relpath": sec.get("relpath"),
                        "orientation": sec.get("orientation"),
                        "section_index": sec.get("index"),
                        "n_wells": n_wells,
                        "metric": "distance",
                        "class_id": "",
                        "dist_lo": b.lo, "dist_hi": b.hi if b.hi >= 0 else "",
                        "correct": cor_b, "total": tot_b,
                        "tp": "", "fp": "", "fn": "",
                        "accuracy": safe_div(cor_b, tot_b),
                        "iou": "",
                    })

            if t % 25 == 0 or t == len(selected):
                print(f"Processed {t}/{len(selected)} sections...")

    # Write summary CSV (aggregated)
    sum_fields = [
        "combo_id", "ng_level", "isbx_level", "ng_pct", "isbx",
        "n_wells",
        "metric",
        "class_id",
        "dist_lo", "dist_hi",
        "correct", "total",
        "tp", "fp", "fn",
        "accuracy", "iou",
    ]

    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields)
        w.writeheader()

        # overall
        for (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells), v in agg_overall.items():
            correct = v["correct"]
            total = v["total"]
            w.writerow({
                "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                "n_wells": n_wells,
                "metric": "overall",
                "class_id": "",
                "dist_lo": "", "dist_hi": "",
                "correct": correct, "total": total,
                "tp": "", "fp": "", "fn": "",
                "accuracy": safe_div(correct, total),
                "iou": "",
            })

        # class
        for (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells, k), v in agg_class.items():
            tp = v["tp"]; fp = v["fp"]; fn = v["fn"]
            total_true = v["total_true"]
            correct = v["correct"]
            w.writerow({
                "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                "n_wells": n_wells,
                "metric": "class",
                "class_id": k,
                "dist_lo": "", "dist_hi": "",
                "correct": correct, "total": total_true,
                "tp": tp, "fp": fp, "fn": fn,
                "accuracy": safe_div(correct, total_true),
                "iou": safe_div(tp, (tp + fp + fn)),
            })

        # distance
        for (combo_id, ng_level, isbx_level, ng_pct, isbx, n_wells, dlo, dhi), v in agg_dist.items():
            correct = v["correct"]
            total = v["total"]
            w.writerow({
                "combo_id": combo_id, "ng_level": ng_level, "isbx_level": isbx_level, "ng_pct": ng_pct, "isbx": isbx,
                "n_wells": n_wells,
                "metric": "distance",
                "class_id": "",
                "dist_lo": dlo, "dist_hi": dhi if dhi >= 0 else "",
                "correct": correct, "total": total,
                "tp": "", "fp": "", "fn": "",
                "accuracy": safe_div(correct, total),
                "iou": "",
            })

    # Write manifest
    manifest = {
        "timestamp": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "model_path": os.path.relpath(model_path, REPO_ROOT),
        "device": str(device),
        "seed": args.seed,
        "selected_sections": len(selected),
        "total_sections_available": int(X_base.shape[0]),
        "max_sections_total": args.max_sections_total,
        "max_sections_per_combo": args.max_sections_per_combo,
        "well_counts": well_counts,
        "dist_bins": [{"lo": b.lo, "hi": b.hi} for b in dist_bins],
        "checkpoint_meta_keys": sorted(list(ckpt.keys())),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\nDone.")
    print("Wrote:", long_path)
    print("Wrote:", summary_path)
    print("Wrote:", manifest_path)


if __name__ == "__main__":
    main()
