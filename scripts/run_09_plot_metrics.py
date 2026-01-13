#!/usr/bin/env python
"""
Plot evaluation metrics from results/metrics_summary.csv.

Inputs:
  - results/metrics_summary.csv   (from run_08_eval2d_grid.py)
  - results/run_manifest.json     (optional, for annotation)

Outputs:
  - results/figures/*.png (and .pdf if enabled)

Plots generated:
  1) overall_accuracy_vs_wells (aggregate across all combos)
  2) per_combo_accuracy_vs_wells (one per combo_id)
  3) heatmap_accuracy_ng_isbx__wells_<n>.png (one per well count)
  4) accuracy_vs_distance (aggregate curves by well count)
  5) class_iou_vs_wells (aggregate curves by class)
"""

import os
import json
import csv
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))


# ---------------- Helpers ---------------- #

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_int(x, default=None):
    try:
        if x is None:
            return default
        s = str(x).strip()
        if s == "":
            return default
        return int(float(s))
    except Exception:
        return default


def _to_float(x, default=np.nan):
    try:
        if x is None:
            return default
        s = str(x).strip()
        if s == "":
            return default
        return float(s)
    except Exception:
        return default


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den and den > 0 else float("nan")


def _bin_label(dist_lo, dist_hi) -> str:
    lo = _to_int(dist_lo, 0)
    hi = _to_int(dist_hi, None)
    if hi is None:
        return f"{lo}+"
    if lo == hi:
        return f"{lo}"
    return f"{lo}-{hi}"


def read_summary_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    rows: List[Dict[str, Any]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            # Normalize types we commonly use
            row["n_wells"] = _to_int(row.get("n_wells"))
            row["class_id"] = _to_int(row.get("class_id"), default=None)
            row["dist_lo"] = _to_int(row.get("dist_lo"), default=None)
            row["dist_hi"] = _to_int(row.get("dist_hi"), default=None)
            row["correct"] = _to_int(row.get("correct"), default=0)
            row["total"] = _to_int(row.get("total"), default=0)
            row["tp"] = _to_int(row.get("tp"), default=0)
            row["fp"] = _to_int(row.get("fp"), default=0)
            row["fn"] = _to_int(row.get("fn"), default=0)
            row["accuracy"] = _to_float(row.get("accuracy"))
            row["iou"] = _to_float(row.get("iou"))
            rows.append(row)

    if not rows:
        raise RuntimeError(f"Summary CSV appears empty: {path}")
    return rows


def try_load_manifest(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_class_names() -> Dict[int, str]:
    # Optional: if you have LABEL_NAMES in pyess.facies_mapping.py
    try:
        from pyess.facies_mapping import LABEL_NAMES
        # LABEL_NAMES is keyed by train label 0..3 in our earlier file; if different, fallback
        return {int(k): str(v) for k, v in LABEL_NAMES.items() if str(k).isdigit()}
    except Exception:
        return {
            0: "Class 0",
            1: "Class 1",
            2: "Class 2",
            3: "Class 3",
        }


def annotate_figure(fig, manifest: Optional[Dict[str, Any]]):
    if not manifest:
        return
    s = (
        f"model={manifest.get('model_path','?')}, "
        f"sections={manifest.get('selected_sections','?')}, "
        f"seed={manifest.get('seed','?')}"
    )
    fig.text(0.01, 0.01, s, fontsize=9, alpha=0.8)


# ---------------- Plotters ---------------- #

def plot_overall_accuracy_vs_wells(rows, outdir, manifest=None, save_pdf=False):
    overall = [r for r in rows if r.get("metric") == "overall"]
    if not overall:
        print("No 'overall' rows found; skipping overall_accuracy_vs_wells.")
        return

    # Aggregate across all combos for each n_wells by summing counts
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in overall:
        n = r["n_wells"]
        agg[n]["correct"] += r["correct"]
        agg[n]["total"] += r["total"]

    wells = sorted(agg.keys())
    acc = [_safe_div(agg[n]["correct"], agg[n]["total"]) for n in wells]

    fig = plt.figure(figsize=(9, 5))
    plt.plot(wells, acc, marker="o")
    plt.xlabel("Wells per cross-section")
    plt.ylabel("Accuracy (between-well, non-NA)")
    plt.title("Overall accuracy vs wells (aggregated across all parameter combos)")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    annotate_figure(fig, manifest)
    plt.tight_layout()

    png = os.path.join(outdir, "overall_accuracy_vs_wells.png")
    plt.savefig(png, dpi=200)
    if save_pdf:
        plt.savefig(os.path.join(outdir, "overall_accuracy_vs_wells.pdf"))
    plt.close(fig)
    print("Wrote:", png)


def plot_per_combo_accuracy_vs_wells(rows, outdir, manifest=None, save_pdf=False):
    overall = [r for r in rows if r.get("metric") == "overall"]
    if not overall:
        print("No 'overall' rows found; skipping per_combo plots.")
        return

    by_combo = defaultdict(list)
    for r in overall:
        by_combo[r.get("combo_id", "UNKNOWN")].append(r)

    for combo_id, rs in sorted(by_combo.items()):
        agg = defaultdict(lambda: {"correct": 0, "total": 0})
        for r in rs:
            n = r["n_wells"]
            agg[n]["correct"] += r["correct"]
            agg[n]["total"] += r["total"]

        wells = sorted(agg.keys())
        acc = [_safe_div(agg[n]["correct"], agg[n]["total"]) for n in wells]

        fig = plt.figure(figsize=(9, 5))
        plt.plot(wells, acc, marker="o")
        plt.xlabel("Wells per cross-section")
        plt.ylabel("Accuracy (between-well, non-NA)")
        plt.title(f"Accuracy vs wells — {combo_id}")
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        annotate_figure(fig, manifest)
        plt.tight_layout()

        safe_combo = combo_id.replace("/", "_").replace("\\", "_")
        png = os.path.join(outdir, f"per_combo_accuracy_vs_wells__{safe_combo}.png")
        plt.savefig(png, dpi=200)
        if save_pdf:
            plt.savefig(os.path.join(outdir, f"per_combo_accuracy_vs_wells__{safe_combo}.pdf"))
        plt.close(fig)

    print(f"Wrote {len(by_combo)} per-combo accuracy plots to:", outdir)


def plot_heatmaps_by_wells(rows, outdir, manifest=None, save_pdf=False):
    overall = [r for r in rows if r.get("metric") == "overall"]
    if not overall:
        print("No 'overall' rows found; skipping heatmaps.")
        return

    # Determine level ordering (fallback to sorted unique)
    ng_levels = sorted({r.get("ng_level") for r in overall if r.get("ng_level")})
    isbx_levels = sorted({r.get("isbx_level") for r in overall if r.get("isbx_level")})

    # Prefer low/med/high ordering if present
    def order_levels(levels):
        pref = ["low", "med", "medium", "high"]
        out = [x for x in pref if x in levels]
        out += [x for x in levels if x not in out]
        return out

    ng_levels = order_levels(ng_levels)
    isbx_levels = order_levels(isbx_levels)

    wells_set = sorted({r["n_wells"] for r in overall if r["n_wells"] is not None})

    # Map (ng_level,isbx_level,n_wells)->accuracy using aggregated correct/total
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in overall:
        key = (r.get("ng_level"), r.get("isbx_level"), r["n_wells"])
        agg[key]["correct"] += r["correct"]
        agg[key]["total"] += r["total"]

    for n in wells_set:
        mat = np.full((len(ng_levels), len(isbx_levels)), np.nan, dtype=np.float32)
        for i, ng in enumerate(ng_levels):
            for j, isbx in enumerate(isbx_levels):
                key = (ng, isbx, n)
                v = agg.get(key, None)
                if v:
                    mat[i, j] = _safe_div(v["correct"], v["total"])

        fig = plt.figure(figsize=(7.5, 6))
        im = plt.imshow(mat, origin="lower", aspect="auto")
        plt.colorbar(im, label="Accuracy")
        plt.xticks(np.arange(len(isbx_levels)), isbx_levels)
        plt.yticks(np.arange(len(ng_levels)), ng_levels)
        plt.xlabel("isbx_level")
        plt.ylabel("ng_level")
        plt.title(f"Accuracy heatmap (ng_level × isbx_level), wells={n}")
        annotate_figure(fig, manifest)
        plt.tight_layout()

        png = os.path.join(outdir, f"heatmap_accuracy_ng_isbx__wells_{n}.png")
        plt.savefig(png, dpi=200)
        if save_pdf:
            plt.savefig(os.path.join(outdir, f"heatmap_accuracy_ng_isbx__wells_{n}.pdf"))
        plt.close(fig)
        print("Wrote:", png)


def plot_accuracy_vs_distance(rows, outdir, manifest=None, save_pdf=False):
    dist = [r for r in rows if r.get("metric") == "distance"]
    if not dist:
        print("No 'distance' rows found; skipping accuracy_vs_distance.")
        return

    # Aggregate across all combos for each (n_wells, dist_bin) by summing correct/total
    agg = defaultdict(lambda: {"correct": 0, "total": 0})
    bin_labels = set()
    wells_set = set()

    for r in dist:
        n = r["n_wells"]
        lo = r.get("dist_lo")
        hi = r.get("dist_hi")
        label = _bin_label(lo, hi)
        key = (n, label)
        agg[key]["correct"] += r["correct"]
        agg[key]["total"] += r["total"]
        bin_labels.add(label)
        wells_set.add(n)

    # Sort bins by numeric lo
    def bin_sort_key(lbl: str):
        if lbl.endswith("+"):
            return int(lbl[:-1])
        if "-" in lbl:
            return int(lbl.split("-")[0])
        return int(lbl)

    bins_sorted = sorted(bin_labels, key=bin_sort_key)
    wells_sorted = sorted(wells_set)

    fig = plt.figure(figsize=(10, 5))
    x = np.arange(len(bins_sorted))

    for n in wells_sorted:
        y = []
        for b in bins_sorted:
            v = agg.get((n, b), {"correct": 0, "total": 0})
            y.append(_safe_div(v["correct"], v["total"]))
        plt.plot(x, y, marker="o", label=f"{n} wells")

    plt.xticks(x, bins_sorted)
    plt.xlabel("Distance to nearest well (cells)")
    plt.ylabel("Accuracy (between-well, non-NA)")
    plt.title("Accuracy vs distance-to-nearest-well (aggregated across combos)")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    annotate_figure(fig, manifest)
    plt.tight_layout()

    png = os.path.join(outdir, "accuracy_vs_distance.png")
    plt.savefig(png, dpi=200)
    if save_pdf:
        plt.savefig(os.path.join(outdir, "accuracy_vs_distance.pdf"))
    plt.close(fig)
    print("Wrote:", png)


def plot_class_iou_vs_wells(rows, outdir, manifest=None, save_pdf=False):
    cls = [r for r in rows if r.get("metric") == "class"]
    if not cls:
        print("No 'class' rows found; skipping class_iou_vs_wells.")
        return

    class_names = get_class_names()

    # Aggregate across all combos for each (n_wells, class_id): sum tp/fp/fn
    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    wells_set = set()
    class_set = set()

    for r in cls:
        n = r["n_wells"]
        k = r.get("class_id")
        if n is None or k is None:
            continue
        key = (n, k)
        agg[key]["tp"] += r["tp"]
        agg[key]["fp"] += r["fp"]
        agg[key]["fn"] += r["fn"]
        wells_set.add(n)
        class_set.add(k)

    wells_sorted = sorted(wells_set)
    class_sorted = sorted(class_set)

    fig = plt.figure(figsize=(10, 5))
    for k in class_sorted:
        y = []
        for n in wells_sorted:
            v = agg.get((n, k), {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = v["tp"], v["fp"], v["fn"]
            y.append(_safe_div(tp, (tp + fp + fn)))
        plt.plot(wells_sorted, y, marker="o", label=class_names.get(k, f"Class {k}"))

    plt.xlabel("Wells per cross-section")
    plt.ylabel("IoU (between-well, non-NA)")
    plt.title("Per-class IoU vs wells (aggregated across combos)")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    annotate_figure(fig, manifest)
    plt.tight_layout()

    png = os.path.join(outdir, "class_iou_vs_wells.png")
    plt.savefig(png, dpi=200)
    if save_pdf:
        plt.savefig(os.path.join(outdir, "class_iou_vs_wells.pdf"))
    plt.close(fig)
    print("Wrote:", png)


# ---------------- Main ---------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", default=os.path.join("results", "metrics_summary.csv"))
    ap.add_argument("--manifest_json", default=os.path.join("results", "run_manifest.json"))
    ap.add_argument("--outdir", default=os.path.join("results", "figures"))
    ap.add_argument("--save_pdf", action="store_true", help="Also save PDFs in addition to PNGs.")
    args = ap.parse_args()

    summary_path = os.path.join(REPO_ROOT, args.summary_csv)
    manifest_path = os.path.join(REPO_ROOT, args.manifest_json)
    outdir = os.path.join(REPO_ROOT, args.outdir)

    _ensure_dir(outdir)

    rows = read_summary_csv(summary_path)
    manifest = try_load_manifest(manifest_path)

    print("Loaded:", summary_path)
    if manifest:
        print("Loaded:", manifest_path)

    plot_overall_accuracy_vs_wells(rows, outdir, manifest=manifest, save_pdf=args.save_pdf)
    plot_per_combo_accuracy_vs_wells(rows, outdir, manifest=manifest, save_pdf=args.save_pdf)
    plot_heatmaps_by_wells(rows, outdir, manifest=manifest, save_pdf=args.save_pdf)
    plot_accuracy_vs_distance(rows, outdir, manifest=manifest, save_pdf=args.save_pdf)
    plot_class_iou_vs_wells(rows, outdir, manifest=manifest, save_pdf=args.save_pdf)

    print("\nDone. Figures in:", outdir)


if __name__ == "__main__":
    main()
