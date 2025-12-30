import numpy as np

def surface_error_stats(surface_est, surface_true):
    diff = surface_est - surface_true
    absd = np.abs(diff)
    return dict(mae=float(np.nanmean(absd)),
                p95=float(np.nanpercentile(absd, 95)))

def p10p90_area(P10, P90, thresh_m=1.5):
    band = P90 - P10
    return float(np.mean(band > thresh_m))  # fraction of area

def iou_for_class(pred_mask, true_mask):
    inter = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    return float(inter/union) if union>0 else 1.0
