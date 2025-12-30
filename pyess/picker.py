import numpy as np
import ruptures as rpt

def pick_parasequences(depth, signal, min_segment_m=0.75, penalty=10.0):
    # simple change-point on smoothed signal derivative
    # 1) smooth (light)
    from scipy.ndimage import gaussian_filter1d
    s = gaussian_filter1d(signal, sigma=1.0)
    ds = np.gradient(s, np.median(np.diff(depth)))

    algo = rpt.Pelt(model="rbf").fit(ds)
    bkps = algo.predict(pen=penalty)
    # bkps are indices *after* the last point of each segment

    # enforce min thickness
    keep = [bkps[0]]
    z0 = 0
    for b in bkps[1:]:
        if depth[b-1] - depth[z0] >= min_segment_m:
            keep.append(b)
            z0 = b
    return keep  # list of indices where a segment ends

def boundary_error(true_bounds_m, picked_bounds_m, tol_m=1.0):
    # precision/recall within tolerance
    import numpy as np
    if len(picked_bounds_m)==0 and len(true_bounds_m)==0:
        return dict(precision=1.0, recall=1.0, mae=0.0)
    if len(picked_bounds_m)==0:
        return dict(precision=0.0, recall=0.0, mae=np.nan)
    dists = []
    hits = 0
    for pb in picked_bounds_m:
        d = np.min(np.abs(true_bounds_m - pb)) if len(true_bounds_m) else np.inf
        dists.append(d)
        if d <= tol_m: hits += 1
    precision = hits / max(len(picked_bounds_m),1)
    recall = sum(np.min(np.abs(picked_bounds_m - tb)) <= tol_m for tb in true_bounds_m) / max(len(true_bounds_m),1)
    mae = np.nan if not dists else float(np.mean([d for d in dists if np.isfinite(d)]))
    return dict(precision=precision, recall=recall, mae=mae)
