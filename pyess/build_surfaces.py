import numpy as np
try:
    from pykrige.ok import OrdinaryKriging
    HAVE_KRIGE = True
except Exception:
    HAVE_KRIGE = False

def _grid_xy(nx, ny, mesh):
    xs = np.arange(nx)*mesh
    ys = np.arange(ny)*mesh
    return np.meshgrid(xs, ys, indexing="ij")

def interpolate_surface(points_xy, depths, nx, ny, mesh, method="rbf"):
    Xi, Yi = _grid_xy(nx, ny, mesh)
    if HAVE_KRIGE and method=="krige":
        ok = OrdinaryKriging(points_xy[:,0], points_xy[:,1], depths,
                             variogram_model="spherical", verbose=False, enable_plotting=False)
        z, _ = ok.execute("grid", Xi[:,0], Yi[0,:])
        return z
    # fallback: simple inverse-distance weighting
    z = np.zeros((nx, ny))
    for i in range(nx):
        for j in range(ny):
            d = np.hypot(points_xy[:,0] - i*mesh, points_xy[:,1] - j*mesh)
            w = 1.0 / np.maximum(d, 1.0)
            w /= w.sum()
            z[i,j] = (w * depths).sum()
    return z

def percentile_surfaces(surface_samples, pcts=(10,50,90)):
    # surface_samples: list of arrays (nx,ny)
    stack = np.stack(surface_samples, axis=-1)
    return {f"P{p}": np.percentile(stack, p, axis=-1) for p in pcts}
