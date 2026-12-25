"""Read a tifxyz mesh, resample it densely, with normals and area."""
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates


def read(path):
    zyx = [tifffile.imread(f"{path}/{c}.tif").astype(np.float32) for c in "zyx"]
    return zyx, zyx[0] > 0


def _spacing(zyx, ok, ax):
    d = np.sqrt(sum(np.diff(a, axis=ax) ** 2 for a in zyx))
    n = ok.shape[ax]
    both = ok.take(range(1, n), ax) & ok.take(range(n - 1), ax)
    return float(np.median(d[both])) if both.any() else 0.0


def _gradient(P, ax):
    """Mean of the available one-sided differences (NaN = invalid)."""
    d = np.diff(P, axis=ax)
    pad = np.full_like(P.take([0], ax), np.nan)
    f, b = np.concatenate([d, pad], ax), np.concatenate([pad, d], ax)
    w = np.isfinite(f).astype(np.float32) + np.isfinite(b)
    return np.where(w > 0, (np.nan_to_num(f) + np.nan_to_num(b)) / np.maximum(w, 1), 0)


def dense(path, lo, hi, spacing=4.0):
    """Points every ~spacing voxels inside the box [lo, hi): (P, N, valid, area in voxel^2, grid step)."""
    zyx, ok = read(path)
    s0, s1 = _spacing(zyx, ok, 0), _spacing(zyx, ok, 1)
    u0, u1 = (max(1, int(round(s / spacing))) for s in (s0, s1))
    H, W = ok.shape
    I, J = np.meshgrid(np.arange((H - 1) * u0 + 1) / u0, np.arange((W - 1) * u1 + 1) / u1, indexing="ij")
    P = np.stack([map_coordinates(a, [I, J], order=1) for a in zyx], -1)
    g = map_coordinates(ok.astype(np.float32), [I, J], order=1) > 0.999
    P[~g] = np.nan
    N = np.cross(_gradient(P, 0), _gradient(P, 1)).astype(np.float32)
    l = np.linalg.norm(N, axis=-1)
    N /= l[..., None] + 1e-9
    P = np.nan_to_num(P)
    g &= (l > 1e-6) & ((P >= lo) & (P < hi)).all(-1)
    return P, N, g, float(l[g].sum()), s0 / u0
