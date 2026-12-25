"""Read sheets.npz written by trace_box.py and give level-0 coordinates."""
import numpy as np
from scipy import ndimage


def load(path):
    d = np.load(path, allow_pickle=False)
    return d


def tear_mask(H, max_step):
    ok = H >= 0
    Hf = H.astype(np.float32)
    tear = np.zeros(H.shape, bool)
    for ax in (0, 1):
        dd = np.abs(np.diff(Hf, axis=ax))
        sl0 = [slice(None)] * 2; sl1 = [slice(None)] * 2
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        big = ok[tuple(sl0)] & ok[tuple(sl1)] & (dd > max_step + 1)
        tear[tuple(sl0)] |= big; tear[tuple(sl1)] |= big
    return tear


def grid_zyx(d, i, smooth=1.0, cut_tears=True):
    """(ok, Z, Y, X) level-0 coordinates on the sheet's own (a, b) grid (one cell = 2**level voxels)."""
    H = d[f"H{i}"]; ax = str(d["axis"][i]); a0 = int(d["a0"][i]); b0 = int(d["b0"][i])
    f = 2 ** int(d["level"]); oz, oy, ox = [int(v) for v in d["origin"]]
    ok = H >= 0
    if cut_tears:
        ok &= ~tear_mask(H, float(d["max_step"]))
    Hf = H.astype(np.float32)
    if smooth > 0:
        w = ndimage.gaussian_filter(ok.astype(np.float32), smooth)
        hs = ndimage.gaussian_filter(np.where(ok, Hf, 0), smooth)
        Hf = np.where(ok, hs / np.maximum(w, 1e-6), -1)
    A, B = np.meshgrid(np.arange(H.shape[0], dtype=np.float32) + a0, np.arange(H.shape[1], dtype=np.float32) + b0,
                       indexing="ij")
    if ax == "y":
        z, y, x = A, Hf, B
    elif ax == "x":
        z, x, y = A, Hf, B
    else:
        y, z, x = A, Hf, B
    c = lambda v, o: (v + 0.5) * f - 0.5 + o
    return ok, c(z, oz), c(y, oy), c(x, ox)
