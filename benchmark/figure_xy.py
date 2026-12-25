#!/usr/bin/env python
"""Cross-section figure: the same XY slice with several sets of tifxyz meshes drawn on the CT.

  python benchmark/figure_xy.py --volume CT_OME_ZARR --z 8864 --origin 3153 3486 --size 700 --out fig.png \\
      --set "Team segment" SEGMENT_DIR --set "Ours" out/box/meshes/t*

--origin is the (y, x) corner of the window, in level-0 voxels.
"""
import argparse

import contourpy
import fsspec
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zarr
from scipy.ndimage import map_coordinates

import meshio


def section(path, z0, lo, hi):
    """Polylines (x, y) where the mesh crosses z = z0; NaN breaks at holes."""
    (z, y, x), ok = meshio.read(path)
    if not ok.any() or z[ok].min() > z0 or z[ok].max() < z0:
        return []
    out = []
    for l in contourpy.contour_generator(z=np.ma.array(z, mask=~ok)).lines(z0):
        c = [l[:, 1], l[:, 0]]
        X, Y = (map_coordinates(v, c, order=1) for v in (x, y))
        bad = map_coordinates(ok.astype(np.float32), c, order=1) < 0.99
        X[bad] = Y[bad] = np.nan
        cut = np.flatnonzero((np.abs(np.diff(l, axis=0)).max(1) > 1.5) | (np.hypot(np.diff(X), np.diff(Y)) > 60)) + 1
        X, Y = np.insert(X, cut, np.nan), np.insert(Y, cut, np.nan)
        if ((X > lo[1]) & (X < hi[1]) & (Y > lo[0]) & (Y < hi[0])).any():
            out.append((X, Y))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--volume", required=True)
    ap.add_argument("--z", type=int, required=True)
    ap.add_argument("--origin", type=int, nargs=2, required=True)
    ap.add_argument("--size", type=int, default=700)
    ap.add_argument("--set", nargs="+", action="append", required=True, metavar="TITLE MESH")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, hi = a.origin, [v + a.size for v in a.origin]
    im = zarr.open(fsspec.get_mapper(a.volume.rstrip("/") + "/0"), mode="r")[a.z, lo[0]:hi[0], lo[1]:hi[1]]
    v = np.percentile(im[im > 0], [2, 99.5])
    fig, axes = plt.subplots(1, len(a.set), figsize=(6 * len(a.set), 6.4), squeeze=False)
    for ax, (title, *meshes) in zip(axes[0], a.set):
        ax.imshow(im, cmap="gray", vmin=v[0], vmax=v[1], extent=(lo[1], hi[1], hi[0], lo[0]))
        n = 0
        for m in meshes:
            lines = section(m, a.z, lo, hi)
            for X, Y in lines:
                ax.plot(X, Y, color="red" if len(meshes) == 1 else plt.cm.tab20(n % 20), lw=1.6)
            n += bool(lines)
        ax.set(xlim=(lo[1], hi[1]), ylim=(hi[0], lo[0]), xticks=[], yticks=[], title=title)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
