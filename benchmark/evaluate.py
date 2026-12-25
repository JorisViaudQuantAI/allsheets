#!/usr/bin/env python
"""Score a set of tifxyz meshes against one trusted segment, inside a box.

  python benchmark/evaluate.py --ref SEGMENT_DIR --origin Z Y X --size DZ DY DX --voxel-um 9.362 MESH_DIR [MESH_DIR ...]

coverage   share of the segment with a mesh within 3 (and 6) voxels along the normal
pieces     number of meshes needed for 90 % of the covered part, share of the segment held by the largest one
on-sheet   for these pieces: points on the segment (<= 3 voxels) / (those + points 8 to 60 voxels away from the segment
           in front of it, at most 300 voxels away, along the mesh, from a point on it), i.e. 1 - layer jumps
on-sheet, all meshes: the same ratio over every mesh that touches the segment. It counts neighbouring windings that
           touch the segment where the papyrus is compressed, so it is a pessimistic bound for a method that traces
           every winding.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

import meshio

LATERAL, REACH, ALONG, MIN_ON = 5, 60, 300, 200


def offsets(p, tree, q, n, radius):
    """Nearest point q of a surface with normal n: found, |offset along the normal|, lateral distance."""
    d, j = tree.query(p, distance_upper_bound=radius, workers=-1)
    hit = np.isfinite(d)
    v = p[hit] - q[j[hit]]
    e = np.abs((v * n[j[hit]]).sum(1))
    return hit, e, np.sqrt(np.maximum((v ** 2).sum(1) - e ** 2, 0))


def evaluate(ref, meshes, origin, size, voxel_um):
    lo, hi = np.array(origin), np.array(origin) + np.array(size)
    cm2 = (voxel_um * 1e-4) ** 2
    R, N, g, area, _ = meshio.dense(ref, lo, hi)
    R, N = R[g], N[g]
    tree = cKDTree(R)
    a, b = R.min(0) - 70, R.max(0) + 70
    near3, near6, rows, total = [], np.zeros(len(R), bool), [], 0.0
    for m in meshes:
        zyx, ok = meshio.read(m)
        far = not ok.any() or any(v[ok].max() < l or v[ok].min() > h for v, l, h in zip(zyx, a, b))
        P, n, g, ar, step = meshio.dense(m, lo, hi, 1e9 if far else 4.0)    # far: only its area is needed
        total += ar * cm2
        if far or g.sum() < 50:
            continue
        p, q = P[g], n[g]
        c = ((p > a) & (p < b)).all(1)
        if not c.any():
            continue
        hit, e, lat = offsets(R, cKDTree(p[c]), p[c], q[c], 8)       # seen from the segment
        on = np.zeros(len(R), bool)
        on[np.flatnonzero(hit)] = (e <= 3) & (lat <= LATERAL)
        near6[np.flatnonzero(hit)[(e <= 6) & (lat <= LATERAL)]] = True
        hit, e, lat = offsets(p[c], tree, R, N, REACH + 2)           # seen from the mesh
        cls = np.zeros(hit.sum(), np.int8)
        cls[(lat <= LATERAL) & (e <= 3)] = 1
        cls[(lat <= LATERAL) & (e >= 8) & (e <= REACH)] = 2
        k = np.zeros(len(p), np.int8)
        k[np.flatnonzero(c)[hit]] = cls
        grid = np.zeros(g.shape, np.int8)
        grid[g] = k
        n_on = int((grid == 1).sum())
        off = 0
        if n_on:
            off = int(((grid == 2) & (distance_transform_edt(grid != 1) * step <= ALONG)).sum())
        near3.append(on)
        rows.append({"mesh": str(m), "area_cm2": round(ar * cm2, 2), "on": n_on, "off": off})
    near3 = np.array(near3) if near3 else np.zeros((0, len(R)), bool)
    left = near3.any(0) if len(near3) else np.zeros(len(R), bool)
    covered = int(left.sum())
    gains, who = [], []
    while left.any():
        c = (near3 & left).sum(1)
        i = int(c.argmax())
        gains.append(int(c[i]))
        who.append(i)
        left = left & ~near3[i]
    k = int(np.searchsorted(np.cumsum(gains), 0.9 * covered) + 1) if covered else 0

    def ratio(r):
        x, y = sum(v["on"] for v in r), sum(v["off"] for v in r)
        return round(x / max(1, x + y), 3)

    return {"segment_cm2_in_box": round(area * cm2, 2), "coverage_3vox": round(covered / len(R), 3),
            "coverage_6vox": round(float(near6.mean()), 3), "pieces_for_90pct": k,
            "largest_piece": round(gains[0] / len(R), 3) if gains else 0.0,
            "on_sheet": ratio([rows[i] for i in who[:k]]),
            "on_sheet_all_meshes": ratio([r for r in rows if r["on"] >= MIN_ON]),
            "meshes": len(meshes), "total_cm2_in_box": round(total, 1),
            "pieces": sorted((r for r in rows if r["on"]), key=lambda r: -r["on"])[:20]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--origin", type=int, nargs=3, required=True)
    ap.add_argument("--size", type=int, nargs=3, required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--json", default=None)
    ap.add_argument("meshes", nargs="+")
    a = ap.parse_args()
    r = evaluate(a.ref, a.meshes, a.origin, a.size, a.voxel_um)
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "pieces"}, indent=1))
