#!/usr/bin/env python
"""trace_box.py : trace ALL the sheets of a box on the public M7 surface (geometry only, no ink).

Input  : a crop of the public M7 surface zarr (binary) saved as .npy, in (z, y, x), at pyramid level L (default 1).
Output : OUT/sheets.npz (one height field per sheet, any of the three axes) and OUT/trace.json (coverage figures).
Usually called by trace_sheets.py, which downloads the crop and writes the tifxyz meshes.

Method : (1) centres of the thin M7 runs along each axis, kept where the sheet normal is near that axis;
(2) every centre is a seed; links follow the slope predicted from the cells behind and are refused when a second
surface is close to the prediction, so a sheet stops instead of jumping to the next winding; (3) the three axes
are reconciled in 3D (the largest sheet keeps a surface voxel), then retraced; (4) small fragments are absorbed
by the large sheets with a looser rule; (5) sheets where two windings are still joined through a narrow bridge are cut
there and the pieces of the same winding joined again across long contacts (splitlib.py, --neck -1 disables).
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from numba import njit
import sheetlib as L


@njit(cache=True)
def _paint(vol, ca, cb, hts, half, rank, perm_code):
    """vol[z,y,x] = max(rank) over the run of every ranked centre (+1 voxel each side along the height)."""
    for i in range(hts.size):
        r = rank[i]
        if r == 0:
            continue
        h0 = hts[i] - (half[i] + 1) // 2 - 1
        h1 = hts[i] + half[i] // 2 + 1
        for h in range(h0, h1 + 1):
            if perm_code == 0:
                z, y, x = ca[i], h, cb[i]
            elif perm_code == 1:
                z, y, x = ca[i], cb[i], h
            else:
                z, y, x = h, ca[i], cb[i]
            if 0 <= z < vol.shape[0] and 0 <= y < vol.shape[1] and 0 <= x < vol.shape[2]:
                if vol[z, y, x] < r:
                    vol[z, y, x] = r


@njit(cache=True)
def _keep(vol, ca, cb, hts, rank, perm_code, keep):
    for i in range(hts.size):
        r = rank[i]
        if r == 0:
            keep[i] = False
            continue
        h = hts[i]
        if perm_code == 0:
            v = vol[ca[i], h, cb[i]]
        elif perm_code == 1:
            v = vol[ca[i], cb[i], h]
        else:
            v = vol[h, ca[i], cb[i]]
        keep[i] = r >= v


def subset(start, cnt, hts, half, keep):
    """CSR of the kept centres only."""
    A, B = cnt.shape
    ca, cb = L.cell_index(start, cnt, hts.size)
    col = (ca.astype(np.int64) * B + cb)[keep]
    cnt2 = np.bincount(col, minlength=A * B).astype(np.int32)
    start2 = np.concatenate([[0], np.cumsum(cnt2)[:-1]]).astype(np.int64)
    return start2.reshape(A, B), cnt2.reshape(A, B), hts[keep], half[keep]


def run(m, a):
    code = {"y": 0, "x": 1, "z": 2}
    axes = [x for x in a.axes]
    T = {}
    t0 = time.time()
    for ax in axes:
        v = m.transpose(L.PERM[ax])
        start, cnt, hts, half = L.centres(v, a.max_thick, a.ratio)
        lab = np.full(hts.size, -1, np.int32)
        n = L.trace(start, cnt, hts, a.tp, a.amb, a.max_step, False, lab, np.zeros(1, np.int64))
        sz = np.bincount(lab, minlength=n)
        T[ax] = [start, cnt, hts, half, lab, sz]
        print(f"[{time.time()-t0:5.0f}s] axis {ax}: {hts.size} centres, {n} raw sheets", flush=True)
    if len(axes) > 1:
        # reconcile the axes : rank = quantised log size of the sheet, ties broken by axis
        vol = np.zeros(m.shape, np.uint8)
        ranks = {}
        for ax in axes:
            start, cnt, hts, half, lab, sz = T[ax]
            q = np.clip((np.log2(np.maximum(sz, 1)) - np.log2(a.min_cells / 4)) * 5, 0, 62).astype(np.int64)
            r = np.where(sz >= a.min_cells // 4, 4 * q + (3 - code[ax]), 0).astype(np.uint8)
            rank = r[lab]
            ca, cb = L.cell_index(start, cnt, hts.size)
            _paint(vol, ca, cb, hts, half, rank, code[ax])
            ranks[ax] = (rank, ca, cb)
        for ax in axes:
            start, cnt, hts, half, lab, sz = T[ax]
            rank, ca, cb = ranks[ax]
            keep = np.zeros(hts.size, np.bool_)
            _keep(vol, ca, cb, hts, rank, code[ax], keep)
            start, cnt, hts, half = subset(start, cnt, hts, half, keep)
            lab = np.full(hts.size, -1, np.int32)
            n = L.trace(start, cnt, hts, a.tp, a.amb, a.max_step, False, lab, np.zeros(1, np.int64))
            sz = np.bincount(lab, minlength=n)
            T[ax] = [start, cnt, hts, half, lab, sz]
            print(f"[{time.time()-t0:5.0f}s] axis {ax} after 3D reconciliation: {hts.size} centres, {n} sheets",
                  flush=True)
        del vol, ranks
    sheets = []
    for ax in axes:
        start, cnt, hts, half, lab, sz = T[ax]
        if a.gap >= 0:
            lab, npairs = L.stitch(start, cnt, hts, lab, sz, G=a.gap, tp=a.tp, tpk=a.gap_tpk, amb=a.grow_amb if a.grow_amb >= 0 else 1.0,
                                   vmin=a.vmin)
            sz = np.bincount(lab[lab >= 0], minlength=sz.size)
            print(f"[{time.time()-t0:5.0f}s] axis {ax} stitched ({npairs} contacts)", flush=True)
        if a.grow_amb >= 0:
            sizes = sz.astype(np.int64)
            order = np.argsort(-sizes).astype(np.int64)
            L.grow(start, cnt, hts, lab, order, a.grow_tp, a.grow_amb, a.max_step, a.min_cells, sizes)
            sz = np.bincount(lab[lab >= 0], minlength=sz.size)
            print(f"[{time.time()-t0:5.0f}s] axis {ax} grown", flush=True)
        ca, cb = L.cell_index(start, cnt, hts.size)
        if a.neck >= 0:
            lab, ns = split_necks(lab, sz, ca, cb, hts, a)
            sz = np.bincount(lab[lab >= 0], minlength=1)
            lab, _ = L.stitch(start, cnt, hts, lab, sz, G=a.rejoin_gap, tp=a.tp, tpk=a.gap_tpk, amb=1.0, vmin=a.rejoin_votes)
            sz = np.bincount(lab[lab >= 0], minlength=sz.size)
            print(f"[{time.time()-t0:5.0f}s] axis {ax}: {ns} sheets cut at narrow necks, pieces joined again", flush=True)
        big = np.flatnonzero(sz >= a.min_cells)
        sel = np.flatnonzero(sz[lab] >= a.min_cells)
        o = sel[np.argsort(lab[sel], kind="stable")]
        bounds = np.concatenate([[0], np.cumsum(sz[big])])
        for i in range(big.size):
            idx = o[bounds[i]:bounds[i + 1]]
            aa, bb, hh = ca[idx], cb[idx], hts[idx]
            a0, a1, b0, b1 = aa.min(), aa.max() + 1, bb.min(), bb.max() + 1
            H = np.full((a1 - a0, b1 - b0), -1, np.int16)
            H[aa - a0, bb - b0] = hh
            sheets.append((ax, int(a0), int(b0), H))
    sheets.sort(key=lambda s: -(s[3] >= 0).sum())
    print(f"[{time.time()-t0:5.0f}s] {len(sheets)} sheets >= {a.min_cells} cells", flush=True)
    return sheets


def split_necks(lab, sz, ca, cb, hts, a):
    """Cut every sheet of at least half the minimum size where two windings are joined through a narrow neck
    (splitlib.py). Returns compact labels and the number of sheets cut."""
    from concurrent.futures import ThreadPoolExecutor
    from splitlib import split_conflicts
    sz = np.asarray(sz)
    o = np.argsort(np.where(lab >= 0, lab, sz.size), kind="stable")
    off = np.concatenate([[0], np.cumsum(sz)])

    def one(k):
        idx = o[off[k]:off[k + 1]]
        aa, bb = ca[idx], cb[idx]
        a0, b0 = aa.min(), bb.min()
        H = np.full((aa.max() + 1 - a0, bb.max() + 1 - b0), -1, np.int16)
        H[aa - a0, bb - b0] = hts[idx]
        return idx, split_conflicts(H, a.max_step, a.neck, a.neck_keep)[aa - a0, bb - b0]

    out = lab.astype(np.int64).copy()
    nxt, cut = sz.size, 0
    with ThreadPoolExecutor(4) as ex:
        for idx, r in ex.map(one, np.flatnonzero(sz >= a.min_cells // 2)):
            n = int(r.max())
            if n > 1:
                cut += 1
                out[idx] = nxt + r - 1
                nxt += n
    used = np.zeros(nxt, np.bool_)
    used[out[out >= 0]] = True
    new = np.cumsum(used) - 1
    return np.where(out >= 0, new[np.maximum(out, 0)], -1).astype(np.int32), cut


def sheet_area_cells(H, max_step):
    """True area of a height field in cell units, and the mask of cells next to a tear."""
    ok = H >= 0
    Hf = H.astype(np.float32)
    ga = np.zeros(H.shape, np.float32)
    gb = np.zeros(H.shape, np.float32)
    tear = np.zeros(H.shape, bool)
    for ax, g in ((0, ga), (1, gb)):
        d = np.diff(Hf, axis=ax)
        v = np.logical_and(ok.take(range(1, H.shape[ax]), ax), ok.take(range(0, H.shape[ax] - 1), ax))
        big = v & (np.abs(d) > max_step + 1)
        d = np.where(v & ~big, d, 0)
        sl0 = [slice(None)] * 2
        sl1 = [slice(None)] * 2
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        g[tuple(sl0)] = d
        tear[tuple(sl0)] |= big
        tear[tuple(sl1)] |= big
    area = float(np.sqrt(1 + ga ** 2 + gb ** 2)[ok & ~tear].sum())
    return area, tear


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m7", required=True, help="M7 crop .npy (z, y, x), binary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--origin", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"),
                    help="level-0 voxel of the first voxel of the crop")
    ap.add_argument("--level", type=int, default=1, help="pyramid level of the crop (1 = half resolution)")
    ap.add_argument("--voxel-um", type=float, required=True, help="level-0 voxel size in micrometres")
    ap.add_argument("--axes", default="yxz")
    ap.add_argument("--max-thick", type=int, default=8)
    ap.add_argument("--ratio", type=float, default=1.6)
    ap.add_argument("--tp", type=float, default=1.25)
    ap.add_argument("--amb", type=float, default=2.0)
    ap.add_argument("--max-step", type=float, default=3.0)
    ap.add_argument("--grow-tp", type=float, default=1.25)
    ap.add_argument("--grow-amb", type=float, default=1.0, help="-1 disables the absorption pass")
    ap.add_argument("--gap", type=int, default=12, help="largest M7 gap bridged when stitching (cells); -1 disables")
    ap.add_argument("--gap-tpk", type=float, default=0.12, help="extra tolerance per cell of gap")
    ap.add_argument("--vmin", type=int, default=4, help="minimum boundary votes to stitch two fragments")
    ap.add_argument("--neck", type=int, default=8, help="cut sheets where two windings are joined through a bridge "
                    "narrower than about twice this (cells) and meet along tears; -1 disables")
    ap.add_argument("--neck-keep", type=float, default=2.0, help="regions stay together if their untorn contact is at "
                    "least this many times the tear length between them")
    ap.add_argument("--rejoin-votes", type=int, default=40, help="contact (cells) needed to join the cut pieces again")
    ap.add_argument("--rejoin-gap", type=int, default=4)
    ap.add_argument("--min-cm2", type=float, default=0.1, help="smallest sheet kept (projected area)")
    a = ap.parse_args()
    f = 2 ** a.level
    cell_cm = a.voxel_um * f * 1e-4
    a.min_cells = int(a.min_cm2 / cell_cm ** 2)
    m = np.ascontiguousarray(np.load(a.m7, mmap_mode="r"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sheets = run(m, a)
    box_area = L.surface_area_vox2(m) * cell_cm ** 2
    areas, tears = [], []
    for ax, a0, b0, H in sheets:
        ar, tear = sheet_area_cells(H, a.max_step)
        areas.append(ar * cell_cm ** 2)
        tears.append(float(tear.sum()) / max(1, (H >= 0).sum()))
    d = {"n": len(sheets), "axis": np.array([s[0] for s in sheets]), "a0": np.array([s[1] for s in sheets]),
         "b0": np.array([s[2] for s in sheets]), "area_cm2": np.array(areas), "tear_frac": np.array(tears),
         "origin": np.array(a.origin), "level": a.level, "voxel_um": a.voxel_um, "shape": np.array(m.shape),
         "max_step": a.max_step}
    for i, s in enumerate(sheets):
        d[f"H{i}"] = s[3]
    np.savez_compressed(out / "sheets.npz", **d)
    ar = np.array(areas)
    rep = {"box_origin_zyx": a.origin, "box_size_zyx_level0": [int(v) * f for v in m.shape], "level": a.level,
           "voxel_um": a.voxel_um, "params": {k: getattr(a, k) for k in
                                              ("axes", "max_thick", "ratio", "tp", "amb", "max_step", "grow_tp",
                                               "grow_amb", "gap", "gap_tpk", "vmin", "neck", "neck_keep",
                                               "rejoin_votes", "rejoin_gap", "min_cm2")},
           "papyrus_cm2_in_box_m7": round(box_area, 1), "sheets": len(sheets),
           "traced_cm2": round(float(ar.sum()), 1), "traced_frac": round(float(ar.sum() / box_area), 4),
           "traced_cm2_in_sheets_ge_1cm2": round(float(ar[ar >= 1].sum()), 1),
           "frac_in_sheets_ge_1cm2": round(float(ar[ar >= 1].sum() / box_area), 4),
           "n_sheets_ge_1cm2": int((ar >= 1).sum()), "largest_cm2": [round(float(v), 2) for v in ar[:10]],
           "by_axis_cm2": {ax: round(float(ar[d["axis"] == ax].sum()), 1) for ax in a.axes},
           "median_tear_frac": float(np.median(tears)) if tears else None}
    import resource
    rep["peak_ram_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
    json.dump(rep, open(out / "trace.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
