#!/usr/bin/env python
"""trace_sheets.py: one command, from a box of a scroll to tifxyz meshes of every sheet in it (CPU, no seed).

  python allsheets/trace_sheets.py --scroll PHerc0139 --scan 20250728140407 --voxel-um 9.362 \\
      --origin 5120 3072 2048 --size 2560 1536 2560 --out out/0139_box

Steps: (1) download the public M7 surface prediction of the box at pyramid level 1; (2) trace_box.py;
(3) write OUT/meshes/t000, t001, ... (tifxyz: x.tif, y.tif, z.tif, meta.json; level-0 voxels, -1 = invalid,
largest first) and OUT/sheets.json (area and bounding box of every mesh). The meshes open directly in VC3D and in any
tifxyz tool. Peak memory is about 8 GB for a 2560 x 1536 x 2560 box: run one box at a time on a 16 GB machine.
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sheetio

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SURFACE = "{b}/{scroll}/representations/predictions/surfaces/{scan}-surface-20260413222639-surface-m7-L0-th0.2.zarr"


def fetch(store, origin, size, out, level=1):
    """Save a crop of an OME-Zarr surface prediction (path or url) as .npy at the given pyramid level."""
    import fsspec
    import zarr
    a = zarr.open(fsspec.get_mapper(f"{store.rstrip('/')}/{level}"), mode="r")
    s = 2 ** level
    lo = [v // s for v in origin]
    hi = [min((v + d) // s, n) for v, d, n in zip(origin, size, a.shape)]
    if any(h <= l for l, h in zip(lo, hi)):
        sys.exit(f"the box {origin} + {size} is outside the volume (shape at level {level}: {a.shape})")
    o = np.lib.format.open_memmap(out, mode="w+", dtype=a.dtype, shape=tuple(h - l for l, h in zip(lo, hi)))
    cz = a.chunks[0]

    def slab(zs):
        z0, z1 = max(zs, lo[0]), min(zs + cz, hi[0])
        for attempt in range(5):
            try:
                o[z0 - lo[0]:z1 - lo[0]] = a[z0:z1, lo[1]:hi[1], lo[2]:hi[2]]
                return
            except Exception:  # network hiccup
                if attempt == 4:
                    raise
                time.sleep(2 + 3 * attempt)

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(slab, range(lo[0] - lo[0] % cz, hi[0], cz)))
    o.flush()
    return o.shape


def export(trace_dir, meshes, min_cm2=0.3, step=2, smooth=1.5):
    """Write the sheets of trace_box.py as tifxyz meshes. Cells next to a tear are cut."""
    d = sheetio.load(Path(trace_dir) / "sheets.npz")
    scale = 1 / (step * 2 ** int(d["level"]))
    rows = []
    for i in range(int(d["n"])):
        area = float(d["area_cm2"][i])
        if area < min_cm2:
            continue
        ok, Z, Y, X = (v[::step, ::step] for v in sheetio.grid_zyx(d, i, smooth=smooth))
        if ok.sum() < 16:
            continue
        name = f"t{i:03d}"
        out = Path(meshes) / name
        out.mkdir(parents=True, exist_ok=True)
        for c, arr in (("x", X), ("y", Y), ("z", Z)):
            tifffile.imwrite(out / f"{c}.tif", np.where(ok, arr, -1).astype(np.float32), compression="zlib")
        lo = [float(v[ok].min()) for v in (X, Y, Z)]
        hi = [float(v[ok].max()) for v in (X, Y, Z)]
        json.dump({"format": "tifxyz", "type": "seg", "uuid": name, "scale": [scale, scale], "bbox": [lo, hi],
                   "area_cm2": round(area, 3), "source": "allsheets/trace_sheets.py",
                   "height_axis": str(d["axis"][i])}, open(out / "meta.json", "w"), indent=1)
        rows.append({"mesh": name, "area_cm2": round(area, 3), "bbox_xyz": [lo, hi]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scroll", help="scroll id in the open-data bucket, e.g. PHerc0139")
    ap.add_argument("--scan", help="scan id, e.g. 20250728140407")
    ap.add_argument("--surface", help="instead of --scroll/--scan: path or url of a binary surface OME-Zarr")
    ap.add_argument("--voxel-um", type=float, required=True, help="level-0 voxel size in micrometres")
    ap.add_argument("--origin", type=int, nargs=3, required=True, metavar=("Z", "Y", "X"), help="level-0 voxels")
    ap.add_argument("--size", type=int, nargs=3, required=True, metavar=("DZ", "DY", "DX"), help="level-0 voxels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cm2", type=float, default=0.3, help="smallest sheet written")
    ap.add_argument("trace_args", nargs=argparse.REMAINDER, help="after --, extra arguments for trace_box.py")
    a = ap.parse_args()
    if not a.surface and not (a.scroll and a.scan):
        ap.error("give --scroll and --scan, or --surface")
    store = a.surface or SURFACE.format(b=BUCKET, scroll=a.scroll, scan=a.scan)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meshes").exists():
        sys.exit(f"{out / 'meshes'} already exists: choose another --out")
    t = time.time()
    crop = out / "surface_l1.npy"
    print(f"surface crop {fetch(store, a.origin, a.size, crop)} in {time.time() - t:.0f} s", flush=True)
    subprocess.run([sys.executable, str(HERE / "trace_box.py"), "--m7", str(crop), "--out", str(out), "--origin",
                    *map(str, a.origin), "--level", "1", "--voxel-um", str(a.voxel_um),
                    *[x for x in a.trace_args if x != "--"]], check=True)
    crop.unlink()
    rows = export(out, out / "meshes", a.min_cm2)
    json.dump(rows, open(out / "sheets.json", "w"), indent=1)
    rep = json.load(open(out / "trace.json"))
    print(f"{len(rows)} meshes, {sum(r['area_cm2'] for r in rows):.0f} cm2, in {time.time() - t:.0f} s")
    if rep["traced_frac"] < 0.30:
        print("WARNING: less than 30 % of the surface prediction could be followed. In this box it is probably not a "
              "clean surface (crushed or flat-lying sheets); expect small and unreliable meshes.")


if __name__ == "__main__":
    main()
