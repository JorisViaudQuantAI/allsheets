#!/usr/bin/env python
"""Baseline: VC3D's vc_grow_seg_from_seed, started from points of the trusted segment.

  python benchmark/run_vc3d.py --ref SEGMENT_DIR --scroll PHerc0211 --scan 20250821151803 --origin Z Y X --size DZ DY DX \\
      --normal-grids DIR --out out/vc3d [--seeds 6] [--generations 50]

Needs vc_grow_seg_from_seed on the PATH (we used the public image ghcr.io/scrollprize/villa/volume-cartographer:main of
13 May 2026) and a local copy of the public normal grids that sit beside the surface prediction in the open-data bucket
(<scan>-surface-20260413222639-surface-m7-L0-th0.2.normal-grids/), at least the slices of the box. The seeds are the point nearest to the
median of the segment, then farthest points: VC3D is told where the right sheet is. Growth is not limited to the box, because a limit
makes the tracer stop as soon as one side of its patch reaches it.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import meshio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "allsheets"))
from trace_sheets import BUCKET, SURFACE

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for n in ("--ref", "--scroll", "--scan", "--normal-grids", "--out"):
    ap.add_argument(n, required=True)
ap.add_argument("--origin", type=int, nargs=3, required=True)
ap.add_argument("--size", type=int, nargs=3, required=True)
ap.add_argument("--seeds", type=int, default=6)
ap.add_argument("--generations", type=int, default=50)
a = ap.parse_args()
zyx, ok = meshio.read(a.ref)
q = np.stack(zyx, -1).reshape(-1, 3)
o, s = np.array(a.origin), np.array(a.size)
q = q[((q > o + 100) & (q < o + s - 100)).all(1)]
seeds = [q[np.argmin(np.linalg.norm(q - np.median(q, 0), axis=1))]]
while len(seeds) < a.seeds:
    seeds.append(q[np.argmax(np.min([np.linalg.norm(q - p, axis=1) for p in seeds], 0))])
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
json.dump({"mode": "seed", "step_size": 20, "generations": a.generations, "min_area_cm": -1, "thread_limit": 1,
           "use_cuda": False, "cache_size": 8e8, "normal_grid_path": str(Path(a.normal_grids).resolve())},
          open(out / "params.json", "w"), indent=1)
for i, (z, y, x) in enumerate(seeds):
    t = time.time()
    d = out / f"s{i:02d}"
    d.mkdir(exist_ok=True)
    with open(out / f"s{i:02d}.log", "w") as log:
        subprocess.run(["vc_grow_seg_from_seed", "-v", SURFACE.format(b=BUCKET, scroll=a.scroll, scan=a.scan), "-t", str(d),
                        "-p", str(out / "params.json"), "-s", str(x), str(y), str(z), "--skip-overlap-check"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"seed {i}: {time.time() - t:.0f} s", flush=True)
