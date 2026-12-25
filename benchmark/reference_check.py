#!/usr/bin/env python
"""Is a published segment registered well enough on this scan to judge a tracer? Uses neither tracer.

  python benchmark/reference_check.py --ref SEGMENT_DIR --scroll PHerc0139 --scan 20250728140407 --origin Z Y X --size DZ DY DX

Prints the share of the segment that has the surface prediction within 3 voxels along its normal, and the density of the
prediction at each offset. A well registered segment gives a clear peak near 0; a flat profile means that the mesh does
not lie on a sheet of this scan (segments are drawn on one scan and transferred to the others).
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

import meshio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "allsheets"))
from trace_sheets import BUCKET, SURFACE, fetch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ref", required=True)
ap.add_argument("--scroll", required=True)
ap.add_argument("--scan", required=True)
ap.add_argument("--origin", type=int, nargs=3, required=True)
ap.add_argument("--size", type=int, nargs=3, required=True)
a = ap.parse_args()
with tempfile.TemporaryDirectory() as tmp:
    fetch(SURFACE.format(b=BUCKET, scroll=a.scroll, scan=a.scan), a.origin, a.size, f"{tmp}/s.npy")
    m = np.load(f"{tmp}/s.npy") > 0
o = np.array(a.origin)
P, N, g, _, _ = meshio.dense(a.ref, o + 30, o + np.array(m.shape) * 2 - 30, spacing=20)
P, N = P[g], N[g]
at = lambda t: m[tuple(((P + t * N - o) / 2).astype(int).T)]
print(f"{len(P)} points, surface prediction within 3 voxels: {np.any([at(t) for t in range(-3, 4)], 0).mean():.3f}")
for t in range(-12, 13, 2):
    print(f"{t:+4d} voxels  {at(t).mean():.2f}  " + "#" * int(60 * at(t).mean()))
