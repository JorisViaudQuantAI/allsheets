# Protocol of the comparison

Written before the scores, amended as noted. All numbers are reported, whoever wins.

- **Input of both methods**: the public M7 surface prediction (`*-surface-20260413222639-surface-m7-L0-th0.2.zarr`) of the
  9.362 um scans.
- **Boxes** (`boxes.json`): 2560 x 1536 x 2560 voxels, placed by rule where they hold the most area of the published
  segment. PHerc0211 was used to develop the tracer. PHerc0139, PHerc0814 and PHerc0500P2 were never used to tune it.
- **Ours**: one run per box, default settings, no seed, every mesh of at least 0.3 cm2.
- **VC3D**: `vc_grow_seg_from_seed` from the public image of 13 May 2026, public normal grids, step 20, 50 generations (a
  patch of about 2000 x 2000 voxels), 6 seeds taken **on** the published segment. This is the first, automatic stage of the
  VC3D workflow. We did not run the later stages (`vc_grow_seg_from_segments`, manual correction).
- **Measures**: see `evaluate.py`.
- **Trusted segments**: published segments are drawn on one scan and transferred to the others, and some do not land
  on a sheet of the 9 um scan. `reference_check.py` measures this without using either tracer. We kept segments with
  the surface prediction within 3 voxels over at least 80 % of their area: 0211 crop1711 0.87, 0139 w028 0.92, 0139 w039
  0.90, 0814 46527 0.81, 0500P2 wrap06 0.90. We dropped 0139 w035 (0.76) and w051 (0.72), 1447 w060 (0.67) and w062 (0.57).
  Two dropped boxes had already been scored for our tracer, with low coverage: 0.31 on 1447 w062, 0.46 on 0139 w035.

Amendments
1. Before any VC3D score: growth is not limited to the box (VC3D stops when one side of its patch meets the limit).
2. After seeing the development box only: the on-sheet share is also given for the pieces that carry the segment,
   because the first version also counted neighbouring windings, which only our tool traces.
3. After seeing the development box and two boxes that were then dropped: the segment check above, and the 6-voxel
   coverage, which tolerates registration noise.
