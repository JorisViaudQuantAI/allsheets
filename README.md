# allsheets: trace every sheet of a scroll region in one run

`allsheets` turns a box of a Herculaneum scroll into tifxyz meshes of **all** the papyrus sheets it contains, with one
command, no seed point, no manual step and no GPU. It reads the public M7 surface prediction and writes meshes that open
directly in VC3D. On a 24 x 14 x 24 mm box it gives 100 to 380 cm2 of meshes in 2 to 8 minutes on 4 CPU cores with about 8 GB of memory.

![cross-section](figures/0211_xy.png)
*PHerc0211, one XY slice. Left: the team's published segment. Middle: VC3D's seed tracer started from six points of that
segment. Right: our output, one colour per mesh. Nothing was selected or cleaned.*

## Why

The usual tools grow one sheet from a seed: somebody picks a seed, grows a patch, checks it, starts again. That is the right way
to make one large, clean segment. It is slow when the question is "what is in this region?": screening a scroll for ink,
choosing where to spend segmentation time, giving an ink model many surfaces, or finding which windings are followable
at all. `allsheets` answers that question first. Its meshes are smaller and less clean than a hand-made segment, but
there are hundreds of them, for every winding at once.

## Quick start

```bash
pip install -r requirements.txt        # Python 3.10 to 3.12
python allsheets/trace_sheets.py --scroll PHerc0139 --scan 20250728140407 --voxel-um 9.362 \
    --origin 6400 3328 3328 --size 768 768 768 --out out/demo      # Z Y X, level-0 voxels
```

This demo box takes about 15 to 20 seconds and writes 12 meshes. A full 2560 x 1536 x 2560 box takes 2 to 8 minutes.
Use `--surface PATH_OR_URL` for your own binary surface prediction (OME-Zarr).

Output:

```
out/demo/meshes/t000/{x,y,z}.tif, meta.json    # tifxyz, level-0 voxels, -1 = invalid, largest sheet first
out/demo/sheets.json                           # area and bounding box of every mesh
out/demo/trace.json                            # parameters, traced area, share of the surface prediction followed
```

The meshes were read back with VC3D's own tools (`vc_tifxyz2obj`). To render one: `vc_render_tifxyz`.

From Python:

```python
import sys; sys.path.insert(0, "allsheets")
import sheetio
d = sheetio.load("out/demo/sheets.npz")
ok, z, y, x = sheetio.grid_zyx(d, 0)            # the largest sheet, on its own 2D grid
```

## How it works

1. **Every voxel is a seed.** Along each of the three axes, take the centre of every thin run of the surface prediction
   where the sheet faces that axis.
2. **Links that refuse to guess.** Neighbouring centres are linked if the next one lies where the local slope predicts.
   If a second surface is also close to the prediction, the link is refused: the sheet stops instead of jumping to the
   next winding.
3. **Three axes, one answer.** The three sets are reconciled in 3D: the largest sheet keeps each voxel.
4. **Stitching.** Pieces are joined across holes of the prediction (up to 12 cells) when both edges point at each other
   and never when they overlap, because two pieces above the same cell are two windings.
5. **Cutting narrow bridges.** Where two windings touch through a small passage, the merged sheet is cut there and each
   side is rebuilt from long contacts only.

## Comparison with VC3D's seed tracer

Five boxes on four scrolls, each scored against one published team segment. PHerc0211 was used to develop the tool; the other
three scrolls were not. VC3D gets six seeds placed on the segment itself; `allsheets` gets nothing.

| Box, trusted segment | Method | Segment covered, 3 voxels | 6 voxels | Pieces for 90 % | On-sheet share | Meshes in the box | Minutes |
|---|---|---|---|---|---|---|---|
| PHerc0211 (development), 7.7 cm2 | **allsheets** | 77 % | 91 % | 6 | 83 % (58 %) | 382 cm2 | 8 |
|  | VC3D, 6 seeds | 58 % | 69 % | 4 | 89 % (82 %) | 15 cm2 | 24 |
| PHerc0139 w028, 14.8 cm2 | **allsheets** | 80 % | 92 % | 6 | 75 % (57 %) | 330 cm2 | 5 |
|  | VC3D, 6 seeds | 50 % | 56 % | 4 | 91 % (80 %) | 13 cm2 | 27 |
| PHerc0139 w039, 11.3 cm2 | **allsheets** | 75 % | 86 % | 7 | 78 % (64 %) | 328 cm2 | 6 |
|  | VC3D, 6 seeds | 56 % | 63 % | 4 | 96 % (90 %) | 10 cm2 | 25 |
| PHerc0814 46527, 3.2 cm2 | **allsheets** | 58 % | 80 % | 4 | 73 % (49 %) | 235 cm2 | 6 |
|  | VC3D, 6 seeds | 63 % | 88 % | 3 | 73 % (55 %) | 15 cm2 | 23 |
| PHerc0500P2 wrap06, 0.6 cm2 | **allsheets** | 37 % | 51 % | 2 | 40 % (23 %) | 97 cm2 | 2 |
|  | VC3D, 6 seeds | 82 % | 99 % | 2 | 81 % (91 %) | 13 cm2 | 20 |

*Segment covered*: share of the segment with a mesh within 3 or 6 voxels (28 or 56 um). *Pieces for 90 %*: meshes needed for
90 % of what is covered. *On-sheet share*: how much of the meshes that carry the segment stays on it where they pass near it, in brackets for all
meshes near it. *Minutes*: wall time on a shared 4-core machine, for the whole box (allsheets) or the six patches (VC3D),
so read them as orders of magnitude.

![flattened](figures/0211_flat.png)
*PHerc0211, the same region flattened from each surface (CT, mean of 3 layers). The fibres are continuous in all three. Black: not covered.*

![w028](figures/0139_w028_xy.png)
*PHerc0139, w028.*

![w028 flat](figures/0139_w028_flat.png)
*PHerc0139, w028, flattened (the scale differs between panels). Our piece is larger, with holes and a seam.*

![0814](figures/0814_xy.png)
*PHerc0814: compact papyrus. Many sheets are followed, in shorter pieces.*

![0814 flat](figures/0814_flat.png)
*PHerc0814, flattened: here our surface is torn, and VC3D's is better.*

![0500P2](figures/0500P2_wrap06_xy.png)
*PHerc0500P2: outer edge of the scroll. VC3D follows the segment much better. We also trace the scroll case.*

What we read in these numbers:

- **Every winding at once.** One run gives 7 to 32 times the mesh area of six VC3D patches, in 3 to 10 times less time, and
  nobody has to choose a seed.
- **On the three PHerc0211 and PHerc0139 boxes, it also covers more of the segment** (75 to 80 % against 50 to 58 % within 3 voxels).
- **On PHerc0814 and PHerc0500P2, VC3D covers more** (63 against 58 %, and 82 against 37 %). Start from VC3D there.
- **VC3D patches are cleaner**: fewer pieces, and a higher on-sheet share in four boxes out of five.

VC3D was run at its first automatic stage only. Its later stages (`vc_grow_seg_from_segments`, manual correction) join and
clean patches, and would improve its result. The two tools fit together: use `allsheets` to see what a region holds, then VC3D
to make the final segment.

We also ran the team's winding model (`infer_volume`, v3) on one 768 x 1024 x 1024 part of the PHerc0211 box. It covered 79 % of
the segment within 3 voxels, against 85 % for `allsheets` and 69 % for VC3D there. It gives one connected, numbered surface
per winding, which `allsheets` does not, but took 3 h 23 min on CPU (it is meant for a GPU).

The full protocol, its amendments and the segments we dropped are in [benchmark/PROTOCOL.md](benchmark/PROTOCOL.md), the
scores in [benchmark/results/results.json](benchmark/results/results.json).

## Limits

- **Pieces, not windings.** A winding comes out as several meshes. This is a starting point for segmentation, not a
  replacement for it.
- **Layer jumps remain.** See the on-sheet column. Check a mesh in cross-section before you trust a line of text on it.
- **It is only as good as the surface prediction.** Where the prediction is clumped (crushed or very compact papyrus)
  little can be followed, and the meshes tear (see PHerc0814 above). The tool prints a warning under 30 %.
- The PHerc0500P2 box is at the damaged outer edge of the scroll, and the tool does poorly there.
- It also traces the scroll case when the prediction covers it (visible in the PHerc0500P2 figure).
- No ink is read, and the written side is not decided: read both faces.

## Data and licence

Code: MIT. Input: the public M7 surface predictions, scans and segments of the Vesuvius Challenge open data; the figures
show that data and keep its CC BY-NC 4.0 licence. No model weights are included.

Written with the help of Claude (Anthropic).
