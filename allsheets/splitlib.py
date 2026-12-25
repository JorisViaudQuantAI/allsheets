"""Split a traced sheet where two neighbouring windings are joined through a narrow neck.

A height field that holds one single winding has almost no tear inside. When two windings are joined through a narrow
bridge (a spot where the surface prediction touches), each column can only keep one of them, so the two fill the plane
side by side and meet along long tears. Regions = cores of the valid, untorn area after an erosion of `neck` cells,
grown back along untorn links ; two regions are kept together only if their untorn contact is at least `keep` times
the length of the tears between them. Geometry only."""
import numpy as np
from numba import njit
from scipy import ndimage

from sheetio import tear_mask


@njit(cache=True)
def _regrow(H, lab, max_step):
    A, B = H.shape
    qa = np.empty(A * B, np.int32); qb = np.empty(A * B, np.int32)
    head = 0; tail = 0
    for a in range(A):
        for b in range(B):
            if lab[a, b] > 0:
                qa[tail] = a; qb[tail] = b; tail += 1
    while head < tail:
        a = qa[head]; b = qb[head]; head += 1
        for da, db in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            c = a + da; e = b + db
            if 0 <= c < A and 0 <= e < B and H[c, e] >= 0 and lab[c, e] == 0 and abs(int(H[c, e]) - int(H[a, b])) <= max_step + 1:
                lab[c, e] = lab[a, b]
                qa[tail] = c; qb[tail] = e; tail += 1


def _pairs(H, lab, max_step, n):
    """(i, j) -> [untorn contact, tear length] in cells."""
    out = {}
    for ax in (0, 1):
        s0 = [slice(None)] * 2; s1 = [slice(None)] * 2
        s0[ax] = slice(0, -1); s1[ax] = slice(1, None)
        s0, s1 = tuple(s0), tuple(s1)
        l0, l1 = lab[s0], lab[s1]
        g = (l0 > 0) & (l1 > 0) & (l0 != l1)
        d = np.abs(H[s0][g].astype(np.int32) - H[s1][g]) > max_step + 1
        lo = np.minimum(l0[g], l1[g]).astype(np.int64); hi = np.maximum(l0[g], l1[g]).astype(np.int64)
        for t in (0, 1):
            k, c = np.unique((lo * (n + 1) + hi)[d == bool(t)], return_counts=True)
            for kk, cc in zip(k, c):
                out.setdefault((int(kk // (n + 1)), int(kk % (n + 1))), [0, 0])[t] += int(cc)
    return out


def split_conflicts(H, max_step=3.0, neck=8, keep=2.0, min_core=400):
    """Label image of the kept regions (0 = no sheet), regions numbered from 1. One region if nothing conflicts."""
    ok = H >= 0
    core = ndimage.distance_transform_edt(np.pad(ok & ~tear_mask(H, max_step), 1))[1:-1, 1:-1] > neck
    lab, n = ndimage.label(core)
    if n:
        sz = np.bincount(lab.ravel(), minlength=n + 1)
        small = sz < min_core
        small[0] = False
        lab[small[lab]] = 0
        ids = np.flatnonzero(~small[1:] & (sz[1:] > 0)) + 1
    else:
        ids = np.zeros(0, int)
    if ids.size == 0:
        return ok.astype(np.int32)
    re = np.zeros(n + 1, np.int32)
    re[ids] = np.arange(1, ids.size + 1)
    lab = re[lab]
    _regrow(H, lab, max_step)
    n = ids.size
    # what no core reaches (behind tears, or thin) : its own pieces
    rest = ok & (lab == 0)
    if rest.any():
        r = np.zeros(H.shape, np.int32)
        l2, m = ndimage.label(rest & ~tear_mask(H, max_step))
        r[l2 > 0] = l2[l2 > 0] + n
        lab = np.where(r > 0, r, lab)
        n += m
    P = _pairs(H, lab, max_step, n)
    par = np.arange(n + 1)

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    nb = {}
    for (i, j), (c, t) in P.items():
        nb.setdefault(i, {})[j] = [c, t]
        nb.setdefault(j, {})[i] = [c, t]
    import heapq
    hq = [(-c, i, j) for (i, j), (c, t) in P.items() if c > 0]
    heapq.heapify(hq)
    while hq:
        c, i, j = heapq.heappop(hq)
        i, j = find(i), find(j)
        if i == j or j not in nb.get(i, {}):
            continue
        c1, t1 = nb[i][j]
        if c1 != -c:  # stale entry : the pair has grown since
            if c1 > -c:
                heapq.heappush(hq, (-c1, i, j))
            continue
        if c1 < keep * t1:
            continue
        if len(nb[i]) < len(nb[j]):
            i, j = j, i
        par[j] = i
        for k, (ck, tk) in nb.pop(j).items():
            del nb[k][j]
            if k == i:
                continue
            e = nb[i].setdefault(k, [0, 0])
            e[0] += ck; e[1] += tk
            nb[k][i] = e
            if e[0] > 0:
                heapq.heappush(hq, (-e[0], i, k))
    root = np.array([find(i) for i in range(n + 1)])
    u, inv = np.unique(root[lab], return_inverse=True)
    out = inv.reshape(H.shape).astype(np.int32)
    return out if u[0] == 0 else out + 1
