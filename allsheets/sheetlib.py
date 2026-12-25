"""Core of the all-sheets tracer (geometry only, reads no ink score).

A sheet is a height field h = f(a, b) along one of the three volume axes, traced on the centres of the thin
M7 surface prediction. Every centre of the box is a seed (no seed columns), links are slope-predicted and refused
when ambiguous (two surfaces close to the prediction), so sheets stop instead of jumping to the next winding.
"""
import numpy as np
from numba import njit

# axis name -> transpose that puts the height axis in position 1, from (z, y, x)
TPS = 0.0  # extra link tolerance per unit of slope (steep sheets have noisier centres)
PERM = {"y": (0, 1, 2), "x": (0, 2, 1), "z": (1, 0, 2)}


@njit(cache=True)
def _runlen(m, i, j, k, ax, cap):
    """Length of the run of non-zero voxels through (i, j, k) along axis ax, capped."""
    n = 1
    s0, s1, s2 = m.shape
    for sgn in (-1, 1):
        t = 1
        while t <= cap:
            ii, jj, kk = i, j, k
            if ax == 0:
                ii = i + sgn * t
                if ii < 0 or ii >= s0:
                    break
            elif ax == 1:
                jj = j + sgn * t
                if jj < 0 or jj >= s1:
                    break
            else:
                kk = k + sgn * t
                if kk < 0 or kk >= s2:
                    break
            if m[ii, jj, kk] == 0:
                break
            n += 1
            t += 1
    return n


@njit(cache=True)
def _centres_pass(m, max_thick, ratio, fill, start, hts, half):
    """m is (A, H, B) with the height axis in the middle. Centre of every run along H that is thin enough and
    whose run along H is not much longer than the runs along A and B (the sheet normal is near H)."""
    A, H, B = m.shape
    n = 0
    for a in range(A):
        for b in range(B):
            if fill:
                start[a, b] = n
            h = 0
            while h < H:
                if m[a, h, b] == 0:
                    h += 1
                    continue
                h0 = h
                while h < H and m[a, h, b] != 0:
                    h += 1
                t = h - h0
                if t > max_thick or h0 == 0 or h == H:
                    continue
                c = (h0 + h - 1) // 2
                cap = int(ratio * t) + 2
                ra = _runlen(m, a, c, b, 0, cap)
                rb = _runlen(m, a, c, b, 2, cap)
                if t > ratio * min(ra, rb):
                    continue
                if fill:
                    hts[n] = c
                    half[n] = t
                n += 1
    return n


def centres(m, max_thick=8, ratio=1.6):
    A, H, B = m.shape
    start = np.zeros((A, B), np.int64)
    n = _centres_pass(m, max_thick, ratio, False, start, np.zeros(1, np.int16), np.zeros(1, np.int8))
    hts = np.zeros(n, np.int16)
    half = np.zeros(n, np.int8)
    _centres_pass(m, max_thick, ratio, True, start, hts, half)
    flat = start.ravel()
    cnt = np.empty(A * B, np.int32)
    cnt[:-1] = np.diff(flat)
    cnt[-1] = n - flat[-1]
    return start, cnt.reshape(A, B), hts, half


@njit(cache=True)
def trace(start, cnt, hts, tp, amb, max_step, relabel, lab, sizes_out):
    """Label every centre with a sheet id. Each sheet is single valued over (a, b).
    tp: max distance between the slope prediction and the accepted centre; amb: a second centre closer than
    (distance of the first + amb) makes the link ambiguous and it is refused.
    If relabel is True, lab already holds ids and growth continues from the existing sheets, largest first
    (sizes_out gives the order); only unlabelled centres are absorbed."""
    A, B = cnt.shape
    stamp = np.full((A, B), -1, np.int32)
    cur = np.zeros((A, B), np.int64)
    qa = np.empty(A * B, np.int32)
    qb = np.empty(A * B, np.int32)
    da = (-1, 1, 0, 0)
    db = (0, 0, -1, 1)
    sid = 0
    nseed = 0
    for a0 in range(A):
        for b0 in range(B):
            for k0 in range(cnt[a0, b0]):
                i0 = start[a0, b0] + k0
                if lab[i0] >= 0:
                    continue
                lab[i0] = sid
                stamp[a0, b0] = sid
                cur[a0, b0] = i0
                qa[0] = a0
                qb[0] = b0
                head = 0
                tail = 1
                while head < tail:
                    a = qa[head]
                    b = qb[head]
                    head += 1
                    y = float(hts[cur[a, b]])
                    for d in range(4):
                        a2 = a + da[d]
                        b2 = b + db[d]
                        if a2 < 0 or a2 >= A or b2 < 0 or b2 >= B or stamp[a2, b2] == sid:
                            continue
                        c = cnt[a2, b2]
                        if c == 0:
                            continue
                        # slope from the cells behind
                        s = 0.0
                        a1 = a - da[d]
                        b1 = b - db[d]
                        if 0 <= a1 < A and 0 <= b1 < B and stamp[a1, b1] == sid:
                            s = y - hts[cur[a1, b1]]
                            a0_ = a - 2 * da[d]
                            b0_ = b - 2 * db[d]
                            if 0 <= a0_ < A and 0 <= b0_ < B and stamp[a0_, b0_] == sid:
                                s = 0.5 * (y - hts[cur[a0_, b0_]])
                        if s > max_step:
                            s = max_step
                        elif s < -max_step:
                            s = -max_step
                        p = y + s
                        st = start[a2, b2]
                        best = -1
                        d1 = 1e9
                        d2 = 1e9
                        for k in range(c):
                            dd = abs(hts[st + k] - p)
                            if dd < d1:
                                d2 = d1
                                d1 = dd
                                best = st + k
                            elif dd < d2:
                                d2 = dd
                        if d1 > tp + TPS * abs(s) or d2 < d1 + amb or abs(hts[best] - y) > max_step:
                            continue
                        if lab[best] >= 0:
                            continue
                        lab[best] = sid
                        stamp[a2, b2] = sid
                        cur[a2, b2] = best
                        qa[tail] = a2
                        qb[tail] = b2
                        tail += 1
                sid += 1
    return sid


@njit(cache=True)
def grow(start, cnt, hts, lab, order, tp, amb, max_step, min_size, sizes):
    """Absorption pass: each sheet of at least min_size cells, largest first, floods over centres that belong
    to fragments smaller than min_size, with the same link rule but a looser ambiguity margin."""
    A, B = cnt.shape
    stamp = np.full((A, B), -1, np.int32)
    cur = np.zeros((A, B), np.int64)
    qa = np.empty(A * B, np.int32)
    qb = np.empty(A * B, np.int32)
    da = (-1, 1, 0, 0)
    db = (0, 0, -1, 1)
    n = hts.size
    # column of every centre
    for oi in range(order.size):
        sid = order[oi]
        if sizes[sid] < min_size:
            break
        tail = 0
        for a in range(A):
            for b in range(B):
                st = start[a, b]
                for k in range(cnt[a, b]):
                    if lab[st + k] == sid:
                        stamp[a, b] = sid
                        cur[a, b] = st + k
                        qa[tail] = a
                        qb[tail] = b
                        tail += 1
                        break
        head = 0
        while head < tail:
            a = qa[head]
            b = qb[head]
            head += 1
            y = float(hts[cur[a, b]])
            for d in range(4):
                a2 = a + da[d]
                b2 = b + db[d]
                if a2 < 0 or a2 >= A or b2 < 0 or b2 >= B or stamp[a2, b2] == sid:
                    continue
                c = cnt[a2, b2]
                if c == 0:
                    continue
                s = 0.0
                a1 = a - da[d]
                b1 = b - db[d]
                if 0 <= a1 < A and 0 <= b1 < B and stamp[a1, b1] == sid:
                    s = y - hts[cur[a1, b1]]
                    a0_ = a - 2 * da[d]
                    b0_ = b - 2 * db[d]
                    if 0 <= a0_ < A and 0 <= b0_ < B and stamp[a0_, b0_] == sid:
                        s = 0.5 * (y - hts[cur[a0_, b0_]])
                if s > max_step:
                    s = max_step
                elif s < -max_step:
                    s = -max_step
                p = y + s
                st = start[a2, b2]
                best = -1
                d1 = 1e9
                d2 = 1e9
                for k in range(c):
                    dd = abs(hts[st + k] - p)
                    if dd < d1:
                        d2 = d1
                        d1 = dd
                        best = st + k
                    elif dd < d2:
                        d2 = dd
                if d1 > tp + TPS * abs(s) or d2 < d1 + amb or abs(hts[best] - y) > max_step:
                    continue
                o = lab[best]
                if o >= 0 and sizes[o] >= min_size:
                    continue
                if o >= 0:
                    sizes[o] -= 1
                lab[best] = sid
                sizes[sid] += 1
                stamp[a2, b2] = sid
                cur[a2, b2] = best
                qa[tail] = a2
                qb[tail] = b2
                tail += 1
    return 0


@njit(cache=True)
def cell_index(start, cnt, n):
    """(a, b) of every centre."""
    A, B = cnt.shape
    ca = np.empty(n, np.int32)
    cb = np.empty(n, np.int32)
    for a in range(A):
        for b in range(B):
            st = start[a, b]
            for k in range(cnt[a, b]):
                ca[st + k] = a
                cb[st + k] = b
    return ca, cb


def surface_area_vox2(m, block=32):
    """Approximate area of the surface prediction (voxel^2 units), per sub-block:
    sqrt(Fz^2 + Fy^2 + Fx^2) / 2 with F the number of surface/background faces along each axis."""
    b = m > 0
    tot = 0.0
    Z, Y, X = b.shape
    for z0 in range(0, Z, block * 8):
        s = b[z0:z0 + block * 8 + 1]
        F = []
        for ax in range(3):
            d = np.diff(s.view(np.int8), axis=ax) != 0
            sl = [slice(0, (min(block * 8, s.shape[0] - (1 if s.shape[0] > block * 8 else 0)))), slice(0, Y - 1),
                  slice(0, X - 1)]
            d = d[tuple(sl)]
            zz, yy, xx = (d.shape[0] // block) * block, (d.shape[1] // block) * block, (d.shape[2] // block) * block
            d = d[:zz, :yy, :xx].reshape(zz // block, block, yy // block, block, xx // block, block).sum((1, 3, 5))
            F.append(d.astype(np.float64))
        n = min(f.shape[0] for f in F)
        tot += float(np.sqrt(F[0][:n] ** 2 + F[1][:n] ** 2 + F[2][:n] ** 2).sum() / 2)
    return tot


@njit(cache=True)
def _find(start, cnt, lab, a, b, L):
    st = start[a, b]
    for k in range(cnt[a, b]):
        if lab[st + k] == L:
            return st + k
    return -1


@njit(cache=True)
def boundary_votes(start, cnt, hts, lab, sizes, smin, G, tp, tpk, amb, fill, oa, ob):
    """For every boundary cell of every fragment, extrapolate the sheet along the missing direction (up to G
    cells, slope from the cells behind) and vote for the fragment found there. Returns the number of votes."""
    A, B = cnt.shape
    da = (-1, 1, 0, 0)
    db = (0, 0, -1, 1)
    n = 0
    for a in range(A):
        for b in range(B):
            st0 = start[a, b]
            for k0 in range(cnt[a, b]):
                i = st0 + k0
                Lb = lab[i]
                if Lb < 0 or sizes[Lb] < smin:
                    continue
                y = float(hts[i])
                for d in range(4):
                    a2 = a + da[d]
                    b2 = b + db[d]
                    if a2 < 0 or a2 >= A or b2 < 0 or b2 >= B:
                        continue
                    if _find(start, cnt, lab, a2, b2, Lb) >= 0:
                        continue
                    s = 0.0
                    for j in (8, 4, 2, 1):
                        a1 = a - j * da[d]
                        b1 = b - j * db[d]
                        if 0 <= a1 < A and 0 <= b1 < B:
                            q = _find(start, cnt, lab, a1, b1, Lb)
                            if q >= 0:
                                s = (y - hts[q]) / j
                                break
                    for k in range(1, G + 1):
                        a3 = a + k * da[d]
                        b3 = b + k * db[d]
                        if a3 < 0 or a3 >= A or b3 < 0 or b3 >= B:
                            break
                        c = cnt[a3, b3]
                        if c == 0:
                            continue
                        p = y + s * k
                        st = start[a3, b3]
                        best = -1
                        d1 = 1e9
                        d2 = 1e9
                        for kk in range(c):
                            dd = abs(hts[st + kk] - p)
                            if dd < d1:
                                d2 = d1
                                d1 = dd
                                best = st + kk
                            elif dd < d2:
                                d2 = dd
                        if d1 > tp + tpk * k:
                            continue
                        if d2 < d1 + amb:
                            break
                        L2 = lab[best]
                        if L2 == Lb:
                            break
                        if L2 < 0 or sizes[L2] < smin:
                            continue
                        if fill:
                            oa[n] = Lb
                            ob[n] = L2
                        n += 1
                        break
    return n


@njit(cache=True)
def group_by_label(lab, sizes):
    off = np.zeros(sizes.size + 1, np.int64)
    for i in range(sizes.size):
        off[i + 1] = off[i] + sizes[i]
    pos = off[:-1].copy()
    idx = np.empty(off[-1], np.int32)
    for i in range(lab.size):
        L_ = lab[i]
        if L_ >= 0:
            idx[pos[L_]] = i
            pos[L_] += 1
    return off, idx


@njit(cache=True)
def merge_fragments(shape, ca, cb, off, idx, sizes, order, smin, adj_off, adj_nbr, adj_votes, vmin, ovl):
    """Largest-first agglomeration of fragments along the voted contacts, refusing any merge whose (a, b)
    footprints overlap (two pieces over the same cell are two different windings)."""
    A, B = shape
    nf = sizes.size
    cluster = np.arange(nf).astype(np.int32)
    assigned = np.zeros(nf, np.bool_)
    stamp = np.full((A, B), -1, np.int32)
    queue = np.empty(nf, np.int32)
    for oi in range(order.size):
        X = order[oi]
        if sizes[X] < smin:
            break
        if assigned[X]:
            continue
        assigned[X] = True
        for t in range(off[X], off[X + 1]):
            stamp[ca[idx[t]], cb[idx[t]]] = X
        queue[0] = X
        head = 0
        tail = 1
        while head < tail:
            F = queue[head]
            head += 1
            for e in range(adj_off[F], adj_off[F + 1]):
                if adj_votes[e] < vmin:
                    break
                Y = adj_nbr[e]
                if assigned[Y]:
                    continue
                o = 0
                for t in range(off[Y], off[Y + 1]):
                    if stamp[ca[idx[t]], cb[idx[t]]] == X:
                        o += 1
                if o > ovl * sizes[Y]:
                    continue
                assigned[Y] = True
                cluster[Y] = X
                for t in range(off[Y], off[Y + 1]):
                    stamp[ca[idx[t]], cb[idx[t]]] = X
                queue[tail] = Y
                tail += 1
    return cluster


def stitch(start, cnt, hts, lab, sizes, smin=30, G=12, tp=1.25, tpk=0.12, amb=1.0, vmin=4, ovl=0.01):
    """Merge fragments of one axis across contacts and small gaps. Returns the new labels (same ids space)."""
    sizes = sizes.astype(np.int64)
    n = boundary_votes(start, cnt, hts, lab, sizes, smin, G, tp, tpk, amb, False, np.zeros(1, np.int32),
                       np.zeros(1, np.int32))
    oa = np.empty(n, np.int32)
    ob = np.empty(n, np.int32)
    boundary_votes(start, cnt, hts, lab, sizes, smin, G, tp, tpk, amb, True, oa, ob)
    nf = sizes.size
    lo = np.minimum(oa, ob).astype(np.int64)
    hi = np.maximum(oa, ob).astype(np.int64)
    key, votes = np.unique(lo * nf + hi, return_counts=True)
    lo = (key // nf).astype(np.int32)
    hi = (key % nf).astype(np.int32)
    src = np.concatenate([lo, hi])
    dst = np.concatenate([hi, lo])
    v = np.concatenate([votes, votes]).astype(np.int32)
    o = np.lexsort((-v, src))
    src, dst, v = src[o], dst[o], v[o]
    adj_off = np.zeros(nf + 1, np.int64)
    np.cumsum(np.bincount(src, minlength=nf), out=adj_off[1:])
    ca, cb = cell_index(start, cnt, hts.size)
    off, idx = group_by_label(lab, sizes)
    order = np.argsort(-sizes).astype(np.int64)
    cluster = merge_fragments(cnt.shape, ca, cb, off, idx, sizes, order, smin, adj_off, dst, v, vmin, ovl)
    return np.where(lab >= 0, cluster[np.maximum(lab, 0)], -1).astype(np.int32), int(len(key))
