"""头发/布条中线精修：BFS 距离场 → 回溯测地路径 → 平滑 → 按曲率自适应重采样。
曲率大的地方点多（骨短），直的地方点少（骨长）。"""
import json, math
from collections import deque
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from example_paths import BASE, IMG
_d = json.loads(BASE.read_text(encoding='utf-8-sig'))
ORIG = {k: dict(v) for s in _d['skins'][0]['attachments'].values() for k, v in s.items()}

NB8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))

def _mask(n, ds, thr=60):
    a = ORIG[n]
    im = Image.open(IMG / (n + ".png")).convert('RGBA')
    w, h = im.size
    im = im.resize((max(1, w // ds), max(1, h // ds)), Image.BILINEAR)
    m = np.asarray(im)[..., 3] > thr
    return m, a['x'] - a['width'] / 2, a['y'] + a['height'] / 2

def path(n, ref, ds=3):
    """从离 ref 最近的像素出发，沿形状走出的最长测地路径（像素回溯），返回世界坐标点列"""
    m, L, T = _mask(n, ds)
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return None
    wx = L + (xs + 0.5) * ds; wy = T - (ys + 0.5) * ds
    k = int(np.argmin((wx - ref[0]) ** 2 + (wy - ref[1]) ** 2))
    sy, sx = int(ys[k]), int(xs[k])
    H, W = m.shape
    dist = np.full(m.shape, -1, np.int32)
    q = deque([(sy, sx)]); dist[sy, sx] = 0
    while q:
        r, c = q.popleft()
        d0 = dist[r, c] + 1
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = d0; q.append((rr, cc))
    # 最远点
    dm = np.where(m, dist, -1)
    far = int(np.argmax(dm)); ey, ex = divmod(far, W)
    # 回溯到起点
    px, py = [], []
    r, c = ey, ex
    for _ in range(400000):
        px.append(c); py.append(r)
        if r == sy and c == sx: break
        d0 = dist[r, c]; best = None
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and dist[rr, cc] >= 0 and dist[rr, cc] < d0:
                if best is None or dist[rr, cc] < best[0]: best = (dist[rr, cc], rr, cc)
        if best is None: break
        r, c = best[1], best[2]
    pts = [(L + (c + 0.5) * ds, T - (r + 0.5) * ds) for c, r in zip(px, py)][::-1]
    return pts

def smooth(pts, k=4):
    if len(pts) < 2 * k + 2: return pts
    out = []
    for i in range(len(pts)):
        a = pts[max(0, i - k):i + k + 1]
        out.append((sum(p[0] for p in a) / len(a), sum(p[1] for p in a) / len(a)))
    return out

def arclen(pts):
    s = [0.0]
    for i in range(1, len(pts)):
        s.append(s[-1] + math.dist(pts[i - 1], pts[i]))
    return s

def curvature(pts, win=6):
    """每点的转角/弧长比，归一化到 0..1"""
    if len(pts) < 5: return [0.0] * len(pts), 0.0
    s = arclen(pts)
    k = [0.0] * len(pts)
    for i in range(len(pts)):
        a, b = max(0, i - win), min(len(pts) - 1, i + win)
        if b - a < 2 or s[b] - s[a] < 1e-6: continue
        ax, ay = pts[a]; bx, by = pts[b]
        v1 = (pts[i][0] - ax, pts[i][1] - ay); v2 = (bx - pts[i][0], by - pts[i][1])
        n1 = math.hypot(*v1); n2 = math.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6: continue
        cosv = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        k[i] = abs(math.acos(cosv)) / (s[b] - s[a]) * 1000.0      # 相对刚度
    return k, s[-1]

def resample(pts, nb, bend_gain=2.5, dense=True):
    """按曲率加权把路径重采样成 nb+1 个点：弯处间距小，直处间距大"""
    if pts is None or len(pts) < 3:
        return pts or [(0, 0), (0, 0)], 0.0
    P = smooth(pts) if dense else pts
    k, L = curvature(P)
    s = arclen(P)
    if L < 1e-6:
        return [P[0], P[-1]], 0.0
    kmax = max(k) or 1.0
    w = [1.0 + bend_gain * (ki / kmax) for ki in k]
    Wc = [0.0]
    for i in range(1, len(P)):
        Wc.append(Wc[-1] + 0.5 * (w[i - 1] + w[i]) * (s[i] - s[i - 1]))
    Wt = Wc[-1]
    out = []
    for j in range(nb + 1):
        target = Wt * j / nb
        lo = 0
        for i in range(1, len(Wc)):
            if Wc[i] >= target: lo = i - 1; break
        else: lo = len(Wc) - 2
        seg = Wc[lo + 1] - Wc[lo]
        f = 0.0 if seg < 1e-9 else (target - Wc[lo]) / seg
        out.append((P[lo][0] + (P[lo + 1][0] - P[lo][0]) * f, P[lo][1] + (P[lo + 1][1] - P[lo][1]) * f))
    return out, L

def near_dist(pt, poly):
    best = 1e18
    for i in range(len(poly) - 1):
        p, q = poly[i], poly[i + 1]
        vx, vy = q[0] - p[0], q[1] - p[1]; L2 = vx * vx + vy * vy
        t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((pt[0] - p[0]) * vx + (pt[1] - p[1]) * vy) / L2))
        best = min(best, math.hypot(pt[0] - p[0] - vx * t, pt[1] - p[1] - vy * t))
    return best

def diverge(pts, host_poly, tol=26):
    """本层路径离开宿主路径的位置：返回 (索引, 到宿主的平均距离)。前段贴着宿主 = 分叉共用根"""
    if not host_poly: return None, 1e9
    ds_ = [near_dist(p, host_poly) for p in pts]
    near = [d for d in ds_[:max(2, len(ds_) // 4)]] or [1e9]
    if sum(near) / len(near) > tol: return None, sum(near) / len(near)
    for i, d in enumerate(ds_):
        if d > tol:
            # 要求之后一直分开，避免中段擦边
            if i + 3 < len(ds_) and all(x > tol * 0.6 for x in ds_[i:]):
                return i, sum(near) / len(near)
            return None, sum(near) / len(near)
    return None, sum(near) / len(near)

def area(n, ds=3, thr=60):
    m, L, T = _mask(n, ds, thr); return int(m.sum()) * ds * ds


# ---------------------------------------------------------------- v10：大片头发的分叉树
def _field(n, ref, ds):
    m, L, T = _mask(n, ds)
    ys, xs = np.nonzero(m)
    wx = L + (xs + 0.5) * ds; wy = T - (ys + 0.5) * ds
    k = int(np.argmin((wx - ref[0]) ** 2 + (wy - ref[1]) ** 2))
    sy, sx = int(ys[k]), int(xs[k])
    H, W = m.shape
    dist = np.full(m.shape, -1, np.int32)
    q = deque([(sy, sx)]); dist[sy, sx] = 0
    while q:
        r, c = q.popleft(); d0 = dist[r, c] + 1
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = d0; q.append((rr, cc))
    return m, L, T, dist, (sy, sx)

def _back(m, dist, ey, ex, sy, sx, L, T, ds):
    H, W = m.shape; px, py = [], []; r, c = ey, ex
    for _ in range(400000):
        px.append(c); py.append(r)
        if r == sy and c == sx: break
        d0 = dist[r, c]; best = None
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and 0 <= dist[rr, cc] < d0:
                if best is None or dist[rr, cc] < best[0]: best = (dist[rr, cc], rr, cc)
        if best is None: break
        r, c = best[1], best[2]
    return [(L + (c + 0.5) * ds, T - (r + 0.5) * ds) for c, r in zip(px, py)][::-1]

def poly_dists(pts, poly):
    """pts(N,2) 到折线 poly(M,2) 的最近距离，向量化"""
    P = np.asarray(pts, float); Q = np.asarray(poly, float)
    if len(Q) < 2: return np.hypot(P[:, 0] - Q[0, 0], P[:, 1] - Q[0, 1])
    A = Q[:-1][None]; B = Q[1:][None]; X = P[:, None]
    V = B - A; L2 = (V ** 2).sum(-1); L2[L2 < 1e-9] = 1e-9
    t = np.clip(((X - A) * V).sum(-1) / L2, 0, 1)
    proj = A + V * t[..., None]
    return np.sqrt(((X - proj) ** 2).sum(-1)).min(1)

def shared_prefix(p, q, tol):
    d = poly_dists(p, q)
    bad = np.nonzero(d >= tol)[0]
    return int(bad[0]) if len(bad) else len(p)

def tree_paths(n, ref, ds=4, max_tips=4, min_branch=250, tol=None):
    """大片头发：根 → 若干发梢的测地路径。第一条最长；之后每条必须在离开已有路径后还有足够长度，才算真分叉"""
    m, L, T, dist, (sy, sx) = _field(n, ref, ds)
    H, W = m.shape
    D = np.where(m, dist, -1)
    Dmax = int(D.max())
    pad = np.pad(D, 4, constant_values=-1)
    mx = D.copy()
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            mx = np.maximum(mx, pad[4 + dy:4 + dy + H, 4 + dx:4 + dx + W])
    cand = np.argwhere((D == mx) & (D >= 0.35 * Dmax))
    cand = sorted(cand.tolist(), key=lambda rc: -D[rc[0], rc[1]])
    paths = []
    for r, c in cand:
        p = smooth(_back(m, dist, r, c, sy, sx, L, T, ds), 3)
        s = arclen(p)
        if s[-1] < 150: continue
        if not paths:
            paths.append(p); continue
        tl = tol or max(30.0, 0.04 * arclen(paths[0])[-1])
        sh = max(shared_prefix(p, q, tl) for q in paths)
        if sh >= len(p): continue
        rem = s[-1] - s[sh]
        if rem >= max(min_branch, 0.25 * s[-1]):
            paths.append(p)
        if len(paths) >= max_tips: break
    return paths


def tree_paths2(n, ref, extra_pts=(), ds=4, max_paths=3):
    """v10b：发梢候选 = 距离场局部极大 + 挂在这片上的子发丝的发根位置（那里就是头发分出去的地方）。
    选择规则：新发梢离已有发梢够远，且离开已有路径后还剩足够长度。"""
    m, L, T, dist, (sy, sx) = _field(n, ref, ds)
    H, W = m.shape
    D = np.where(m, dist, -1)
    Dmax = int(D.max())
    pad = np.pad(D, 4, constant_values=-1)
    mx = D.copy()
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            mx = np.maximum(mx, pad[4 + dy:4 + dy + H, 4 + dx:4 + dx + W])
    cand = sorted(np.argwhere((D == mx) & (D >= 0.3 * Dmax)).tolist(), key=lambda rc: -D[rc[0], rc[1]])
    ys, xs = np.nonzero(m)
    wx = L + (xs + 0.5) * ds; wy = T - (ys + 0.5) * ds
    for ex, ey in extra_pts:                       # 子发丝发根 → 片内最近像素
        k = int(np.argmin((wx - ex) ** 2 + (wy - ey) ** 2))
        if (wx[k] - ex) ** 2 + (wy[k] - ey) ** 2 < 150 ** 2:
            cand.append([int(ys[k]), int(xs[k])])
    paths, tips = [], []
    for r, c in cand:
        p = smooth(_back(m, dist, r, c, sy, sx, L, T, ds), 3)
        s = arclen(p)
        if s[-1] < 200: continue
        if not paths:
            paths.append(p); tips.append(p[-1]); continue
        L0 = arclen(paths[0])[-1]
        if min(math.dist(p[-1], t) for t in tips) < max(220, 0.2 * L0): continue
        tl = max(35.0, 0.035 * L0)
        sh = max(shared_prefix(p, q, tl) for q in paths)
        if sh >= len(p) - 3: continue
        if s[-1] - s[sh] < max(180, 0.15 * s[-1]): continue
        paths.append(p); tips.append(p[-1])
        if len(paths) >= max_paths: break
    return paths


# ---------------------------------------------------------------- v10c：大片头发走"中轴"，按真实分叉分组
def sheet_tree(n, ref, ds=6, max_branches=3, min_frac=0.22, min_len=260, cost_pow=2.0):
    """距离变换加权的最短路（路径偏向图形中间，不抄近道）→ 前驱树 → 发梢 = 沿路径长度的局部极大。
    返回 {'main': 根到最远梢的点列, 'branches': [{'s': 在主干上的分叉弧长, 'pts': 分叉点到梢}]}"""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    m, L, T = _mask(n, ds)
    E = ndimage.distance_transform_edt(m)
    ys, xs = np.nonzero(m)
    idx = -np.ones(m.shape, np.int64); idx[ys, xs] = np.arange(len(ys))
    Emax = E.max()
    rows, cols, wts = [], [], []
    H, W = m.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        ok[ok] &= m[y2[ok], x2[ok]]
        a = idx[ys[ok], xs[ok]]; b = idx[y2[ok], x2[ok]]
        step = math.hypot(dy, dx)
        e = 0.5 * (E[ys[ok], xs[ok]] + E[y2[ok], x2[ok]])
        w = step * (Emax / (e + 0.5)) ** cost_pow
        rows += [a, b]; cols += [b, a]; wts += [w, w]
    G = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys),) * 2).tocsr()
    wx = L + (xs + 0.5) * ds; wy = T - (ys + 0.5) * ds
    src = int(np.argmin((wx - ref[0]) ** 2 + (wy - ref[1]) ** 2))
    dist, pred = dijkstra(G, indices=src, return_predecessors=True)
    order = np.argsort(dist)
    Ls = np.full(len(ys), np.inf); Ls[src] = 0.0
    for v in order:
        p = pred[v]
        if p >= 0 and np.isfinite(Ls[p]): Ls[v] = Ls[p] + math.hypot(wx[v] - wx[p], wy[v] - wy[p])
    Lgrid = np.full(m.shape, -1.0); fin = np.isfinite(Ls); Lgrid[ys[fin], xs[fin]] = Ls[fin]
    r = max(2, int(140 / ds))
    mx = ndimage.maximum_filter(Lgrid, size=2 * r + 1)
    cand = [int(idx[y, x]) for y, x in np.argwhere((Lgrid == mx) & (Lgrid > 0))]
    cand.sort(key=lambda v: -Ls[v])
    def chain(v):
        out = []
        while v >= 0:
            out.append(v)
            if v == src: break
            v = pred[v]
        return out[::-1]
    main = chain(cand[0]); Lm = Ls[cand[0]]
    on = set(main); branches = []
    for v in cand[1:]:
        ch = chain(v)
        k = 0
        while k < len(ch) and ch[k] in on: k += 1
        if k == 0 or k >= len(ch): continue
        div = ch[k - 1]
        blen = Ls[v] - Ls[div]
        if blen < max(min_len, min_frac * Lm): continue
        if any(math.hypot(wx[v] - wx[b['tip']], wy[v] - wy[b['tip']]) < 250 for b in branches): continue
        # 分叉点落在主干还是已有分支上：只接受落在主干上的（保持"主干 + 分支"两层）
        if div not in set(main): continue
        branches.append({'tip': v, 'div': div, 's': float(Ls[div]),
                         'pts': [(float(wx[i]), float(wy[i])) for i in ch[k - 1:]]})
        on |= set(ch)
        if len(branches) >= max_branches: break
    to_w = lambda ids: [(float(wx[i]), float(wy[i])) for i in ids]
    return {'main': smooth(to_w(main), 3), 'branches': [dict(b, pts=smooth(b['pts'], 3)) for b in branches], 'Lmain': float(Lm)}

def slice_by_s(path, s0, s1):
    s = arclen(path); out = []
    for i in range(len(path)):
        if s0 - 1e-6 <= s[i] <= s1 + 1e-6: out.append(path[i])
    return out if len(out) >= 2 else [path[0], path[-1]]
