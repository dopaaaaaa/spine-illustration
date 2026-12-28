import json, math
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from example_paths import BASE, IMG
_d = json.loads(BASE.read_text(encoding='utf-8-sig'))
ORIG = {k: dict(v) for s in _d['skins'][0]['attachments'].values() for k, v in s.items()}
SLOTS = [s['name'] for s in _d['slots']]

def mask(n, ds=4, thr=60):
    """返回 (bool数组, 左上世界x, 左上世界y, ds)。数组行向下=世界y减小"""
    a = ORIG[n]
    im = Image.open(IMG / (n + ".png")).convert('RGBA')
    w, h = im.size
    im = im.resize((max(1, w // ds), max(1, h // ds)), Image.BILINEAR)
    m = np.asarray(im)[..., 3] > thr
    return m, a['x'] - a['width'] / 2, a['y'] + a['height'] / 2, ds

def to_world(m, L, T, ds, r, c):
    return L + (c + 0.5) * ds, T - (r + 0.5) * ds

def slices(n, axis='y', step=100, ds=4):
    m, L, T, ds = mask(n, ds)
    out = []
    if axis == 'y':
        for r0 in range(0, m.shape[0], max(1, step // ds)):
            rows = m[r0:r0 + max(1, step // ds)]
            cs = np.nonzero(rows.any(0))[0]
            if len(cs) == 0: continue
            y = T - (r0 + rows.shape[0] / 2) * ds
            out.append((round(y), round(L + cs.min() * ds), round(L + cs.max() * ds), round(L + np.nonzero(rows)[1].mean() * ds)))
    return out

def geodesic_centerline(n, ref, nseg, ds=4):
    """从离 ref 最近的像素开始做 BFS 测地距离，按距离分 nseg+1 个点取质心，返回世界坐标点列与长度"""
    from collections import deque
    m, L, T, ds = mask(n, ds)
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return None, 0
    wx = L + (xs + 0.5) * ds; wy = T - (ys + 0.5) * ds
    k = np.argmin((wx - ref[0]) ** 2 + (wy - ref[1]) ** 2)
    H, W = m.shape
    dist = np.full(m.shape, -1, np.int32)
    q = deque([(ys[k], xs[k])]); dist[ys[k], xs[k]] = 0
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and m[rr, cc] and dist[rr, cc] < 0:
                dist[rr, cc] = dist[r, c] + 1; q.append((rr, cc))
    D = dist[ys, xs].astype(float)
    ok = D >= 0
    Dm = np.percentile(D[ok], 98)
    pts = []
    edges = np.linspace(0, Dm, nseg + 1)
    band = Dm / nseg * 0.25
    for i, e in enumerate(edges):
        lo, hi = (e - band, e + band)
        if i == 0: lo, hi = 0, band * 1.5
        if i == nseg: lo, hi = Dm - band * 1.5, Dm + 1e9
        sel = ok & (D >= lo) & (D <= hi)
        pts.append((float(wx[sel].mean()), float(wy[sel].mean())))
    length = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    return pts, length

def area(n, ds=4):
    m, *_ = mask(n, ds); return int(m.sum()) * ds * ds
