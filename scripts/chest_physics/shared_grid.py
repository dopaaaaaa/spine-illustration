"""Conforming shared topology. Each texture edge is a constraint, even inside another layer."""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import Delaunay, cKDTree

from . import local_rig as rig
from .soft_region import values


def shared_topology(boxes, temp, step, spacing=0.82, near=0.255, first=0.016, second=0.65):
    h, w = temp[0][0].shape
    xs = np.unique(np.asarray(boxes)[:, [0, 2]])
    ys = np.unique(np.asarray(boxes)[:, [1, 3]])
    if (len(xs) - 1) * (len(ys) - 1) > 60:
        raise ValueError("相交的层边界过多")

    def fill(seq):
        return np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, max(1, int(np.ceil((b - a) / step))), endpoint=False)
                    for a, b in zip(seq, seq[1:])
                ]
            ),
            seq[-1],
        ]

    allx, ally = fill(xs), fill(ys)
    col = np.vstack([np.c_[np.full(len(ally), x), ally] for x in xs])
    row = np.vstack([np.c_[allx, np.full(len(allx), y)] for y in ys])
    extras = [np.unique(np.vstack([col, row]), axis=0)]

    def add(points, sep):
        q = np.array(points, dtype=float).reshape(-1, 2)
        if not len(q):
            return
        protect = np.minimum(abs(q[:, 0, None] - xs).min(axis=1), abs(q[:, 1, None] - ys).min(axis=1))
        ok = (protect > near * step) & (q[:, 0] > 0) & (q[:, 0] < w) & (q[:, 1] > 0) & (q[:, 1] < h)
        q = q[ok]
        q = q[cKDTree(np.vstack(extras)).query(q)[0] > sep * step]
        if not len(q):
            return
        skip = np.zeros(len(q), bool)
        for i, j in sorted(cKDTree(q).query_pairs(sep * step)):
            if not skip[i]:
                skip[j] = True
        if (~skip).any():
            extras.append(q[~skip])

    active = np.zeros((h, w), np.uint8)
    for alpha, pr in temp:
        r, off = rig.proxy(alpha, pr)
        cs, end = rig.axes(r, off, pr)
        add(cs + 0.5, 0.36)
        add(end.reshape(-1, 2) + 0.5, 0.41)
        active |= np.uint8(r.mask[off[1] : off[1] + h, off[0] : off[0] + w])
        for i, level in enumerate(
            [max(2.0, r.radius * first), r.width + step * second, r.width + 1.78 * step]
        ):
            m = np.uint8((r.distance >= level) & r.mask)
            co = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
            ring = []
            for curve in co:
                q = curve.reshape(-1, 2).astype(float)
                if len(q) < step * 0.65:
                    continue
                closed = np.vstack([q, q[0]])
                arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
                samp = np.linspace(
                    0, arc[-1], max(3, int(round(arc[-1] / (step * spacing)))), endpoint=False
                )
                pts = np.stack([np.interp(samp, arc, a) for a in closed.T], axis=1)
                ring.extend(pts - off + 0.5)
            if ring:
                add(ring, 0.40 if i == 0 else 0.47)
    sx = step * 1.035
    sy = sx * 0.87
    yy, xx = np.mgrid[0 : int(h / sy) + 2, 0 : int(w / sx) + 2]
    points = np.c_[((xx + 0.5 + 0.5 * (yy % 2)) * sx).ravel(), ((yy + 0.5) * sy).ravel()]
    live = values(maximum_filter(active, size=int(step * 2) + 1), points) > 0.2
    add(points[live | ((yy.ravel() % 4 == 0) & (xx.ravel() % 4 == 0))], 0.61)
    p = np.vstack(extras).round(5)
    if len(p) > 24000:
        raise ValueError("网格超出编辑预算")
    tt = []
    for a, b in zip(xs, xs[1:]):
        for c, d in zip(ys, ys[1:]):
            idx = np.flatnonzero((p[:, 0] >= a) & (p[:, 0] <= b) & (p[:, 1] >= c) & (p[:, 1] <= d))
            local = Delaunay(p[idx]).simplices
            tt.append(idx[local])
    t = np.vstack(tt)
    on = np.sum((p[:, 0] == 0) | (p[:, 0] == w) | (p[:, 1] == 0) | (p[:, 1] == h))
    if len(t) != 2 * len(p) - 2 - on:
        raise ValueError("共用网格边界存在不连续点")
    det = np.linalg.det(p[t[:, :2]] - p[t[:, 2:]])
    if det.min() <= 0.025:
        raise ValueError("极小三角形，停止自动绑定")

    def grid(a, r, off, z, c, e):
        return p, t, 0

    return grid
