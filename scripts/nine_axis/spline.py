"""v8 shared pose kernel and robust cubic plates in units of one face width."""
from __future__ import annotations

from functools import lru_cache
import numpy as np


def _features(q):
    x, y = q.T
    return np.c_[x, y, .53*x*x, .51*y*y, .47*x*y, .16*x**3, .14*y**3,
                 .20*x*x*y, .18*x*y*y, .11*x*x*y*y]


def _kernel(q, keys):
    def gauss(d):
        return np.exp(-.5*np.sum((d/[.64, .67])**2, axis=-1))
    # Anchor both terms at neutral. The polynomial gives a common tangent at
    # the origin. A small short-range term can pick up non-polynomial effects.
    g = (gauss(q[:, None]-keys) - gauss(q)[:, None] - gauss(keys)[None] + 1.)
    return _features(q) @ _features(keys).T + .068**2*g


class PoseField:
    """Use the same pose weights for complete sets of solved material offsets.

    A missing measurement has a spatial prior, not a synthetic observation.
    Unseen edges get a weak zero *correction* so rotation continues there.
    """
    def __init__(self, keys, weights):
        xy = np.asarray(keys, float).reshape(-1, 2)
        self.count = len(xy)
        self.keys = xy
        self.guards = []
        self.cache = {}
        if not len(xy):
            return
        if len(xy) > 160:
            raise ValueError('请从视频筛选至多 160 个可信姿态，其余作为留出检查。')
        corners = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y], float)
        distance = np.linalg.norm(corners[:, None]-xy, axis=2).min(1)
        unseen = distance > .52
        self.guards = corners[unseen].tolist()
        self.keys = np.vstack([xy, corners[unseen]])
        # Adjust the observation noise, not the measured offset itself.
        w = np.clip(np.asarray(weights, float), 0., 1.)
        std = np.r_[.014+.18*(1.-w)**1.7, .048/np.minimum(1., distance[unseen])]
        eye = np.eye(len(self.keys))
        self.map = np.linalg.solve(_kernel(self.keys, self.keys) + np.diag(std**2),
                                   eye[:, :self.count])

    def weights(self, x, y):
        if not self.count or not (x or y):
            return np.zeros(self.count)
        key = float(x), float(y)
        if key not in self.cache:
            row = (_kernel(np.array([key]), self.keys) @ self.map)[0]
            # A cluster of nearly coincident video frames must not give an
            # enormous lever arm over a missing corner.
            norm = abs(row).sum()
            if norm > 4.:
                row *= (4.+np.tanh(norm-4.))/norm
            if len(self.cache) >= 4096:
                self.cache.clear()
            self.cache[key] = row
        return self.cache[key]


def _basis(x, n, lo, hi):
    z = np.clip((x-lo)*(n-3)/(hi-lo), 0., n-3-1.e-8)
    i = z.astype(int)
    t = z-i
    a = np.zeros((len(x), n))
    a[np.arange(len(x))[:, None], i[:, None]+np.arange(4)] = np.column_stack([
        (1-t)**3, 4-6*t*t+3*t**3, 1+3*t+3*t*t-3*t**3, t**3])/6.
    return a


@lru_cache(12)
def _regularizer(nx, ny, rigidity, bend):
    # Tensor first differences resist stretch. Second and cross differences
    # penalize ripples while preserving constant shifts and local slopes.
    mat = np.eye(nx*ny)*.000025
    for i,j,k in [(1,0,rigidity),(0,1,rigidity),(2,0,bend),(0,2,bend),(1,1,bend*1.6)]:
        d = np.kron(np.diff(np.eye(ny), j, axis=0), np.diff(np.eye(nx), i, axis=0))
        mat += k*(d.T @ d)
    return mat


class Plate:
    """Cubic tensor B-spline. Fit *displacements*, leaving the ink intact."""
    def __init__(self, bounds, shape, rigidity=.04, bend=.21):
        self.bounds = bounds
        self.nx, self.ny = shape
        self.reg = _regularizer(*shape, rigidity, bend)
        self.constraints = []

    def basis(self, q):
        x0,y0,x1,y1 = self.bounds
        x = _basis(q[:, 0], self.nx, x0, x1)
        y = _basis(q[:, 1], self.ny, y0, y1)
        return (y[:, :, None]*x[:, None, :]).reshape(len(q), -1)

    def add(self, p, delta, weight):
        p = np.asarray(p, float).reshape(-1, 2)
        if not len(p):
            return
        offset = np.broadcast_to(np.asarray(delta, float), p.shape)
        w = np.broadcast_to(np.asarray(weight, float), (len(p),))
        self.constraints.append((p, offset, w))

    def solve(self, threshold=.037):
        if not self.constraints:
            return np.zeros((len(self.reg), 2))
        p, delta, weight = (np.concatenate(x, axis=0) for x in zip(*self.constraints))
        mat = self.basis(p)
        w = weight
        for i in range(3):
            qt = mat.T*w[None]
            coef = np.linalg.solve(qt @ mat + self.reg, qt @ delta)
            dist = np.linalg.norm(mat @ coef - delta, axis=1)
            if not (dist > threshold).any():
                break
            w = weight*np.minimum(1., threshold/np.maximum(dist, 1.e-8))
        return coef


def arc_pair(points, chin, samples=16):
    """Uniform arc length separately from each cheek to the shared chin."""
    p = np.asarray(points, float)
    if len(p) < 3:
        return None
    if p[0,0] > p[-1,0]:
        p = p[::-1]
    i = int(np.linalg.norm(p-chin, axis=1).argmin()) if chin is not None else int(p[:,1].argmax())
    if not 0 < i < len(p)-1:
        return None
    q = p.copy()
    if chin is not None and np.linalg.norm(q[i]-chin) < .085:
        q[i] = chin
    sides = []
    for side in (q[:i+1], q[i:]):
        length = np.r_[0., np.linalg.norm(np.diff(side, axis=0), axis=1).cumsum()]
        if length[-1] < .025:
            return None
        t = np.linspace(0., length[-1], samples+1)
        sides.append(np.stack([np.interp(t, length, col) for col in side.T], axis=1))
    return np.vstack([sides[0][:-1], sides[1]])


def smooth_shift(d):
    a = np.pad(d, ((2,2),(0,0)), mode='edge')
    return sum(c*a[i:i+len(d)] for i,c in enumerate((1,4,6,4,1)))/16.

