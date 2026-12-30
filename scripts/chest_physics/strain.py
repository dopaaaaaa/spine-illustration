"""Limit local compression of a linear skin, with zero motion on the true seam.
The field is expressed per unit of x/y control motion. No runtime solver needed.
"""

import numpy as np
from scipy import sparse as S


def grad_op(p, t):
    p = np.asarray(p, float)
    t = np.asarray(t, int).reshape(-1, 3)
    dm = p[t[:, :2]] - p[t[:, 2:]]
    gi = np.linalg.inv(dm)
    g = np.concatenate((gi, -gi.sum(axis=2, keepdims=True)), axis=2)
    rows = np.repeat(np.arange(len(t)), 3)
    return tuple(
        S.csr_matrix((g[:, j].ravel(), (rows, t.ravel())), shape=(len(t), len(p))) for j in range(2)
    )


def response(points, parts, pivots, radius, sign, gains, comp, tilt, lateral):
    """Linear response in material space. 2x2 block per vertex."""
    out = np.zeros((len(points), 2, 2))
    out[:, 0, 0] = out[:, 1, 1] = parts[:, 0]
    for i in (0, 1):
        x, y = (points - pivots[i]).T
        w = parts[:, i + 1]
        # The rotation component uses degrees in Spine.
        theta = np.deg2rad(tilt[i])
        out[:, 0, 0] += w * (gains[i] - y * theta)
        out[:, 1, 1] += w * gains[i]
        out[:, 1, 0] += w * (x * theta)
        out[:, 0, 1] += w * (sign * lateral[i] + (1 - 2 * i) * x * comp / radius)
    return out
