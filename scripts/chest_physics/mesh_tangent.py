"""Tangential motion bases and the constrained projection used to fit a Spine mesh.
All vectors use local x-right, y-up. Distance samples are in image coordinates.
"""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import factorized

from .soft_region import values
from .strain import grad_op


def tangent_basis():
    angles = np.arange(4) * np.pi / 4
    basis = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return 0.985 * basis[:, :, None] * basis[:, None, :]


def tangent_field(r, uv, mu=0.33, width=0.15, blur=None):
    if blur is None:
        blur = max(r.radius * 0.067, 1.25)
    d = values(r.distance, uv)
    depth = (d - r.width) / r.radius
    sm = ndimage.gaussian_filter(r.distance, blur)
    gy, gx = np.gradient(sm)
    a = np.arctan2(-values(gy, uv), values(gx, uv)) + np.pi / 2
    angles = np.arange(4) * np.pi / 4
    basis = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    mat = 0.985 * basis[:, :, None] * basis[:, None, :]
    diff = a[:, None] - angles[None, :]
    col = np.maximum(0.0, np.cos(2 * diff)) ** 2
    col = col / np.sum(col, axis=1, keepdims=True)
    u = np.maximum(0.0, depth / width)
    roll = mu * col * (u * np.exp(1.0 - u)).clip(0, 1)[:, None]
    return np.einsum("nk,kij->nij", roll, mat), roll, mat


def fit_tangent(P, T, W, A, D, reserve, cap, rounds=120, smooth_pen=1.0, shear=0.025):
    # Project linearized area gradient into a disk. Include a second bound for in-plane shear.
    gx, gy = grad_op(P, T)
    diag = lambda x: sparse.diags(x, format="csr")

    def term(M):
        a, b = [(gx @ diag(M[:, 0, j]) + gy @ diag(M[:, 1, j])) / cap for j in range(2)]
        e, f = [(gx @ diag(M[:, 1, j]) - gy @ diag(M[:, 0, j])) / shear for j in range(2)]
        return sparse.vstack([a, b, e, f], format="csr")

    op1 = term(A)
    op2 = term(D)
    mask = (W > 0) & (W < 0.99999)
    idx = np.flatnonzero(mask)
    n = len(idx)
    M = sparse.hstack([op1[:, idx], op2[:, idx]], format="csr")
    b = op1 @ np.where(mask, 0.0, W)
    v = np.r_[W[idx], np.ones(n)]
    scale = reserve[idx]
    ar = np.abs(np.linalg.det(P[T[:, :2]] - P[T[:, 2:]])) * 0.5
    L = gx.T @ diag(ar) @ gx + gy.T @ diag(ar) @ gy
    L = diag(1 / np.maximum(L.diagonal(), 0.001)) @ L
    Q = (L.T @ L) * smooth_pen
    w0 = np.where(mask, 0.0, W)
    k = Q[idx, :][:, idx]
    unit = sparse.eye(n, format="csr")
    rq = 0.07
    H = sparse.block_diag([unit + k, unit * rq + k * 0.095], format="csr")
    rho = 0.10
    R = sparse.diags(np.r_[np.ones(n), np.full(n, 0.11)], format="csr")
    solve = factorized((H + rho * (M.T @ M) + R * 0.32).tocsc())
    rhs = np.r_[v[:n] - (Q @ w0)[idx], np.full(n, rq)]
    x = v.copy()
    z = (M @ x + b).reshape(2, 2, -1)
    u = np.zeros_like(z)
    p = x.copy()
    y = np.zeros_like(x)
    for it in range(rounds):
        x = solve(rhs + rho * (M.T @ ((z - u).ravel() - b)) + 0.32 * (R @ (p - y)))
        g = (M @ x + b).reshape(2, 2, -1)
        w = g + u
        z = w / np.maximum(1.0, np.sqrt((w * w).sum(axis=1, keepdims=True)))
        u = w - z
        f = x + y
        f1 = f[:n]
        f2 = f[n:]
        # L2 projection in a weighted metric onto a truncated half-plane
        q = np.clip(f1, 0.0, 1.0)
        v2 = np.clip(f2, 0.0, 1.0)
        sel = q + v2 * scale > 1
        if sel.any():
            r = (f1 + f2 * scale - 1) / (1 + scale**2 / 0.11)
            v2[sel] = np.clip(f2 - r * scale / 0.11, 0.0, 1.0)[sel]
            q[sel] = 1 - v2[sel] * scale[sel]
        p = np.r_[q, v2]
        y = f - p
    w3 = w0.copy()
    w3[idx] = p[:n]
    z = np.zeros(len(W))
    z[idx] = p[n:]
    return w3, z


def triangle_range(p, t, D, mag=56):
    gx, gy = grad_op(p, t)
    g = np.stack([(a @ D.reshape(len(p), 4)).reshape(-1, 2, 2) for a in (gx, gy)], axis=-1)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    m = np.stack([np.cos(a), np.sin(a)], axis=1)
    J = np.einsum("qijr,nj->qnir", g, m * mag) + np.eye(2)
    rel = J[:, :, 0, 0] * J[:, :, 1, 1] - J[:, :, 0, 1] * J[:, :, 1, 0]
    return rel.min(), rel.max(), np.min(rel, axis=1)
