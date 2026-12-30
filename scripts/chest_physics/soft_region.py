"""按接缝和局部轴生成可迁移的三通道柔性权重。坐标原点是左上像素中心，Y 向下。
默认整圈固定。可另给附着线蒙版，此时其他边按自由边求解。
输入必须为单个相连部件。遮挡或裁切应先补足运动代理面。
"""

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


def values(image, points):
    x, y = np.asarray(points, dtype=float).T
    return ndimage.map_coordinates(image, [y, x], order=1, mode="constant", cval=0.0, prefilter=False)


def smooth(u):
    z = np.clip(u, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


class SoftRegion:
    def __init__(
        self,
        alpha,
        slot,
        *,
        locked=None,
        guide=None,
        anchors=None,
        step=3,
        inset=0.023,
        guard=0.011,
        rise=4.8,
        plateau=0.92,
        contact=None,
        brace=0.12,
        reach=0.18,
    ):
        a = np.asarray(alpha)
        if (
            a.ndim != 2
            or not slot
            or int(step) != step
            or step < 1
            or not (0 <= guard < inset < 0.5)
            or rise <= 0
            or not (0 < plateau <= 1)
        ):
            raise ValueError("需要二维 Alpha、非空附件名、正整数采样步长、有效的固定宽度和过渡参数")
        self.slot = slot
        self.step = int(step)
        self.mask = mask = a > 10
        self.closed = anchors is None
        if not mask.any():
            raise ValueError("没有可用的形状")

        def aligned(x):
            v = np.asarray(x, float)
            if v.shape != a.shape or not np.isfinite(v).all():
                raise ValueError("蒙版必须与原图对齐，数值有效")
            return v

        fixed = np.zeros_like(mask) if locked is None else aligned(locked) > 0

        def dist(m):
            return cv2.distanceTransform(np.uint8(m), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

        self.boundary = dist(np.pad(mask, 1))[1:-1, 1:-1]
        self.radius = float(self.boundary.max())
        # Only the specified contact pixels are Dirichlet in open mode.
        if self.closed:
            self.distance = dist(np.pad(mask & ~fixed, 1))[1:-1, 1:-1]
        else:
            anchor = (aligned(anchors) > 0) & mask
            if not anchor.any():
                raise ValueError("附着线需要画在部件内部")
            self.distance = dist(~(anchor | fixed))
        self.width = inset * self.radius
        self.guard = guard * self.radius
        self.rise = rise
        self.plateau = plateau
        self.contact = contact
        self.brace = brace
        self.reach = reach
        if contact is not None and (
            np.shape(contact) != (2,)
            or not np.all(np.isfinite(contact))
            or reach <= 0
            or not 0 <= brace <= 1
        ):
            raise ValueError("无效的接触区")
        # Screened height proxy. No flux leaves a free edge.
        subs = np.s_[:: self.step, :: self.step]
        domain = mask[subs]
        z = self.distance[subs]
        active = domain & (z > self.width)
        ny, nx = np.where(active)
        count = len(ny)
        if count < 12:
            raise ValueError("内部采样点过少，减小步长")
        idx = np.full((active.shape[0] + 2, active.shape[1] + 2), -1, int)
        idx[ny + 1, nx + 1] = np.arange(count)
        border = np.pad(domain, 1)
        diag = np.zeros(count)
        A = sparse.csr_matrix((count, count))
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            j = idx[ny + 1 + dy, nx + 1 + dx]
            present = j >= 0
            diag += 1 if self.closed else border[ny + 1 + dy, nx + 1 + dx]
            A -= sparse.csr_matrix(
                (np.ones(present.sum()), (np.flatnonzero(present), j[present])), shape=A.shape
            )
        A += sparse.diags(diag)
        nc, labels = sparse.csgraph.connected_components(A, directed=False)
        support = (A @ np.ones(count)) > 0
        if np.any(np.bincount(labels[support], minlength=nc) == 0):
            raise ValueError("存在无支撑的部件，无法确定固定位置")
        load = np.ones(count)
        if guide is not None:
            load = 0.25 + 1.5 * np.clip(aligned(guide)[subs][active], 0.0, 1.0)
        h = spsolve(A, load)
        height = np.zeros(active.shape, float)
        height[active] = h / h.max()
        g = lambda t: ndimage.gaussian_filter(t, 1.2)
        if self.closed:
            height = g(height)
        else:
            height = g(height) / np.maximum(g(domain.astype(float)), 1e-8)
            # Interpolate across a free image edge, including the last partial grid cell.
        height[~active] = 0.0
        self.height = height / height.max()
        cy, cx = np.unravel_index(np.argmax(self.height), self.height.shape)
        self.center = np.array([cx, cy], float) * self.step
        if not self.closed:
            ix = ndimage.distance_transform_edt(~domain, return_distances=False, return_indices=True)
            self.height = self.height[tuple(ix)]
        self.rounded = ndimage.gaussian_filter(z, 1.06)

    def sample(self, points):
        points = np.asarray(points, float)
        z = values(self.distance, points)
        pi = np.minimum(points / self.step, np.array(self.height.shape[::-1]) - 1)
        h = np.clip(values(self.height, pi), 0, 1)
        # A single saturating transition, followed by a gentle crown.
        # Do not multiply two near-zero distance terms.
        t = np.maximum(
            0.0, (0.27 * z + 0.73 * values(self.rounded, pi) - self.width) / (self.radius - self.width)
        )
        w = (np.tanh(self.rise * t) / np.tanh(self.rise)) * (self.plateau + (1 - self.plateau) * h)
        if self.contact is not None:
            dr = np.sum((points - np.asarray(self.contact)) ** 2, axis=1)
            w *= 1 - self.brace * np.exp(-0.5 * dr / (self.reach * self.radius) ** 2)
        w += (1.0 - w) * smooth((h - 0.94) / 0.06)
        w[z <= self.width] = 0.0
        if not self.closed:
            w[values(np.float32(self.mask), points) < 0.5] = 0
        return np.clip(w, 0, 1)

    def protect(self, points, triangles, weights):
        p = np.asarray(points, float)
        w = np.asarray(weights, float).copy()
        d = values(self.distance, p)
        w[d <= self.width] = 0
        for t in np.asarray(triangles, int).reshape(-1, 3):
            if w[t].max() == 0:
                continue
            v = p[t]
            long = np.max(np.linalg.norm(v - np.roll(v, 1, axis=0), axis=1))
            if d[t].min() > self.guard + long + 2:
                continue
            if d[t].min() <= self.guard + 0.7:
                w[t] = 0
                continue
            tri = np.rint(v).astype("int32")
            x, y, l, r = cv2.boundingRect(tri)
            patch = self.distance[y : y + r, x : x + l]
            if patch.shape != (r, l) or x < 0 or y < 0:
                w[t] = 0
                continue
            stamp = np.zeros((r, l), np.uint8)
            cv2.fillConvexPoly(stamp, tri - np.array([x, y], np.int32), 1)
            if patch[stamp > 0].min() <= self.guard + 0.55:
                w[t] = 0
        w[w < 0.001] = 0
        return w

    def mesh_weights(self, slot, points, triangles):
        if slot != self.slot:
            return np.zeros(len(points))
        return self.protect(points, triangles, self.sample(points))

    def axis_ends(self, axis=(0, -1), fraction=0.80):
        u = np.asarray(axis, float)
        if (
            u.shape != (2,)
            or not np.isfinite(u).all()
            or np.linalg.norm(u) < 1e-6
            or not 0 < fraction < 1
        ):
            raise ValueError("需要非零方向和在 0 到 1 之间的位置比例")
        u = u / np.linalg.norm(u)
        result = []
        for k in (1, -1):
            ray = self.center + np.arange(0, np.linalg.norm(self.mask.shape) + 1, 0.25)[:, None] * u * k
            end = np.flatnonzero(values(self.boundary, ray) <= 0.5)[0]
            result.append(self.center + (ray[end] - self.center) * fraction)
        return np.array(result)


def split_zones(points, center, radius, pivots, *, ring=0.96, flank=0.66):
    """Return center, upper, lower normalized shares. All coordinates in the same frame."""
    pts = np.asarray(points, float) - np.asarray(center, float)
    axis = np.asarray(pivots, float) - np.asarray(center, float)
    length = np.maximum(np.linalg.norm(axis, axis=1), 0.15 * radius)
    u = axis[0] / max(np.linalg.norm(axis[0]), 1.0e-8)
    x = pts @ np.array([-u[1], u[0]]) / radius
    y = pts @ u
    q = y / np.where(y >= 0, length[0], length[1])
    r = np.hypot(flank * x, q)
    outer = ring * smooth((r - 0.105) / 0.915)
    up = smooth(0.5 + 0.57 * q)
    return np.column_stack([1.0 - outer, outer * up, outer * (1 - up)])
