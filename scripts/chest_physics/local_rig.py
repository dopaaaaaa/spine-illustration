"""Geometry and native Spine constraints for one supported region."""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Delaunay, cKDTree

from .mesh_tangent import fit_tangent, tangent_basis, tangent_field, triangle_range
from .soft_region import SoftRegion, smooth, split_zones, values
from .strain import response

NAMES = ["中心", "上圈", "下圈", "切向横", "切向右斜", "切向纵", "切向左斜"]
COLOR = ["ffb057ff", "80bbfeff", "f693a0ff"] + ["6199bb60"] * 4
TAKES = ["01_定身检查", "02_惯性跟随", "03_关闭物理"]


def fmt(a, n=5):
    return round(float(a), n)


def pts(a):
    q = np.asarray(a, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("点列应为 [x,y] 坐标对")
    return q


def draw_mask(a, shape, width, fill=False):
    mask = np.zeros(shape, np.uint8)
    for path in a:
        p = np.rint(pts(path)).astype(np.int32)
        if fill:
            if len(p) < 3:
                raise ValueError("活动区至少需要三个点")
            cv2.fillPoly(mask, [p], 1)
        elif len(p) > 3 and np.array_equal(p[0], p[-1]):
            cv2.fillPoly(mask, [p], 1)
            cv2.polylines(mask, [p], True, 1, width)
        elif len(p) == 1:
            cv2.circle(mask, p[0], max(1, width // 2), 1, -1)
        else:
            cv2.polylines(mask, [p], False, 1, width)
    return mask.astype(bool)


def shift_lines(lines, off):
    return [pts(a) + off for a in lines]


def grid(alpha, region, off, step, centers, ends):
    # Rectangle includes even low-opacity antialiasing. Vertices away from the active patch
    # are rigid. A contour ring prevents long triangles from leaking through a sewn seam.
    h, w = alpha.shape
    s = step

    def along(a, b):
        k = math.ceil(math.dist(a, b) / s)
        return np.linspace(a, b, k, endpoint=False)

    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    border = np.vstack([along(a, b) for a, b in zip(corners, np.roll(corners, -1, axis=0))])
    rest = []
    offset = off - 0.5

    def add(p, gap=0.5):
        p = np.asarray(p, dtype=float)
        if p.size == 0:
            return
        p = p[
            (p[:, 0] > 0.23 * s)
            & (p[:, 1] > 0.23 * s)
            & (p[:, 0] < w - 0.23 * s)
            & (p[:, 1] < h - 0.23 * s)
        ]
        if rest:
            p = p[cKDTree(np.vstack(rest)).query(p)[0] > gap * s]
        if len(p):
            close = cKDTree(p).query_pairs(gap * s)
            skip = set()
            for i, j in sorted(close):
                if i not in skip:
                    skip.add(j)
            rest.append(p[[i for i in range(len(p)) if i not in skip]])

    add(centers + 0.5, 0.3)
    add(ends.reshape(-1, 2) + 0.5, 0.44)
    levels = [region.width + 1.5, region.width + 1.15 * s, region.width + 2.2 * s]
    for level in levels:
        z = np.uint8((region.distance >= level) & region.mask)
        for c in cv2.findContours(z, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < s:
                continue
            add(c.reshape(-1, 2)[:: max(2, int(s * 0.94))] - offset, 0.54)
    y, x = np.mgrid[0 : int(h / (s * 0.86)) + 2, 0 : int(w / s) + 1]
    q = np.column_stack([(s * (x + 0.5 + 0.5 * (y % 2))).ravel(), (s * (y + 0.58) * 0.86).ravel()])
    near = values(ndimage.maximum_filter(np.uint8(region.mask), size=round(s * 2) + 1), q + offset) > 0
    rare = (y.ravel() % 4 == 0) & (x.ravel() % 4 == 0)
    add(q[near | rare], 0.6)
    p = np.vstack([border, *rest])
    t = Delaunay(p).simplices
    if len(t) != 2 * len(p) - 2 - len(border):
        raise ValueError("区域网格边界无效")
    return p, t, len(border)


def validate_size(w, h):
    if min(w, h) < 20 or max(w, h) > 12000 or w * h > 13000000:
        raise ValueError(
            "图像过小或过大。建议先用单张透明拆件，边长 20 至 12000 像素，总像素不超过 1300 万"
        )


def open_image(image):
    with Image.open(image) as pic:
        validate_size(*pic.size)
        return pic.convert("RGBA")


def validate_profile(alpha, profile):
    h, w = alpha.shape
    validate_size(w, h)
    if not isinstance(profile, dict) or set(profile) - {
        "centers",
        "up",
        "outline",
        "pins",
        "locked",
        "fraction",
        "mirror",
    }:
        raise ValueError("内部轮廓描述无效，需重新判断连接关系")
    if "mirror" in profile and not isinstance(profile["mirror"], bool):
        raise ValueError("镜像须为布尔值")
    if not 0.55 <= float(profile.get("fraction", 0.84)) <= 0.91:
        raise ValueError("上下圈比例应为 55% 到 91%")
    if not np.any(alpha > 10):
        raise ValueError("没有不透明的图案")
    if not np.any(alpha < 11) and not profile.get("outline"):
        raise ValueError("无法从整张不透明贴图推断边界")
    paths = list(profile.get("pins", [])) + list(profile.get("locked", []))
    if profile.get("outline"):
        paths.append(profile["outline"])
    if len(paths) > 256 or sum(len(p) for p in paths) > 50000:
        raise ValueError("轮廓过于复杂，等待复查")
    for path in paths:
        if np.max(np.abs(pts(path))) > 4 * max(w, h):
            raise ValueError("自动推断的轮廓超出贴图合理范围")
    if len(profile.get("centers", [])) > 2:
        raise ValueError("每片最多设置两个中心")


def proxy(alpha, profile):
    validate_profile(alpha, profile)
    # Drawing coordinates follow the first pixel center convention. A virtual material
    # patch can extend beyond the crop. Only the real PNG is textured.
    height, width = alpha.shape
    poly = profile.get("outline", [])
    pins = profile.get("pins", [])
    locks = profile.get("locked", [])
    if poly:
        v = pts(poly)
        if np.max(abs(v)) > 4 * max(width, height):
            raise ValueError("代理轮廓超出可用范围")
        lo = np.floor(np.minimum(v.min(axis=0), 0)).astype(int)
        hi = np.ceil(np.maximum(v.max(axis=0), [width, height])).astype(int)
    else:
        lo = np.array([0, 0])
        hi = np.array([width, height])
    pad = 5
    off = pad - lo
    w, h = hi - lo + 2 * pad
    if w * h > 16000000:
        raise ValueError("完整代理轮廓过大，请缩小图片或活动区")
    if poly:
        shape = draw_mask([v + off], (h, w), 1, True)
        if not (shape[off[1] : off[1] + height, off[0] : off[0] + width] & (alpha > 10)).any():
            raise ValueError("活动区没有接触到素材")
    else:
        shape = np.pad(alpha > 10, pad)
        shape = ndimage.binary_fill_holes(shape)
        labels, n = ndimage.label(shape)
        if n > 1:
            counts = np.bincount(labels.ravel())
            counts[0] = 0
            if np.partition(counts, -2)[-2] > 0.025 * counts.max():
                raise ValueError("检测到多个分离部件，无法推断是否应共同变形")
            shape = labels == counts.argmax()
    R = cv2.distanceTransform(np.uint8(shape), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max()
    if R < 14:
        raise ValueError("活动区内接半径低于 14 像素，请使用更大的原图或更宽的区域")
    k = max(1, round(float(R) / 85))
    anchor = (
        draw_mask(shift_lines(pins, off), shape.shape, max(k * 3, round(0.046 * R))) if pins else None
    )
    lock = draw_mask(shift_lines(locks, off), shape.shape, max(3, round(0.046 * R))) if locks else None
    if anchor is not None and not (anchor & shape).any():
        raise ValueError("推断的附着位置不在活动区内")
    if lock is not None and not (lock & shape).any():
        raise ValueError("推断的固定位置没有与活动区相交")
    if anchor is not None and poly:
        # A boundary drawn inside painted material is a real junction. Never let
        # unmarked free edges pull the surrounding torso.
        art = np.zeros_like(shape)
        art[off[1] : off[1] + height, off[0] : off[0] + width] = alpha > 10
        internal = ndimage.binary_dilation(art & ~shape, iterations=max(2, 2 * k)) & shape
        anchor |= internal
        if lock is None:
            lock = np.zeros_like(shape)
        lock |= art & ~shape
    if anchor is not None:
        # Clip the stroke to the material. Opposite and unmarked edges stay free.
        anchor &= shape
        if not anchor.any():
            raise ValueError("没有找到可靠的连接弧")
    r = SoftRegion(
        np.uint8(shape) * 255,
        "表面",
        locked=lock,
        anchors=anchor,
        step=k,
        inset=max(0.016, 1.15 / R),
        guard=0.006,
        rise=8.15,
        plateau=0.95,
    )
    return r, off


def axes(r, off, profile):
    controls = profile.get("centers", [])
    if not controls:
        center = r.center.copy()
        if not r.closed:
            score = r.height * ndimage.gaussian_filter(
                np.minimum(1.0, r.boundary[:: r.step, :: r.step] / (0.60 * r.radius)), 0.7
            )
            center = np.array(np.unravel_index(np.argmax(score), score.shape)[::-1]) * r.step
        controls = [dict(point=(center - off).tolist(), up=profile.get("up", [0, -1]))]
    if len(controls) > 2:
        raise ValueError("一片最多两个中心。请把多片分别处理")
    centers = []
    ends = []
    for item in controls:
        c = np.asarray(item["point"], float)
        if c.shape != (2,) or not np.isfinite(c).all() or values(r.boundary, [c + off])[0] <= 0.5:
            raise ValueError("中心必须位于活动区内")
        r.center = c + off
        pivots = r.axis_ends(item.get("up", [0, -1]), float(profile.get("fraction", 0.84))) - off
        if np.linalg.norm(pivots - c, axis=1).min() < 0.08 * r.radius:
            raise ValueError("预测中心过于靠边，等待复查")
        centers.append(c)
        ends.append(pivots)
    centers = np.asarray(centers)
    if len(centers) == 2 and np.linalg.norm(centers[0] - centers[1]) < 0.36 * r.radius:
        raise ValueError("两处预测中心过近，无法可靠分离")
    return centers, np.asarray(ends)


def design(alpha, profile, grid_builder=None):
    r, off = proxy(alpha, profile)
    c, e = axes(r, off, profile)
    R = r.radius
    step = max(3.0, min(R / 15.0, max(alpha.shape) / 36))
    if max(alpha.shape) / step > 360:
        step = max(alpha.shape) / 360
    p, t, h = (grid_builder or grid)(alpha, r, off, step, c, e)
    if len(p) > 30000:
        raise ValueError("网格超过 30000 个点，请裁出有效区域再试")
    # Material coordinates are x right and y up.
    uv = p + off - 0.5
    P = (p - 0.5) * [1, -1]
    C = c * [1, -1]
    E = e * [1, -1]
    W = r.mesh_weights("表面", uv, t)
    if not r.closed:
        # Outside the alpha hull, duplicate free-edge values into transparent padding.
        # Do not extrapolate through an internal protected region.
        imask = np.float32(r.mask)
        outside = values(imask, uv) < 0.5
        ids = ndimage.distance_transform_edt(~r.mask, return_distances=False, return_indices=True)
        # Do not bilinearly interpolate nearest-point indices. Two samples can lie on
        # different branches of a concave silhouette. Their average can fall outside it.
        ij = np.rint(uv).astype(int)
        ij = np.maximum(0, np.minimum(ij, np.array(r.mask.shape[::-1]) - 1))
        nearest = ids[:, ij[:, 1], ij[:, 0]][::-1].T
        free = r.sample(nearest)
        W[outside] = free[outside]
        if profile.get("outline"):
            over = values(np.pad(np.float32(alpha > 10), 1), p + 0.5) > 0.05
            W[outside & over] = 0
        W = r.protect(uv, t, W)
    if W.max() < 0.5:
        raise ValueError("可靠的可动区域太小，等待复查")
    distances = np.linalg.norm(P[:, None, :] - C[None, :, :], axis=2)
    if len(c) == 1:
        shares = np.ones((len(p), 1))
    else:
        # A continuous partition, with no artificial fixed seam along the middle of shared cloth.
        span = np.linalg.norm(C[0] - C[1])
        side = (distances[:, 0] ** 2 - distances[:, 1] ** 2) / (2 * span)
        q = smooth(0.5 + side / (max(0.65 * R, 0.36 * span)))
        shares = np.c_[1.0 - q, q]
    fields = []
    matrices = []
    hints = []
    gains = [0.789, 0.822]
    tilt = [-0.02, -0.028]
    lat = [0.02, -0.03]
    comp = 0.264
    tang, roll, basis = tangent_field(r, uv, 0.5, 0.102)
    for i, (o, ep) in enumerate(zip(C, E)):
        mode = split_zones(P, o, R, ep, ring=0.94, flank=0.69)
        sign = (1 if i else -1) * (-1 if profile.get("mirror", False) else 1)
        resp = response(P, mode, ep, R, sign, gains, comp, tilt, lat)
        fields.append(mode)
        matrices.append(resp)
        hints.append(dict(center=c[i].tolist(), upper=e[i, 0].tolist(), lower=e[i, 1].tolist()))
    A = sum(m * shares[:, i, None, None] for i, m in enumerate(matrices))
    target = 0.216 * R
    cap = 0.765 / target
    z, b = fit_tangent(
        P, t, W, A, tang, roll.sum(axis=1), cap, rounds=175, smooth_pen=1.0, shear=1.51 / target
    )
    weight = []
    actions = []
    influence = z[:, None, None] * A + b[:, None, None] * tang
    for i, (m, a) in enumerate(zip(fields, matrices)):
        weight.append(np.c_[m * z[:, None], roll * b[:, None]] * shares[:, i, None])
        actions.append((a * z[:, None, None] + tang * b[:, None, None]) * shares[:, i, None, None])
    # Check coherent, single-control and opposite-direction displacement.
    lo = 1.0
    hi = 1.0
    limit = target
    tests = [influence, *actions]
    if len(c) > 1:
        tests.append(actions[0] - actions[1])
    for j in range(14):
        extrema = [triangle_range(P, t, q, limit)[:2] for q in tests]
        lo = float(min(x[0] for x in extrema))
        hi = float(max(x[1] for x in extrema))
        if lo >= 0.16:
            break
        limit *= 0.92
    if lo < 0.12:
        raise ValueError("网格局部压缩过大，请检查形状，尤其是尖角或很窄的接缝")
    return dict(
        points=p,
        tri=t,
        hull=h,
        uv=uv,
        weights=np.hstack(weight),
        R=R,
        region=r,
        offset=off,
        centers=c,
        pivots=e,
        info=dict(
            controls=hints,
            closed=r.closed,
            radius=fmt(R),
            points=len(p),
            triangles=len(t),
            testedDrag=fmt(limit),
            minSignedAreaRatio=fmt(lo, 5),
            maxSignedAreaRatio=fmt(hi),
            testedDirections=48,
        ),
        gain=gains,
        tilt=tilt,
        lat=lat,
        comp=comp,
        limit=limit,
        mirror=profile.get("mirror", False),
    )


def track(seq):
    t, v = np.asarray(seq, float).T
    dv = PchipInterpolator(t, v).derivative()(t)
    dv[0] = dv[-1] = 0
    out = []
    for j, (f, w) in enumerate(seq):
        q = dict(value=fmt(w))
        if f:
            q["time"] = fmt(f / 30, 7)
        if j + 1 < len(t) and v[j] != v[j + 1]:
            l = (t[j + 1] - t[j]) / 3
            q["curve"] = [
                fmt((f + l) / 30, 7),
                fmt(w + dv[j] * l),
                fmt((t[j + 1] - l) / 30, 7),
                fmt(v[j + 1] - dv[j + 1] * l),
            ]
        out.append(q)
    return out


def skeleton(design, width, height):
    g = design
    R = g["R"]
    lim = g["limit"]
    local = lambda uv: (np.asarray(uv) + 0.5 - [width / 2, height / 2]) * [1, -1]
    nodes = []
    coords = {}
    ids = {}
    links = []
    pl = []
    manual = {}

    def bone(n, parent, center, color="65d8caff", icon="circle"):
        coords[n] = np.asarray(center, float)
        rel = coords[n] - coords.get(parent, np.zeros(2))
        d = dict(name=n, x=fmt(rel[0]), y=fmt(rel[1]), color=color, icon=icon)
        if parent:
            d["parent"] = parent
        ids[n] = len(nodes)
        nodes.append(d)

    def link(n, src, dst, coeff):
        b = nodes[ids[src]]
        rule = {}
        for a, f in coeff.items():
            to = {
                k: dict(offset=int(k.startswith("scale")), scale=fmt(v, 8))
                for k, v in f.items()
                if abs(v) > 1e-8
            }
            if to:
                rule[a] = dict(offset=b.get(a, 0.0), to=to)
        links.append(
            dict(
                name=n,
                bones=[dst],
                source=src,
                type="transform",
                additive=True,
                localSource=True,
                localTarget=True,
                properties=rule,
            )
        )

    bone("root", None, [0, 0])
    bone("整体", "root", [0, 0], "7e93faff", "arrows")
    for i, (c, pivots) in enumerate(zip(g["centers"], g["pivots"])):
        s = f"区域{i + 1}_"
        center = local(c)
        sign = (-1 if i == 0 else 1) * (-1 if g.get("mirror") else 1)
        n = s + NAMES[0]
        bone(n, "整体", center, COLOR[0], "diamond")
        pivots = local(pivots)
        helpers = center + np.array([[-0.32, 0.09], [-0.16, 0.28], [0.16, 0.28], [0.32, 0.09]]) * R
        for j, (k, z) in enumerate(zip(NAMES[1:], np.vstack([pivots, helpers])), 1):
            bone(s + k, n, z, COLOR[j])
        for j, key in enumerate(("主体", "承接")):
            probe = s + key
            bone(probe, "整体", center + [(-0.66 if not j else 0.66) * R, 0.0], "68828860", "square")
            pl.append("物理_" + probe)
            links.append(
                dict(
                    name=pl[-1],
                    bone=probe,
                    type="physics",
                    fps=60,
                    inertia=fmt([0.47, 0.593][j] * (1 - 0.025 * i)),
                    strength=[90, 177][j] + i * [5, 10][j],
                    damping=[0.846, 0.803][j],
                    mass=0.86,
                    x=0.68,
                    y=0.95,
                    limit=fmt(3.0 * R),
                )
            )
        link(s + "驱动", s + "主体", n, {"x": {"x": 1}, "y": {"y": 1, "x": 0.061 * sign}})
        link(s + "侧摆", s + "承接", n, {"y": {"x": -0.171 * sign}})
        for j, t in enumerate(("上圈", "下圈")):
            a = (0.60, -0.257)[j]
            for v, m in [("主体", -a), ("承接", a)]:
                link(s + t + v, s + v, s + t, {"x": {"x": m}, "y": {"y": m}})
            link(
                s + t + "收放",
                n,
                s + t,
                {
                    "y": {
                        "scaleX": (1 - 2 * j) * g["comp"] / R,
                        "y": g["gain"][j] - 1,
                        "x": sign * g["lat"][j],
                    },
                    "x": {"rotate": g["tilt"][j], "x": g["gain"][j] - 1},
                },
            )
        for k, A in zip(NAMES[3:], tangent_basis()):
            B = A - np.eye(2)
            link(
                s + k + "投影",
                n,
                s + k,
                {a: {b: B[l, j] for l, b in enumerate(["x", "y"])} for j, a in enumerate(["x", "y"])},
            )
        # Pose check: only the center needs keys. Rings and boundary projections
        # follow the existing transform links. The other takes test the phase lag.
        yy = [
            (6, 0),
            (13 + i, -0.71),
            (21 + i, 0.49),
            (29 + i, -0.228),
            (37 + i, 0.09),
            (48, 0),
            (54, 0),
            (61 + i, 0.21),
            (69 + i, -0.126),
            (79, 0),
        ]
        xx = [
            (6, 0),
            (13 + i, 0.12),
            (21 + i, -0.065),
            (30 + i, 0.028),
            (47, 0),
            (54, 0),
            (61 + i, 0.515),
            (69 + i, -0.27),
            (78 + i, 0.13),
            (88, 0),
        ]
        manual[n] = {
            "translatex": track([(f, v * lim * sign) for f, v in xx]),
            "translatey": track([(f, v * lim) for f, v in yy]),
        }
    drive = {
        "整体": {
            "translatey": track(
                [
                    (f, v * lim)
                    for f, v in [
                        (0, 0),
                        (6, -0.12),
                        (20, 1.23),
                        (28, -0.98),
                        (48, 0),
                        (55, 0),
                        (64, 0.82),
                        (72, -0.41),
                        (82, 0),
                        (108, 0),  # Keep a single tail for the physics to settle.
                    ]
                ]
            ),
            "translatex": track(
                [
                    (f, v * lim)
                    for f, v in [
                        (0, 0),
                        (15, -0.18),
                        (29, 0.22),
                        (44, 0),
                        (55, 0),
                        (67, 0.64),
                        (75, -0.32),
                        (89, 0),
                    ]
                ]
            ),
        }
    }

    def take(bones, on):
        return dict(bones=bones, physics={n: {"mix": [{"value": int(on)}]} for n in pl})

    return dict(
        bones=nodes,
        constraints=links,
        animations={
            TAKES[0]: take(manual, False),
            TAKES[1]: take(drive, True),
            TAKES[2]: take(drive, False),
        },
    )


def draw_map(g, im):
    w, h = im.size
    result = np.zeros((h, w), np.float32)
    for vs in g["tri"]:
        p = g["points"][vs]
        x, y = np.floor(p.min(axis=0)).astype(int)
        u, v = np.ceil(p.max(axis=0)).astype(int)
        yy, xx = np.mgrid[y:v, x:u]
        q = np.c_[xx.ravel(), yy.ravel()] + 0.5
        ab = (q - p[2]) @ np.linalg.inv(p[:2] - p[2])
        bar = np.c_[ab, 1.0 - ab.sum(axis=1)]
        valid = bar.min(axis=1) >= -1.0e-6
        result[yy.ravel()[valid], xx.ravel()[valid]] = bar[valid] @ g["weights"][vs].sum(axis=1)
    alpha = np.asarray(im)[:, :, 3] > 10
    result[~alpha] = 0
    col = np.array([[34, 52, 76], [48, 114, 158], [57, 192, 185], [255, 203, 106], [252, 125, 84]])
    rgb = np.stack([np.interp(result, np.linspace(0, 1, 5), k) for k in col.T], axis=2)
    rgb[~alpha] = [17, 25, 40]
    plate = Image.fromarray(np.uint8(rgb))
    d = ImageDraw.Draw(plate)
    for c, ends in zip(g["centers"], g["pivots"]):
        d.line([tuple(x) for x in ends], fill="white", width=max(1, round(g["R"] / 65)))
        for k, pt in enumerate([c, *ends]):
            x, y = pt
            r = max(3, int(0.045 * g["R"]))
            d.ellipse(
                (x - r, y - r, x + r, y + r),
                fill="#" + COLOR[k][:6],
                outline="#151e31",
                width=max(1, r // 3),
            )
    return plate, result
