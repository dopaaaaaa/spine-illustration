"""Fuse pose hypotheses. All measurements below use scene-preview pixels + Y down."""

import numpy as np
from PIL import Image, ImageDraw

from .layers import font
from .pose import pose


def norm(x):
    return float(np.linalg.norm(x))


def unit(x):
    return x / max(1e-6, norm(x))


def human(im):
    poses = []
    idx = [0, 5, 6, 11, 12, 18, 19]
    h, w = im.shape[:2]

    def add(box=None, zoom=1.0):
        a, b = [pose(im, box, zoom, j) for j in (0, 1)]
        fused = (a + b) * 0.5
        r = norm(fused[5, :2] - fused[6, :2])
        drift = float(np.median(np.linalg.norm(a[idx, :2] - b[idx, :2], axis=1)) / max(2, r))
        quality = float(np.mean(fused[idx, 2]) * np.exp(-2.0 * drift))
        poses.append((quality, fused, drift))

    for z in [1.12, 0.87, 0.65]:
        add(zoom=z)
    start = max(poses, key=lambda a: a[0])[1]
    mid = (start[5, :2] + start[6, :2]) * 0.5
    s = norm(start[5, :2] - start[6, :2])
    if s > 12:
        c = mid + 0.43 * (start[19, :2] - mid)
        # Recentre to eliminate empty image borders and distant FX
        span = max(3.6 * s, 1.9 * norm(start[19, :2] - mid))
        for k in (1.0, 1.36):
            v = np.array([span * 0.5, span * 2 / 3]) * k
            add(box=[*(c - v), *(c + v)])
    best = max(poses, key=lambda a: a[0])
    q, p, drift = best
    s = norm(p[5, :2] - p[6, :2])
    if s < 18 or q < 0.235 or drift > 0.32:
        raise ValueError("未找到稳定的单人肩颈和骨盆，停止自动绑定")
    a = [
        (a, v)
        for a, v, d in poses
        if a > 0.59 * q and np.linalg.norm(v[idx, :2] - p[idx, :2], axis=1).mean() < 0.27 * s
    ]
    if len(a) < 2:
        raise ValueError("多尺度定位结果不一致，请用 AI 检查合成图和人物范围")
    fused = np.average([v for _, v in a], axis=0, weights=[z * z for z, _ in a])
    return fused, dict(score=float(q), mirrorError=drift, agree=len(a), total=len(poses))


def frame(p):
    a, b = p[[5, 6], :2]
    if a[0] < b[0]:
        a, b = b, a
    shoulder = (a + b) * 0.5
    midHip = (p[11, :2] + p[12, :2]) * 0.5
    core = 0.54 * midHip + 0.46 * p[19, :2]
    u = unit(a - b)
    v = np.array([-u[1], u[0]])
    if v @ (core - shoulder) < 0:
        v = -v
    down = unit(0.65 * v + 0.35 * unit(core - shoulder))
    right = unit(np.array([down[1], -down[0]]))
    if right @ u < 0:
        right = -right
    width = norm(a - b)
    height = norm(core - shoulder)
    base = 0.70 * width + 0.30 * np.clip(height / 1.63, 0.73 * width, 1.35 * width)
    if not (0.34 < height / width < 4.4):
        raise ValueError("躯干比例或透视无法稳定判断，停止绑定")
    xy = shoulder + down * base * 0.425
    return dict(
        shoulder=shoulder,
        hip=core,
        scale=float(base),
        width=float(width),
        height=float(height),
        right=right,
        down=down,
        point=xy,
    )


def crop(s, f, side=1.6):
    x, y = f["point"]
    r = f["scale"] * side * 0.5
    return np.rint(
        [max(0, x - r), max(0, y - r * 0.80), min(s.wh[0], x + r), min(s.wh[1], y + 0.80 * r)]
    ).astype(int)


def fields(s, f):
    ys, xs = np.indices(s.shape, dtype="float32")
    X = xs - float(f["point"][0])
    Y = ys - float(f["point"][1])
    project = lambda v: np.float32((X * v[0] + Y * v[1]) / f["scale"])
    return project(f["right"]), project(f["down"])


def analyze(s):
    p, a = human(s.view)
    return dict(keypoints=p, quality=a, **frame(p))


def coarse(s, f):
    x, y = fields(s, f)
    roi = np.float32((x / 0.76) ** 2 + (y / 0.55) ** 2 < 1.0)
    selected = s.selected(roi)
    return sorted(
        [p for p in selected if p.roisize > max(2, 0.002 * f["scale"] ** 2)], key=lambda p: -p.roivis
    )[:36]


def report(s, f, sel):
    out = Image.new("RGB", (1456, 300 + 122 * ((len(sel) + 7) // 8)), "#132737")
    l, t, r, b = crop(s, f, 2.1)
    c = s.view[t:b, l:r]
    for i, im in enumerate([c, s.draw(sorted(sel, key=lambda a: a.index))[t:b, l:r]]):
        pic = Image.fromarray(im).resize((round(296 * (r - l) / (b - t)), 296), Image.Resampling.LANCZOS)
        if not i:
            z = 296 / (b - t)
            d = ImageDraw.Draw(pic)
            for k in [0, 0.45, 0.85]:
                center = f["shoulder"] + f["down"] * k * f["scale"]
                d.line(
                    [tuple((center + f["right"] * f["scale"] * v - [l, t]) * z) for v in (-0.60, 0.60)],
                    fill=["#87f2e0", "#f25859", "#87f2e0"][[0, 0.45, 0.85].index(k)],
                    width=2,
                )
        out.paste(pic, (i * 380, 2))
    text = ImageDraw.Draw(out)
    text.text((780, 27), str(f["quality"]), font=font(14), fill="white")
    for i, k in enumerate(["shoulder", "point", "down", "scale", "hip"]):
        text.text((780, 55 + 32 * i), k + "  " + str(np.round(f[k], 2)), font=font(19), fill="#ade5ff")
    small = s.sheet(sel, 1456, 8, False, 98)
    out.paste(small, (0, 300))
    return out
