"""Recover truncated panels from two independent cues. No filename or stored template is used."""

import itertools
import math

import cv2
import numpy as np

from .pairs import common, gaussian


def chord(mask, r):
    h, w = mask.shape
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return None
    last = int(yy.max()) + 1
    low = np.flatnonzero(mask[max(0, last - max(1, round(0.012 * r))) : last].all(axis=0))
    if not len(low):
        return None
    run = max(np.split(low, np.flatnonzero(np.diff(low) > 1) + 1), key=len)
    span = len(run) / max(1, int(np.ptp(xx)) + 1)
    if span <= (0.53 if h - last > max(5, 0.08 * r) else 0.39):
        return None
    return (int(run[0]), int(run[-1]), last, float(span))


def pigment(p):
    # Compare color distributions; shadows or a local highlight need not match pixel-for-pixel.
    inside = cv2.erode(np.uint8(p.alpha > 0.52), np.ones((3, 3), np.uint8)) > 0
    px = p.pix[inside, :3]
    if not len(px):
        return np.zeros(12**3)
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    lab = np.clip((lab.astype(np.float32) - [0, 80, 80]) / [23.0, 8.0, 8.0], 0, 11.99).astype(int)
    idx = (lab[:, 0] * 12 + lab[:, 1]) * 12 + lab[:, 2]
    return np.sqrt(np.bincount(idx, minlength=12**3) / len(idx))


def infer_depth(mask, span, number=1, outer=None):
    """Estimate missing height. A paired garment is wider than a single panel.
    Do not let an almost open arc alone determine the fitted ellipse."""
    l, r, last, ratio = span
    x, y, w, h = cv2.boundingRect(np.uint8(mask))
    if number > 1:
        # A two-lobed shared cover: the combined width would greatly overestimate depth.
        estimated = 0.605 * w - h
        return int(round(np.clip(estimated, 0.085 * w, 0.39 * w)))
    contour = max(
        cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    points = contour.reshape(-1, 2)
    upper = points[points[:, 1] < last - 1 - max(1, 0.018 * h)]
    # Rounded tips, loose folds and a partially hidden underside can make a fitted conic unstable.
    # Blend a robust cap-depth prior with a clipped fit to the remaining support.
    d = 0.39 * (r - l + 1)
    if len(upper) > 12:
        (cx, cy), (a, b), angle = cv2.fitEllipse(upper)
        phi = math.radians(angle)
        extra = cy + 0.5 * math.hypot(a * math.sin(phi), b * math.cos(phi)) - last
        if np.isfinite(extra) and abs(cx - (x + w * 0.5)) < 0.57 * w:
            d = 0.68 * d + 0.32 * np.clip(extra, 0.08 * w, 0.70 * w)
    if outer is not None:
        # When a collar removes a large part of a fitted panel, estimate its depth from
        # the paired silhouette. Preserve the observed material width at the truncation.
        ox, oy, ow, oh = cv2.boundingRect(np.uint8(outer))
        d = 0.36 * d + 0.64 * np.clip(ow - oh, 0.10 * ow, 0.62 * ow)
        return int(round(np.clip(d, 0.13 * w, 0.98 * w)))
    # The cut half of an oblique cap is usually wider than its height.
    # A narrowing chord implies that the visible panel already extends past the equator.
    low = max(0.08 * w, min(0.39 * w, 0.76 * w - h))
    high = max(0.16 * w, 0.91 * w - h) if h < 0.77 * w else max(0.17 * w, 0.39 * (r - l))
    if h > 0.74 * w and ratio > 0.7:
        high = max(high, 0.46 * w)
    return int(round(np.clip(d, low, min(high, 0.58 * w))))


def cropped_material(pic, mask, down, dist, disk, biggest):
    """Evidence of a separate material at a fastener. Keep the connected panel ending at the crop."""
    rgb = np.float32(pic[:, :, :3])
    D = dist(mask)
    R = float(D.max())
    w = cv2.GaussianBlur(rgb[:, :, 0] - rgb[:, :, 2], (0, 0), max(1.2, 0.018 * R))
    inner = w[D > 0.055 * R]
    if not len(inner) or np.mean(inner > 20) < 0.115 or np.percentile(inner, 15) > 5:
        return mask
    neutral = (w < 10) & (rgb.mean(axis=2) > 68) & mask
    z = cv2.morphologyEx(np.uint8(neutral), cv2.MORPH_OPEN, disk(0.035 * R))
    z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, disk(0.047 * R))
    if not z.any():
        return mask
    z = biggest(z) & mask
    if not 0.165 < z.sum() / mask.sum() < 0.91 or dist(z).max() < 0.36 * R:
        return mask
    cut = chord(z, R)
    if cut is None or cut[2] < np.where(mask)[0].max() - 0.02 * R:
        return mask
    # The neutral panel must lie mainly below the warm region in shoulder space.
    hot = np.argwhere(mask & (w > 20))
    if not len(hot):
        return mask
    if (np.argwhere(z).mean(axis=0) - np.median(hot, axis=0)) @ down[::-1] < 0.22 * R:
        return mask
    return z


def cropped_options(s, f, ft, ordinary):
    if f["down"][1] < 0.60:
        return ordinary
    pool = []
    cut = {}
    palette = {}
    for k, z in ft.items():
        p = s.index[k]
        if (
            p.blend != "normal"
            or z["w"] < 0.20
            or z["w"] > 1.60
            or z["h"] < 0.125
            or z["h"] > 1.06
            or abs(z["x"]) > 0.89
            or abs(z["y"]) > 0.60
            or z["r"] < 0.063
            or z["sol"] < 0.67
            or z["e"] < 0.16
        ):
            continue
        low = chord(p.alpha > 0.22, z["r"] * f["scale"])
        if low is not None:
            cut[k] = ((low[2] + p.box[1]) / f["scale"], low[3])
        pool.append(p)
    if not cut:
        return ordinary

    # In a clipped bust the pelvis can fall outside the artwork. The reliable cues here are
    # the same cut, comparable upper contours, and material/occlusion relationships.
    def col(a, b):
        for p in (a, b):
            if p.id not in palette:
                palette[p.id] = pigment(p)
        return float(palette[a.id] @ palette[b.id])

    def order(a, b):
        return [p.id for p in sorted((a, b), key=lambda p: ft[p.id]["x"])]

    def eligible(p):
        z = ft[p.id]
        return (
            0.245 < z["w"] < 0.94
            and 0.15 < z["h"] < 0.84
            and z["r"] > 0.071
            and z["e"] > 0.29
            and z["round"] > 0.29
            and z["sol"] > 0.91
            and z["ymin"] < 0.065
            and z["ymin"] > -0.69
            and z["ymax"] < 0.62
            and abs(z["x"]) < 0.80
        )

    small = [p for p in pool if eligible(p)]
    proposals = {}
    for a, b in itertools.combinations(small, 2):
        if a.id not in cut or b.id not in cut:
            continue
        A, B = ft[a.id], ft[b.id]
        dx = abs(A["x"] - B["x"])
        dy = abs(A["y"] - B["y"])
        gap = dx * 2 / (A["w"] + B["w"])
        center = abs((A["x"] + B["x"]) / 2)
        edge = abs(cut[a.id][0] - cut[b.id][0])
        top = abs(A["ymin"] - B["ymin"])
        if (
            dx < 0.21
            or dx > 0.91
            or dy > 0.19
            or not (0.46 < gap < 1.48)
            or center > 0.50
            or edge > 0.26
            or top > 0.195
        ):
            continue
        overlap = common(a, b) / min(a.area, b.area)
        if overlap > 0.35:
            continue
        hue = col(a, b)
        if min(A["w"], B["w"]) < 0.58 * max(A["w"], B["w"]):
            continue
        if min(a.ratio, b.ratio) < 0.038 or a.ratio + b.ratio < 0.72:
            continue
        adj = abs(a.index - b.index)
        if hue < 0.27 or (adj > 10 and (top > 0.11 or hue < 0.46)):
            continue
        sim = gaussian(math.log(A["w"] / B["w"]), 0, 0.38)
        shared_edge = gaussian(edge, 0, 0.215)
        align = gaussian(top, 0, 0.14)
        form = gaussian(gap, 0.92, 0.40)
        material = min(1.0, hue / 0.78)
        match = (
            0.21 * material
            + 0.16 * align
            + 0.12 * sim
            + 0.12 * form
            + 0.11 * shared_edge
            + 0.10 * gaussian(dy, 0, 0.12)
            + 0.09 * gaussian(max(0.0, center - 0.23), 0, 0.26)
            + 0.09 * min(1.0, (a.ratio + b.ratio) / 1.28)
        )
        match *= min(1.0, (A["sol"] + B["sol"]) / 1.95)
        if adj > 10:
            match *= 0.96
        ids = order(a, b)
        proposals[tuple(ids)] = dict(
            form="pair",
            ids=ids,
            score=float(match),
            truncated=dict(reason="aligned-pair", color=hue, topDifference=top, cutDifference=edge),
        )
    # A cropped single cover is accepted only when it spans two independently supported panels.
    # Prefer the top material, retaining the nearly hidden backings on the same grid.
    for p in pool:
        z = ft[p.id]
        if p.id not in cut or not (
            0.72 < z["w"] < 1.56
            and 0.18 < z["h"] < 0.84
            and z["w"] > 1.26 * z["h"]
            and z["sol"] > 0.70
            and z["vis"] > 0.52
            and abs(z["x"]) < 0.53
        ):
            continue
        back = []
        for a in small:
            if not (0 < p.index - a.index <= 12 and a.ratio < 0.45):
                continue
            ratio = common(a, p)
            if ratio / a.area < 0.44 or not 0.21 < ratio / p.area < 0.85:
                continue
            if a.id in cut and abs(cut[a.id][0] - cut[p.id][0]) > 0.17:
                continue
            back.append(a)
        for a, b in itertools.combinations(back, 2):
            A, B = ft[a.id], ft[b.id]
            dx = abs(A["x"] - B["x"])
            if (
                not 0.19 < dx < 0.86
                or abs(A["y"] - B["y"]) > 0.18
                or abs((A["x"] + B["x"]) / 2 - z["x"]) > 0.14
            ):
                continue
            if abs(a.index - b.index) > 5 or min(A["w"], B["w"]) < 0.66 * max(A["w"], B["w"]):
                continue
            union = ((a.full(s.shape) + b.full(s.shape)).clip(0, 1) * p.full(s.shape)).sum() / p.area
            if union < 0.79:
                continue
            hue = col(a, b)
            if hue < 0.31:
                continue
            value = (
                0.55
                + 0.25 * min(1.0, float(union))
                + 0.10 * min(1.0, hue / 0.70)
                + 0.1 * gaussian(A["y"] - B["y"], 0, 0.14)
            )
            ids = [p.id]
            backing = [q.id for q in sorted([a, b], key=lambda t: t.index)]
            if value > proposals.get(tuple(ids), {}).get("score", 0.0):
                proposals[tuple(ids)] = dict(
                    form="shared",
                    ids=ids,
                    score=float(value),
                    truncated=dict(
                        reason="supported-cover", backing=backing, area=float(union), color=hue
                    ),
                )
    # If the scene itself ends on the torso, a candidate made from a single straight
    # truncation or a foreground arm cannot qualify merely because its aspect ratio is good.
    global_cut = sum(abs(v[0] - s.wh[1] / f["scale"]) < 0.028 for v in cut.values()) >= 3
    for option in ordinary:
        k = tuple(option["ids"])
        if k in proposals:
            continue
        ends = [q for q in k if q in cut]
        if not ends:
            if not global_cut:
                proposals[k] = option
            continue
        if len(ends) == 1 and len(k) == 2:
            a, b = [s.index[j] for j in k]
            if (
                eligible(a)
                and eligible(b)
                and max(a.ratio, b.ratio) > 0.58
                and min(a.ratio, b.ratio) > 0.10
                and col(a, b) > 0.43
                and abs(ft[a.id]["ymin"] - ft[b.id]["ymin"]) < 0.18
            ):
                proposals[k] = option
    return sorted(proposals.values(), key=lambda opt: -opt["score"])
