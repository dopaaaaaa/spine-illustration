"""Model-guided, name-blind reasoning on the layer graph. No project IDs or pixel presets."""

import itertools
import math

import cv2
import numpy as np
from scipy import ndimage

from . import local_rig as rig
from .feature import candidates, features
from .locate import norm, unit
from .pairs import common, scores, shape
from .truncated import chord, cropped_material, cropped_options, infer_depth, pigment


class NeedReview(ValueError):
    pass


def localmask(main, other):
    x, y, u, v = main.rect
    l, t, z, d = np.rint(other.rect - [x, y, x, y]).astype(int)
    L, T, Z, D = max(l, 0), max(t, 0), min(z, int(u - x)), min(d, int(v - y))
    a = np.zeros((int(v - y), int(u - x)), np.uint8)
    if L < Z and T < D:
        a[T:D, L:Z] = np.asarray(other.get().getchannel("A"))[T - t : D - t, L - l : Z - l]
    return a


def corroborate(s, ft, options):
    # Treat "two matching sides" and "one broad layer" as competing explanations of
    # the same material. Do not split one side into two centers just because it is wide.
    paired = set()
    colors = {}

    def ink(p):
        if p.id not in colors:
            colors[p.id] = pigment(p)
        return colors[p.id]

    for opt in options:
        if opt["form"] != "pair" or "truncated" in opt or opt["score"] < 0.56:
            continue
        a, b = [s.index[x] for x in opt["ids"]]
        A = ft[a.id]
        B = ft[b.id]
        if (
            min(A["sol"], B["sol"]) < 0.92
            or abs(A["y"] - B["y"]) > 0.14
            or abs(A["ymin"] - B["ymin"]) > 0.17
            or abs(A["ymax"] - B["ymax"]) > 0.19
            or min(A["w"], B["w"]) < 0.57 * max(A["w"], B["w"])
        ):
            continue
        hue = float(ink(a) @ ink(b))
        agreement = math.exp(-0.5 * ((A["y"] - B["y"]) / 0.115) ** 2) * max(
            0.0, min(1.0, (hue - 0.50) / 0.35)
        )
        if agreement < 0.41:
            continue
        if opt["score"] < 0.74:
            opt["score"] += 0.09 * agreement
            opt["pairEvidence"] = agreement
        if opt["score"] >= 0.69 and a.ratio + b.ratio > 0.78:
            paired.update(opt["ids"])
    for opt in options:
        if opt["form"] == "shared" and opt["ids"][0] in paired and ft[opt["ids"][0]]["w"] < 0.91:
            opt["score"] *= 0.68
    return sorted(options, key=lambda t: -t["score"])


def decide(s, f):
    ft = candidates(s, f)
    opts = corroborate(s, ft, cropped_options(s, f, ft, scores(s, ft)))
    if not opts:
        raise NeedReview("没有足够的独立拆层证据，保留原图")
    best = opts[0]
    gap = float(best["score"] - (opts[1]["score"] if len(opts) > 1 else 0))
    best["margin"] = gap
    if best["score"] < 0.705 or gap < 0.068:
        raise NeedReview("主层候选不够明确，保留原图。优先检查遮挡、共用服装和身体整片")
    mains = [s.index[i] for i in best["ids"]]
    # Compare the depth ordering and silhouette support of independent pieces and a shared cover.
    extra = []
    anchors = []
    under = []
    memo = []
    for p in s.items:
        if p.id in best["ids"]:
            continue
        ow = p.area / f["scale"] ** 2
        if ow < 0.0008 or ow > 1.6:
            continue
        ratio = [common(p, t) / max(p.area, 1.0) for t in mains]
        cover = [common(p, t) / max(t.area, 1.0) for t in mains]
        if max(ratio) < 0.10:
            continue
        near = min(abs(t.index - p.index) for t in mains)
        front = p.index > max(t.index for t in mains)
        back = p.index < min(t.index for t in mains)
        typ = "occluder" if front else "independent"
        z = ft.get(p.id)
        if z is None:
            z = features(s, p, f)
        if z is None:
            continue
        if (
            front
            and len(mains) == 2
            and near <= 7
            and min(ratio) > 0.145
            and sum(ratio) > 0.78
            and min(cover) > 0.048
            and 0.018 < ow < 0.25
            and z["e"] < 0.57
            and z["w"] > 0.37
            and z["h"] < 0.48
            and p.ratio > 0.45
            and p.blend == "normal"
        ):
            extra.append(p)
            typ = "bridge"
        elif (
            len(mains) == 1
            and back
            and near <= 12
            and shape(z)
            and ratio[0] > 0.60
            and 0.265 < cover[0] < 0.80
            and z["round"] > 0.51
            and z["r"] > 0.125
            and p.ratio < 0.40
        ):
            under.append((p, z))
            typ = "backing-candidate"
        elif (
            near <= 5
            and not back
            and sum(ratio) > 0.48
            and p.ratio > 0.55
            and (
                (ow < 0.02 and z["r"] > 0.018 and z["sol"] > 0.62 and z["e"] > 0.29)
                or (not front and len(ratio) == 2 and min(ratio) > 0.18 and ow < 0.08 and z["e"] < 0.50)
            )
        ):
            anchors.append(p)
            typ = "fastener"
        memo.append(dict(id=p.id, role=typ, depth=p.index, on=ratio, cover=cover))
    backing = best.get("truncated", {}).get("backing")
    if backing:
        extra = [s.index[i] for i in backing]
        for z in memo:
            if z["id"] in backing:
                z["role"] = "backing"
    elif len(under) >= 2:
        test = []
        for (a, za), (b, zb) in itertools.combinations(under, 2):
            diff = abs(za["x"] - zb["x"])
            if 0.20 < diff < 0.84 and abs(za["y"] - zb["y"]) < 0.19:
                base = mains[0]
                ratio = (
                    (a.full(s.shape) + b.full(s.shape)).clip(0, 1) * base.full(s.shape)
                ).sum() / base.area
                if ratio > 0.68:
                    test.append((ratio, a, b))
        if test:
            _, a, b = max(test, key=lambda t: t[0])
            extra.extend([a, b])
            for z in memo:
                if z["id"] in (a.id, b.id):
                    z["role"] = "backing"
    # A cover has to occupy interior material. Point attachments are guards only.
    if len(mains) + len(extra) > 5:
        raise NeedReview("重叠关系复杂，未生成不确定的绑定")
    return dict(
        best=best,
        alternatives=opts[1:5],
        main=mains,
        extra=extra,
        anchors=anchors,
        relations=memo,
        features={str(p.id): ft[p.id] for p in mains},
    )


def biggest(mask):
    cnt, lab, stats, cen = cv2.connectedComponentsWithStats(np.uint8(mask), 8)
    if cnt < 2:
        raise NeedReview("未找到有效轮廓")
    n = 1 + stats[1:, 4].argmax()
    return lab == n


def dist(mask):
    return cv2.distanceTransform(np.uint8(np.pad(mask, 1)), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[
        1:-1, 1:-1
    ]


def disk(n):
    n = int(max(1, round(n)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def poly(mask, eps=1.3):
    co = max(
        cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
        key=cv2.contourArea,
    )
    return cv2.approxPolyDP(co, eps, True).reshape(-1, 2).tolist()


def layer_visibility(p):
    return cv2.resize(
        np.float32(np.clip(p.vis / np.maximum(0.03, p.alpha), 0, 1)),
        tuple(map(int, p.rect[2:] - p.rect[:2])),
        interpolation=cv2.INTER_LINEAR,
    )


def support(s, p, plan, f):
    x, y, u, v = p.rect
    outline = np.zeros((int(v - y), int(u - x)), np.uint8)
    selected = set(t.id for t in plan["main"] + plan["extra"])
    # The complete image bounds are not a sewn edge. Ignore full-canvas backing layers / effects.
    for item in s.items:
        if item.id in selected or item.blend != "normal":
            continue
        area = item.area / f["scale"] ** 2
        if area > 5.4 or area < 0.05 or item.index > max(t.index for t in plan["main"]) + 20:
            continue
        if np.any(item.rect[:2] >= p.rect[2:]) or np.any(item.rect[2:] <= p.rect[:2]):
            continue
        outline = np.maximum(outline, localmask(p, item))
    return outline > 72


def classify_edges(mask, down, attached, allow_open=True, number=1, outer=None):
    """A transparent image crop, a join over other art, and a strong unsupported silhouette
    are distinct hypotheses. The default for a fully surrounded piece is to close it."""
    h, w = mask.shape
    r = float(dist(mask).max())
    edge = np.uint8(mask) & (
        1
        - cv2.erode(
            np.uint8(mask), disk(max(2, 0.016 * r)), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
    )
    yy, xx = np.nonzero(mask)
    cut = chord(mask, r)
    if cut and down[1] > 0.60:
        # Continue the proxy beyond the image. Only the actual PNG gets UVs.
        base = np.uint8(mask)
        l, b, last, _ = cut
        ext = infer_depth(mask, cut, number, outer)
        out = np.pad(base, ((0, max(0, last + ext + 2 - h)), (0, 0)))
        cv2.ellipse(out, ((l + b) // 2, last - 1), (max(1, (b - l) // 2), ext), 0, 0, 180, 1, -1)
        return dict(
            kind="lower-crop",
            extended=ext,
            outline=poly(out, max(0.65, r * 0.005)),
            pins=[],
            support=None,
        )
    yr, xr = np.nonzero(edge)
    p = np.c_[xr, yr]
    d = (p - [xx.mean(), yy.mean()]) @ down / r
    near = cv2.dilate(np.uint8(attached), disk(max(1, 0.05 * r)))[yr, xr] > 0
    frac = lambda sel: float(np.mean(near[sel])) if sel.any() else 0.0
    upper, lower = frac(d < -0.45), frac(d > 0.45)
    side = frac(np.abs(d) < 0.4)
    evidence = dict(top=upper, bottom=lower, side=side)
    if (
        allow_open
        and upper > 0.78
        and lower < 0.12
        and side < 0.57
        and np.count_nonzero(d > 0.45) > 0.65 * r
    ):
        # Require a support arc in the upper part, and leave the unsupported lower edge free.
        hold = near & (d < 0.08)
        if hold.sum() > 0.5 * r:
            boundary = poly(mask, max(0.6, 0.006 * r))
            k = np.asarray(boundary)
            constrained = ((k - [xx.mean(), yy.mean()]) @ down) < -0.015 * r
            lines = [
                [a, b]
                for a, b, lock, lock2 in zip(
                    boundary, boundary[1:] + boundary[:1], constrained, np.roll(constrained, -1)
                )
                if lock and lock2
            ]
            if lines:
                return dict(
                    kind="unsupported-bottom", extended=0, outline=[], pins=lines, support=evidence
                )
    return dict(kind="closed", extended=0, outline=[], pins=[], support=evidence)


def material_zone(pic, mask, has_contact, down):
    # Split contrasting panels only if there is an independent attachment at the join.
    # A warm-to-neutral transition inside one uninterrupted patch is not enough evidence.
    if not has_contact:
        return mask
    rgb = np.float32(pic[:, :, :3])
    D = dist(mask)
    R = D.max()
    y, x = np.indices(mask.shape, dtype="float32")
    v = (x - x[mask].mean()) * down[0] + (y - y[mask].mean()) * down[1]
    warm = cv2.GaussianBlur(rgb[:, :, 0] - rgb[:, :, 2], (0, 0), max(1.2, 0.018 * R))
    cold = warm[(v > 0.18 * R) & (D > 0.23 * R)]
    high = warm[(v < -0.3 * R) & (D > 0.06 * R)]
    if not cold.size or not high.size:
        return mask
    low = np.median(cold)
    up = np.percentile(high, 79)
    if low > 10 or up < 19 or up - low < 30:
        return mask
    tint = (warm < np.clip(low + 0.53 * (up - low), 7.0, 12.0)) & (rgb.mean(axis=2) > 68)
    z = cv2.morphologyEx(np.uint8(tint & mask), cv2.MORPH_OPEN, disk(0.035 * R))
    z = cv2.morphologyEx(z, cv2.MORPH_CLOSE, disk(0.047 * R))
    z = biggest(z) & mask
    if 0.36 < z.sum() / mask.sum() < 0.949 and dist(z).max() > 0.45 * R:
        return ndimage.binary_fill_holes(z) & mask
    return mask


def hardware(mask, main, anchors, R):
    lines = []
    for a in anchors:
        if a.index < main.index:
            continue
        m = localmask(main, a) > 30
        if not (m & mask).any():
            continue
        z = cv2.dilate(np.uint8(m), disk(0.032 * R))
        # Keep the whole contact footprint rigid, including small pin interiors.
        for c in cv2.findContours(z, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c) < 2:
                continue
            q = cv2.approxPolyDP(c, max(0.9, 0.005 * R), True).reshape(-1, 2)
            if len(q) >= 2:
                lines.append(np.vstack([q, q[:1]]).tolist())
    return lines


def eyelets(src, mask, centers, down):
    if len(centers) != 2:
        return []
    # Embedded fittings form a pair of compact dark rings with a lighter enclosed core.
    U = dist(mask)
    R = float(U.max())
    gray = cv2.cvtColor(src[:, :, :3], cv2.COLOR_RGB2GRAY)
    inside = gray[mask]
    thr = float(np.clip(np.percentile(inside, 12), 48, 113))
    potential = []
    for cut in np.linspace(0.79 * thr, 1.40 * thr, 9):
        binary = np.uint8((gray < cut) & mask)
        cs, h = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            a = cv2.contourArea(c)
            if len(c) < 5 or not (0.002 * R * R < a < 0.08 * R * R):
                continue
            (x, y), (w, b), ang = cv2.fitEllipse(c)
            if min(w, b) < 0.26 * max(w, b) or not 0.079 * R < max(w, b) < 0.38 * R:
                continue
            if a < 0.54 * np.pi * w * b * 0.25:
                continue
            center = np.array([x, y])
            j = int(np.argmin(np.linalg.norm(centers - center, axis=1)))
            top = (centers[j] - center) @ down / R
            if not 0.67 < top < 1.5 or norm(center - centers[j]) > 1.6 * R:
                continue
            if not 0 <= round(y) < mask.shape[0] or not 0 <= round(x) < mask.shape[1]:
                continue
            if U[round(y), round(x)] > 0.43 * R:
                continue
            win = gray[
                max(0, round(y - 0.14 * R)) : round(y + 0.14 * R) + 1,
                max(0, round(x - 0.14 * R)) : round(x + 0.14 * R) + 1,
            ]
            if win.size < 5 or np.percentile(win, 88) - np.percentile(win, 12) < 46:
                continue
            potential.append((j, center, float(max(w, b) / 2), float(top)))
    pairs = []
    for a, b in itertools.combinations(potential, 2):
        if a[0] == b[0] or abs(a[-1] - b[-1]) > 0.43 or abs(np.log(a[2] / b[2])) > 0.59:
            continue
        if norm(a[1] - b[1]) < 0.62 * norm(centers[1] - centers[0]):
            continue
        pairs.append((abs(np.log(a[2] / b[2])) + 0.3 * abs(a[-1] - b[-1]), a, b))
    if not pairs:
        return []
    _, a, b = min(pairs, key=lambda x: x[0])
    theta = np.arange(17)[:, None] * np.pi / 8
    return [
        (v[1] + np.clip(1.32 * v[2], 0.089 * R, 0.158 * R) * np.hstack([np.cos(theta), np.sin(theta)]))
        .round(2)
        .tolist()
        for v in (a, b)
    ]


def centers_from_shape(mask, visibility, right, down, count=1):
    D = dist(mask)
    y, x = np.nonzero(mask)
    P = np.c_[x, y].astype(float)
    r = D.max()
    xx = (P - P.mean(axis=0)) @ right
    yy = (P - P.mean(axis=0)) @ down
    prob = np.minimum(D[y, x] / r, 1.0) ** 1.8 * (0.67 + 0.33 * visibility[y, x])
    score = prob * (0.86 + 0.14 * np.tanh(yy / r * 1.55))
    if count == 1:
        sets = [np.ones(len(y), bool)]
    else:
        c = np.percentile(xx, [23, 77])
        for i in range(10):
            j = xx < np.mean(c)
            c = np.array(
                [np.average(xx[a], weights=np.maximum(score[a], 1.0e-5) ** 0.5) for a in [j, ~j]]
            )
        sets = [j, ~j]
    out = []
    for where in sets:
        w = score[where]
        positions = P[where]
        if w.sum() <= 0:
            raise NeedReview("轮廓无法分成连续区域")
        mean = np.average(positions, axis=0, weights=w)
        # Snap to deep material with a distance cost, even if the bounding box center is a hole.
        dist2 = ((positions - mean) ** 2).sum(axis=1) / max(1.0, r * r)
        peak = positions[np.argmax(w / w.max() - 2.0 * dist2)]
        c = 0.65 * mean + 0.35 * peak
        if D[tuple(np.rint(c[::-1]).astype(int))] < 0.33 * r:
            c = peak
        out.append(c)
    return np.asarray(out)


def isolate_panel(mask, vis, p, s, f, z):
    # Use the continuous visible pocket of a tall garment, with modest extension below overlapping trim.
    # A nearby waist piece must not move even if it lives on the same texture.
    y, x = np.indices(mask.shape, dtype=np.float32)
    center = s.unmap(f["shoulder"]) - p.rect[:2]
    scale = f["scale"] / s.scale
    down = f["down"]
    right = f["right"]
    h = ((x - center[0]) * down[0] + (y - center[1]) * down[1]) / scale
    side = ((x - center[0]) * right[0] + (y - center[1]) * right[1]) / scale
    back = mask & (vis > 0.20) & (h > -0.13) & (h < 0.70) & (abs(side) < 0.78)
    if back.sum() < 0.19 * mask.sum():
        raise NeedReview("连体衣料在上身的可见范围不足")
    inner = cv2.morphologyEx(np.uint8(back), cv2.MORPH_OPEN, disk(scale * 0.025))
    inner = biggest(inner)
    S = np.c_[side[inner], h[inner]]
    # Locate the convex surface in shoulder space and follow the tilt of the visible shirt.
    avg = np.median(S, axis=0)
    u = np.percentile(S[:, 0], [1, 99])
    lo, hi = np.percentile(S[:, 1], [1, 99])
    slope = float(np.clip(np.cov(S.T)[0, 1] / max(1.0e-6, np.var(S[:, 0])), -0.42, 0.42))
    local_h = h - slope * (side - avg[0])
    row = np.percentile(local_h[inner], [2, 98])
    cx = (u[0] + u[1]) / 2 + 0.025 * np.sign(avg[0])
    cy = float(np.mean(row))
    rx = min(0.65, (u[1] - u[0]) * 0.542)
    ry = min(0.36, (row[1] - row[0]) * 0.575)
    if min(rx, ry) < 0.1:
        raise NeedReview("衣料可视区过小")
    cap = (abs((side - cx) / rx) ** 2.45 + abs((local_h - cy) / ry) ** 2.45) < 1.0
    cushion = cv2.dilate(np.uint8(inner), disk(0.038 * scale)) > 0
    crop = cap & mask & cushion & (h < 0.69)
    crop = cv2.morphologyEx(np.uint8(crop), cv2.MORPH_CLOSE, disk(0.030 * scale))
    crop = cv2.morphologyEx(crop, cv2.MORPH_OPEN, disk(0.028 * scale))
    z = biggest(crop) & mask
    if z.sum() < 0.21 * mask.sum() or z.sum() > 0.96 * mask.sum():
        raise NeedReview("未能分离肩腰与活动区")
    return z


def derive_centers(zone, visibility, edge, right, down, n):
    if edge["extended"]:
        outline = edge["outline"]
        height = max(zone.shape[0], max(p[1] for p in outline) + 4)
        m = rig.draw_mask([outline], (height, zone.shape[1]), 1, True)
        v = np.pad(visibility, ((0, height - zone.shape[0]), (0, 0)), constant_values=1.0)
        v[: zone.shape[0]][~zone] = 1.0
        return centers_from_shape(m, v, right, down, n)
    return centers_from_shape(zone, visibility, right, down, n)


def prepare(s, f, plan):
    mains = plan["main"]
    group = []
    points = []
    for j, p in enumerate(mains):
        src = np.asarray(p.get())
        full = ndimage.binary_fill_holes(src[:, :, 3] > 10)
        mask = biggest(full)
        if mask.sum() < 0.975 * full.sum():
            raise NeedReview("一个主层含多个分离图形，未自动连成一体")
        attached = support(s, p, plan, f)
        edge = classify_edges(mask, f["down"], attached, number=2 if len(mains) == 1 else 1)
        R = dist(mask).max()
        anchor = [q for q in plan["anchors"] if common(q, p) > 0.025 * q.area]
        zone = material_zone(src, mask, len(anchor) > 0, f["down"]) if edge["kind"] == "closed" else mask
        if edge["extended"] and len(mains) == 2 and plan["anchors"]:
            mat = cropped_material(src, mask, f["down"], dist, disk, biggest)
            if not np.array_equal(mat, mask):
                updated = classify_edges(mat, f["down"], attached, outer=mask)
                if updated["extended"]:
                    zone, edge = mat, updated
        ft = plan["features"][str(p.id)]
        tall = (
            len(mains) == 1
            and not plan["extra"]
            and (ft["h"] > 0.72 or (ft["h"] > 0.61 and ft["ymin"] < -0.57))
        )
        if tall and edge["kind"] == "closed":
            zone = isolate_panel(mask, layer_visibility(p), p, s, f, ft)
        outline = edge["outline"]
        if not edge["extended"] and not np.array_equal(zone, mask):
            outline = poly(zone, max(0.68, 0.004 * R))
        locked = hardware(zone, p, anchor, R)
        centers = derive_centers(
            zone, layer_visibility(p), edge, f["right"], f["down"], 2 if len(mains) == 1 else 1
        )
        locked += eyelets(src, zone, centers, f["down"])
        yy, xx = np.nonzero(zone)
        z = np.c_[xx, yy]
        height = z @ f["down"]
        foot = np.median(z[height >= np.quantile(height, 0.79)], axis=0)
        head = np.median(z[height <= np.quantile(height, 0.21)], axis=0)
        drape = unit(foot - head)
        if len(centers) > 1:
            drape = f["down"]
        points.extend(centers + p.rect[:2] + 0.5)
        info = dict(
            role="cover" if len(centers) > 1 else "surface",
            id=p.id,
            slot=p.slot,
            contact=[a.id for a in anchor],
            boundary=edge["kind"],
            support=edge["support"],
            materialArea=float(zone.sum() / mask.sum()),
            drape=drape.tolist(),
            isolatedPanel=bool(tall),
        )
        group.append(
            dict(
                slot=p.slot,
                profile={
                    "centers": [dict(point=c.round(3).tolist()) for c in centers],
                    "mirror": bool(j == 1),
                    "fraction": 0.84,
                    "outline": outline,
                    "pins": edge["pins"],
                    "locked": locked,
                },
                info=info,
            )
        )
    dx = unit(points[-1] - points[0])
    normal = np.array([-dx[1], dx[0]])
    if normal @ f["down"] < 0:
        normal = -normal
    down = unit(0.58 * normal + 0.42 * f["down"])
    cloth = np.asarray([g["info"]["drape"] for g in group]).mean(axis=0)
    # A sloping contact line can disagree with the pose if the figure is in perspective.
    if any(g["info"]["materialArea"] < 0.95 for g in group):
        down = unit(0.53 * down + 0.47 * cloth)
    for g in group:
        for d in g["profile"]["centers"]:
            d["up"] = (-down).round(6).tolist()
    return dict(
        groups=group,
        linked=[p.slot for p in plan["extra"]],
        pose=f,
        selection={k: v for k, v in plan.items() if k not in ["main", "extra", "anchors"]},
        space=dict(
            imageOrigin=s.origin,
            pixelsPerUnit=s.scale,
            drawOrder={
                str(p.id): p.slot
                for p in s.items
                if p.id in {q.id for q in plan["main"] + plan["extra"] + plan["anchors"]}
            },
        ),
    )
