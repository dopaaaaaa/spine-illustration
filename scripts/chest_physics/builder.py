"""Bind a new copy. Preserve draw order, setup bounds and every non-target attachment."""

import copy
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import flat_merge as fm
from . import local_rig as rig
from .layers import save
from .planner import NeedReview
from .shared_grid import shared_topology

TAKES = fm.TAKES


def add_controls(o, g, tag, offset, order, material, attenuation=1.0):
    W, H = material
    # Independent regions share one world basis, even if their image bounds are different.
    small = rig.skeleton(g, int(W), int(H))
    idx = {0: 0}
    for j, b in enumerate(small["bones"][1:], 1):
        v = copy.deepcopy(b)
        v["name"] = tag + b["name"]
        if b["parent"] == "root":
            v["x"], v["y"] = map(rig.fmt, offset * [1, -1])
        else:
            v["parent"] = tag + b["parent"]
        idx[j] = len(o["bones"])
        o["bones"].append(v)
    for con in small["constraints"]:
        v = copy.deepcopy(con)
        for k in ("name", "source", "bone"):
            if k in v:
                v[k] = tag + v[k]
        if "bones" in v:
            v["bones"] = [tag + n for n in v["bones"]]
        if v["type"] == "physics":
            # Predictable phase offset without driving two separately cut halves in exact lockstep.
            v["inertia"] = rig.fmt(v["inertia"] * (1.0 - 0.025 * order) * attenuation)
            v["strength"] = int(round(v["strength"] * (1.0 + 0.052 * order)))
        o["constraints"].append(v)
    anim = o["animations"]
    for i, key in enumerate(TAKES):
        a = small["animations"][rig.TAKES[i]]
        anim[key]["physics"].update({tag + j: t for j, t in a["physics"].items()})
        if i == 0:
            tracks = copy.deepcopy(a["bones"])
            if order:
                for track in tracks.values():
                    for ch in track.values():
                        for v in ch:
                            t = v.get("time", 0.0)
                            if 0 < t < 3.58:
                                v["time"] = rig.fmt(t + order / 30.0, 7)
                            if "curve" in v:
                                for sub in [0, 2]:
                                    if 0.11 < v["curve"][sub] < 3.53:
                                        v["curve"][sub] = rig.fmt(v["curve"][sub] + order / 30.0, 7)
            anim[key]["bones"].update({tag + j: t for j, t in tracks.items()})
    return small, idx, small["animations"][rig.TAKES[1]]["bones"]["整体"]


def make_mesh(p, t, h, w, rect, center, bindings, src, n):
    ix = [bindings[0][1][1]]
    coords = [np.zeros(2)]
    for small, remap in bindings:
        mp = {"root": np.zeros(2)}
        for j, b in enumerate(small["bones"][1:], 1):
            mp[b["name"]] = mp[b["parent"]] + np.array([b["x"], b["y"]])
            if b["name"].endswith(tuple("_" + x for x in rig.NAMES)):
                ix.append(remap[j])
                coords.append(mp[b["name"]])
    if not (len(ix) == 1 + w.shape[1] and sorted(set(ix)) == ix):
        raise RuntimeError("骨骼表与控制面不匹配")
    if not np.isfinite(w).all() or np.min(w) < -1e-6 or np.max(w.sum(axis=1)) > 1.00001:
        raise RuntimeError("网格权重归一化异常")
    coords = np.array(coords)
    verts = []
    for pt, wt in zip((p - center) * [1, -1], w):
        row = np.r_[max(0.0, 1.0 - wt.sum()), wt]
        use = np.flatnonzero(row > 1.0e-5)
        vals = np.rint(row[use] / row[use].sum() * 1.0e5).astype(int)
        vals[vals.argmax()] += 100000 - vals.sum()
        verts.append(len(use))
        for j, a in zip(use, vals):
            loc = pt - coords[j]
            verts.extend([ix[j], rig.fmt(loc[0]), rig.fmt(loc[1]), int(a) / 100000.0])
    uv = (p - rect[:2]) / (rect[2:] - rect[:2])
    if uv.min() < -1.0e-6 or uv.max() > 1.000001:
        raise ValueError("纹理坐标越界")
    edges = set(tuple(sorted((int(a), int(b)))) for tri in t for a, b in zip(tri, np.roll(tri, 1)))
    hull = [(u, (u + 1) % h) for u in range(h)]
    edges -= {tuple(sorted(k)) for k in hull}
    out = dict(
        type="mesh",
        path=src.get("path", n),
        width=src["width"],
        height=src["height"],
        hull=h,
        uvs=uv.clip(0, 1).round(7).ravel().tolist(),
        triangles=t.ravel().tolist(),
        edges=[2 * j for e in hull + sorted(edges) for j in e],
        vertices=verts,
    )
    for key in ["color", "name"]:
        if key in src:
            out[key] = src[key]
    return out


def new_rig(data, images, decision, plots=False):
    files = fm.validate(data, images)
    o = copy.deepcopy(data)
    o["skeleton"]["images"] = "./images/"
    o["skeleton"].pop("hash", None)
    o["constraints"] = []
    aset = o["skins"][0]["attachments"]
    anim = o.setdefault("animations", {})
    for k in TAKES:
        anim[k] = {"bones": {}, "physics": {}}
    slots = {p["name"]: p for p in o["slots"]}
    groups = decision["groups"]
    links = decision["linked"]
    sets = [(groups, links)] if links else [([g], []) for g in groups]
    drives = []
    seq = 0
    report = []
    maps = {}
    for gs, link in sets:
        names = [g["slot"] for g in gs] + link
        local = {}
        for name in names:
            s = slots[name]
            if s["bone"] != "root" or len(aset[name]) != 1:
                raise NeedReview("目标层包含多个附件或已有父级")
            n = s["attachment"]
            q = aset[name][n]
            if q.get("rotation", 0) != 0 or q.get("scaleX", 1) != 1 or q.get("scaleY", 1) != 1:
                raise NeedReview("目标贴图含预变换")
            w, h = int(q["width"]), int(q["height"])
            x, y = q.get("x", 0), -q.get("y", 0)
            local[name] = (n, q, np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
        bounds = np.asarray([a[2] for a in local.values()])
        xy = bounds[:, :2].min(axis=0)
        boxes = bounds - np.tile(xy, 2)
        if np.max(np.abs(boxes - np.rint(boxes))) > 1.0e-5:
            raise NeedReview("共用网格的贴图未在同一像素网格上")
        boxes = np.rint(boxes).astype(int)
        W, H = boxes[:, 2:].max(axis=0)
        rig.validate_size(W, H)
        center = np.array([W, H]) * 0.5
        weights = []
        binds = []
        subs = []
        geos = []
        temp = []
        for g0, (l, t, u, v) in zip(gs, boxes):
            name = g0["slot"]
            n, q, _ = local[name]
            alpha = np.zeros((H, W), np.uint8)
            alpha[t:v, l:u] = np.asarray(rig.open_image(files[name, n]).getchannel("A"))
            profile = fm.shift(g0["profile"], np.array([l, t]))
            # Protect the narrow joint where the two texture rectangles meet under a bridge.
            # Never decide this from a filename or a hand-placed vertical guide.
            for peer, rect in zip(gs, boxes):
                if peer is g0:
                    continue
                x0, y0 = np.maximum([l, t], rect[:2])
                x1, y1 = np.minimum([u, v], rect[2:])
                if x0 < x1 and y0 < y1:
                    other = peer["slot"]
                    bn = local[other][0]
                    peer_alpha = np.asarray(rig.open_image(files[other, bn]).getchannel("A"))
                    peer_mask = np.zeros((H, W), np.uint8)
                    peer_mask[rect[1] : rect[3], rect[0] : rect[2]] = np.uint8(peer_alpha > 10)
                    raw = np.uint8((alpha > 10) & (peer_mask > 0))
                    fraction = float(raw.sum() / max(1, np.sum(alpha > 10)))
                    if fraction > 0.072:
                        raise NeedReview("贴布下有大面积重叠，独立运动会产生冲突")
                    if raw.any():
                        radius = max(1, int(round(0.005 * min(u - l, v - t))))
                        contact = cv2.dilate(
                            raw,
                            cv2.getStructuringElement(
                                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
                            ),
                        )
                        for contour in cv2.findContours(
                            contact, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
                        )[0]:
                            path = cv2.approxPolyDP(contour, 0.85, True).reshape(-1, 2).tolist()
                            if path:
                                profile.setdefault("locked", []).append(path + [path[0]])
                    g0["info"]["bridgeGuardFraction"] = fraction
            temp.append((alpha, profile))
        if len(names) > 1:
            radii = [rig.proxy(a, pr)[0].radius for a, pr in temp]
            step = max(3.0, min(min(radii) / 16.0, max(W, H) / 39.0))
            grid = shared_topology(boxes, temp, step)
        else:
            grid = None
        offset = xy + center
        for (alpha, prof), cfg in zip(temp, gs):
            tag = f"柔性{seq + 1}_"
            g = rig.design(alpha, prof, grid)
            if geos and not (
                np.array_equal(g["points"], geos[0]["points"])
                and np.array_equal(g["tri"], geos[0]["tri"])
            ):
                raise RuntimeError("共用网格无法对齐")
            small, idx, drive = add_controls(o, g, tag, offset, seq, (W, H))
            drives.append((g["limit"], drive))
            binds.append((small, idx))
            weights.append(g["weights"])
            geos.append(g)
            subs.append(
                dict(prefix=tag, slot=cfg["slot"], report=g["info"], rule=cfg["info"]["boundary"])
            )
            seq += 1
        maxn = 0
        if len(gs) > 1:
            z = np.stack([w.sum(axis=1) for w in weights])
            maxn = int(np.sum(np.count_nonzero(z > 1.0e-5, axis=0) > 1))
            if maxn:
                raise NeedReview("两片活动面在贴布下有相冲突的位移，停止自动共用权重")
        report.append(
            dict(
                prefix=subs[0]["prefix"],
                slots=names,
                originImage=xy.tolist(),
                report=subs[0]["report"],
                surfaces=subs,
                layers={},
                overlapConflicts=maxn,
            )
        )
        wt = np.hstack(weights)
        ref = geos[0]
        pp, tt = ref["points"], ref["tri"]
        for j, (name, rect) in enumerate(zip(names, boxes)):
            n, q, _ = local[name]
            # Never let the other side's controller drive a primary piece, even in transparent padding.
            component = wt
            if len(gs) > 1 and j < len(gs):
                component = np.hstack([w if i == j else np.zeros_like(w) for i, w in enumerate(weights)])
            p, tr, w, hull = fm.reorder(pp, tt, component, rect)
            if w.max() < 0.115:
                raise NeedReview("附加层没有实际活动面积")
            active = np.flatnonzero(w.sum(axis=1) > 1.0e-5)
            aset[name][n] = make_mesh(p, tr, hull, w, rect, center, binds, q, n)
            alpha_ink = np.asarray(rig.open_image(files[name, n]).getchannel("A")) > 10
            # Mark all triangles whose interpolation can influence any actual texel of this layer.
            # Transparent margins that overlap another texture rectangle do not imply a material join.
            shared_pts = set()
            visible = np.uint8(alpha_ink)
            if len(names) > 1:
                for tri in tr:
                    ppix = np.int32(np.rint(p[tri] - rect[:2] - 0.5))
                    a, b, tw, th = cv2.boundingRect(ppix)
                    x, y = max(0, a), max(0, b)
                    endx, endy = min(visible.shape[1], a + tw), min(visible.shape[0], b + th)
                    if endx <= x or endy <= y:
                        continue
                    zone = visible[y:endy, x:endx]
                    if not zone.any():
                        continue
                    stamp = np.zeros_like(zone)
                    cv2.fillConvexPoly(stamp, ppix - [x, y], 1)
                    if (stamp & zone).any():
                        shared_pts.update(int(z) for z in tri)
            report[-1]["layers"][name] = {
                "points": len(p),
                "triangles": len(tr),
                "stationary": int(len(p) - len(active)),
                "paintedVertices": sorted(shared_pts),
            }
            if plots:
                im = rig.open_image(files[name, n])
                ctrls = sum([r["report"]["controls"] for r in subs], [])
                controls = [
                    c
                    for c in ctrls
                    if (np.array(c["center"]) >= rect[:2]).all()
                    and (np.array(c["center"]) < rect[2:]).all()
                ]
                display = dict(
                    points=p - rect[:2],
                    tri=tr,
                    weights=w,
                    R=min(g["R"] for g in geos),
                    centers=np.array([c["center"] for c in controls]).reshape((-1, 2)) - rect[:2],
                    pivots=np.array([[c["upper"], c["lower"]] for c in controls]).reshape((-1, 2, 2))
                    - rect[:2],
                )
                plate, field = rig.draw_map(display, im)
                mask = np.asarray(im.getchannel("A")) > 10
                d = report[-1]["layers"][name]
                d.update(
                    coverage=float(np.mean(field[mask] > 0.001)), half=float(np.mean(field[mask] >= 0.5))
                )
                maps[name] = plate, field
    # Motion comes from native constraints in the driven take. The other two isolate mesh and root motion.
    for key in TAKES[1:]:
        anim[key]["bones"]["root"] = copy.deepcopy(min(drives, key=lambda v: v[0])[1])
    return o, report, files, maps


def build(s, decision, dest, plots=True):
    d = Path(dest).resolve()
    if d.exists() or d.is_relative_to(s.images):
        raise ValueError("请使用尚不存在、在原图集之外的输出目录")
    out, stats, files, maps = new_rig(s.data, s.images, decision, plots)
    d.mkdir(parents=True)
    for f in set(files.values()):
        target = d / "images" / f.relative_to(s.images)
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(f, target)
    save(d / "rig.json", out)
    save(d / "decision.json", decision)
    save(d / "audit.json", stats)
    if maps:
        for j, (name, (plate, field)) in enumerate(maps.items()):
            plate.save(d / f"weight_{j + 1}.png")
            Image.fromarray(np.uint16(np.clip(field * 65535, 0, 65535))).save(d / f"mask_{j + 1}.png")
    return stats
