"""Copy a single-root Spine 4.3 illustration into a NEW test project with one or more regions.
A region can drive several coincident design layers through one aligned grid.
This does not merge into arbitrary animated/weighted production rigs.
"""

import copy

import numpy as np

from . import local_rig as rig

TAKES = ["形变测试/01_定身检查", "形变测试/02_整体驱动", "形变测试/03_关闭物理"]


def safe_image(images, q, name):
    rel = q.get("path", name) + ".png"
    f = (images / rel).resolve()
    if not f.is_relative_to(images) or not f.is_file():
        raise ValueError("缺少本地贴图或路径在图集外 " + str(rel))
    return f


def validate(o, images):
    if not o.get("skeleton", {}).get("spine", "").startswith("4.3."):
        raise ValueError("仅限 Spine 4.3 JSON")
    if (
        o["bones"] != [{"name": "root"}]
        or o.get("constraints")
        or any(o.get(k) for k in ["transform", "ik", "path", "physics"])
    ):
        raise ValueError("仅支持初始单 root、无约束的分层立绘。已有绑定请使用未绑定底稿")
    if any(v for v in o.get("animations", {}).values()) or any(
        n in o.get("animations", {}) for n in TAKES
    ):
        raise ValueError("已有动作或检查动画重名。请使用单独的未绑定底稿")
    if len(o["skins"]) != 1 or o["skins"][0]["name"] != "default":
        raise ValueError("仅支持一份 default 皮肤")
    aset = o["skins"][0]["attachments"]
    paths = {}
    for s, layer in aset.items():
        for n, q in layer.items():
            if q.get("type", "region") != "region" or q.get("sequence"):
                raise ValueError("只支持普通区域附件，检测到其他类型 " + s)
            paths[(s, n)] = safe_image(images, q, n)
    return paths


def reorder(p, t, w, box):
    x, y, u, v = box
    keep = np.all((p >= [x - 1e-6, y - 1e-6]) & (p <= [u + 1e-6, v + 1e-6]), axis=1)
    ids = np.flatnonzero(keep)
    q = p[ids]
    top = np.isclose(q[:, 1], y, atol=1e-5, rtol=0)
    right = np.isclose(q[:, 0], u, atol=1e-5, rtol=0)
    bottom = np.isclose(q[:, 1], v, atol=1e-5, rtol=0)
    left = np.isclose(q[:, 0], x, atol=1e-5, rtol=0)
    order = []
    for valid, sortby in [
        (top & ~right, q[:, 0]),
        (right & ~bottom, q[:, 1]),
        (bottom & ~left, -q[:, 0]),
        (left & ~top, -q[:, 1]),
    ]:
        vtx = np.flatnonzero(valid)
        order.extend(ids[vtx[np.argsort(sortby[vtx])]])
    h = len(order)
    order.extend(ids[~(top | bottom | left | right)])
    order = np.array(order)
    back = np.full(len(p), -1)
    back[order] = np.arange(len(order))
    cells = back[t[keep[t].all(axis=1)]]
    if not (h >= 4 and cells.size and cells.min() >= 0 and len(cells) == 2 * len(order) - 2 - h):
        raise ValueError("共用网格边界无效")
    return p[order], cells, w[order], h


def shift(cfg, delta):
    out = copy.deepcopy(cfg)

    def moved(line):
        return (rig.pts(line) + delta).tolist()

    if out.get("outline"):
        out["outline"] = moved(out["outline"])
    for name in ("pins", "locked"):
        if out.get(name):
            out[name] = [moved(l) for l in out[name]]
    for d in out.get("centers", []):
        d["point"] = (np.asarray(d["point"]) + delta).tolist()
    return out
