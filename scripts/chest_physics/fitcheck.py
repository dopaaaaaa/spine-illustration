"""Structural acceptance on raw and round-tripped Spine data."""

import numpy as np
from scipy.spatial import cKDTree

from .builder import TAKES


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def attachment(obj, n):
    a = next(s["attachment"] for s in obj["slots"] if s["name"] == n)
    return obj["skins"][0]["attachments"][n][a]


def inspectmesh(m, src, bones, loc):
    vals = m["vertices"]
    N = len(m["uvs"]) // 2
    pts = np.zeros((N, 2))
    weights = np.zeros((N, len(bones)))
    i = 0
    extreme = 0
    for j in range(N):
        n = int(vals[i])
        i += 1
        require(n > 0, "无骨骼影响的网格点")
        for z in range(n):
            bone, x, y, w = vals[i : i + 4]
            i += 4
            require(int(bone) == bone and 0 <= int(bone) < len(bones), "无效骨骼索引")
            bone = int(bone)
            weights[j, bone] += w
            pts[j] += w * (loc[bone] + [x, y])
        extreme = max(extreme, n)
    require(i == len(vals) and np.min(weights) >= -1.0e-6, "权重数据不完整")
    err = np.max(abs(np.sum(weights, axis=1) - 1.0))
    require(err < 0.0005, "权重和偏离 1")
    tex = np.array(m["uvs"]).reshape(-1, 2)
    expect = (tex - 0.5) * [src["width"], -src["height"]] + [src.get("x", 0), src.get("y", 0)]
    diff = float(np.linalg.norm(pts - expect, axis=1).max())
    require(diff < 0.15, f"初始姿态的网格位置有误 {diff:.4f}")
    tri = np.array(m["triangles"], dtype=int).reshape(-1, 3)
    require(tri.min() >= 0 and tri.max() < N and len(tri) == N * 2 - m["hull"] - 2, "三角形拓扑错误")
    det = np.linalg.det(pts[tri[:, :2]] - pts[tri[:, 2:]])
    require(np.min(abs(det)) > 0.0001 and (np.all(det < 0) or np.all(det > 0)), "初始三角形退化或翻转")
    return (
        pts,
        weights,
        dict(vertices=int(N), setupMax=diff, normalization=float(err), maxInfluences=int(extreme)),
    )


def structural(orig, rig, groups, decision):
    fields = {
        "nodes": 0,
        "shared": 0,
        "maxShared": 0.0,
        "maxSetup": 0.0,
        "untouched": 0,
        "meshes": {},
        "outside": 0,
    }
    require(rig["skeleton"].get("images", "").replace("\\", "/").strip("/.") == "images", "贴图路径丢失")
    require(rig["slots"] == orig["slots"], "插槽绘制顺序或初始附件变化")
    require(set(TAKES) <= set(rig["animations"]), "缺少检查动画")
    require(
        len(rig["constraints"]) == 14 * sum(len(g["profile"]["centers"]) for g in decision["groups"]),
        "约束数异常",
    )
    require(
        sum(c["type"] == "physics" for c in rig["constraints"])
        == 2 * sum(len(g["profile"]["centers"]) for g in decision["groups"]),
        "物理约束丢失",
    )
    # Both comparison takes must have exactly the same input motion.
    first, on, off = (rig["animations"][name] for name in TAKES)
    require(on["bones"] == off["bones"] and set(on["bones"]) == {"root"}, "物理开关对照的驱动不一致")
    require(all(b.endswith("_中心") for b in first["bones"]), "测试动画重复驱动了从骨")
    for take, enabled in ((first, 0), (on, 1), (off, 0)):
        for c in rig["constraints"]:
            if c["type"] == "physics":
                mix = take["physics"][c["name"]]["mix"]
                require(len(mix) == 1 and mix[0].get("value", 1) == enabled, "物理开关错误")
    bones = rig["bones"]
    loc = {"root": np.zeros(2)}
    for b in bones[1:]:
        loc[b["name"]] = loc[b["parent"]] + np.array([b.get("x", 0), b.get("y", 0)])
    coords = np.array([loc[b["name"]] for b in bones])
    fixed = [i for i, b in enumerate(bones) if b["name"].endswith("_整体")]
    allow = {g["slot"] for g in decision["groups"]} | set(decision["linked"])
    for k, layer in orig["skins"][0]["attachments"].items():
        if k not in allow:
            if layer != rig["skins"][0]["attachments"][k]:
                fields["outside"] += 1
                raise ValueError("无关附件被修改 " + k)
            fields["untouched"] += 1
    require(set(orig["skins"][0]["attachments"]) == set(rig["skins"][0]["attachments"]), "附件列表变化")
    for group in groups:
        cores = {v["slot"]: v["prefix"] for v in group["surfaces"]}
        info = {}
        for name in group["slots"]:
            require(name in allow, "组中出现额外层")
            m = attachment(rig, name)
            src = attachment(orig, name)
            require(m.get("type") == "mesh", "未写入网格 " + name)
            pts, wt, a = inspectmesh(m, src, bones, coords)
            wt[:, fixed] = 0.0
            require(wt.max() > 0.07, "有效活动量不足 " + name)
            if name in cores:
                for i, b in enumerate(bones):
                    if not b["name"].startswith(cores[name]):
                        require(np.max(wt[:, i]) < 0.00001, "主层串入另一侧的权重")
            st = group["layers"][name]
            if st.get("paintedVertices"):
                ii = st["paintedVertices"]
                if len(ii) == len(pts):
                    ids = np.arange(len(pts))
                else:
                    ids = np.array(ii, dtype=int)
            else:
                ids = np.arange(len(pts))
            info[name] = (pts[ids], wt[ids])
            fields["nodes"] += len(pts)
            fields["maxSetup"] = max(a["setupMax"], fields["maxSetup"])
            fields["meshes"][name] = a
        for name in group["slots"]:
            if name in cores:
                continue
            z, t = info[name]
            for base in cores:
                p, w = info[base]
                ds, ix = cKDTree(p).query(z)
                ok = ds < 0.012
                if not ok.any():
                    continue
                err = float(abs(w[ix[ok]] - t[ok]).max())
                fields["maxShared"] = max(fields["maxShared"], err)
                fields["shared"] += int(ok.sum())
                require(err < 0.00005, f"贴合面与主层的有效网格不一致 {err:.5f}")
    require(set(fields["meshes"]) == allow, "有目标层未处理")
    if decision["linked"]:
        require(fields["shared"] >= 3, "重合样本过少")
    return fields
