"""Spine 4.3 sparse key authoring helper and read-only timeline audit.

A candidate is a reason to check the source, never permission to delete keys.
Times in the JSON are absolute seconds. Tangents in span() use units per frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def span(first, last, start, end, *, fps, speed_in, speed_out, arms=(1 / 3, 1 / 3)):
    """Two endpoint keys with independent incoming/outgoing speeds (scalar or XY)."""
    if not (
        isinstance(first, int)
        and isinstance(last, int)
        and 0 <= first < last
        and math.isfinite(fps)
        and fps > 0
    ):
        raise ValueError("请用递增的非负整数帧和正帧率。")
    left, right = arms
    if not (left > 0 and right > 0 and left + right <= 1):
        raise ValueError("两侧手柄长度用区间占比，合计不能大于 1。")
    vals = np.asarray([start, end, speed_in, speed_out], dtype=float)
    if vals.shape not in ((4,), (4, 2)) or not np.isfinite(vals).all():
        raise ValueError("值与速度应同为标量或 XY 对。")
    vals = vals.reshape(4, -1)
    out = [{"time": first / fps, "curve": []}, {"time": last / fps}]
    dt = last - first
    labels = ("value",) if vals.shape[1] == 1 else ("x", "y")
    for field, (a, b, v0, v1) in zip(labels, vals.T.tolist()):
        out[0][field] = a
        out[1][field] = b
        out[0]["curve"].extend(
            [
                (first + left * dt) / fps,
                a + v0 * left * dt,
                (last - right * dt) / fps,
                b - v1 * right * dt,
            ]
        )
    return out


def timelines(tree, path=()):
    """Count timeline entries, never the items inside a key (e.g. curve handles)."""
    if isinstance(tree, dict):
        for name, value in tree.items():
            yield from timelines(value, (*path, name))
    elif isinstance(tree, list) and tree and all(isinstance(k, dict) for k in tree):
        yield path, tree


def spec(path):
    if len(path) != 3:
        return None
    group, _, prop = path
    if group == "bones":
        if prop in ("translate", "scale", "shear"):
            return ("x", "y"), float(prop == "scale")
        if prop in ("rotate", "translatex", "translatey", "scalex", "scaley", "shearx", "sheary"):
            return ("value",), float(prop.startswith("scale"))
    if group == "slots" and prop == "alpha":
        return ("value",), 0.0
    if group == "slider" and prop == "time":
        return ("value",), 0.0
    if group == "physics" and prop in (
        "inertia",
        "strength",
        "damping",
        "mass",
        "wind",
        "gravity",
        "mix",
    ):
        return ("value",), float(prop == "mix")
    return None


def piece(a, b, key, start, end):
    """Return monotone direction, sample times and values, and endpoint slopes."""
    curve = key.get("curve")
    if curve == "stepped":
        return None
    if curve is None or curve == "linear":
        handles = np.column_stack(
            [
                np.full_like(start, (2 * a + b) / 3),
                (2 * start + end) / 3,
                np.full_like(start, (a + 2 * b) / 3),
                (start + 2 * end) / 3,
            ]
        )
    else:
        if not isinstance(curve, list) or len(curve) != 4 * len(start):
            raise ValueError("未知曲线格式")
        handles = np.array(curve, dtype=float).reshape(-1, 4)
        if not np.isfinite(handles).all():
            raise ValueError("手柄不是有限数值")
    t1, y1, t2, y2 = handles.T
    if np.any((t1 <= a) | (t2 >= b) | (t1 > t2)):
        return None  # Vertical or folded handles: do not infer a replacement.
    # A pulse can have identical endpoint values. Keep it even if values appear flat.
    direction = np.sign(end - start)
    diff = np.diff(np.stack([start, y1, y2, end]), axis=0)
    if np.any(diff * direction < -1e-10) or np.any((direction == 0) & (np.abs(diff) > 1e-10)):
        return None
    u = np.linspace(0, 1, 13)[:, None]
    r = 1 - u
    times = r**3 * a + 3 * r * r * u * t1 + 3 * r * u * u * t2 + u**3 * b
    values = r**3 * start + 3 * r * r * u * y1 + 3 * r * u * u * y2 + u**3 * end
    return tuple(direction), times, values, (y1 - start) / (t1 - a), (end - y2) / (b - t2)


def candidate(parts):
    """Compare with a single cubic, preserving both endpoint speeds and checking all axes."""
    x = np.concatenate([p[1][:-1] for p in parts] + [parts[-1][1][-1:]])
    y = np.concatenate([p[2][:-1] for p in parts] + [parts[-1][2][-1:]])
    duration = x[-1] - x[0]
    start, end = y[0], y[-1]
    h1 = start + parts[0][3] * duration / 3
    h2 = end - parts[-1][4] * duration / 3
    if np.any((h2 - h1) * (end - start) < -1e-10):
        return None
    u = (x - x[0]) / duration
    r = 1 - u
    fit = r**3 * start + 3 * r * r * u * h1 + 3 * r * u * u * h2 + u**3 * end
    delta = fit - y
    extent = np.maximum(np.abs(end - start), 1e-9)
    speed_error = np.diff(delta, axis=0) / np.diff(x, axis=0)
    pos = float(np.max(np.abs(delta) / extent))
    speed = float(np.max(np.abs(speed_error) * duration / extent))
    if pos > 0.005 or speed > 0.05:
        return None
    handles = np.column_stack((x[0] + duration / 3, h1, x[-1] - duration / 3, h2))
    return dict(
        curve=handles.ravel().tolist(),
        maxError=np.max(np.abs(delta), axis=0).tolist(),
        relativeError=pos,
        speedError=speed,
    )


def check_track(keys, schema, fps, pins):
    fields, default = schema
    times = np.array([k.get("time", 0) for k in keys], dtype=float)
    values = np.array([[k.get(field, default) for field in fields] for k in keys], dtype=float)
    if not np.isfinite(times).all() or not np.isfinite(values).all() or np.any(np.diff(times) <= 0):
        raise ValueError("时间重复、倒序或数值无效")
    frames = np.round(times * fps, 4)
    frames = np.where(np.abs(frames - np.rint(frames)) < 0.001, np.rint(frames), frames)
    issues = []

    def add(reason, i, j, **details):
        issues.append(
            dict(
                reason=reason, first=float(frames[i]), last=float(frames[j]), count=j - i + 1, **details
            )
        )

    if np.any(frames != np.rint(frames)):
        indices = np.flatnonzero(frames != np.rint(frames))
        add("非整数帧", int(indices[0]), int(indices[-1]), affected=len(indices))
    # Split on real reversals, holds, stepped keys and explicitly protected beats.
    run = []

    def flush(j):
        if len(run) < 2:
            return
        i = j - len(run)
        test = candidate(run)
        if test is not None:
            add("可试两键", i, j, **test)
        elif len(run) >= 3:
            add("同向多键", i, j)
        elif any(np.any((np.abs(p[4]) < 1e-9) & (np.array(p[0]) != 0)) for p in run[:-1]):
            add("中途收停", i, j)

    for i, (a, b) in enumerate(zip(times, times[1:])):
        p = piece(a, b, keys[i], values[i], values[i + 1])
        if any(frames[i] < f < frames[i + 1] for f in pins):
            p = None
        if p is None or frames[i] in pins or (run and run[-1][0] != p[0]):
            flush(i)
            run = []
        if p is not None:
            run.append(p)
    flush(len(keys) - 1)
    # Also catch sampled jitter and alternating every-frame poses that
    # never form one monotone run. Do not cross protected beats or steps.
    left = 0
    for i in range(len(keys)):
        if (
            i == len(keys) - 1
            or frames[i + 1] - frames[i] > 1.001
            or keys[i].get("curve") == "stepped"
            or any(frames[i] <= f < frames[i + 1] for f in pins)
        ):
            if i - left >= 4 and not any(
                q["first"] <= frames[left] and q["last"] >= frames[i]
                for q in issues
                if q["reason"] != "非整数帧"
            ):
                add("连续密集键", left, i)
            left = i + 1
    return frames.tolist(), issues


def audit(data, *, animation=None, baseline=None, fps=None, pins=(), protect=(), spans=()):
    animations = data.get("animations", {})
    if animation is not None and animation not in animations:
        raise ValueError("找不到动画 " + animation)
    rate = float(fps if fps is not None else data.get("skeleton", {}).get("fps", 30))
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("帧率必须为正数")
    if (pins or spans) and animation is None:
        raise ValueError("使用 --pin 或 --span 时须指定 --anim。")
    fixed = {}
    plans = {}
    for group, control, prop, frame in pins:
        fixed.setdefault((group, control, prop), set()).add(int(frame))
    for group, control, prop, start, end in spans:
        left, right = int(start), int(end)
        if not 0 <= left < right:
            raise ValueError("--span 请填写递增的非负整数帧。")
        plans.setdefault((group, control, prop), []).append((left, right))
    old = (baseline or {}).get("animations", {})
    protected = set(protect)
    for project in (data, baseline or {}):
        protected.update(
            c.get("animation") for c in project.get("constraints", []) if c.get("type") == "slider"
        )
    result = []
    for name in [animation] if animation is not None else animations:
        tracks = dict(timelines(animations[name]))
        before = dict(timelines(old.get(name, {})))
        functional = (
            name in protected
            or name.startswith("九轴自动/")
            or name.split("/")[-1].lower() in {"turn_xy", "00_九轴造型编辑", "00_九轴总开关"}
        )
        for path in fixed.keys() | plans.keys():
            if path not in tracks or not spec(path) or functional:
                raise ValueError("无法定位可检查的连续轨道 " + " / ".join(path))

        rows = []
        for path, keys in tracks.items():
            prior = before.get(path, [])
            row = dict(path=list(path), count=len(keys), previous=len(prior), issues=[])
            rows.append(row)
            schema = spec(path)
            if baseline is not None and prior == keys and path not in plans:
                row["status"] = "未变"
            elif functional or not schema:
                row["status"] = "保护或仅计数"
            else:
                row["status"] = "检查"
                try:
                    frames, issues = check_track(keys, schema, rate, fixed.get(path, set()))
                    row.update(frames=frames, issues=issues)
                    for left, right in plans.get(path, []):
                        present = [t for t in frames if left <= t <= right]
                        if present != [left, right]:
                            issues.append(
                                dict(
                                    reason="未按计划只留两个端点",
                                    first=left,
                                    last=right,
                                    count=len(present),
                                    frames=present,
                                )
                            )
                except (ValueError, TypeError) as err:
                    row["issues"] = [dict(reason="需人工核对格式", error=str(err))]
        result.append(
            dict(
                animation=name,
                fps=rate,
                keys=sum(map(len, tracks.values())),
                previous=sum(map(len, before.values())) if baseline is not None else None,
                removed=[list(p) for p in before if p not in tracks],
                tracks=rows,
                review=sum(len(r["issues"]) for r in rows) + len(before.keys() - tracks.keys()),
            )
        )
    if animation is None:
        for name in old.keys() - animations.keys():
            prior = list(timelines(old[name]))
            result.append(
                dict(
                    animation=name,
                    fps=rate,
                    keys=0,
                    previous=sum(len(k) for _, k in prior),
                    removed=[list(p) for p, _ in prior] or [["整条动画"]],
                    tracks=[],
                    review=max(1, len(prior)),
                )
            )
    return result


def display(results, verbose):
    for anim in results:
        total = anim["keys"]
        previous = anim["previous"]
        stats = f"{previous} → {total}" if previous is not None else str(total)
        rows = anim["tracks"]
        seen = sum(r["status"] == "检查" for r in rows)
        print(
            f"{anim['animation']}  {anim['fps']:g} fps  {stats} 键  检查 {seen}/{len(rows)} 轨  待复核 {anim['review']} 处"
        )
        for r in rows:
            name = " / ".join(x or "全局" for x in r["path"])
            if verbose:
                times = " ".join(f"F{v:g}" for v in r.get("frames", []))
                print(f"  {name}  {r['count']} 键  {r['status']} {times}".rstrip())
            for item in r["issues"]:
                section = (
                    f"F{item['first']:g}–F{item['last']:g}  {item['count']} 键"
                    if "first" in item
                    else item["error"]
                )
                print(f"  {item['reason']}  {name}  {section}")
        if anim["removed"]:
            for path in anim["removed"]:
                print("  基线轨道缺失，请核对改动范围  " + " / ".join(x or "全局" for x in path))
    print("只读筛查。复核中间键的用途、接触、速度和画面，勿按数量直接删键。")


def read(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("animations", {}), dict)
        or "skeleton" not in data
    ):
        raise ValueError("请提供 Spine 骨架 JSON。")
    return data


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="只读检查 Spine 4.3 关键帧，按连续运动段复核。", allow_abbrev=False
    )
    cli.add_argument("source", type=Path)
    cli.add_argument("--anim", help="精确动画名，省略时逐个统计")
    cli.add_argument("--baseline", type=Path, help="原工程 JSON，跳过未变轨道")
    cli.add_argument("--fps", type=float, help="工程帧率，默认取骨架 fps，缺省为 30")
    cli.add_argument(
        "--pin",
        action="append",
        nargs=4,
        default=[],
        metavar=("组", "控制", "属性", "帧"),
        help="保护该轨道的接触等拍点，可重复。配合 --anim",
    )
    cli.add_argument(
        "--span",
        action="append",
        nargs=5,
        default=[],
        metavar=("组", "控制", "属性", "起帧", "止帧"),
        help="核验指定区间只含两个端点键，可重复。配合 --anim",
    )
    cli.add_argument("--protect", action="append", default=[], help="仅计数的功能动画全名，可重复")
    cli.add_argument("--all", action="store_true", help="显示各控制名、属性、帧号和键数")
    cli.add_argument("--json", action="store_true", help="输出结构化检查结果和可试用的绝对手柄")
    cli.add_argument("--strict", action="store_true", help="存在待复核项时返回 2")
    args = cli.parse_args(argv)
    results = audit(
        read(args.source),
        animation=args.anim,
        baseline=read(args.baseline) if args.baseline else None,
        fps=args.fps,
        pins=args.pin,
        protect=args.protect,
        spans=args.span,
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        display(results, args.all)
    return 2 if args.strict and any(r["review"] for r in results) else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as err:
        sys.exit(str(err))
