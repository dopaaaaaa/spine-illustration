"""Opt-in local chest binding and read-only diagnosis for Spine 4.3.

No registration hooks. Ordinary illustration, idle and export commands never call this module.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def identify(constraint, links, bones):
    """Match both the reference-bone and automatic layouts, including the three driven controls."""
    name = constraint["name"]
    match = re.fullmatch(r"物理_参照_([左右])侧(主体|承接)", name)
    if match:
        side, role = match.groups()
        source = name.removeprefix("物理_")
        targets = {side + "_" + part for part in ("柔软中心", "上圈承接", "下圈回弹")}
    else:
        match = re.fullmatch(r"(柔性[1-9]\d*)_物理_(区域[1-9]\d*)_(主体|承接)", name)
        if not match:
            return None
        group, region, role = match.groups()
        prefix = group + "_" + region + "_"
        source = prefix + role
        targets = {prefix + part for part in ("中心", "上圈", "下圈")}
    if constraint.get("bone") != source or source not in bones or not targets.issubset(bones):
        return None
    if links.get(source) != targets:
        return None
    return role


def read_rig(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not data.get("skeleton", {}).get("spine", "").startswith("4.3."):
        raise ValueError("请先在工作副本导出一份 Spine 4.3 骨架 JSON。")
    return data


def physics_rows(data):
    links = {}
    bones = {b["name"] for b in data["bones"]}
    for c in data.get("constraints", []):
        if c.get("type") == "transform":
            links.setdefault(c.get("source"), set()).update(c.get("bones", []))
    result = []
    for c in data.get("constraints", []):
        if c.get("type") != "physics":
            continue
        role = identify(c, links, bones)
        if not role:
            continue
        name = c["name"]
        keys = {}
        fps = float(data.get("skeleton", {}).get("fps", 30))
        for anim, info in data.get("animations", {}).items():
            channels = info.get("physics", {})
            for k, keyed in (("局部", channels.get(name, {})), ("全局", channels.get("", {}))):
                for prop, frames in keyed.items():
                    if frames and (k == "局部" or c.get(prop + "Global")):
                        points = []
                        for frame in frames:
                            t = round(frame.get("time", 0) * fps, 3)
                            v = frame.get("value", 1 if prop == "mix" else 0)
                            mark = f"F{t:g}"
                            if prop != "reset":
                                mark += f" {v * 100:g}%" if prop == "mix" else f" {v:g}"
                            points.append(mark)
                        keys.setdefault(anim, []).append(dict(scope=k, prop=prop, points=points))
        result.append(dict(name=name, role=role, strength=c.get("strength", 100), tracks=keys))
    return result


def describe(rows):
    if not rows:
        print("没有识别到已知胸部控制链。请查物理骨、变换约束和受影响的网格，不按名称猜测。")
        return
    for row in rows:
        print(f"{row['name']}  ·  {row['role']}  ·  力度 {row['strength']:g}")
        for animation, props in row["tracks"].items():
            for tr in props:
                print(f"  {animation}  {tr['scope']} {tr['prop']}  {' → '.join(tr['points'])}")


def softened(data, names, percent):
    """Produce a copy with only the exact, verified setup strengths changed."""
    if not names or len(set(names)) != len(names):
        raise ValueError("需逐一指定不重复的主体约束全名。")
    if not (0 < percent < 100):
        raise ValueError("请给出大于 0、小于 100 的降低百分比。")
    rows = physics_rows(data)
    updated = copy.deepcopy(data)
    changes = []
    for name in names:
        candidates = [r for r in rows if r["name"] == name and r["role"] == "主体"]
        matched = [c for c in updated["constraints"] if c.get("name") == name]
        if len(candidates) != 1 or len(matched) != 1:
            raise ValueError("名称不明确或未验证为主体，未写入 " + name)
        control = candidates[0]
        if any(prop["prop"] == "strength" for props in control["tracks"].values() for prop in props):
            raise ValueError("力度已有关键帧，先核对时间线，避免设置值被覆盖。")
        old = control["strength"]
        if not math.isfinite(old) or old <= 0:
            raise ValueError("主体力度需要为正数。")
        value = math.floor(old * (100 - percent) / 100 + 0.5)
        if not 0 < value < old:
            raise ValueError("取整后力度未降低或已降到零，请检查数值。")
        matched[0]["strength"] = value
        changes.append((name, old, value))
    return updated, changes


def parse(argv=None):
    parser = argparse.ArgumentParser(
        description="仅在用户点名胸部回弹时使用。默认无操作，不影响常规绑定或待机。", allow_abbrev=False
    )
    sub = parser.add_subparsers(dest="action", required=True)
    view = sub.add_parser("inspect", help="只读列出已知主体、承接和生效的时间线", allow_abbrev=False)
    view.add_argument("source", type=Path, help="导出的 Spine 4.3 JSON")
    for action, desc in (
        ("bind", "未绑定底稿 → 新的局部绑定示例"),
        ("soften", "已绑定 JSON → 仅降低指定主体力度的副本"),
    ):
        p = sub.add_parser(action, help=desc, description=desc, allow_abbrev=False)
        p.add_argument(
            "--enable-chest-physics",
            action="store_true",
            required=True,
            help="仅在用户明确要求这项操作后，由助手传入",
        )
        p.add_argument(
            "source",
            type=Path,
            help="单 root 底稿 .json / .spine" if action == "bind" else "已绑定的 4.3 JSON",
        )
        p.add_argument(
            "--output",
            type=Path,
            required=True,
            help="新示例的工作父目录" if action == "bind" else "尚不存在的工作 JSON 文件",
        )
        if action == "bind":
            p.add_argument("--images", type=Path, help="贴图目录，默认底稿同级 images")
            p.add_argument("--spine", type=Path, help="Spine 4.3 CLI")
            p.add_argument("--model", type=Path, help="本地 RTMPose-m HALPE26 模型")
        else:
            p.add_argument(
                "--target", action="append", required=True, help="inspect 核对过的主体全名，可重复指定"
            )
            p.add_argument("--percent", type=float, required=True, help="降低百分比，例如 15")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    if args.action == "bind":
        if args.model is not None:
            os.environ["SPINE_CHEST_MODEL"] = str(args.model.resolve())
        from chest_physics.autobind import process

        root = process(
            args.source,
            dest=args.output,
            images=args.images,
            exe=args.spine,
            notify=lambda n, s: print(f"{n}%  {s}", flush=True),
        )
        print("局部副本与核对记录", root)
        return
    data = read_rig(args.source)
    if args.action == "inspect":
        describe(physics_rows(data))
        return
    if args.output.suffix.lower() != ".json" or args.source.resolve() == args.output.resolve():
        raise ValueError("请提供不同于输入的工作 JSON 文件名。")
    result, changes = softened(data, args.target, args.percent)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    for name, old, new in changes:
        print(f"{name}  ·  力度 {old:g} → {new}")
    print("仅生成工作 JSON。沿用原贴图相对路径，导入新工程后核验。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as err:
        sys.exit(str(err))
