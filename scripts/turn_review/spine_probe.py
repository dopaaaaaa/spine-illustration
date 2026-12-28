#!/usr/bin/env python3
"""Render a fixed view of a Spine 4.3 project and optionally try a bounded edit on a copy."""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from mesh_space import Pose, at as key_at


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, payload):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=2)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def patch(data, spec, fps, box=None):
    """An experiment is a single intervention. Never write the input file."""
    if spec == {"control": True}:
        return {"control":True, "diagnostic_only":False, "changed":[]}
    if "hide" in spec:
        require("changes" not in spec, "隔离与试改分开执行")
        require(isinstance(spec["hide"],list), "hide 是槽名列表")
        names = set(spec["hide"])
        require(names and names <= {s["name"] for s in data["slots"]}, "诊断槽名无效")
        for slot in data["slots"]:
            if slot["name"] in names:
                slot.pop("attachment", None)
        for anim in data["animations"].values():
            for name in names:
                anim.get("slots", {}).get(name, {}).pop("attachment", None)
        return {"diagnostic_only": True, "hidden": sorted(names)}
    require(spec.get("changes"), "需要至少一项局部改动")
    anim = data["animations"][spec["animation"]]
    frame = spec["frame"]
    require(type(frame) is int and frame >= 0, "请指定现有编辑键的整数帧")
    require(type(spec.get("neutral")) is int and spec["neutral"] >= 0, "请声明原画所在的编辑帧 neutral")
    require(frame != spec["neutral"], "禁止改动原画起点帧")
    touched = []
    for change in spec["changes"]:
        if "bone" in change:
            channels = anim["bones"][change["bone"]]
            dx, dy = change["delta"]
            require(all(math.isfinite(v) for v in (dx,dy)) and (dx or dy), "需要非零平移")
            for axis, v in zip("xy", (dx,dy)):
                if v:
                    if "translate" in channels:
                        key, field = key_at(channels["translate"],frame,fps), axis
                    else:
                        key, field = key_at(channels["translate"+axis],frame,fps), "value"
                    track=channels["translate"] if "translate" in channels else channels["translate"+axis]
                    pos=track.index(key)
                    require(not any(isinstance(k.get("curve"),list) for k in track[max(pos-1,0):pos+1]),
                            "贝塞尔曲线需同步处理手柄，改用原工程编辑工具")
                    key[field] = key.get(field, 0) + v
            touched.append({"bone": change["bone"]})
        else:
            pose = Pose(data,spec['animation'],frame,fps,change.get('skin','default'))
            mesh = pose.mesh(change['slot'],change.get('attachment'))
            touched.append({'slot':change['slot'],'vertices':mesh.move(change,box)})
    return {"diagnostic_only":False,"changed":touched}


def make_jobs(config):
    jobs, outputs = [], {}
    for group in ("peak", "context", "isolate", "guard"):
        entries = config.get(group, {})
        if group == "peak":
            entries = {"peak": config["peak"]}
        for label, (name, frame) in entries.items():
            require(type(frame) is int and frame >= 0 and name and label, "检查采样帧和动画名")
            outputs[group, label] = (name, frame)
    for name in dict.fromkeys(a for a,_ in outputs.values()):
        points = sorted(set(f for a,f in outputs.values() if a == name))
        for frame in points:
            if jobs and name == jobs[-1]["anim"] and frame-jobs[-1]["hi"] <= config.get("bridge", 8):
                jobs[-1]["hi"] = frame
            else:
                jobs.append(dict(id=f"j{len(jobs)}", anim=name, lo=frame, hi=frame,
                                 box=config["box"], scale=config.get("scale", 60)))
    return jobs, outputs


def render_project(studio, project, name, out, version, fps, jobs):
    dest = out/"readback"
    dest.mkdir()
    args = ["-i", project, "-o", dest, "-e", "json"]
    by_job = {}
    for i, job in enumerate(jobs):
        folder = dest/f"render-{i:02d}"
        folder.mkdir()
        config, count = studio._config(folder, name, fps, job)
        args += ["-i", project, "-e", config]
        by_job[job["id"]] = folder
    studio._run(version, *args)
    frames = {}
    for job in jobs:
        folder = by_job[job["id"]]
        paths = sorted(folder.glob("*.png"), key=studio._frame_number)
        require(len(paths) == job["hi"]-job["lo"]+1, "帧数与动画范围不符")
        frames[job["id"]] = paths
    return studio._select(dest,name), frames


def execute(project, config_path, out, official=None, edit=None, portable=False):
    src = Path(project).resolve(strict=True)
    require(src.suffix.lower() == ".spine", "需要 .spine 工程")
    start_hash = digest(src)
    cfg = read(config_path)
    out = Path(out).resolve()
    jobs, lookup = make_jobs(cfg)
    name, fps, version = cfg["skeleton"], cfg.get("fps",30), cfg.get("version","4.3")
    require(len(cfg.get("context",{}))<=12 and len(cfg.get("isolate",{}))<=12 and len(cfg.get("guard",{}))<=12,
            "每组最多十二个证据视图")
    require(isinstance(name,str) and name.strip() and not name.startswith("-"), "骨架名称无效")
    skill = Path(official) if official else Path(__file__).resolve().parents[2]
    scripts = skill/"scripts"
    require((scripts/"nine_axis"/"studio.py").is_file(), "请用 --official 指定正式版 spine-illustration 根目录")
    sys.path.insert(0, str(scripts.resolve()))
    from nine_axis import studio
    out.mkdir(parents=True, exist_ok=False)
    log = {"source": str(src), "source_sha256":start_hash, "config":cfg}
    if edit:
        raw = studio.export_source(src, out, version, name)
        data = read(raw)
        spec = read(edit)
        log.update(patch(data, spec, fps, cfg["box"]))
        log["edit"] = spec
        images = (src.parent / data["skeleton"].get("images", "images")).resolve(strict=True)
        require(images.is_dir(), "未找到工程的图片目录")
        if portable:
            require(not out.is_relative_to(images), "输出目录不能放进图片目录")
            def pictures_only(folder, names):
                excluded=[]
                for item in names:
                    entry=Path(folder)/item
                    if entry.is_symlink() or (entry.is_file() and entry.suffix.lower() not in
                         {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tga", ".gif"}):
                        excluded.append(item)
                return excluded
            images = Path(shutil.copytree(images,out/"images",ignore=pictures_only))
        try:
            route = Path(os.path.relpath(images,out)).as_posix()
        except ValueError:
            route = images.as_posix()
        data["skeleton"].pop("hash", None)
        data["skeleton"]["images"] = route.rstrip("/")+"/"
        js, target = out/"trial.json", out/"trial.spine"
        write(js,data)
        exported, frames = studio.roundtrip(js,target,name,out,version,fps,jobs)
        back = read(exported)
        for section in ("animations","bones","slots","constraints","skins"):
            get_names = lambda d: sorted(d.get(section,{})) if section=="animations" else [v.get("name") for v in d.get(section,[])]
            require(get_names(data)==get_names(back), "回读后结构不符 "+section)
    else:
        target = src
        exported, frames = render_project(studio,src,name,out,version,fps,jobs)
    from PIL import Image
    files = {}
    for job in jobs:
        for i, f in enumerate(frames[job["id"]]):
            frame = job["lo"] + i
            require(studio._frame_number(f)==frame, f"帧号不符 {f.name} / {frame}")
            with Image.open(f) as im:
                require(im.convert("RGBA").getchannel("A").getbbox(), f"{job['anim']} 第 {frame} 帧为空")
            files[job["anim"],frame] = f.relative_to(out).as_posix()
    require(start_hash == digest(src), "输入工程已被改动，请重新建立基线")
    src_recipe = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode()
    manifest = {"view":hashlib.sha256(src_recipe).hexdigest(), "diagnostic_only":log.get("diagnostic_only",False)}
    for (group, label), pair in lookup.items():
        if group == "peak":
            manifest[group] = files[pair]
        else:
            manifest.setdefault(group, {})[label] = files[pair]
    log.update(project=str(target),project_sha256=digest(target),readback=str(exported))
    write(out/"audit.json", log)
    write(out/"frames.json",manifest)
    print(out/"frames.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("config_path", metavar="config")
    parser.add_argument("out")
    parser.add_argument("--official", help="正式版 spine-illustration 目录")
    parser.add_argument("--edit", help="局部试改或临时隐藏槽的 JSON")
    parser.add_argument("--portable", action="store_true", help="为试改副本复制贴图")
    try:
        execute(**vars(parser.parse_args()))
    except (ValueError, KeyError, OSError, StopIteration, RuntimeError, IndexError) as e:
        parser.exit(2, f"停止，保留原工程。{e}\n")
