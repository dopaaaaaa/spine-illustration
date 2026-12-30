"""Spine 4.3 CLI and native preview export. Only operate on freshly created projects."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from spine_config import find_spine

from .builder import TAKES
from .layers import load, save


def spine_exe(exe=None):
    value = exe or find_spine()
    if not value or not Path(value).is_file():
        raise FileNotFoundError("请用 --spine 或 SPINE_EXE 指定已安装的 Spine 4.3 命令行")
    return Path(value).resolve()


SKEL = "illustration"


def run(args, d, exe=None, log="spine.log", timeout=1200):
    version = os.environ.get("SPINE_CHEST_VERSION", "4.3.26")
    if not re.fullmatch(r"4[.]3[.]\d+", version):
        raise ValueError("请用 SPINE_CHEST_VERSION 指定已安装的 4.3 补丁版本。")
    out = Path(d) / log
    with out.open("wb") as fo:
        p = subprocess.run(
            [str(spine_exe(exe)), "-u", version] + [str(a) for a in args],
            stdout=fo,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=timeout,
            cwd=d,
        )
    logtext = re.sub(
        r"(?im)^Licensed to:.*$", "", out.read_bytes().decode("utf-8", "replace").replace("\r", "")
    )
    out.write_text(logtext, "utf-8")
    if p.returncode or "Complete." not in logtext or re.search(r"(^|\n)(ERROR|Error:|Cause:)", logtext):
        raise RuntimeError("Spine 命令未通过，请查看 " + str(out) + "\n" + "请用本机日志定位失败阶段。")
    return logtext


def export_src(original, dest, exe=None):
    src = Path(original).resolve()
    dest = Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    if src.suffix.lower() == ".json":
        return src
    if src.suffix.lower() != ".spine":
        raise ValueError("请提供一个 Spine 4.3 的 .spine 或 .json 文件")
    p = dest / "original.spine"
    shutil.copy2(src, p)
    run(["-i", p, "-o", dest, "-e", "json"], dest, exe)
    files = list(dest.glob("*.json"))
    if len(files) != 1:
        raise ValueError("需要单骨架工程")
    return files[0]


def import_args(d, out=None):
    d = Path(d).resolve()
    out = Path(out or d / "自动绑定.spine").resolve()
    if out.exists():
        raise FileExistsError("已存在工程 " + str(out))
    return ["-i", d / "rig.json", "-o", out, "-r", SKEL]


def return_args(d, out=None):
    d = Path(d).resolve()
    r = d / "return"
    r.mkdir(exist_ok=True)
    if any(r.iterdir()):
        raise FileExistsError(r)
    return ["-i", Path(out or d / "自动绑定.spine").resolve(), "-o", r, "-e", "json"]


def framebox(d, context=True):
    d = Path(d)
    data = load(d / "audit.json")
    plan = load(d / "decision.json")
    env = plan["space"]
    pose = plan["pose"]
    S = pose["scale"] / env["pixelsPerUnit"]
    points = np.array(
        [
            np.array(g["originImage"]) + c["center"]
            for g in data
            for v in g["surfaces"]
            for c in v["report"]["controls"]
        ]
    )
    center = points.mean(axis=0)
    c = np.rint(center + [0, -S * (0.25 if context else 0.08)]).astype(int)
    width = round(S * (2.30 if context else 1.74) / 4) * 4
    height = round(width * (0.89 if context else 0.702) / 4) * 4
    return [int(c[0] - width // 2), int(-c[1] - height // 2), int(width), int(height)]


def config(job, output, box, take=None, lo=0, hi=0, scale=100, skel=SKEL, rate=30, aa=4):
    x, y, w, h = box
    cfg = {
        "class": "export-png",
        "exportType": "animation",
        "skeletonType": "single",
        "skeleton": skel,
        "animationType": "single",
        "animation": take or TAKES[0],
        "skinType": "current",
        "skinNone": False,
        "skin": None,
        "maxBounds": False,
        "renderImages": True,
        "renderBones": False,
        "renderOthers": False,
        "scale": scale,
        "fitWidth": 0,
        "fitHeight": 0,
        "enlarge": False,
        "background": None,
        "fps": rate,
        "lastFrame": True,
        "cropWidth": w,
        "cropHeight": h,
        "rangeStart": lo,
        "rangeEnd": hi,
        "packAtlas": None,
        "compression": 1,
        "bruteForce": False,
        "quantize": False,
        "quality": 100,
        "speed": 4,
        "dither": 0.5,
        "maxColors": 256,
        "pad": False,
        "msaa": aa,
        "smoothing": 8,
        "renderSelection": False,
        "cropX": x,
        "cropY": y,
        "warmUp": 0,
        "output": (output / "fr").as_posix(),
        "id": -1,
        "open": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    save(job, cfg)


def previews(d):
    box = framebox(d)
    ops = []
    stages = d / "render"
    stages.mkdir()
    for label, take, frame in [
        ("key0", TAKES[0], 0),
        ("key13", TAKES[0], 13),
        ("key21", TAKES[0], 21),
        ("key61", TAKES[0], 61),
        ("on", TAKES[1], 29),
        ("off", TAKES[2], 29),
    ]:
        job = stages / (label + ".json")
        config(job, stages / label, box, take, frame, frame, scale=round(74000 / box[2], 4))
        ops.extend(["-i", d / "自动绑定.spine", "-e", job])
    return ops


def pngs(path):
    return sorted(
        Path(path).glob("*.png"),
        key=lambda p: int(re.findall(r"\d+", p.stem)[-1]) if re.findall(r"\d+", p.stem) else 0,
    )
