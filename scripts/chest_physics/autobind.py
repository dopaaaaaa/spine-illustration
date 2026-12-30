"""Offline path from a flat Spine illustration to editable native rig, validation and preview."""

import datetime
import hashlib
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from spine_keys import audit as key_audit

from .builder import build
from .display import check
from .fitcheck import require, structural
from .layers import Scene, font, load, save, shrink
from .locate import analyze, coarse, report
from .nativeio import (
    SKEL,
    config,
    export_src,
    framebox,
    import_args,
    pngs,
    previews,
    return_args,
    run,
    spine_exe,
)
from .planner import decide, prepare


def filehash(p):
    sha = hashlib.sha256()
    with p.open("rb") as q:
        for chunk in iter(lambda: q.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fresh(path, label):
    for k in range(10000):
        p = path / (label + ("_" + str(k + 1) if k else ""))
        try:
            p.mkdir(parents=True, exist_ok=False)
            return p
        except FileExistsError:
            continue
    raise FileExistsError("输出目录重名过多")


def checked_source(src, images=None):
    src = Path(src).resolve()
    if not src.is_file() or src.suffix.lower() not in [".spine", ".json"]:
        raise ValueError("输入应为单骨架的 Spine 工程或导出的 4.3 JSON")
    img = Path(images).resolve() if images else (src.parent / "images").resolve()
    if not img.is_dir():
        raise ValueError("找不到同级 images 贴图目录。请将底稿和原贴图放在同一文件夹中")
    return src, img


def write_report(out, info, metrics, name="识别结果.txt"):
    pose = info["pose"]
    w = info["selection"]["best"]
    sides = info["groups"]
    clips = sum(len(q["profile"]["centers"]) for q in sides)
    desc = {
        "closed": "四周固定",
        "lower-crop": "补全裁断轮廓",
        "unsupported-bottom": "上部连接，下缘自由",
    }
    text = [
        "Spine 4.3  |  自动识别与绑定",
        "",
        "打开「自动绑定.spine」，保留旁边的 images 文件夹。播放「形变测试」下的三条动作。",
        "01 固定人物看局部形变，02 整体位移驱动物理，03 相同位移关闭物理。物理从第 0 帧连续播放。",
        "橙色菱形是中心，蓝色与粉色圆点是上下圈。灰蓝色辅助点承担边缘变形。",
        "",
        f"主层 {len(sides)} 片，控制中心 {clips} 个。",
    ]
    for m in sides:
        zone = m["info"]
        text.append(
            "  · "
            + m["slot"]
            + "    "
            + desc[zone["boundary"]]
            + "    "
            + ("已限制到衣料局部" if zone.get("isolatedPanel") else "自动轮廓")
        )
    if any(m["info"]["boundary"] == "lower-crop" for m in sides):
        text.extend(
            [
                "注意，下沿有裁切。延伸轮廓只参与权重计算，不补画贴图。",
                "中心和下圈位置含估计，截口本身会移动。请让成片取景留出回弹余量，避免露底。",
            ]
        )
    if any(m["info"]["boundary"] == "unsupported-bottom" for m in sides):
        text.append("下缘缺少周边支撑，已按可移动边处理。请回看相邻贴图交界处。")
    text.extend(
        [
            "  · 共用网格    " + (" / ".join(info["linked"]) if info["linked"] else "无"),
            f"空间关系评分 {w['score']:.2f}，只用于候选排序。姿态检测有 {pose['quality']['agree']} 组尺度相互支持。",
            f"保留其他 {metrics['untouched']} 个插槽的原附件。网格共 {metrics['nodes']} 点，初始位置最大误差 {metrics['maxSetup']:.4f} 原画单位。",
            f"共享网格核对 {metrics['shared']} 个节点。",
            "",
            "这是当前视角的局部物理示例，人物其他部位仍保留原底稿的绑定。自动评分和网格检查无法保证任意新素材的判断都正确。",
        ]
    )
    text.extend(
        [
            "",
            "物理约束（只为此副本生成）",
            "主体管主要回位，承接管上下圈的先后。改软先降主体力度，保留承接、惯性、阻尼和混合。",
            "现有力度与降低约 15% 的试调值如下，程序未自动调软。",
        ]
    )
    for c in load(out / "检查记录" / "build" / "return" / (SKEL + ".json"))["constraints"]:
        if c.get("type") == "physics":
            k = c.get("strength", 100)
            trial = (
                " → " + str(max(1, int(k * 0.85 + 0.5))) if c["name"].endswith("_主体") else "（先保留）"
            )
            text.append("  " + c["name"] + "   " + str(k) + trial)
    (out / name).write_text("\n".join(text), "utf-8-sig")


def native_check(d, baseline=None):
    def img(name):
        p = pngs(d / "render" / name)
        require(len(p) == 1, "缺少原生渲染帧 " + name)
        with Image.open(p[0]) as a:
            return np.array(a.convert("RGBA"))

    setup = img("key0")
    delta = lambda a, b: np.abs(a.astype("int16") - b.astype("int16")).max(axis=2)
    require((setup[:, :, 3] > 24).mean() > 0.028, "有效画面范围过小，未确定主体")
    stats = {}
    if baseline is not None:
        ref = img("before")
        diff = delta(setup, ref)
        stats.update(setupMax=int(diff.max()), setupMean=float(diff.mean()), over5=int((diff > 5).sum()))
        require(stats["setupMean"] < 0.5 and (diff > 8).mean() < 0.002, "原生初始姿态与输入不符")
    for k in [13, 21, 61]:
        diff = delta(img("key" + str(k)), setup)
        stats[str(k)] = int((diff > 3).sum())
        require(stats[str(k)] > 8, "在合成图内未发现可辨识形变")
    stats["physicsOnOff"] = int((delta(img("on"), img("off")) > 3).sum())
    require(stats["physicsOnOff"] > 8, "同一动作开关物理后未见可辨识差异，需检查动作和局部范围")
    return stats


def contact(d, fig, caption="Spine 4.3"):
    ink = "#132234"
    accent = "#78dfc2"
    muted = "#adbed4"
    result = Image.new("RGB", (1320, 858), ink)
    draw = ImageDraw.Draw(result)
    draw.text((26, 20), "自动绑定   /   " + caption, font=font(27, True), fill="white")
    draw.text((1292, 26), "原生帧与控制区域", font=font(19), anchor="ra", fill=accent)
    for i, j in enumerate([0, 13, 21]):
        im = Image.open(pngs(d / "render" / ("key" + str(j)))[0]).convert("RGBA")
        im = shrink(im, (418, 369))
        x = 24 + 430 * i
        y = 82
        result.paste(im, (x, y), im)
        draw.text(
            (x, y + 373),
            ["初始姿态", "下压", "回弹"][i] + f"   ·   F{j:02}",
            fill=muted,
            font=font(18, True),
        )
    result.paste(shrink(fig, (638, 303)), (24, 508))
    draw.text(
        (25, 815), "青色轮廓    橙色中心    红线固定    黄虚线为裁切估计", fill=accent, font=font(17)
    )
    num = len(load(d / "decision.json")["groups"])
    w = 615 // num
    for j in range(num):
        pic = shrink(Image.open(d / f"weight_{j + 1}.png"), (w - 4, 284))
        result.paste(pic, (672 + w * j + (w - pic.width) // 2, 518 + (284 - pic.height) // 2))
    draw.text((680, 815), "主层动态权重从深蓝到橙色逐渐增加", fill=muted, font=font(17))
    return result


def process(input_file, *, dest=None, images=None, exe=None, notify=lambda *a: None):
    src, img = checked_source(input_file, images)
    dest = Path(dest).resolve() if dest else src.parent
    if dest.is_relative_to(img):
        raise ValueError("输出目录不能放入原图集")
    if dest.is_file():
        raise ValueError("输出位置需要是文件夹")
    cli = spine_exe(exe)
    start = time.perf_counter()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    root = fresh(dest, src.stem + "_自动绑定_" + stamp)
    proof = root / "检查记录"
    proof.mkdir()
    startHash = filehash(src)

    def progress(n, msg):
        notify(n, msg)
        with (proof / "进度.txt").open("a", encoding="utf8") as fp:
            fp.write(f"{time.perf_counter() - start:.1f} s    {msg}\n")

    state = dict(input=src.name, originalHash=startHash, status="working")
    scene = None
    pose = None
    try:
        progress(5, "读取底稿，保留原工程")
        source_json = export_src(src, proof / "source", cli)
        progress(17, "按绘制顺序合成，计算可见区域")
        scene = Scene(source_json, img)
        progress(30, "用本地模型定位肩颈，复核翻转和缩放")
        pose = analyze(scene)
        progress(41, "判断分片、接缝、遮挡与贴合关系")
        pick = decide(scene, pose)
        cfg = prepare(scene, pose, pick)
        fig = check(scene, cfg, 680, 328)
        fig.save(proof / "计算范围.png")
        progress(51, "按轮廓生成权重，检查单侧和反向拖动")
        d = proof / "build"
        info = build(scene, cfg, d, True)
        draft = load(d / "rig.json")
        structural(scene.data, draft, info, cfg)

        def verify_keys(doc):
            reports = key_audit(doc, baseline=scene.data, fps=30)
            require(not any(a["review"] for a in reports), "检查动画有待复核的密集键或轨道变化")
            return {a["animation"]: a["keys"] for a in reports if a["keys"]}

        draft_counts = verify_keys(draft)
        progress(68, "用本机 Spine 写入骨骼和物理")
        run(import_args(d), d, cli, "import.log")
        new = d / "自动绑定.spine"
        require(new.is_file() and new.stat().st_size > 100, "Spine 未生成工程")
        progress(81, "回读工程，比较原画和动作关键帧")
        exports = return_args(d) + previews(d)
        baseline = src.suffix.lower() == ".spine" and any(k for k in scene.data.get("animations", {}))
        if baseline:
            file = d / "baseline.spine"
            shutil.copy2(src, file)
            job = d / "render" / "before.json"
            box = framebox(d)
            factor = float(round(74000 / box[2], 4))
            config(
                job,
                d / "render" / "before",
                box,
                take=next(iter(scene.data["animations"])),
                scale=factor,
                skel=source_json.stem,
            )
            exports.extend(["-i", file, "-e", job])
        run(exports, d, cli, "export.log")
        returned = load(d / "return" / (SKEL + ".json"))
        metrics = structural(scene.data, returned, info, cfg)
        state["keys"] = verify_keys(returned)
        require(state["keys"] == draft_counts, "回读键数发生变化")
        visual = native_check(d, baseline or None)
        progress(95, "核对未选图层，整理可编辑副本")
        state.update(
            geometry=metrics,
            render=visual,
            seconds=round(time.perf_counter() - start, 2),
            edgeTypes=[m["info"]["boundary"] for m in cfg["groups"]],
        )
        require(filehash(src) == startHash, "处理期间原文件发生变化，已中止发布")
        require(
            all(
                filehash(z) == filehash(img / z.relative_to(d / "images"))
                for z in (d / "images").rglob("*.png")
            ),
            "图片副本与源文件不一致",
        )
        contact(d, fig, src.stem[:24]).save(root / "结果预览.png")
        write_report(root, cfg, metrics)
        # Move only our freshly created outputs. The source illustration and its images are never touched.
        if (root / "images").exists() or (root / "自动绑定.spine").exists():
            raise FileExistsError("成品位置已被占用")
        (d / "images").rename(root / "images")
        new.rename(root / "自动绑定.spine")
        if baseline and file.exists():
            file.rename(proof / "底稿比对副本.spine")
        state.update(status="verified", seconds=round(time.perf_counter() - start, 2))
        save(proof / "核对记录.json", state)
        progress(100, "已生成并回读，原工程保留")
        return root
    except Exception as err:
        if scene is not None:
            try:
                if pose is not None:
                    parts = coarse(scene, pose)
                    report(scene, pose, parts).save(root / "候选拼图.jpg", quality=94, subsampling=0)
                    save(
                        proof / "候选层.json",
                        [dict(number=p.id, slot=p.slot, visibility=p.ratio) for p in parts],
                    )
                else:
                    shrink(Image.fromarray(scene.view), (960, 1120)).save(root / "合成图.png")
            except Exception as preview_error:
                progress(0, "候选图生成失败 " + str(preview_error))
        save(proof / "核对记录.json", dict(state, status="review", reason=str(err)))
        (proof / "错误记录.txt").write_text(traceback.format_exc(), "utf8")
        (root / "需要复查.txt").write_text(
            "未发布自动绑定工程，原文件保留。\n"
            + str(err)
            + "\n可把此目录的拼图和检查记录交给 AI 继续判断，无需手工绘制。",
            "utf-8-sig",
        )
        raise RuntimeError(str(err) + "\n检查目录  " + str(root)) from err
