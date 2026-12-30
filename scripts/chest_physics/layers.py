"""Read a flat illustration in Spine draw order. Numeric IDs are ephemeral and contain no semantics."""

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import flat_merge


def load(p):
    return json.loads(Path(p).read_text("utf-8-sig"))


def save(p, x):
    Path(p).write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False, default=lambda q: q.tolist()),
        "utf8",
    )


def shrink(pic, size):
    a = pic.copy()
    a.thumbnail(size, Image.Resampling.LANCZOS)
    return a


def font(n, bold=False):
    for name in ["msyhbd.ttc" if bold else "msyh.ttc", "arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, n)
        except OSError:
            pass
    return ImageFont.load_default()


def composite(canvas, p, mode):
    a = p[:, :, 3:4] / np.float32(255.0)
    if mode in ["screen", "multiply", "additive"]:
        src = p[:, :, :3].astype(np.float32)
        dst = canvas[:, :, :3].astype(np.float32)
        if mode == "multiply":
            mix = dst * src / 255.0
        elif mode == "screen":
            mix = 255 - (255 - src) * (255 - dst) / 255.0
        else:
            mix = np.minimum(255, src + dst)
        canvas[:, :, :3] = np.uint8(0.5 + dst + (mix - dst) * a)
    else:
        canvas[:, :, :3] = np.uint8(0.5 + canvas[:, :, :3] * (1 - a) + p[:, :, :3] * a)
    canvas[:, :, 3] = np.maximum(canvas[:, :, 3], p[:, :, 3])


def alpha_resize(pic, size):
    if pic.size == size:
        return np.array(pic.convert("RGBA"))
    return np.asarray(pic.convert("RGBA").resize(size, Image.Resampling.LANCZOS, reducing_gap=2.5))


@dataclass
class Layer:
    index: int
    id: int
    slot: str
    file: Path
    rect: np.ndarray
    box: np.ndarray
    pix: np.ndarray
    blend: str
    alpha: np.ndarray = None
    vis: np.ndarray = None

    @property
    def sl(self):
        l, t, r, b = self.box
        return np.s_[t:b, l:r]

    def put(self, canvas):
        composite(canvas[self.sl], self.pix, self.blend)

    def info(self):
        return dict(
            id=self.id,
            rect=self.box.tolist(),
            area=round(self.area, 1),
            visible=round(self.visible, 1),
            visibility=round(self.ratio, 4),
        )

    def full(self, shape, vis=False):
        m = np.zeros(shape, np.float32)
        m[self.sl] = self.vis if vis else self.alpha
        return m

    def get(self):
        with Image.open(self.file) as im:
            return im.convert("RGBA")


class Scene:
    def __init__(self, src, images, res=1320, seed=311):
        self.source = Path(src).resolve()
        self.images = Path(images).resolve()
        self.data = o = load(src)
        files = flat_merge.validate(o, self.images)
        aset = o["skins"][0]["attachments"]
        raw = []
        for i, s in enumerate(o["slots"]):
            name = s.get("attachment")
            if not name:
                continue
            q = aset[s["name"]][name]
            if q.get("rotation", 0) != 0 or q.get("scaleX", 1) != 1 or q.get("scaleY", 1) != 1:
                raise ValueError("平面底稿含旋转或缩放的附件，请使用拆图初始姿态")
            w, h = int(q["width"]), int(q["height"])
            x, y = q.get("x", 0), -q.get("y", 0)
            raw.append(
                (
                    i,
                    s,
                    files[(s["name"], name)],
                    np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2]),
                    q,
                )
            )
        if not raw:
            raise ValueError("无可见附件")
        bb = np.asarray([row[3] for row in raw])
        self.origin = bb[:, :2].min(axis=0)
        wh = bb[:, 2:].max(axis=0) - self.origin
        self.scale = min(1.0, res / wh.max())
        self.wh = np.ceil(wh * self.scale).astype(int)
        self.shape = tuple(self.wh[::-1])
        self.items = []
        ids = random.Random(seed).sample(range(100, max(1000, len(raw) * 3 + 100)), len(raw))
        for (i, s, f, rect, q), k in zip(raw, ids):
            box = np.rint(self.map(rect.reshape(2, 2))).astype(int).ravel()
            box[:2] = np.minimum(box[:2], self.wh - 1)
            box[2:] = np.maximum(box[2:], box[:2] + 1)
            with Image.open(f) as pic:
                if pic.size != (int(q["width"]), int(q["height"])):
                    raise ValueError("贴图尺寸与源工程不匹配 " + str(f))
                pix = alpha_resize(pic, tuple(box[2:] - box[:2]))
            for col in [s.get("color"), q.get("color")]:
                if col and len(col) == 8:
                    pix = np.uint8(pix * np.array(list(bytes.fromhex(col))) / 255.0)
            p = Layer(i, k, s["name"], f, rect, box, pix, s.get("blend", "normal"))
            p.alpha = np.float32(pix[:, :, 3]) / 255.0
            self.items.append(p)
        self.index = {p.id: p for p in self.items}
        cover = np.ones(self.shape, np.float32)
        for p in reversed(self.items):
            p.vis = p.alpha * cover[p.sl]
            p.visible = float(p.vis.sum())
            p.area = float(p.alpha.sum())
            p.ratio = p.visible / max(0.01, p.area)
            if p.blend == "normal":
                cover[p.sl] *= 1 - p.alpha
        self.view = self.draw()

    def map(self, xy):
        return (np.asarray(xy) - self.origin) * self.scale

    def unmap(self, xy):
        return np.asarray(xy) / self.scale + self.origin

    def draw(self, items=None, bg=(109, 119, 135)):
        c = np.zeros((*self.shape, 4), np.uint8)
        c[:, :, :3] = bg
        for p in self.items if items is None else items:
            p.put(c)
        return c[:, :, :3].copy()

    def sheet(self, items, width=1400, ncol=10, context=True, ht=105):
        chips = list(items)
        cw = width // ncol
        ch = ht + 24
        nrow = math.ceil(len(chips) / ncol)
        h0 = min(460, round(width * 0.4)) if context else 0
        page = Image.new("RGB", (width, h0 + nrow * ch), "#192535")
        d = ImageDraw.Draw(page)
        ft = font(14, True)
        if context:
            v = shrink(Image.fromarray(self.view), (width // 2 - 4, h0 - 5))
            page.paste(v, ((width // 2 - v.width) // 2, 0))
            v2 = shrink(Image.fromarray(self.draw(chips)), (width // 2 - 4, h0 - 5))
            page.paste(v2, (width // 2 + (width // 2 - v2.width) // 2, 0))
        for j, p in enumerate(chips):
            x = j % ncol * cw
            y = h0 + j // ncol * ch
            d.rectangle((x + 2, y + 2, x + cw - 2, y + ht), fill="#647082")
            chip = Image.fromarray(p.pix)
            crop = chip.getbbox()
            if crop:
                chip = chip.crop(crop)
            chip = shrink(chip, (cw - 7, ht - 5))
            page.paste(chip, (x + (cw - chip.width) // 2, y + (ht - chip.height) // 2), chip)
            d.text((x + 6, y + ht + 1), f"{p.id}   {p.ratio:.0%}", fill="#dce8f4", font=ft)
        return page

    def selected(self, roi):
        out = []
        for p in self.items:
            p.roisize = float((roi[p.sl] * p.alpha).sum())
            p.roivis = float((roi[p.sl] * p.vis).sum())
            if p.roisize > max(3, roi.sum() * 0.0008) or p.roivis > 2:
                out.append(p)
        return out
