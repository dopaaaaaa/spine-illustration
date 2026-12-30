import numpy as np
from PIL import Image, ImageDraw

from . import local_rig as rig
from .planner import poly


def check(s, cfg, w=630, h=315):
    layers = {p.slot: p for p in s.items}
    parts = [layers[g["slot"]] for g in cfg["groups"]]
    region = np.asarray([p.rect for p in parts])
    edges = [region[:, :2], region[:, 2:]]
    for g, p in zip(cfg["groups"], parts):
        if g["profile"].get("outline"):
            edges.append(p.rect[:2] + np.array(g["profile"]["outline"]))
    full = np.vstack(edges)
    lo = np.min(full, axis=0)
    hi = np.max(full, axis=0)
    size = hi - lo
    scale = min((w - 22) / size[0], (h - 24) / size[1])
    buf = Image.new("RGBA", (w, h), (40, 53, 73, 255))
    pos = lambda p: np.rint((p - lo) * scale + (np.asarray([w, h]) - size * scale) * 0.5).astype(int)
    d = ImageDraw.Draw(buf)
    for p in sorted(parts + [layers[n] for n in cfg["linked"]], key=lambda q: q.index):
        x, y = pos(p.rect[:2])
        r, b = pos(p.rect[2:])
        im = p.get().resize((r - x, b - y), Image.Resampling.LANCZOS)
        buf.alpha_composite(im, (int(x), int(y)))
    for g, p in zip(cfg["groups"], parts):
        pr = g["profile"]
        r, off = rig.proxy(np.asarray(p.get().getchannel("A")), pr)
        cs, piv = rig.axes(r, off, pr)
        line = lambda a: [tuple(pos(np.array(t) + p.rect[:2])) for t in a]
        path = pr["outline"] or poly(r.mask)
        if not pr["outline"]:
            path = (np.array(path) - off).tolist()
        if g["info"]["boundary"] == "lower-crop":
            # A dotted virtual envelope is distinct from observed material. Do not invent pixels.
            edges = np.asarray(path + [path[0]])
            for a, b in zip(edges, edges[1:]):
                if max(a[1], b[1]) < p.rect[3] - p.rect[1]:
                    d.line(line([a, b]), fill="#50edcf", width=2)
                else:
                    aa, bb = line([a, b])
                    dist = max(1.0, float(np.linalg.norm(np.subtract(aa, bb))))
                    for i in np.arange(0, dist, 7):
                        d.line(
                            [
                                tuple(np.array(aa) + np.subtract(bb, aa) * t / dist)
                                for t in [i, min(i + 4, dist)]
                            ],
                            fill="#ffcd73",
                            width=2,
                        )
        else:
            d.line(line(path + [path[0]]), fill="#50edcf", width=2)
        for path in pr["locked"] + pr["pins"]:
            d.line(line(path), fill="#ff7051", width=3)
        for cen, ends in zip(cs, piv):
            d.line(line(ends), fill="#f9fcfc", width=2)
            for j, (x, y) in enumerate(line([cen, *ends])):
                if j == 0:
                    d.polygon(
                        [(x - 8, y), (x, y - 8), (x + 8, y), (x, y + 8)],
                        fill="#ffb32d",
                        outline="#1b2939",
                        width=2,
                    )
                else:
                    d.ellipse(
                        (x - 6, y - 6, x + 6, y + 6),
                        fill=["#ffb32d", "#7ec0fa", "#ff8289"][j],
                        outline="#1b2939",
                        width=2,
                    )
    return buf.convert("RGB")
