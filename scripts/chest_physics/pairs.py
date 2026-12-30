import itertools
import math

import numpy as np


def gaussian(x, mean, width):
    return math.exp(-0.5 * ((x - mean) / width) ** 2)


def shape(ft):
    return (
        abs(ft["x"]) < 0.84
        and -0.54 < ft["y"] < 0.42
        and ft["ymax"] < 0.69
        and 0.11 < ft["r"] < 0.46
        and 0.07 < ft["area"] < 1.1
        and ft["h"] < 1.03
        and ft["sol"] > 0.74
        and ft["e"] > 0.38
        and ft["round"] > 0.32
    )


def scores(s, ft):
    # Prior in shoulder units. A side may be mostly hidden under an arm.
    eligible = [p for p in s.items if p.id in ft and shape(ft[p.id])]
    choices = []
    for a, b in itertools.combinations(eligible, 2):
        A, B = ft[a.id], ft[b.id]
        dx = abs(A["x"] - B["x"])
        dy = abs(A["y"] - B["y"])
        if dx < 0.18 or dy > min(0.35, 0.67 * dx) or dx > 0.98:
            continue
        overlap = common(a, b) / min(a.area, b.area)
        sameh = gaussian(math.log(A["h"] / B["h"]), 0, 0.43)
        samer = gaussian(math.log(A["r"] / B["r"]), 0, 0.46)
        areaRatio = gaussian(math.log(A["area"] / B["area"]), 0, 0.66)
        center = gaussian((A["x"] + B["x"]) / 2, 0, 0.39) * gaussian((A["y"] + B["y"]) / 2, -0.038, 0.30)
        space = gaussian(dx / (A["r"] + B["r"]), 1.07, 0.45)
        adj = gaussian(max(0, abs(a.index - b.index) - 1), 0, 10.0)
        quality = math.sqrt(A["sol"] * B["sol"]) * np.sqrt(
            np.clip(A["round"] / 0.70, 0, 1) * np.clip(B["round"] / 0.70, 0, 1)
        )
        score = (
            0.12 * sameh
            + 0.1 * samer
            + 0.08 * areaRatio
            + 0.16 * center
            + 0.18 * space
            + 0.1 * adj
            + 0.13 * gaussian(dy, 0, 0.13)
            + 0.13 * quality
        )
        score *= 0.59 + 0.41 * quality
        score *= gaussian(max(0, overlap - 0.24), 0, 0.26)
        score *= 0.62 + 0.38 * min(1.0, (a.ratio + b.ratio) / 1.2)
        score *= np.clip(0.5 + 0.5 * min(A["r"], B["r"]) / 0.172, 0.5, 1.0)
        score *= gaussian(max(0, abs((A["x"] + B["x"]) / 2) - 0.28), 0, 0.165)
        choices.append(
            dict(
                form="pair",
                ids=[p.id for p in sorted([a, b], key=lambda p: ft[p.id]["x"])],
                score=float(score),
            )
        )
    for p in eligible:
        u = ft[p.id]
        # A central shirt can include part of the shoulder, making it taller than the two
        # panels considered in isolation. Require a continuous visible pocket across the torso.
        tall = (
            0.73 < u["w"] < 1.35
            and 0.68 < u["h"] < 1.02
            and u["ymin"] < -0.5
            and u["ymax"] > -0.035
            and u["xmax"] > 0.25
            and u["xmin"] < -0.16
            and u["r"] > 0.24
            and u["sol"] > 0.915
            and 0.38 < u["vis"] < 0.92
            and abs(u["x"]) < 0.27
        )
        # A short panel wholly on one side can become wider than tall after foreshortening.
        # It does not establish the presence of two centers on a single garment.
        if u["w"] < 0.74 or u["vis"] < 0.15:
            continue
        if u["w"] < 0.91 and min(u["xmax"], -u["xmin"]) < 0.115:
            continue
        if not tall and (u["h"] > 0.94 or u["w"] < 1.16 * u["h"]):
            continue
        # A mostly hidden base ending above the expected body of the garment is not a safe cover.
        if u["vis"] < 0.45 and u["ymax"] < 0.085:
            continue
        aspect = u["w"] / u["h"]
        score = (
            0.18 * gaussian(aspect, 1.70, 0.63)
            + 0.17 * gaussian(u["w"], 1.0, 0.40)
            + 0.12 * gaussian(u["r"], 0.24, 0.11)
            + 0.12 * gaussian(u["x"], 0, 0.44)
            + 0.11 * gaussian(u["y"], 0, 0.29)
            + 0.13 * u["sol"]
            + 0.17 * min(1.0, u["vis"] / 0.75)
        )
        score *= gaussian(max(0, abs(u["x"]) - 0.38), 0, 0.17)
        score *= 0.60 + 0.40 * min(1.0, u["r"] / 0.20)
        # A broad shared surface normally begins above the nominal chest level, and spans
        # a meaningful part of both sides. A belt buckle sitting below it does neither.
        score *= gaussian(max(0.0, u["ymin"] + 0.108), 0, 0.18)
        score *= gaussian(max(0.0, 0.12 - min(u["xmax"], -u["xmin"])), 0, 0.22)
        if tall and aspect < 1.16:
            score += 0.078 * gaussian(aspect, 0.99, 0.31)
        choices.append(dict(form="shared", ids=[p.id], score=float(score)))
    return sorted(choices, key=lambda a: -a["score"])


def common(a, b, vis=False):
    l, t = np.maximum(a.box[:2], b.box[:2])
    r, d = np.minimum(a.box[2:], b.box[2:])
    if r <= l or d <= t:
        return 0.0
    crop = lambda p, m: m[t - p.box[1] : d - p.box[1], l - p.box[0] : r - p.box[0]]
    return float((crop(a, a.vis if vis else a.alpha) * crop(b, b.alpha)).sum())
