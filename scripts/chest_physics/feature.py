import cv2
import numpy as np

from .locate import fields


def features(s, p, f):
    alpha = p.alpha > 0.25
    if alpha.sum() < 6:
        return None
    yy, xx = np.nonzero(alpha)
    q = np.c_[xx + p.box[0] + 0.5, yy + p.box[1] + 0.5]
    S = f["scale"]
    r = (q - f["point"]) / S
    x, y = r @ f["right"], r @ f["down"]
    qmin, qmax = np.quantile(np.c_[x, y], [0.002, 0.998], axis=0)
    width, height = qmax - qmin
    l, t = qmin
    pt = np.array([np.mean(x), np.mean(y)])
    cov = np.cov(x, y)
    lam, v = np.linalg.eigh(cov)
    elong = np.sqrt(max(lam[0], 0) / max(lam[1], 1.0e-6))
    contour = max(
        cv2.findContours(np.uint8(alpha), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
    )
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = cv2.contourArea(contour) / max(1.0, hull)
    D = cv2.distanceTransform(np.uint8(np.pad(alpha, 1)), cv2.DIST_L2, 5)[1:-1, 1:-1]
    j, i = np.unravel_index(D.argmax(), D.shape)
    radius = D[j, i] / S
    fill = np.mean(alpha)
    area = alpha.sum() / (S * S)
    roundness = np.pi * radius**2 / max(1.0e-7, area)
    base = r[np.argmin((yy - j) ** 2 + (xx - i) ** 2)]
    # Exclude long bands, limb crossings, clutter and torso sprites.
    feat = dict(
        x=pt[0],
        y=pt[1],
        w=width,
        h=height,
        e=elong,
        sol=solidity,
        r=radius,
        fill=fill,
        area=area,
        round=roundness,
        vis=p.ratio,
        coreX=base @ f["right"],
        coreY=base @ f["down"],
        xmin=qmin[0],
        ymin=qmin[1],
        xmax=qmax[0],
        ymax=qmax[1],
    )
    return {k: float(v) for k, v in feat.items()}


def candidates(s, f):
    x, y = fields(s, f)
    roi = np.float32((x / 0.86) ** 2 + (y / 0.64) ** 2 < 1.0)
    sel = s.selected(roi)
    out = {}
    for p in sel:
        if p.roisize < 0.008 * f["scale"] ** 2 or p.area > 1.7 * f["scale"] ** 2:
            continue
        ft = features(s, p, f)
        if ft is not None:
            out[p.id] = ft
    return out
