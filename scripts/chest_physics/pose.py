"""Top-down pose inference with a frozen RTMPose-m body-26 ONNX net."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from spine_config import load as config


def model_path():
    value = os.environ.get("SPINE_CHEST_MODEL") or config().get("chestModel")
    if not value:
        raise FileNotFoundError(
            "请指定 --model 或 SPINE_CHEST_MODEL，或本地 config.json 中的 chestModel。不会联网下载模型。"
        )
    return Path(value).expanduser().resolve()


CHECKSUM = "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf"


@lru_cache(None)
def engine():
    src = model_path()
    if not src.exists():
        raise FileNotFoundError("缺少 pose.onnx，用 --model 指定本地 RTMPose-m HALPE26 ONNX")
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("模型校验失败")
    net = cv2.dnn.readNetFromONNX(np.frombuffer(raw, dtype="uint8"))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    if int(cv2.__version__.split(".")[0]) < 5:
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


def pose(im, box=None, pad=1.0, flip=False):
    h, w = im.shape[:2]
    x0, y0, x1, y1 = [0, 0, w, h] if box is None else box
    ratio = max((x1 - x0) / 192.0, (y1 - y0) / 256.0) * pad
    offset = np.array([(x1 + x0) * 0.5 - 96 * ratio, (y0 + y1) * 0.5 - 128 * ratio])
    M = np.c_[np.eye(2), -offset] / ratio
    ip = cv2.warpAffine(im, M, (192, 256), flags=cv2.INTER_LINEAR, borderValue=(109, 119, 135))
    if flip:
        ip = ip[:, ::-1]
    a = np.float32((ip.astype(float) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375])
    net = engine()
    net.setInput(np.ascontiguousarray(a.transpose(2, 0, 1)[None]))
    X, Y = net.forward(["simcc_x", "simcc_y"])
    X = X[0]
    Y = Y[0]
    points = np.c_[np.argmax(X, axis=-1), np.argmax(Y, axis=-1)] / 2.0
    scores = np.minimum(X.max(axis=-1), Y.max(axis=-1))
    if flip:
        points[:, 0] = 191 - points[:, 0]
        ids = np.arange(len(points))
        for i in [1, 3, 5, 7, 9, 11, 13, 15, 20, 22, 24]:
            ids[i], ids[i + 1] = i + 1, i
        scores = scores[ids]
        points = points[ids]
    return np.c_[points * ratio + offset, scores]
