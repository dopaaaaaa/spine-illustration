# -*- coding: utf-8 -*-
"""第三档自检：不看图，只对渲染出来的全部帧算数字。
用法: python spine_check.py <帧目录>
输出：循环接缝、相邻帧差异的异常峰值（跳帧/抖动/部件飞出）、包围盒变化、质心轨迹范围。
"""
import sys, io, os, glob, re
import numpy as np
from PIL import Image
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

d = sys.argv[1]
fs = [f for f in glob.glob(os.path.join(d, '*.png')) if not os.path.basename(f).startswith('_')]
fs.sort(key=lambda p: int(re.findall(r'(\d+)', os.path.basename(p))[-1]))
A = [np.asarray(Image.open(f).convert('RGBA'), dtype=np.float32) for f in fs]
n = len(A)
print('帧数', n, '尺寸', A[0].shape[1], 'x', A[0].shape[0])

def diff(a, b):
    m = np.maximum(a[..., 3], b[..., 3]) > 8
    return float(np.abs(a[..., :3] * a[..., 3:] / 255 - b[..., :3] * b[..., 3:] / 255)[m].mean()) if m.any() else 0.0

cons = [diff(A[i], A[i + 1]) for i in range(n - 1)]
seam = diff(A[-1], A[0])
med = float(np.median(cons))
print('相邻帧差 中位 %.3f  最大 %.3f(帧%d→%d)  接缝(末→首) %.3f  接缝/中位 %.2f' % (
    med, max(cons), int(np.argmax(cons)), int(np.argmax(cons)) + 1, seam, seam / (med or 1)))
spikes = [(i, c) for i, c in enumerate(cons) if c > 2.5 * med and c > 0.5]
print('突变帧(>2.5倍中位):', ', '.join('%d→%d(%.2f)' % (i, i + 1, c) for i, c in spikes) or '无')

cx, cy, bw, bh = [], [], [], []
for a in A:
    al = a[..., 3] > 8
    ys, xs = np.nonzero(al)
    cx.append(xs.mean()); cy.append(ys.mean())
    bw.append(xs.max() - xs.min()); bh.append(ys.max() - ys.min())
cx, cy = np.array(cx), np.array(cy)
print('质心轨迹 x 范围 %.1fpx  y 范围 %.1fpx（渲染像素）' % (np.ptp(cx), np.ptp(cy)))
print('包围盒 宽 %d..%d  高 %d..%d' % (min(bw), max(bw), min(bh), max(bh)))
jb = [i for i in range(n - 1) if abs(bw[i + 1] - bw[i]) > 6 or abs(bh[i + 1] - bh[i]) > 6]
print('包围盒跳变帧:', jb or '无')

