# -*- coding: utf-8 -*-
"""仪玄 idle v5：
- 头发/布条中线改为「BFS 测地路径 + 平滑 + 按曲率自适应重采样」：弯处骨短而多，直处骨长而少
- 细分发丝 4~5 骨；整片大头发 2~3 骨
- 分叉发（如 hair_25/26）共用根部骨，只在分叉后建子骨
- 呆毛：骨多但速度/幅度与其他头发一致
- 手指加轻微开合
"""
import json, io, sys, math, os, zlib
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from example_paths import WORK as W, BASE, IMG
from mask import mask, area as layer_area
from hairpath import path, resample, diverge
OUT = os.path.join(W, 'yixuan_idle_v21.json')
d = json.loads(BASE.read_text(encoding='utf-8-sig'))
ORIG = {k: dict(v) for s in d['skins'][0]['attachments'].values() for k, v in s.items()}
DROP = {'R_eye_3', 'R_eye_2', 'L_eye_1'}          # 多余眉毛层
d['slots'] = [s for s in d['slots'] if s['name'] not in DROP]
for k in DROP: d['skins'][0]['attachments'].pop(k, None)
SLOTN = [s['name'] for s in d['slots']]
FPS, LF, P, TS = 30, 120, 60, 1.5              # 设计在 120 帧空间，输出 ×1.5：6s 循环，比上一版的 5s 再慢 20%

def sstep(a, b, x):
    if b == a: return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)

# ---------------------------------------------------------------- 眼睛
def curve_from(n):
    a = ORIG[n]
    al = np.asarray(Image.open(os.path.join(IMG, n + '.png')).convert('RGBA'))[..., 3] > 100
    L, T = a['x'] - a['width'] / 2, a['y'] + a['height'] / 2
    pts = []
    for c in range(0, al.shape[1], 2):
        ys = np.nonzero(al[:, c])[0]
        if len(ys) < 3: continue
        pts.append((L + c + 0.5, T - ys.max() - 0.5, T - ys.min() - 0.5))
    return pts
class Eye:
    def __init__(self, pts):
        self.xs = [p[0] for p in pts]; bot = [p[1] for p in pts]; top = [p[2] for p in pts]
        k = 5
        sm = lambda a: [sum(a[max(0, i - k):i + k + 1]) / len(a[max(0, i - k):i + k + 1]) for i in range(len(a))]
        self.bot, self.top = sm(bot), sm(top)
        self.omax = max(t - b for b, t in zip(self.bot, self.top))
        self.cx = sum(self.xs) / len(self.xs)
        self.mid = (max(self.top) + min(self.bot)) / 2
    def at(self, x):
        xs = self.xs
        if x <= xs[0]: i, f = 0, 0.0
        elif x >= xs[-1]: i, f = len(xs) - 2, 1.0
        else:
            i = max(j for j in range(len(xs) - 1) if xs[j] <= x); f = (x - xs[i]) / (xs[i + 1] - xs[i])
        b = self.bot[i] + (self.bot[i + 1] - self.bot[i]) * f
        t = self.top[i] + (self.top[i + 1] - self.top[i]) * f
        return b, t, max(0.0, t - b)
EYE = {'R': Eye(curve_from('R_eye_11')), 'L': Eye(curve_from('L_eye_6'))}
UPPER_TO, LOWER_TO, BONE_TRAVEL, ARC = 0.28, 0.06, 0.95, 0.20
EYE_UPPER = {'R_eye_6', 'R_eye_18', 'R_eye_1', 'R_eye_5', 'R_eye_4', 'R_eye_9',
             'L_eye_2', 'L_eye_7', 'L_eye_8', 'L_eye_13'}
EYE_LOWER = {'R_eye_7', 'L_eye_3'}
EYE_SQUASH = {'R_eye_11', 'R_eye_10', 'R_eye_8_1', 'R_eye_8_2', 'R_eye_8_3', 'L_eye_6', 'L_eye_5', 'L_eye_4'}
EYE_SPIKE = {'R_eye_16', 'R_eye_12', 'R_eye_13', 'R_eye_14', 'R_eye_15',
             'L_eye_9', 'L_eye_10', 'L_eye_11', 'L_eye_12'}

# ---------------------------------------------------------------- 关节坐标
BODY = [(440, 650), (560, 1250), (590, 1800), (430, 2330)]
NECK0, HEAD0, HEAD1 = (430, 2330), (335, 2580), (390, 3300)
HIP_L, KNEE_L, ANK_L, TOE_L = (650, 520), (530, -900), (100, -2420), (230, -3000)
HIP_R, KNEE_R, ANK_R, TOE_R = (200, 430), (410, -950), (440, -2430), (620, -3330)
SH_R, EL_R, WR_R, KN_R = (-60, 2120), (-190, 1330), (-610, 1520), (-860, 1480)
SH_L, EL_L, WR_L, KN_L = (820, 2280), (1360, 1660), (830, 2330), (575, 2545)
PERCH = (-810, 1590)
FACE_ROOT = (-380, 3150)
BIRD = {'body0': (-810, 1700), 'body1': (-790, 2650), 'head0': (-880, 2850), 'head1': (-900, 3050), 'crest1': (-880, 3260)}
COL = {'body': 'e5b94cff', 'arm': '4a8ae4ff', 'finger': '7fb2ffff', 'leg': '8a8a8aff', 'hair': 'd96cc8ff',
       'hairB': 'b04fa0ff', 'cloth': '5fc48aff', 'ik': 'ff3f3fff', 'facec': 'ff3cdcff', 'eyec': '00d8ffff',
       'ctrl': 'ffc400ff', 'bird': '9b6cffff', 'root': 'ffffffff'}

world = {'root': (0.0, 0.0, 0.0, 0.0, 1.0)}
out_bones = [{'name': 'root'}]
def add_bone(name, parent, start, end=None, col='body', icon=None, sc=1):
    px, py, pa, _, ps = world[parent]
    assert ps == 1, '缩放骨不能有子骨 ' + name
    assert name not in world, name
    sx, sy = start
    if end is None: wa, ln = 0.0, 0.0
    else: wa = math.atan2(end[1] - sy, end[0] - sx); ln = math.hypot(end[0] - sx, end[1] - sy)
    dx, dy = sx - px, sy - py
    c, s = math.cos(-pa), math.sin(-pa)
    world[name] = (sx, sy, wa, ln, sc)
    b = {'name': name, 'parent': parent, 'x': round(dx * c - dy * s, 2), 'y': round(dx * s + dy * c, 2),
         'rotation': round(math.degrees(wa - pa), 3), 'color': COL[col]}
    if ln: b['length'] = round(ln, 2)
    if sc != 1: b['scaleX'] = sc; b['scaleY'] = sc
    if icon: b['icon'] = icon
    out_bones.append(b)
def add_chain(prefix, parent, pts, col):
    names = []
    for i in range(len(pts) - 1):
        bn = '%s_%d' % (prefix, i + 1)
        add_bone(bn, parent if i == 0 else names[-1], pts[i], pts[i + 1], col)
        names.append(bn)
    return names

add_bone('char_root', 'root', (300, -3300), None, 'root', 'diamond')
add_bone('bird_root', 'root', PERCH, None, 'root', 'diamond')
add_bone('center', 'char_root', BODY[0], BODY[1])
add_bone('abdomen', 'center', BODY[1], BODY[2])
add_bone('chest', 'abdomen', BODY[2], BODY[3])
add_bone('neck', 'chest', NECK0, HEAD0)
add_bone('head', 'neck', HEAD0, HEAD1)
add_bone('face_root', 'head', FACE_ROOT, None, 'facec', 'diamond')
SEP = {}
for sd, e in EYE.items():
    top_y, bot_y = max(e.top) + 25, min(e.bot) - 25
    SEP[sd] = top_y - bot_y
    add_bone('eye_%s' % sd, 'face_root', (e.cx, e.mid), None, 'eyec', 'diamond', 3)
    add_bone('eye_%s_up' % sd, 'face_root', (e.cx, top_y), None, 'eyec', 'circle', 3)
    add_bone('eye_%s_down' % sd, 'face_root', (e.cx, bot_y), None, 'eyec', 'circle', 3)
# 头发总骨：功能骨，横放在画布顶部外面，发根权重全给它
HAIR_ROOT = 'hair_root'
add_bone(HAIR_ROOT, 'head', (1300, 3750), (2400, 3750), 'hair')
add_bone('shoulder_R', 'chest', (330, 2300), SH_R, 'arm')
add_bone('upper_arm_R', 'shoulder_R', SH_R, EL_R, 'arm')
add_bone('forearm_R', 'upper_arm_R', EL_R, WR_R, 'arm')
add_bone('hand_R', 'forearm_R', WR_R, KN_R, 'arm')
add_bone('bird_perch', 'hand_R', PERCH, None, 'ik', 'circle')
add_bone('shoulder_L', 'chest', (560, 2300), SH_L, 'arm')
add_bone('upper_arm_L', 'shoulder_L', SH_L, EL_L, 'arm')
add_bone('forearm_L', 'upper_arm_L', EL_L, WR_L, 'arm')
add_bone('hand_L', 'forearm_L', WR_L, KN_L, 'arm')
FINGER = {}
def finger(layer, ref, parent, nb=2):
    pts = path(layer, ref, 2)
    pts, _ = resample(pts, nb, bend_gain=1.5)
    pts[0] = ref
    names = add_chain('fg_' + layer, parent, pts, 'finger')
    FINGER[layer] = (names, pts)
finger('R_hand_5', (-860, 1525), 'hand_R')
finger('R_hand_3', (-850, 1400), 'hand_R')
add_bone('thumb_R', 'hand_R', (-700, 1470), (-790, 1440), 'finger')
for ly in ('L_hand_5', 'L_hand_4', 'L_hand_3', 'L_hand_2'):
    a = ORIG[ly]
    finger(ly, (a['x'] + a['width'] / 2 - 15, a['y'] + a['height'] / 2 - 25), 'hand_L')
add_bone('thigh_L', 'center', HIP_L, KNEE_L, 'leg')
add_bone('shin_L', 'thigh_L', KNEE_L, ANK_L, 'leg')
add_bone('thigh_R', 'center', HIP_R, KNEE_R, 'leg')
add_bone('shin_R', 'thigh_R', KNEE_R, ANK_R, 'leg')
add_bone('ik_foot_L', 'char_root', ANK_L, None, 'ik', 'circle')
add_bone('ik_foot_R', 'char_root', ANK_R, None, 'ik', 'circle')
add_bone('foot_L', 'ik_foot_L', ANK_L, TOE_L, 'leg')
add_bone('foot_R', 'ik_foot_R', ANK_R, TOE_R, 'leg')
add_bone('bird_body', 'bird_root', BIRD['body0'], BIRD['body1'], 'bird')
BLEG = {'L': {'layer': 'bird_7', 'hip': (-815, 2120), 'knee': (-708, 1840), 'ank': (-740, 1650), 'toe': (-880, 1612), 'cut': 1650},
        'R': {'layer': 'bird_5', 'hip': (-610, 2200), 'knee': (-548, 1840), 'ank': (-580, 1632), 'toe': (-690, 1572), 'cut': 1625}}
for sd, g in BLEG.items():
    add_bone('bird_thigh_%s' % sd, 'bird_body', g['hip'], g['knee'], 'bird')
    add_bone('bird_shin_%s' % sd, 'bird_thigh_%s' % sd, g['knee'], g['ank'], 'bird')
    add_bone('ik_bird_%s' % sd, 'hand_R', g['ank'], None, 'ik', 'circle')
    add_bone('bird_foot_%s' % sd, 'ik_bird_%s' % sd, g['ank'], g['toe'], 'bird')
add_bone('bird_neck', 'bird_body', BIRD['body1'], BIRD['head0'], 'bird')
add_bone('bird_head', 'bird_neck', BIRD['head0'], BIRD['head1'], 'bird')

def to_local(bone, wx, wy):
    bx, by, ba, _, sc = world[bone]
    dx, dy = wx - bx, wy - by
    c, s = math.cos(-ba), math.sin(-ba)
    return (dx * c - dy * s) / sc, (dx * s + dy * c) / sc
def nearest_bone(pt, bones):
    best = None
    for b in bones:
        x, y, a, ln, _ = world[b]
        ex, ey = x + math.cos(a) * ln, y + math.sin(a) * ln
        vx, vy = ex - x, ey - y
        t = max(0, min(1, ((pt[0] - x) * vx + (pt[1] - y) * vy) / (vx * vx + vy * vy or 1)))
        dd = math.hypot(pt[0] - x - vx * t, pt[1] - y - vy * t)
        if best is None or dd < best[0]: best = (dd, b)
    return best[1]

def chain_fn(pts, bones, radii, anchor=None):
    segs, s0 = [], 0.0
    for i in range(len(bones)):
        L = math.dist(pts[i], pts[i + 1]); segs.append((bones[i], s0, s0 + L, pts[i], pts[i + 1])); s0 += L
    joints = [segs[i][2] for i in range(len(segs) - 1)]
    names = list(bones); radii = list(radii)
    if anchor:
        L0 = segs[0][2]
        joints = [0.12 * L0] + joints; radii = [0.10 * L0] + radii; names = [anchor] + names
    def proj(x, y):
        best = None
        for b, a0, a1, p, q in segs:
            vx, vy = q[0] - p[0], q[1] - p[1]; L2 = vx * vx + vy * vy
            t = ((x - p[0]) * vx + (y - p[1]) * vy) / L2
            tc = max(0.0, min(1.0, t))
            dd = math.hypot(x - p[0] - vx * tc, y - p[1] - vy * tc)
            if best is None or dd < best[0]: best = (dd, a0 + t * (a1 - a0))
        return best[1]
    def f(x, y):
        s = proj(x, y)
        for j, (J, R) in enumerate(zip(joints, radii)):
            if J - R < s < J + R:
                t = sstep(J - R, J + R, s); return {names[j]: 1 - t, names[j + 1]: t}
        return {names[sum(1 for j in joints if s > j)]: 1.0}
    f.main = None
    return f
def jr(pts, frac=0.25):
    return [frac * min(math.dist(pts[i], pts[i + 1]), math.dist(pts[i + 1], pts[i + 2])) for i in range(len(pts) - 2)]

# ---------------------------------------------------------------- 头发
REF = (380, 3350)
SCALP = (380, 3050)
AHOGE = 'hair_11'
CLIP = ('hair_1', 'hair_2')
BACK_LIMIT = SLOTN.index('neck_yin')
CELL = 8
def cells(n):
    m, L, T, ds = mask(n, CELL)
    rr, cc = np.nonzero(m)
    return set(zip(((L + (cc + 0.5) * ds) // CELL).astype(int).tolist(), ((T - (rr + 0.5) * ds) // CELL).astype(int).tolist()))
hair_layers = [n for n in SLOTN if n.startswith('hair_')]
HINFO = {}
for n in hair_layers:
    ar = layer_area(n)
    r4 = path(n, REF, 3)
    L = 0.0
    if r4:
        L = sum(math.dist(r4[i], r4[i + 1]) for i in range(len(r4) - 1))
    HINFO[n] = {'area': ar, 'len': L, 'wid': ar / max(L, 1), 'root': r4[0] if r4 else REF,
                'cells': cells(n), 'back': SLOTN.index(n) < BACK_LIMIT}
HAIR_FN, HAIR_CHAINS, HAIR_LOG = {}, {}, []
from hairpath import near_dist
def fork_fn(raw, i0, host_fn, branch_fn):
    """分叉前用宿主发链的权重（根部同骨同动），分叉点附近平滑过渡到分叉子骨"""
    sub = raw[::2]
    acc = [0.0]
    for i in range(1, len(sub)): acc.append(acc[-1] + math.dist(sub[i - 1], sub[i]))
    sdiv = acc[min(len(sub) - 1, i0 // 2)]
    R = max(25.0, 0.08 * acc[-1])
    def f(x, y):
        best = None
        for i in range(len(sub) - 1):
            p, q = sub[i], sub[i + 1]
            vx, vy = q[0] - p[0], q[1] - p[1]; L2 = vx * vx + vy * vy or 1e-9
            t = max(0.0, min(1.0, ((x - p[0]) * vx + (y - p[1]) * vy) / L2))
            dd = math.hypot(x - p[0] - vx * t, y - p[1] - vy * t)
            if best is None or dd < best[0]: best = (dd, acc[i] + t * (acc[i + 1] - acc[i]))
        w = sstep(sdiv - R, sdiv + R, best[1])
        out = {}
        if w < 1:
            for b, v in host_fn(x, y).items(): out[b] = out.get(b, 0) + v * (1 - w)
        if w > 0:
            for b, v in branch_fn(x, y).items(): out[b] = out.get(b, 0) + v * w
        return out
    f.main = None
    return f
def n_bones(n, hi):
    if hi['wid'] >= 150:                                     # 一大片：只取主方向
        return max(2, min(3, round(hi['len'] / 450)))
    # v7：细分发丝至少 7 骨，长发丝 8~9 骨（弯处更密由 resample 的曲率加权保证）
    return 7 if hi['len'] < 700 else (8 if hi['len'] < 1000 else 9)
# ---------------------------------------------------------------- v10：大片头发 = 沿中轴的多组骨，分组点放在有发丝分出去的地方
from hairpath import sheet_tree, slice_by_s, arclen as hp_arclen
def proj_sd(poly, x, y):
    best = None; acc = 0.0
    for i in range(len(poly) - 1):
        p, q = poly[i], poly[i + 1]; vx, vy = q[0] - p[0], q[1] - p[1]
        L2 = vx * vx + vy * vy or 1e-9; Lg = math.sqrt(L2)
        t = max(0.0, min(1.0, ((x - p[0]) * vx + (y - p[1]) * vy) / L2))
        dd = math.hypot(x - p[0] - vx * t, y - p[1] - vy * t)
        if best is None or dd < best[1]: best = (acc + t * Lg, dd)
        acc += Lg
    return best
def point_at(poly, s):
    acc = 0.0
    for i in range(len(poly) - 1):
        Lg = math.dist(poly[i], poly[i + 1])
        if acc + Lg >= s:
            f = (s - acc) / (Lg or 1)
            return (poly[i][0] + (poly[i + 1][0] - poly[i][0]) * f, poly[i][1] + (poly[i + 1][1] - poly[i][1]) * f)
        acc += Lg
    return poly[-1]
def joint_index(pts, pt):
    s, _ = proj_sd(pts, *pt); acc = hp_arclen(pts)
    return min(range(1, len(pts)), key=lambda j: abs(acc[j] - s))
def joint_parent(host, pt):
    c = HAIR_CHAINS[host]
    if c['big']: return c['bones'][joint_index(c['pts'], pt) - 1]   # 挂在分组关节上
    return nearest_bone(pt, c['bones'])
SHEET_TREE, SHEET_ATTACH, SHEET_BR = {}, {}, {}
for n in hair_layers:
    if n in CLIP or HINFO[n]['wid'] < 150: continue
    SHEET_TREE[n] = sheet_tree(n, REF)
for S_, T_ in SHEET_TREE.items():
    hs = HINFO[S_]; lst = []
    for X in hair_layers:
        if X == S_ or X in CLIP: continue
        hx = HINFO[X]
        if hx['back'] != hs['back'] or hx['area'] >= hs['area'] / 1.8: continue
        rc = (int(hx['root'][0] // CELL), int(hx['root'][1] // CELL))
        if not ({(rc[0] + i, rc[1] + j) for i in range(-3, 4) for j in range(-3, 4)} & hs['cells']): continue
        lst.append((proj_sd(T_['main'], *hx['root'])[0], X))
    SHEET_ATTACH[S_] = lst
def build_sheet(n, parent, host, hi):
    T_ = SHEET_TREE[n]; main = T_['main']; Lm = hp_arclen(main)[-1]
    brs = []
    for b in T_['branches']:          # 只要顺着头发走向的支路，横向的边角不算
        p0 = point_at(main, b['s'])
        mv = (main[-1][0] - p0[0], main[-1][1] - p0[1]); bv = (b['pts'][-1][0] - b['pts'][0][0], b['pts'][-1][1] - b['pts'][0][1])
        cs = (mv[0] * bv[0] + mv[1] * bv[1]) / ((math.hypot(*mv) or 1) * (math.hypot(*bv) or 1))
        if cs > 0.5: brs.append(b)
        else: HAIR_LOG.append('%s: 忽略横向支路（cos %.2f）' % (n, cs))
    cuts = sorted(s for s in [s for s, _ in SHEET_ATTACH.get(n, [])] + [b['s'] for b in brs] if 0.12 * Lm < s < 0.88 * Lm)
    groups = []
    for s in cuts:
        if groups and s - groups[-1][-1] < 250: groups[-1].append(s)
        else: groups.append([s])
    groups.sort(key=lambda g: -len(g)); groups = groups[:3]
    B = sorted(sum(g) / len(g) for g in groups) or [Lm / 2]
    edges = [0.0] + B + [Lm]
    pts = []
    for s0, s1 in zip(edges[:-1], edges[1:]):
        nbg = max(3, min(6, round((s1 - s0) / 110)))
        seg, _ = resample(slice_by_s(main, s0, s1), nbg)
        pts += seg if not pts else seg[1:]
    col = 'hairB' if hi['back'] else 'hair'
    names = add_chain('h' + n[5:], parent, pts, col)
    fm = chain_fn(pts, names, jr(pts), parent)
    items = []
    for k, b in enumerate(brs):
        j = joint_index(pts, point_at(main, b['s']))
        bp = b['pts']; Lb = hp_arclen(bp)[-1]
        bpts, _ = resample(bp, max(3, min(6, round(Lb / 110))))
        bpts[0] = pts[j]
        bn = add_chain('h%sb%d' % (n[5:], k + 1), names[j - 1], bpts, col)
        items.append((bpts, chain_fn(bpts, bn, jr(bpts), names[j - 1]), proj_sd(pts, *pts[j])[0]))
        SHEET_BR['%s#b%d' % (n, k + 1)] = {'bones': bn, 'pts': bpts, 'raw': bp, 'parent': names[j - 1], 'host': n,
                                           'big': True, 'back': hi['back'], 'len': Lb, 'fork': True}
    def f(x, y):
        out = fm(x, y)
        if not items: return out
        sm, dm = proj_sd(pts, x, y)
        for bpts, fb, sd in items:
            db = proj_sd(bpts, x, y)[1]; R = 80.0
            wb = sstep(-R, R, dm - db) * sstep(sd - R, sd + R, sm)
            if wb <= 0: continue
            nw = {k_: v * (1 - wb) for k_, v in out.items()}
            for k_, v in fb(x, y).items(): nw[k_] = nw.get(k_, 0) + v * wb
            out = nw
        return out
    f.main = None
    HAIR_CHAINS[n] = {'bones': names, 'pts': pts, 'raw': main, 'parent': parent, 'host': host, 'big': True,
                      'back': hi['back'], 'len': Lm, 'fork': False}
    HAIR_FN[n] = ('mesh', f)
    HAIR_LOG.append('%s: 大片，主干 %d 骨分 %d 组（分组点 s=%s），支路 %d 条，挂 %s' % (
        n, len(names), len(B) + 1, [round(v) for v in B], len(brs), parent))
for n in sorted(hair_layers, key=lambda k: -HINFO[k]['area']):
    hi = HINFO[n]
    if n in CLIP: continue                                   # 发卡：硬物，后面单独挂
    raw = path(n, REF, 3)
    if raw is None or len(raw) < 4:
        HAIR_FN[n] = ('bone', 'head'); HAIR_LOG.append('%s: 太小，刚性挂 head' % n); continue
    big = hi['wid'] >= 150
    rc = (int(raw[0][0] // CELL), int(raw[0][1] // CELL))
    near = {(rc[0] + i, rc[1] + j) for i in range(-3, 4) for j in range(-3, 4)}
    host = None
    for m_ in HAIR_CHAINS:
        hm = HINFO[m_]
        if hm['back'] != hi['back'] or hm['area'] < 1.8 * hi['area']: continue
        if near & hm['cells'] and (host is None or hm['area'] < HINFO[host]['area']): host = m_
    if host:
        inside = len(hi['cells'] & HINFO[host]['cells']) / max(1, len(hi['cells']))
        if inside > 0.75 and hi['len'] < 0.7 * HINFO[host]['len']:
            HAIR_FN[n] = ('mesh', HAIR_FN[host][1])
            HAIR_LOG.append('%s: 覆盖层，共用 %s 的权重' % (n, host)); continue
    nb = n_bones(n, hi)
    # 分叉共用根：本层路径前段（从发根起连续）贴着某条已有细发链，之后才分开
    if not big and n != AHOGE:
        best = None
        for m_, c in HAIR_CHAINS.items():
            if c['big'] or c['back'] != hi['back'] or m_ == AHOGE: continue
            sh = 0
            for p in raw:
                if near_dist(p, c['raw'][::2]) < 30: sh += 1
                else: break
            if sh / len(raw) >= 0.10 and len(raw) - sh >= 8 and (best is None or sh > best[1]):
                # 头皮附近大家都挤在发际线上，不算分叉；共用 ≥50% 或分叉点已离开头皮才算
                if sh / len(raw) >= 0.5 or math.dist(raw[sh], SCALP) > 520:
                    best = (m_, sh)
        if best:
            fh, i0 = best
            parent = nearest_bone(raw[i0], HAIR_CHAINS[fh]['bones'])
            shared = HAIR_CHAINS[fh]['bones'].index(parent) + 1     # 根部共用的骨数
            nbf = max(3, nb - shared)                               # 共用 + 分叉 合计不少于 nb
            pts, _ = resample(raw[i0:], nbf)
            names = add_chain('h' + n[5:], parent, pts, 'hairB' if hi['back'] else 'hair')
            HAIR_CHAINS[n] = {'bones': names, 'pts': pts, 'raw': raw, 'parent': parent, 'host': fh,
                              'big': big, 'back': hi['back'], 'len': hi['len'], 'fork': True, 'shared': shared}
            HAIR_FN[n] = ('mesh', fork_fn(raw, i0, HAIR_FN[fh][1], chain_fn(pts, names, jr(pts, 0.3), parent)))
            HAIR_LOG.append('%s: 与 %s 分叉（前 %d%% 共用），共用根部骨，分叉后 %d 骨（挂 %s）'
                            % (n, fh, 100 * i0 // len(raw), nbf, parent))
            continue
    if math.dist(raw[0], SCALP) < 520:
        host = None
        if hi['back']:      # v9：发根虽靠头皮，但整条叠在某片后发上、走向一致 → 跟那片走（hair_24 脱离问题）
            dv = (raw[-1][0] - raw[0][0], raw[-1][1] - raw[0][1]); dn = math.hypot(*dv) or 1
            best_c = None
            for m_ in HAIR_CHAINS:
                hm = HINFO[m_]
                if not hm['back'] or hm['area'] < 1.8 * hi['area'] or not (near & hm['cells']): continue
                r2 = HAIR_CHAINS[m_]['raw']; hv = (r2[-1][0] - r2[0][0], r2[-1][1] - r2[0][1]); hn = math.hypot(*hv) or 1
                cs = (dv[0] * hv[0] + dv[1] * hv[1]) / (dn * hn)
                if cs > 0.85 and (best_c is None or cs > best_c[1]): best_c = (m_, cs)
            if best_c:
                host = best_c[0]; HAIR_LOG.append('%s: 叠在 %s 上且走向一致（cos %.2f），改挂它' % (n, host, best_c[1]))
    elif not host:
        cand = [b for m_, c in HAIR_CHAINS.items() if c['back'] == hi['back'] for b in c['bones']]
        if cand:
            pb = nearest_bone(raw[0], cand)
            host = next(m_ for m_, c in HAIR_CHAINS.items() if pb in c['bones'])
    if big:
        build_sheet(n, joint_parent(host, raw[0]) if host else HAIR_ROOT, host, hi); continue
    pts, _ = resample(raw, nb)
    parent = joint_parent(host, pts[0]) if host else HAIR_ROOT
    names = add_chain('h' + n[5:], parent, pts, 'hairB' if hi['back'] else 'hair')
    HAIR_CHAINS[n] = {'bones': names, 'pts': pts, 'raw': raw, 'parent': parent, 'host': host,
                      'big': big, 'back': hi['back'], 'len': hi['len'], 'fork': False}
    HAIR_FN[n] = ('mesh', chain_fn(pts, names, jr(pts), parent))
    HAIR_LOG.append('%s: %s %d 骨，挂 %s%s' % (n, '大片' if big else '发丝', nb, parent,
                                              '（宿主 %s）' % host if host else ''))
# 呆毛最后单独覆盖：路径按图走、骨多，但运动与其他头发同速
_A = path(AHOGE, REF, 3)
_ah, _ = resample(_A, 7, bend_gain=2.0)
for b in HAIR_CHAINS[AHOGE]['bones']:
    out_bones = [x for x in out_bones if x['name'] != b]
    world.pop(b, None)
HAIR_CHAINS.pop(AHOGE, None)
_names = add_chain('ahoge', HAIR_ROOT, _ah, 'hair')
HAIR_CHAINS[AHOGE] = {'bones': _names, 'pts': _ah, 'raw': _A, 'parent': HAIR_ROOT, 'host': None,
                      'big': False, 'back': False, 'len': sum(math.dist(_ah[i], _ah[i + 1]) for i in range(len(_ah) - 1)), 'fork': False}
HAIR_FN[AHOGE] = ('mesh', chain_fn(_ah, _names, jr(_ah, 0.3), HAIR_ROOT))
HAIR_LOG = [l for l in HAIR_LOG if not l.startswith(AHOGE)]
HAIR_LOG.append('%s: 呆毛 7 骨（按图走），运动与其他头发同速' % AHOGE)
# 发卡 hair_1（条形）+ hair_2（圆环）：刚性，一根骨，挂在它压着的那片刘海 hair_9 的骨上，不走网格
clip_parent = nearest_bone((449, 3067), HAIR_CHAINS['hair_9']['bones'])
add_bone('hairclip', clip_parent, (310, 3075), (600, 3030), 'ctrl')
for ly in CLIP: HAIR_FN[ly] = ('bone', 'hairclip')
HAIR_LOG.append('hair_1/hair_2: 发卡，刚性挂 hairclip（父 %s）' % clip_parent)
HAIR_CHAINS.update(SHEET_BR)       # 大片的支路链最后并入（只参与动画）
out_bones = [{'name': 'root'}] + [x for x in out_bones if x['name'] != 'root']

# ---------------------------------------------------------------- 衣服垂布
CLOTH = {}
def cloth(key, layer, ref, nb, parent, pts=None):
    if pts is None:
        raw = path(layer, ref, 3)
        pts, _ = resample(raw, nb)
    if parent not in world:
        cand = [b for c in CLOTH.values() for b in c['bones']] or [HAIR_ROOT]
        parent = nearest_bone(pts[0], cand)
    names = add_chain(key, parent, pts, 'cloth')
    CLOTH[key] = {'bones': names, 'pts': pts, 'parent': parent}
    return chain_fn(pts, names, jr(pts), parent)
CF = {}
CF['drapeL'] = cloth('drapeL', 'R_hand_9', (-119, 1850), 4, 'shoulder_R')
CF['drapeL_b'] = cloth('drapeL_b', 'R_hand_10', (-462, 820), 3, 'drapeL')
CF['drapeL_c'] = cloth('drapeL_c', 'R_hand_11', (-501, 800), 3, 'drapeL')
CF['tagL'] = cloth('tagL', None, None, 0, 'drapeL_c', pts=[(-581, -41), (-600, -260), (-595, -430), (-500, -650), (-400, -820)])
CF['cord'] = cloth('cord', 'R_hand_16', (135, 2230), 3, 'chest')
CF['drapeR'] = cloth('drapeR', 'L_hand_10', (1074, 1900), 4, 'upper_arm_L')
CF['drapeR_b'] = cloth('drapeR_b', 'L_hand_11', (1326, 1140), 3, 'drapeR')
CF['drapeR_c'] = cloth('drapeR_c', 'L_hand_12', (1340, 1130), 3, 'drapeR')
CF['tasR'] = cloth('tasR', None, None, 0, 'drapeR_c', pts=[(2121, 1046), (2300, 960), (2450, 860), (2470, 620)])
CF['beltT'] = cloth('beltT', 'body_12', (626, 1430), 2, 'abdomen')
BIRDC = {}
for key, par, pts in [('tail', 'bird_body', [(-680, 2000), (-480, 1650), (-260, 1280)]),
                      ('wingL', 'bird_body', [(-1000, 2650), (-1450, 2980), (-1950, 2450), (-2400, 1950)]),
                      ('wingR', 'bird_body', [(-600, 2700), (-200, 3150), (500, 3150), (1500, 3050)]),
                      ('crest', 'bird_head', [BIRD['head1'], BIRD['crest1']])]:
    names = add_chain(key, par, pts, 'bird'); BIRDC[key] = names
    CF[key] = chain_fn(pts, names, jr(pts), par)

BIDX = {b['name']: i for i, b in enumerate(out_bones)}
CF['body'] = chain_fn(BODY, ['center', 'abdomen', 'chest'], [180, 220])
CF['legL'] = chain_fn([HIP_L, KNEE_L, ANK_L, TOE_L], ['thigh_L', 'shin_L', 'foot_L'], [200, 110], 'center')
CF['legR'] = chain_fn([HIP_R, KNEE_R, ANK_R, TOE_R], ['thigh_R', 'shin_R', 'foot_R'], [200, 110], 'center')
CF['sleeveR'] = chain_fn([(60, 2550), SH_R, EL_R], ['shoulder_R', 'upper_arm_R'], [90])
CF['armR'] = chain_fn([EL_R, WR_R, KN_R], ['forearm_R', 'hand_R'], [60])
def bird_leg_fn(sd):
    g = BLEG[sd]
    up = chain_fn([g['hip'], g['knee'], g['ank']], ['bird_thigh_' + sd, 'bird_shin_' + sd], [70], 'bird_body')
    foot = 'bird_foot_' + sd
    def f(x, y):
        t = sstep(g['cut'] - 18, g['cut'] + 18, y)
        w = {k: v * t for k, v in up(x, y).items()}
        if t < 1: w[foot] = w.get(foot, 0) + 1 - t
        return w
    f.main = 'bird_shin_' + sd
    return f
CF['birdlegL'] = bird_leg_fn('L'); CF['birdlegR'] = bird_leg_fn('R')
CF['birdbody'] = chain_fn([BIRD['body0'], BIRD['body1'], BIRD['head0']], ['bird_body', 'bird_neck'], [90])
for ly, (names, pts) in FINGER.items():
    CF['fg_' + ly] = chain_fn(pts, names, jr(pts, 0.3), 'hand_R' if ly.startswith('R') else 'hand_L')

def eye_fn(side, kind):
    e, sep = EYE[side], SEP[side]
    ctl, up, dn = 'eye_%s' % side, 'eye_%s_up' % side, 'eye_%s_down' % side
    travel = BONE_TRAVEL * sep
    half = max(e.cx - e.xs[0], e.xs[-1] - e.cx)
    Dc = (1 - UPPER_TO) * e.omax
    lift = LOWER_TO * e.omax
    def disp(x):
        u = min(1.0, abs(x - e.cx) / half); return Dc * (1 - ARC * u * u)
    def line(x):
        b, t, _ = e.at(x); return t - disp(x)
    def f(x, y):
        if kind == 'upper': dy = max(-disp(x), (line(x) - 2) - y)
        elif kind == 'lower': dy = lift
        elif kind == 'spike': dy = (line(x) + 6) - y
        else: dy = (line(x) + 2) - y
        wu = min(0.99, max(0.0, -dy) / travel) + 0.002
        wd = min(0.99, max(0.0, dy) / travel) + 0.002
        return {ctl: max(0.0, 1 - wu - wd), up: wu, dn: wd}
    f.main = ctl
    return f

def route(n, x, y):
    if n in EYE_SPIKE: return ('mesh', eye_fn(n[0], 'spike'), 4)
    if n in EYE_UPPER: return ('mesh', eye_fn(n[0], 'upper'), 8)
    if n in EYE_LOWER: return ('mesh', eye_fn(n[0], 'lower'), 8)
    if n in EYE_SQUASH: return ('mesh', eye_fn(n[0], 'squash'), 8)
    if n in ('face', 'mouth', 'nose', 'L_ear', 'R_ear', 'neck_yin') or n.startswith('face_yin'): return ('bone', 'head')
    if n in HAIR_FN:
        r = HAIR_FN[n]
        return ('bone', r[1]) if r[0] == 'bone' else ('mesh', r[1], None)
    if n == 'neck': return ('bone', 'neck')
    if n == 'body_15': return ('mesh', CF['body'], 60)
    if n == 'body_12': return ('mesh', CF['beltT'], 30)
    if n in ('body_16', 'body_14', 'body_13', 'body_11', 'body_10'): return ('bone', 'abdomen')
    if n == 'body_1': return ('mesh', CF['sleeveR'], 60)
    if n.startswith('body_'): return ('bone', 'chest')
    if n in ('R_leg_1', 'R_leg_2'): return ('mesh', CF['legR'], 100)
    if n == 'L_leg': return ('mesh', CF['legL'], 100)
    if n in ('R_hand_8', 'R_hand_7'): return ('bone', 'upper_arm_R')
    if n == 'R_hand_6': return ('mesh', CF['armR'], 40)
    if n in ('R_hand_4', 'R_hand_2'): return ('bone', 'hand_R')
    if n == 'R_hand_1': return ('bone', 'thumb_R')
    if n in ('R_hand_5', 'R_hand_3'): return ('mesh', CF['fg_' + n], 16)
    if n == 'R_hand_16': return ('mesh', CF['cord'], 50)
    if n == 'R_hand_9': return ('mesh', CF['drapeL'], 70)
    if n == 'R_hand_10': return ('mesh', CF['drapeL_b'], 50)
    if n == 'R_hand_11': return ('mesh', CF['drapeL_c'], 40)
    if n in ('R_hand_12', 'R_hand_13', 'R_hand_14', 'R_hand_15'): return ('mesh', CF['tagL'], 30)
    if n == 'L_hand_9': return ('bone', 'chest')
    if n == 'L_hand_7': return ('bone', 'shoulder_L')
    if n == 'L_hand_8': return ('bone', 'upper_arm_L')
    if n == 'L_hand_6': return ('bone', 'forearm_L')
    if n == 'L_hand_1': return ('bone', 'hand_L')
    if n in ('L_hand_2', 'L_hand_3', 'L_hand_4', 'L_hand_5'): return ('mesh', CF['fg_' + n], 12)
    if n == 'L_hand_10': return ('mesh', CF['drapeR'], 70)
    if n == 'L_hand_11': return ('mesh', CF['drapeR_b'], 50)
    if n == 'L_hand_12': return ('mesh', CF['drapeR_c'], 50)
    if n in ('L_hand_13', 'L_hand_14', 'L_hand_15', 'L_hand_16', 'L_hand_17'): return ('mesh', CF['tasR'], 25)
    if n == 'bird_7': return ('mesh', CF['birdlegL'], 25)
    if n == 'bird_5': return ('mesh', CF['birdlegR'], 25)
    if n == 'bird_6': return ('mesh', CF['birdbody'], 50)
    if n in ('bird_1', 'bird_3', 'bird_4'): return ('bone', 'bird_head')
    if n == 'bird_2': return ('mesh', CF['crest'], 30)
    if n in ('bird_8', 'bird_9', 'bird_10', 'bird_23', 'bird_24'): return ('mesh', CF['tail'], 50)
    if n == 'bird_11': return ('bone', 'bird_body')
    if n in ('bird_17', 'bird_18', 'bird_19', 'bird_20', 'bird_21', 'bird_22'): return ('mesh', CF['wingL'], None)
    if n in ('bird_12', 'bird_13', 'bird_14', 'bird_15', 'bird_16'): return ('mesh', CF['wingR'], None)
    raise SystemExit('未分配图层 ' + n)

def make_mesh(a, wfun, step):
    w, h = a['width'], a['height']
    cols = max(2, min(60, int(round(w / step)))); rows = max(2, min(60, int(round(h / step))))
    grid = [(i, j) for j in range(rows + 1) for i in range(cols + 1)]
    border = ([(i, 0) for i in range(cols + 1)] + [(cols, j) for j in range(1, rows + 1)] +
              [(i, rows) for i in range(cols - 1, -1, -1)] + [(0, j) for j in range(rows - 1, 0, -1)])
    bset = set(border)
    order_ = border + [g for g in grid if g not in bset]
    idx = {g: k for k, g in enumerate(order_)}
    uvs, verts = [], []
    for (i, j) in order_:
        u, v = i / cols, j / rows
        wx = a['x'] + (u - 0.5) * w; wy = a['y'] + (0.5 - v) * h
        uvs += [round(u, 5), round(v, 5)]
        ws = {b: x for b, x in wfun(wx, wy).items() if x > 0.0005}
        tot = sum(ws.values())
        verts.append(len(ws))
        for b, x in sorted(ws.items(), key=lambda kv: BIDX[kv[0]]):
            lx, ly = to_local(b, wx, wy)
            verts += [BIDX[b], round(lx, 3), round(ly, 3), round(x / tot, 5)]
    tris = []
    for j in range(rows):
        for i in range(cols):
            a0, a1, a2, a3 = idx[(i, j)], idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]
            tris += [a0, a1, a2, a0, a2, a3]
    nb = len(border)
    edges = []
    for k in range(nb): edges += [k * 2, ((k + 1) % nb) * 2]
    return {'type': 'mesh', 'uvs': uvs, 'triangles': tris, 'vertices': verts, 'hull': nb, 'edges': edges,
            'width': w, 'height': h}

att = d['skins'][0]['attachments']
nmesh = 0
for s in d['slots']:
    n = s['name']; a = ORIG[s['attachment']]
    r = route(n, a['x'], a['y'])
    if r[0] == 'mesh':
        fn, step = r[1], r[2] or (max(12, max(a['width'], a['height']) / 30) if n.startswith('hair_') else max(20, max(a['width'], a['height']) / 16))
        att[n][s['attachment']] = make_mesh(a, fn, step); nmesh += 1
        main = getattr(fn, 'main', None)
        s['bone'] = main or max(fn(a['x'], a['y']).items(), key=lambda kv: kv[1])[0]
    else:
        b = r[1]; s['bone'] = b
        lx, ly = to_local(b, a['x'], a['y'])
        att[n][s['attachment']] = {'x': round(lx, 3), 'y': round(ly, 3), 'rotation': round(-math.degrees(world[b][2]), 4),
                                   'width': a['width'], 'height': a['height']}

def bend_positive(hip, knee, ank):
    a1 = math.atan2(knee[1] - hip[1], knee[0] - hip[0]); a2 = math.atan2(ank[1] - knee[1], ank[0] - knee[0])
    r = math.degrees((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
    return r > 0, r
bpL, rL = bend_positive(HIP_L, KNEE_L, ANK_L)
bpR, rR = bend_positive(HIP_R, KNEE_R, ANK_R)
bpBL, rBL = bend_positive(BLEG['L']['hip'], BLEG['L']['knee'], BLEG['L']['ank'])
bpBR, rBR = bend_positive(BLEG['R']['hip'], BLEG['R']['knee'], BLEG['R']['ank'])
d['constraints'] = [
    {'type': 'transform', 'name': 'bird_follow', 'source': 'bird_perch', 'bones': ['bird_root'],
     'properties': {'x': {'offset': 0, 'to': {'x': {'scale': 1}}}, 'y': {'offset': 0, 'to': {'y': {'scale': 1}}}},
     'mixX': 1, 'mixY': 1},
    {'type': 'ik', 'name': 'ik_bird_L', 'bones': ['bird_thigh_L', 'bird_shin_L'], 'target': 'ik_bird_L', 'bendPositive': bpBL, 'stretch': True, 'mix': 1},
    {'type': 'ik', 'name': 'ik_bird_R', 'bones': ['bird_thigh_R', 'bird_shin_R'], 'target': 'ik_bird_R', 'bendPositive': bpBR, 'stretch': True, 'mix': 1},
    {'type': 'ik', 'name': 'ik_leg_L', 'bones': ['thigh_L', 'shin_L'], 'target': 'ik_foot_L', 'bendPositive': bpL, 'stretch': True, 'mix': 0.7},
    {'type': 'ik', 'name': 'ik_leg_R', 'bones': ['thigh_R', 'shin_R'], 'target': 'ik_foot_R', 'bendPositive': bpR, 'stretch': True, 'mix': 0.7},
]

# ---------------------------------------------------------------- 动画
def fr(f): return round(f * TS / FPS, 6)
def hermite(keys):
    out = []
    for i, (t, v, m) in enumerate(keys):
        k = {'time': fr(t), 'value': round(v, 4)}
        if i + 1 < len(keys):
            t1, v1, m1 = keys[i + 1]; dt = t1 - t
            k['curve'] = [round(fr(t + dt / 3), 5), round(v + m * dt / 3, 4), round(fr(t1 - dt / 3), 5), round(v1 - m1 * dt / 3, 4)]
        out.append(k)
    out[0].pop('time')
    return out
def wave(lo, hi, peak, per=P):
    mid, amp = (hi + lo) / 2, (hi - lo) / 2
    w = 2 * math.pi / per
    val = lambda t: mid + amp * math.cos(w * (t - peak))
    slope = lambda t: -amp * w * math.sin(w * (t - peak))
    ts, k = set(), math.floor(-peak / (per / 2)) - 1
    while True:
        t = peak + k * per / 2
        if t > LF + 1e-9: break
        if 1e-9 < t < LF - 1e-9: ts.add(round(t, 4))
        k += 1
    return hermite([(0, val(0), slope(0))] + [(t, val(t), 0.0) for t in sorted(ts)] + [(LF, val(LF), slope(LF))])
def blink(f0, closed, open_v):
    t0 = f0 * TS / FPS; t1, t2, t3 = t0 + 3 / FPS, t0 + 4 / FPS, t0 + 8 / FPS
    r = lambda v: round(v, 5)
    return [{'time': 0, 'value': open_v},
            {'time': r(t0), 'value': open_v, 'curve': [r(t0 + 0.4 * (t1 - t0)), open_v, r(t1 - 0.05 * (t1 - t0)), closed]},
            {'time': r(t1), 'value': closed},
            {'time': r(t2), 'value': closed, 'curve': [r(t2 + 0.1 * (t3 - t2)), closed, r(t3 - 0.5 * (t3 - t2)), open_v]},
            {'time': r(t3), 'value': open_v}]
A = {}
def put(b, prop, keys): A.setdefault(b, {})[prop] = keys
def rot(b, lo, hi, peak, per=P): put(b, 'rotate', wave(lo, hi, peak, per))
def chain_rot(bones, amps, peak0, lag=4, per=P, sign=1):
    for i, (b, a) in enumerate(zip(bones, amps)): rot(b, -a * sign, a * sign, peak0 + i * lag, per)

put('center', 'translatey', wave(-40, 0, 0))
put('center', 'translatex', wave(-6, 6, 15))
rot('abdomen', -0.5, 0.5, 18)
rot('chest', -0.7, 0.7, 21)
put('chest', 'scalex', wave(1.0, 1.01, 3))
rot('neck', -0.4, 0.4, 24)
rot('head', -0.6, 0.6, 27)
rot('shoulder_R', 0.8, -0.8, 3); rot('shoulder_L', -0.8, 0.8, 3)
rot('upper_arm_R', -0.6, 0.6, 6); rot('forearm_R', -0.7, 0.7, 9); rot('hand_R', -0.9, 0.9, 12)
# 手指：轻微开合（相邻指错帧，指尖比指根多）
for ly, (names, _) in FINGER.items():
    ph = 0 if ly.startswith('R') else 3
    if ly.startswith('R'):
        chain_rot(names, [1.5, 2.2], 18 + ph, lag=3)      # 托鸟的手：小幅张合，鸟会跟着轻动
    else:
        chain_rot(names, [1.2, 1.8], 20 + ph, lag=3)      # 托下巴的手：指节微动
rot('thumb_R', -2.2, 2.2, 18)
# 衣服
chain_rot(CLOTH['cord']['bones'], [1.5, 2.5, 3.5], 20, lag=5)
chain_rot(CLOTH['drapeL']['bones'], [0.6, 1.0, 1.4, 1.8], 20, lag=5)
chain_rot(CLOTH['drapeL_b']['bones'], [1.0, 1.6, 2.2], 36, lag=5)
chain_rot(CLOTH['drapeL_c']['bones'], [1.0, 1.6, 2.2], 38, lag=5)
chain_rot(CLOTH['tagL']['bones'], [2.0, 3.0, 4.0, 5.0], 44, lag=5)
chain_rot(CLOTH['drapeR']['bones'], [0.8, 1.2, 1.6, 2.0], 22, lag=5)
chain_rot(CLOTH['drapeR_b']['bones'], [1.2, 1.8, 2.4], 40, lag=5)
chain_rot(CLOTH['drapeR_c']['bones'], [1.2, 1.8, 2.4], 42, lag=5)
chain_rot(CLOTH['tasR']['bones'], [3.0, 4.5, 6.0], 48, lag=5)
chain_rot(CLOTH['beltT']['bones'], [3.0, 4.5], 26, lag=5)

def root_of(n):
    h = n; hops = 0
    while HAIR_CHAINS[h].get('fork') and hops < 10: h = HAIR_CHAINS[h]['host']; hops += 1
    return h
def is_bang(n):
    c = HAIR_CHAINS[n]
    return (not c['back']) and c['raw'][0][1] > 2700 and c['raw'][-1][1] > 2400
bangs = sorted([n for n in HAIR_CHAINS if is_bang(n) and not HAIR_CHAINS[n].get('fork')],
               key=lambda n: HAIR_CHAINS[n]['raw'][0][0])
BANGSET = set(bangs)
OFF = {}
for k, n in enumerate(bangs): OFF[n] = k * 2
rest_h = sorted([n for n in HAIR_CHAINS if n not in OFF and not HAIR_CHAINS[n].get('fork')],
                key=lambda k: int(k[5:].split('#')[0]))
base_rest = (max(OFF.values()) + 8) if OFF else 0
for k, n in enumerate(rest_h): OFF[n] = base_rest + 8 * k
for n, c in HAIR_CHAINS.items():
    if c.get('fork'): OFF[n] = OFF[root_of(n)]
# ---------------------------------------------------------------- 头发：纯手 K（不用 AutoSway）
# 做法：每根骨独立一条正弦，幅度从根到梢递增，逐节错帧形成从根到梢的波；不发散、不累加放大。
# 每束的梢部位移按"占发束长度的百分比"反推每骨摆角，这样长短发束在屏幕上的观感一致。
HK = {'tip_pct_back': 0.13, 'tip_pct_bang': 0.10, 'tip_min': 40.0, 'tip_max': 200.0,
      'lag_cycle_back': 0.22, 'lag_cycle_bang': 0.18, 'lag_cycle_sheet': 0.26,
      'lag_extra': 2.0,
      'amp_scale': 1.3,            # v20：整体幅度 +30%
      'tip_min_back': 70.0,        # 后发细链的梢部位移下限
      'bang_shift': (0.0, 10.0),   # v21：刘海整体节奏收到 0~10 帧
      'bang_amp': 0.7,             # v21：前发幅度削弱 30%
      'back_shift': (20.0, 60.0),  # 后发铺在 20~60 帧
      'branch_step': 2}
# v18 整体节奏错帧（只平移整条链的峰值时刻，不改曲线形状）：
# - 刘海：一根根挨得近，每 4 束才错 1 帧，整块节奏一致，不至于露出一块缺口
# - 后发：和刘海是两个区域，整体错开 8 帧，区内每 3 束再错 1 帧
# - 后发分支：在它底下的根链基础上再错 1~2 帧（跟随父级，不会上下反相）
def base_chain(n):
    h = n
    for _ in range(10):
        c = HAIR_CHAINS[h]
        if c.get('fork'): h = c['host']; continue
        if c.get('host') and HAIR_CHAINS[c['host']].get('big'): h = c['host']; continue
        break
    return h
SHIFT = {}
_BANG_BASES = sorted([x for x in HAIR_CHAINS if base_chain(x) == x and root_of(x) in BANGSET],
                     key=lambda x: HAIR_CHAINS[x]['raw'][0][0])
_BACK_BASES = sorted([x for x in HAIR_CHAINS if base_chain(x) == x and root_of(x) not in BANGSET],
                     key=lambda x: HAIR_CHAINS[x]['raw'][0][0])
def _spread(lst, lo, hi):
    m = len(lst)
    for _i, _x in enumerate(lst):
        SHIFT[_x] = lo if m <= 1 else lo + (hi - lo) * _i / (m - 1)
_spread(_BANG_BASES, *HK['bang_shift'])
_spread(_BACK_BASES, *HK['back_shift'])
PARENT2CHAIN = {}
for _cn, _c0 in HAIR_CHAINS.items():
    for _b0 in _c0['bones']: PARENT2CHAIN[_b0] = _cn
SHIFT_ALL = {}
for _n in HAIR_CHAINS:
    _b = base_chain(_n)
    if _b == _n:
        SHIFT_ALL[_n] = SHIFT[_b]
# 分支：同一根链下的分支按顺序递增错帧（分支1 +2、分支2 +4…），不再随机，避免几根分支节奏撞在一起
# 同一父链下的分支依次递增：分支1 +2、分支2 +4、分支3 +6…（按发根位置排序），不随机、不撞车
_CHILD = {}
for _n in HAIR_CHAINS:
    if base_chain(_n) == _n:
        continue
    _pb = HAIR_CHAINS[_n]['parent']
    _pn = PARENT2CHAIN.get(_pb, base_chain(_n))
    _CHILD.setdefault(_pn, []).append(_n)
for _pn, _lst in _CHILD.items():
    _lst.sort(key=lambda x: HAIR_CHAINS[x]['raw'][0][0])          # 按发根从左到右
    _base_shift = SHIFT_ALL.get(_pn, SHIFT.get(base_chain(_pn), 0))
    for _i, _n in enumerate(_lst):
        SHIFT_ALL[_n] = min(_base_shift + HK['branch_step'] * (_i + 1),
                            (HK['bang_shift'] if root_of(_n) in BANGSET else HK['back_shift'])[1])

def hk_frames(n, c):
    """返回 (每骨幅度列表, 峰值帧列表, 梢部预计位移px)"""
    N = len(c['bones'])
    p = c['pts']; lens = [math.dist(p[i], p[i + 1]) for i in range(N)]
    w = [1.0 + 1.1 * i / max(1, N - 1) for i in range(N)]          # 根小梢大
    # 梢部位移 ≈ Σ a_i(rad) × 剩余长度
    coef = sum(w[i] * sum(lens[i:]) for i in range(N))
    is_bang = root_of(n) in BANGSET
    tgt = (HK['tip_pct_bang'] if is_bang else HK['tip_pct_back']) * c['len']
    tgt = max(HK['tip_min'], min(HK['tip_max'], tgt))
    a0 = tgt / max(1.0, coef)
    # 先按长度和整体系数估算，再对后发细链设置可见位移的下限。
    tip_now = tgt * HK['amp_scale']
    if not is_bang and not c['big']:
        tip_now = max(tip_now, HK['tip_min_back'])
    tip_now = min(tip_now, HK['tip_max'])
    tip_now = max(tip_now, HK['tip_min'])
    a0 = tip_now / max(1.0, coef)
    amps = [math.degrees(a0 * wi) for wi in w]
    if is_bang: amps = [a * HK['bang_amp'] for a in amps]
    lc = HK['lag_cycle_sheet'] if c['big'] else (HK['lag_cycle_bang'] if is_bang else HK['lag_cycle_back'])
    tot = lc * P + HK['lag_extra'] / TS                                # 骨间错帧：每循环再加 2 帧（更软）
    peak0 = 26 + SHIFT_ALL[n] / TS
    peaks = [peak0 + (tot * i / max(1, N - 1)) for i in range(N)]
    return amps, peaks, tgt
HK_LOG = []
for n in sorted(HAIR_CHAINS, key=lambda k: OFF.get(k, 0)):
    c = HAIR_CHAINS[n]
    amps, peaks, tgt = hk_frames(n, c)
    if c['host']: amps = [a * 0.9 for a in amps]                  # 挂在别的发束上的稍收一点
    for i, b in enumerate(c['bones']):
        rot(b, -amps[i], amps[i], peaks[i])
    HK_LOG.append('%s %s 骨%d 节奏+%.1f帧 单骨%.1f~%.1f° 错帧%.1f~%.1f' % (
        n, '刘海' if root_of(n) in BANGSET else '后发', len(c['bones']), SHIFT_ALL[n],
        amps[0], amps[-1], peaks[0], peaks[-1]))
# 飘带 / 衣服：同样手 K，轻的错帧拉开
chain_rot(CLOTH['cord']['bones'], [1.5, 2.5, 3.5], 20, lag=5)
chain_rot(CLOTH['drapeL']['bones'], [0.8, 1.2, 1.6, 2.0], 20, lag=5)
chain_rot(CLOTH['drapeL_b']['bones'], [1.2, 1.8, 2.4], 36, lag=5)
chain_rot(CLOTH['drapeL_c']['bones'], [1.2, 1.8, 2.4], 38, lag=5)
chain_rot(CLOTH['tagL']['bones'], [2.5, 3.5, 4.5, 5.5], 44, lag=5)
chain_rot(CLOTH['drapeR']['bones'], [1.0, 1.4, 1.8, 2.2], 22, lag=5)
chain_rot(CLOTH['drapeR_b']['bones'], [1.4, 2.0, 2.6], 40, lag=5)
chain_rot(CLOTH['drapeR_c']['bones'], [1.4, 2.0, 2.6], 42, lag=5)
chain_rot(CLOTH['tasR']['bones'], [3.0, 4.5, 6.0], 48, lag=5)
chain_rot(CLOTH['beltT']['bones'], [3.0, 4.5], 26, lag=5)
BF = 70
for sd in EYE:
    put('eye_%s_up' % sd, 'translatey', blink(BF, -BONE_TRAVEL * SEP[sd], 0))
    put('eye_%s_down' % sd, 'translatey', blink(BF, BONE_TRAVEL * SEP[sd], 0))
put('bird_body', 'translatey', wave(-22, 0, 8))
rot('bird_body', -0.8, 0.8, 20)
rot('bird_neck', -1.2, 1.2, 14)
rot('bird_head', -2.5, 2.5, 40, per=120)
chain_rot(BIRDC['crest'], [4.0], 48, per=120)
chain_rot(BIRDC['tail'], [1.5, 2.5], 24, lag=4)
chain_rot(BIRDC['wingL'], [2.0, 2.5, 3.0], 0, lag=6, per=120, sign=-1)
chain_rot(BIRDC['wingR'], [1.2, 1.6, 2.0], 0, lag=6, per=120)

d['bones'] = out_bones
d['animations'] = {'idle': {'bones': A}}
d['skeleton']['images'] = './images/'
d['skeleton'].pop('hash', None)
open(OUT, 'w', encoding='utf-8').write(json.dumps(d, ensure_ascii=False))
json.dump({k: v[:4] for k, v in world.items()}, open(os.path.join(W, 'bones_world_v21.json'), 'w'))
open(os.path.join(W, 'hair_log_v21.txt'), 'w', encoding='utf-8').write('\n'.join(HAIR_LOG))
open(os.path.join(W, 'handoK_log_v21.txt'), 'w', encoding='utf-8').write('\n'.join(HK_LOG))
print('bones', len(out_bones), 'slots', len(d['slots']), 'meshes', nmesh, 'animated', len(A))
print('头发链', len(HAIR_CHAINS), '| 呆毛骨数', len(HAIR_CHAINS[AHOGE]['bones']))
print('膝盖预弯 L %.1f bend=%s R %.1f bend=%s | 鸟腿 L %.1f R %.1f' % (rL, bpL, rR, bpR, rBL, rBR))
