# -*- coding: utf-8 -*-
"""千夏案例的完整构建脚本（示例）。换角色时当作模板：改骨骼坐标/图层名规则，保留下面这些函数。

需要的输入：
  <work>/base.json   由已导入分层的 .spine 工程导出，保留槽位和绘制顺序。
  <work>/eye_curves.json  左右眼上下沿采样，格式 {"L": [[x, bottom, top], ...], "R": [...]}。
  工作目录中的 images/，或由 SPINE_IMAGES 指定的切图目录。

通过 SPINE_WORK / SPINE_IMAGES 或本地 config.json 指定输入。默认按包含 base.json 的当前目录查找，未指定贴图位置时读取工作目录下的 images/。
复用函数：chain_fn（链投影权重）、dist_weights、make_mesh（规则网格+权重）、eye_fn（眨眼权重）、
          facew/with_face（转面权重场）、wave/blink/hermite（循环曲线）、bend_positive（IK 预弯方向）。
"""
import json, io, sys, math, re, os
from collections import Counter
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine_config

W, IMG = spine_config.example_paths(os.path.join(spine_config.SKILL_DIR, 'work'))
OUT = os.path.join(W, 'qianxia_idle_v10.json')
BASE = os.path.join(W, 'base.json')
if not os.path.isfile(BASE):
    raise SystemExit('[config] 工作目录缺少 base.json。请先从分层工程导出骨架 JSON。')
if not os.path.isdir(IMG):
    raise SystemExit('[config] 找不到 images 目录，请在 config.json 填 "images" 或设环境变量 SPINE_IMAGES。')
d = json.loads(open(BASE, 'rb').read().decode('utf-8'))
ORIG = {k: dict(v) for s in d['skins'][0]['attachments'].values() for k, v in s.items()}

FPS, LF, P = 30, 120, 60

def sstep(a, b, x):
    if b == a: return 1.0 if x >= b else 0.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)

# ---------------------------------------------------------------- 眼睛开口曲线
EC = json.load(open(os.path.join(W, 'eye_curves.json')))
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
        fade = sstep(xs[0] - 16, xs[0] + 8, x) * (1 - sstep(xs[-1] - 8, xs[-1] + 16, x))
        return b, t, max(0.0, t - b) * fade
EYE = {'R': Eye(EC['R']), 'L': Eye(EC['L'])}
UPPER_TO, LOWER_TO = 0.28, 0.06      # 上眼皮合到 28%（留 72% 行程，闭合线高于下眼睑），下眼皮抬 6%
BONE_TRAVEL = 0.95                    # up/down 骨骼行程（占两骨间距的比例）

# ---- 闭眼位移曲线：D(x)=上睫毛主体下沿 - 下眼睑线，按列整体平移（同一列不拉伸）
EYE_PARTS = {
    'R': {'main': 'QX_eyelashes_R2',
          'upper': ['QX_eyelid_R3', 'QX_eyelid_R1', 'QX_eyelashes_R2', 'QX_eyelashes_R1'],
          'lower': ['QX_eyelid_R2', 'QX_eyelashes_R711', 'QX_eyelashes_R7', 'QX_eyelashes_R6',
                    'QX_eyelashes_R5', 'QX_eyelashes_R4', 'QX_eyelashes_R3']},
    'L': {'main': 'QX_eyelashes_L1',
          'upper': ['QX_eyelashes_L2', 'QX_eyelashes_L5', 'QX_eyelashes_L1', 'QX_eyelash_L1'],
          'lower': ['QX_eyelid_L', 'QX_eyelashes_L8', 'QX_eyelashes_L7', 'QX_eyelashes_L6',
                    'QX_eyelashes_L4', 'QX_eyelashes_L3']},
}
UPPER_SET = {n for v in EYE_PARTS.values() for n in v['upper']}
LOWER_SET = {n for v in EYE_PARTS.values() for n in v['lower']}
# 刺状小睫毛：闭眼时收进闭眼线，藏到上睫毛下面
SPIKE_SET = {'QX_eyelashes_R7', 'QX_eyelashes_R6', 'QX_eyelashes_R5', 'QX_eyelashes_R4', 'QX_eyelashes_R3',
             'QX_eyelashes_L7', 'QX_eyelashes_L6', 'QX_eyelashes_L4', 'QX_eyelashes_L3', 'QX_eyelashes_L5'}
UPPER_SET -= SPIKE_SET; LOWER_SET -= SPIKE_SET
ARC = 0.20          # 上睫毛整体下移，两端少走 20% → 闭眼是保留弧度的一条线

def _alpha(n):
    a = ORIG[n]
    al = np.asarray(Image.open(os.path.join(IMG, n + '.png')).convert('RGBA'))[..., 3]
    ys, xs = np.nonzero(al > 100)
    return a['x'] - a['width'] / 2 + xs + 0.5, a['y'] + a['height'] / 2 - ys - 0.5

class Close:
    def __init__(self, side):
        e, p = EYE[side], EYE_PARTS[side]
        allx = np.concatenate([_alpha(n)[0] for n in p['upper'] + p['lower']])
        cx = np.arange(np.floor(allx.min()) - 10, np.ceil(allx.max()) + 11, 2.0)
        idx = lambda px: np.clip(((px - cx[0]) / 2).astype(int), 0, len(cx) - 1)
        U = np.full(len(cx), np.inf); R = np.full(len(cx), -np.inf)
        mx, my = _alpha(p['main']); np.minimum.at(U, idx(mx), my)
        for n in p['lower']:
            px, py = _alpha(n); np.maximum.at(R, idx(px), py)
        U[np.isinf(U)] = np.nan; R[np.isinf(R)] = np.nan
        bot = np.interp(cx, e.xs, e.bot, left=np.nan, right=np.nan)
        R = np.where(np.isnan(R), bot, R)
        k = np.nonzero(~np.isnan(R))[0]; i0, i1 = k[0], k[-1]; m = min(10, len(k) - 1)
        s0 = (R[k[m]] - R[i0]) / (cx[k[m]] - cx[i0]); s1 = (R[i1] - R[k[-1 - m]]) / (cx[i1] - cx[k[-1 - m]])
        R[:i0] = R[i0] + s0 * (cx[:i0] - cx[i0]); R[i1 + 1:] = R[i1] + s1 * (cx[i1 + 1:] - cx[i1])
        D = U - R
        kk = np.nonzero(~np.isnan(D))[0]
        D[:kk[0]] = D[kk[0]]; D[kk[-1] + 1:] = D[kk[-1]]
        D = np.interp(cx, cx[~np.isnan(D)], D[~np.isnan(D)])
        ker = np.ones(31) / 31
        sm = lambda a: np.convolve(np.pad(a, 15, mode='edge'), ker, 'valid')
        D, R = sm(np.clip(D, 0, None)), sm(R)
        D = np.maximum(D, 0.45 * D.max())
        self.cx, self.D, self.R = cx, D, R
    def at(self, x):
        return float(np.interp(x, self.cx, self.R)), float(np.interp(x, self.cx, self.D))
CLOSE = {'R': Close('R'), 'L': Close('L')}

# ---------------------------------------------------------------- 骨骼
HIP_R, KNEE_R, ANK_R, TOE_R = (-330, 320), (-260, -1600), (-545, -3380), (-230, -3780)
HIP_L, KNEE_L, ANK_L, TOE_L = (440, 320), (590, -1650), (1050, -2980), (820, -3470)
KNOT = (20, 950)
BODY = [(80, 480), (120, 850), (210, 1550), (240, 2200)]
FACE_ROOT = (-620, 3000)             # 头外侧
COL = {'body': 'e5b94cff', 'arm': '4a8ae4ff', 'leg': '8a8a8aff', 'hair': 'd96cc8ff', 'face': 'f2f2f2ff',
       'cloth': '5fc48aff', 'acc': 'f08a4bff', 'ik': 'ff3f3fff',
       'facec': 'ff3cdcff', 'eyec': '00d8ffff', 'ctrl': 'ffc400ff'}
eR, eL = EYE['R'], EYE['L']
SEP = {}
EYE_BONES = []
for sd, e in EYE.items():
    top_y, bot_y = max(e.top) + 30, min(e.bot) - 30
    SEP[sd] = top_y - bot_y
    EYE_BONES += [('eye_%s' % sd, 'face_root', (e.cx, e.mid), None, 'eyec', 'diamond', 3),
                  ('eye_%s_up' % sd, 'face_root', (e.cx, top_y), None, 'eyec', 'circle', 3),
                  ('eye_%s_down' % sd, 'face_root', (e.cx, bot_y), None, 'eyec', 'circle', 3)]

BONES = [  # name, parent, start, end(None=零长度、世界朝向 0), color, icon, scale
    ('center', 'root', BODY[0], BODY[1], 'body', None, 1),
    ('abdomen', 'center', BODY[1], BODY[2], 'body', None, 1),
    ('chest', 'abdomen', BODY[2], BODY[3], 'body', None, 1),
    ('neck', 'chest', BODY[3], (190, 2580), 'body', None, 1),
    ('head', 'neck', (190, 2580), (150, 3450), 'body', None, 1),
    ('face_root', 'head', FACE_ROOT, None, 'facec', 'diamond', 1),
    ('face_up', 'face_root', (FACE_ROOT[0], FACE_ROOT[1] + 300), None, 'facec', 'circle', 3),
    ('face_down', 'face_root', (FACE_ROOT[0], FACE_ROOT[1] - 300), None, 'facec', 'circle', 3),
] + EYE_BONES + [
    ('brow_L', 'face_root', (245, 2872), None, 'ctrl', 'square', 3),
    ('brow_R', 'face_root', (-97, 2954), None, 'ctrl', 'square', 3),
    ('mouth', 'face_root', (6, 2518), None, 'ctrl', 'square', 3),
    ('nose', 'face_root', (-28, 2690), None, 'ctrl', 'square', 3),
    ('ear', 'face_root', (564, 2696), None, 'ctrl', 'square', 3),
    ('shoulder_L', 'chest', (200, 2235), (430, 2150), 'arm', None, 1),
    ('shoulder_R', 'chest', (180, 2235), (-300, 2050), 'arm', None, 1),
    ('ribbon_1', 'chest', (-88, 1690), (-40, 1560), 'cloth', None, 1),
    ('ribbon_2', 'ribbon_1', (-40, 1560), (45, 1435), 'cloth', None, 1),
    ('back_ctrl', 'head', (400, 3300), None, 'hair', 'diamond', 1),
    ('ponytail_1', 'back_ctrl', (800, 3550), (1100, 3200), 'hair', None, 1),
    ('ponytail_2', 'ponytail_1', (1100, 3200), (1350, 2850), 'hair', None, 1),
    ('ponytail_3', 'ponytail_2', (1350, 2850), (1600, 2480), 'hair', None, 1),
    ('hair_back_R1', 'back_ctrl', (650, 3150), (680, 2600), 'hair', None, 1),
    ('hair_back_R2', 'hair_back_R1', (680, 2600), (700, 2050), 'hair', None, 1),
    ('hair_back_M1', 'back_ctrl', (346, 3000), (346, 2600), 'hair', None, 1),
    ('hair_back_M2', 'hair_back_M1', (346, 2600), (346, 2290), 'hair', None, 1),
    ('hair_back_L1', 'back_ctrl', (-80, 2950), (-80, 2600), 'hair', None, 1),
    ('hair_back_L2', 'hair_back_L1', (-80, 2600), (-80, 2262), 'hair', None, 1),
    ('bang_A1', 'head', (320, 3550), (350, 2950), 'hair', None, 1),
    ('bang_A2', 'bang_A1', (350, 2950), (372, 2300), 'hair', None, 1),
    ('bang_B1', 'head', (-40, 3550), (0, 3150), 'hair', None, 1),
    ('bang_B2', 'bang_B1', (0, 3150), (40, 2860), 'hair', None, 1),
    ('side_L1', 'head', (620, 3450), (760, 2850), 'hair', None, 1),
    ('side_L2', 'side_L1', (760, 2850), (900, 2300), 'hair', None, 1),
    ('side_L3', 'side_L2', (900, 2300), (1000, 1950), 'hair', None, 1),
    ('side_R1', 'head', (-230, 3050), (-290, 2750), 'hair', None, 1),
    ('side_R2', 'side_R1', (-290, 2750), (-350, 2450), 'hair', None, 1),
    ('upper_arm_L', 'shoulder_L', (430, 2150), (780, 1250), 'arm', None, 1),
    ('forearm_L', 'upper_arm_L', (780, 1250), (1340, 160), 'arm', None, 1),
    ('hand_L', 'forearm_L', (1340, 160), (1600, 40), 'arm', None, 1),
    ('upper_arm_R', 'shoulder_R', (-300, 2050), (-650, 1380), 'arm', None, 1),
    ('forearm_R', 'upper_arm_R', (-650, 1380), (-920, 2300), 'arm', None, 1),
    ('hand_R', 'forearm_R', (-920, 2300), (-1010, 2620), 'arm', None, 1),
    ('weapon', 'hand_R', (-930, 2450), (-1080, 3340), 'acc', None, 1),
    ('tie_1', 'chest', (380, 2000), (450, 1450), 'cloth', None, 1),
    ('tie_2', 'tie_1', (450, 1450), (1000, 1250), 'cloth', None, 1),
    ('wing_R', 'chest', (-650, 1750), (-1600, 1950), 'acc', None, 1),
    ('wing_L', 'chest', (150, 1450), (950, 1150), 'acc', None, 1),
    ('tama', 'center', (60, 1150), (40, 700), 'acc', None, 1),
    ('bow_L', 'tama', KNOT, (-290, 1080), 'cloth', None, 1),
    ('bow_R', 'tama', KNOT, (300, 860), 'cloth', None, 1),
    ('skirt_M', 'center', (60, 800), (60, -150), 'cloth', None, 1),
    ('skirt_L1', 'center', (300, 800), (800, 350), 'cloth', None, 1),
    ('skirt_L2', 'skirt_L1', (800, 350), (1150, 100), 'cloth', None, 1),
    ('skirt_R1', 'center', (-200, 800), (-700, 300), 'cloth', None, 1),
    ('skirt_R2', 'skirt_R1', (-700, 300), (-1050, -50), 'cloth', None, 1),
    ('thigh_L', 'center', HIP_L, KNEE_L, 'leg', None, 1),
    ('shin_L', 'thigh_L', KNEE_L, ANK_L, 'leg', None, 1),
    ('thigh_R', 'center', HIP_R, KNEE_R, 'leg', None, 1),
    ('shin_R', 'thigh_R', KNEE_R, ANK_R, 'leg', None, 1),
    ('ik_foot_L', 'root', ANK_L, None, 'ik', 'circle', 1),
    ('ik_foot_R', 'root', ANK_R, None, 'ik', 'circle', 1),
    ('foot_L', 'ik_foot_L', ANK_L, TOE_L, 'leg', None, 1),
    ('foot_R', 'ik_foot_R', ANK_R, TOE_R, 'leg', None, 1),
]
world = {'root': (0.0, 0.0, 0.0, 0.0, 1.0)}
out_bones = [{'name': 'root'}]
for name, parent, (sx, sy), end, col, icon, sc in BONES:
    px, py, pa, _, ps = world[parent]
    assert ps == 1, '缩放骨不能有子骨'
    if end is None:
        wa, ln = 0.0, 0.0
    else:
        wa = math.atan2(end[1] - sy, end[0] - sx); ln = math.hypot(end[0] - sx, end[1] - sy)
    dx, dy = sx - px, sy - py
    c, s = math.cos(-pa), math.sin(-pa)
    world[name] = (sx, sy, wa, ln, sc)
    b = {'name': name, 'parent': parent, 'x': round(dx * c - dy * s, 2), 'y': round(dx * s + dy * c, 2),
         'rotation': round(math.degrees(wa - pa), 3), 'color': COL[col]}
    if ln: b['length'] = round(ln, 2)
    if sc != 1: b['scaleX'] = sc; b['scaleY'] = sc
    if icon: b['icon'] = icon
    out_bones.append(b)
BIDX = {b['name']: i for i, b in enumerate(out_bones)}

def to_local(bone, wx, wy):
    bx, by, ba, _, sc = world[bone]
    dx, dy = wx - bx, wy - by
    c, s = math.cos(-ba), math.sin(-ba)
    return (dx * c - dy * s) / sc, (dx * s + dy * c) / sc

def bend_positive(hip, knee, ank):
    a1 = math.atan2(knee[1] - hip[1], knee[0] - hip[0]); a2 = math.atan2(ank[1] - knee[1], ank[0] - knee[0])
    r = math.degrees((a2 - a1 + math.pi) % (2 * math.pi) - math.pi)
    return r > 0, r

# ---------------------------------------------------------------- 脸部权重场（转面）
# v9 转面逻辑（二次元扁平脸）：把头当球，抬头时
#   下巴离观众最近 → 跟 face_up 走得最多；脸中心（鼻/眼）只动一点；
#   眼线以上（额头、头顶）往反方向 → 跟 face_down 走；耳朵在转轴后面 → 也跟 face_down；
#   脸轮廓边缘离观众远 → 两侧递减。
FACE_CX, FACE_HW = 120.0, 520.0
FACE_UP_W = 0.06                       # 教程做法：脸上所有部件先统一给 up 6%
def facew(x, y):
    """down 从下巴 2% → 脸中 3% → 头顶 4%；face_up 正向、face_down 反向，
    净位移=(up-down)×行程：下巴走最多、头顶最少，整张脸同向、一体转动。"""
    t = sstep(2420, 3500, y)
    return FACE_UP_W, 0.02 + 0.02 * t

FACE_MODES = {
    'skin': facew,
    'hair': facew,                          # 刘海/鬓发也在同一张权重场里，跟脸一体
    'ear': facew,
}

def with_face(fn, mode='skin'):
    wf = FACE_MODES[mode]
    def f(x, y):
        base = fn(x, y)
        fu, fd = wf(x, y)
        k = 1 - fu - fd
        out = {b: v * k for b, v in base.items()}
        out['face_up'] = out.get('face_up', 0) + fu
        out['face_down'] = out.get('face_down', 0) + fd
        return out
    f.main = getattr(fn, 'main', None)
    return f

def solid(bone):
    f = lambda x, y: {bone: 1.0}
    f.main = bone
    return f

# ---------------------------------------------------------------- 眼睛权重
def eye_fn(side, kind):
    """所有眼部图层都绑 eye_X(主) + up + down。按“闭眼时这个顶点要去哪”换算权重：
    up 骨闭眼时下移 travel，down 骨上移 travel；需要下移 dy 就给 up=dy/travel，上移给 down。"""
    e, sep = EYE[side], SEP[side]
    ctl, up, dn = 'eye_%s' % side, 'eye_%s_up' % side, 'eye_%s_down' % side
    travel = BONE_TRAVEL * sep
    x0, x1 = e.xs[0], e.xs[-1]
    half = max(e.cx - x0, x1 - e.cx)
    Dc = (1 - UPPER_TO) * e.omax
    lift = LOWER_TO * e.omax
    def disp(x):                                   # 上睫毛在 x 列的下移量（只随 x 缓变 → 不拉伸）
        u = min(1.0, abs(x - e.cx) / half)
        return Dc * (1 - ARC * u * u)
    def line(x):                                   # 闭眼线：上睫毛下沿下移后的位置
        b, t, _ = e.at(x)
        return t - disp(x)
    def f(x, y):
        if kind == 'upper':
            dy = -disp(x)
        elif kind == 'lower':
            dy = lift
        else:                                      # squash / spike：收到闭眼线上（藏进上睫毛里）
            dy = (line(x) + (4 if kind == 'spike' else 2)) - y
        wu = max(0.0, -dy) / travel + 0.002
        wd = max(0.0, dy) / travel + 0.002
        return {ctl: 1 - wu - wd, up: wu, dn: wd}
    f.main = ctl
    return f

# ---------------------------------------------------------------- 链式权重（头发/身体/腿）
def chain_fn(pts, bones, radii, anchor=None):
    segs, s0 = [], 0.0
    for i in range(len(bones)):
        L = math.dist(pts[i], pts[i + 1]); segs.append((bones[i], s0, s0 + L, pts[i], pts[i + 1])); s0 += L
    joints = [segs[i][2] for i in range(len(segs) - 1)]
    names = list(bones)
    if anchor:
        L0 = segs[0][2]
        joints = [0.12 * L0] + joints; radii = [0.10 * L0] + list(radii); names = [anchor] + names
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
                t = sstep(J - R, J + R, s)
                return {names[j]: 1 - t, names[j + 1]: t}
        return {names[sum(1 for j in joints if s > j)]: 1.0}
    f.main = None
    return f

def dist_weights(bones, smooth, maxinf=3):
    def seg_d(px, py, bone):
        x, y, a, ln, _ = world[bone]
        ex, ey = x + math.cos(a) * ln, y + math.sin(a) * ln
        vx, vy = ex - x, ey - y
        t = max(0, min(1, ((px - x) * vx + (py - y) * vy) / (vx * vx + vy * vy or 1)))
        return math.hypot(px - (x + vx * t), py - (y + vy * t))
    def f(wx, wy):
        ds = sorted((seg_d(wx, wy, b), b) for b in bones)
        d0 = ds[0][0]
        return {b: max(0.0, 1 - (dd - d0) / smooth) for dd, b in ds[:maxinf] if 1 - (dd - d0) / smooth > 0}
    f.main = None
    return f

def jr(pts, frac=0.22):
    return [frac * min(math.dist(pts[i], pts[i + 1]), math.dist(pts[i + 1], pts[i + 2])) for i in range(len(pts) - 2)]
def hair(pts, bones, anchor):
    return chain_fn(pts, bones, jr(pts), anchor)

CH = {
    'pony': hair([(800, 3550), (1100, 3200), (1350, 2850), (1600, 2480)], ['ponytail_1', 'ponytail_2', 'ponytail_3'], 'back_ctrl'),
    'hbR': hair([(650, 3150), (680, 2600), (700, 2050)], ['hair_back_R1', 'hair_back_R2'], 'back_ctrl'),
    'hbM': hair([(346, 3000), (346, 2600), (346, 2290)], ['hair_back_M1', 'hair_back_M2'], 'back_ctrl'),
    'hbL': hair([(-80, 2950), (-80, 2600), (-80, 2262)], ['hair_back_L1', 'hair_back_L2'], 'back_ctrl'),
    'bangA': hair([(320, 3550), (350, 2950), (372, 2300)], ['bang_A1', 'bang_A2'], 'head'),
    'bangB': hair([(-40, 3550), (0, 3150), (40, 2860)], ['bang_B1', 'bang_B2'], 'head'),
    'sideL': hair([(620, 3450), (760, 2850), (900, 2300), (1000, 1950)], ['side_L1', 'side_L2', 'side_L3'], 'head'),
    'sideR': hair([(-230, 3050), (-290, 2750), (-350, 2450)], ['side_R1', 'side_R2'], 'head'),
    'body': chain_fn(BODY, ['center', 'abdomen', 'chest'], [150, 260]),
    'legL': chain_fn([HIP_L, KNEE_L, ANK_L, TOE_L], ['thigh_L', 'shin_L', 'foot_L'], [200, 110]),
    'legR': chain_fn([HIP_R, KNEE_R, ANK_R, TOE_R], ['thigh_R', 'shin_R', 'foot_R'], [200, 110]),
    'skirt': dist_weights(['skirt_M', 'skirt_L1', 'skirt_R1'], 400),
    'tie': dist_weights(['tie_1', 'tie_2'], 300),
    'bow': dist_weights(['tama', 'bow_L', 'bow_R'], 120),
    'ribbon': hair([(-88, 1690), (-40, 1560), (45, 1435)], ['ribbon_1', 'ribbon_2'], 'chest'),
}

def route(n, x, y):
    """返回 ('mesh', 权重函数, 网格步长) 或 ('bone', 骨名)"""
    if re.search(r'(sclera|^QX_eye_[LR]$|highlight)', n):
        return ('mesh', with_face(eye_fn('L' if x > 60 else 'R', 'squash')), 10)
    if n in SPIKE_SET:
        return ('mesh', with_face(eye_fn('L' if x > 60 else 'R', 'spike')), 8)
    if n in UPPER_SET:
        return ('mesh', with_face(eye_fn('L' if x > 60 else 'R', 'upper')), 10)
    if n in LOWER_SET:
        return ('mesh', with_face(eye_fn('L' if x > 60 else 'R', 'lower')), 10)
    if n == 'QX_hair_m_7':                       # 头皮发际，不飘，跟脸走
        return ('mesh', with_face(solid('head')), None)
    if n == 'QX_buckle_6':                        # 飘带
        return ('mesh', CH['ribbon'], 16)
    if 'eyebrow_L' in n: return ('mesh', with_face(solid('brow_L')), None)
    if 'eyebrow_R' in n: return ('mesh', with_face(solid('brow_R')), None)
    if n.startswith('QX_mouth'): return ('mesh', with_face(solid('mouth')), 12)
    if n == 'QX_nose': return ('mesh', with_face(solid('nose')), 12)
    if n.startswith('QX_ear'): return ('mesh', with_face(solid('ear'), 'ear'), None)
    if n in ('QX_face', 'QX_line_face', 'QX_hair_back_1', 'QX_ponytail_acc') or 'hair_shadow' in n:
        return ('mesh', with_face(solid('head')), None)
    if 'ponytail' in n: return ('mesh', CH['pony'], None)
    if n == 'QX_hair_back_2': return ('mesh', CH['hbR'], None)
    if n in ('QX_hair_back_3', 'QX_hair_Lying_4_a'): return ('mesh', CH['hbM'], None)
    if n == 'QX_hair_back_111': return ('mesh', CH['hbL'], None)
    if n in ('QX_r_m_5', 'QX_hair_m_3', 'QX_hair_ACC_4'): return ('mesh', with_face(CH['bangB'], 'hair'), None)
    if n.startswith('QX_hair_m') or n.startswith('QX_hair_ACC'): return ('mesh', with_face(CH['bangA'], 'hair'), None)
    if n.startswith('QX_hair_L'): return ('mesh', with_face(CH['sideL'], 'hair'), None)
    if n.startswith('QX_hair_R'): return ('mesh', with_face(CH['sideR'], 'hair'), None)
    if n.startswith('QX_leg_L_bag') or n.startswith('QX_leg_R'): return ('mesh', CH['legR'], None)
    if n.startswith('QX_leg_L'): return ('mesh', CH['legL'], None)
    if n in ('QX_Tamagotchi_rosette_1', 'QX_Tamagotchi_rosette_2'): return ('mesh', CH['bow'], None)
    if 'Tamagotchi' in n: return ('bone', 'tama')
    if n == 'QX_skirt_1': return ('mesh', CH['skirt'], None)
    if n in ('QX_skirt_3', 'QX_skirt_9'): return ('bone', 'skirt_M')
    if n == 'QX_skirt_6skirt_9111': return ('bone', 'chest')
    if 'skirt' in n:
        return ('bone', min(['skirt_L1', 'skirt_L2', 'skirt_R1', 'skirt_R2'], key=lambda b: math.dist((x, y), world[b][:2])))
    if n == 'QX_tie_2': return ('mesh', CH['tie'], None)
    if n in ('QX_tie_1', 'QX_shadow_tie_2'): return ('bone', 'tie_1')
    if n in ('QX_shadow_tie_1', 'QX_shadow_tie_211'): return ('bone', 'tie_2')
    if n.startswith('QX_tie') or n.startswith('QX_collar'): return ('bone', 'chest')
    if n == 'QX_neck': return ('bone', 'neck')
    if n in ('QX_arm_L_01', 'QX_line_arm_L_01'): return ('bone', 'forearm_L')
    if n.startswith('QX_arm_L') or n.startswith('QX_line_arm_L'): return ('bone', 'upper_arm_L')
    if n.startswith('QX_hand_L'): return ('bone', 'hand_L')
    if n in ('QX_arm_R4', 'QX_arm_R2111'): return ('bone', 'upper_arm_R')
    if n in ('QX_hand_R61111', 'QX_arm_R2'): return ('bone', 'forearm_R')
    if 'weapon' in n: return ('bone', 'weapon')
    if n.startswith('QX_hand_R'): return ('bone', 'hand_R')
    if n == 'QX_wings_R': return ('bone', 'wing_R')
    if n == 'QX_wings_L': return ('bone', 'wing_L')
    if n in ('QX_waist_belt', 'QX_waist_belt_shadow'): return ('bone', 'center')
    if re.search(r'(body_0|line_body|clothing|pocket|buttons)', n): return ('mesh', CH['body'], None)
    return ('bone', 'chest')

def make_mesh(a, wfun, step):
    w, h = a['width'], a['height']
    cols = max(2, int(round(w / step))); rows = max(2, int(round(h / step)))
    grid = [(i, j) for j in range(rows + 1) for i in range(cols + 1)]
    border = ([(i, 0) for i in range(cols + 1)] + [(cols, j) for j in range(1, rows + 1)] +
              [(i, rows) for i in range(cols - 1, -1, -1)] + [(0, j) for j in range(rows - 1, 0, -1)])
    bset = set(border)
    order = border + [g for g in grid if g not in bset]
    idx = {g: k for k, g in enumerate(order)}
    uvs, verts = [], []
    for (i, j) in order:
        u, v = i / cols, j / rows
        wx = a['x'] + (u - 0.5) * w; wy = a['y'] + (0.5 - v) * h
        uvs += [round(u, 5), round(v, 5)]
        ws = {b: x for b, x in wfun(wx, wy).items() if x > 0.0005}
        tot = sum(ws.values())
        verts.append(len(ws))
        for b, x in sorted(ws.items(), key=lambda kv: BIDX[kv[0]]):   # 骨骼索引必须升序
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
cnt, nmesh = Counter(), 0
for s in d['slots']:
    n = s['name']; a = ORIG[s['attachment']]
    r = route(n, a['x'], a['y'])
    if r[0] == 'mesh':
        fn, step = r[1], r[2] or max(24, max(a['width'], a['height']) / 14)
        att[n][s['attachment']] = make_mesh(a, fn, step); nmesh += 1
        main = getattr(fn, 'main', None)
        s['bone'] = main or max(fn(a['x'], a['y']).items(), key=lambda kv: kv[1])[0]
    else:
        b = r[1]; s['bone'] = b
        ba = world[b][2]
        lx, ly = to_local(b, a['x'], a['y'])
        att[n][s['attachment']] = {'x': round(lx, 3), 'y': round(ly, 3), 'rotation': round(-math.degrees(ba), 4),
                                   'width': a['width'], 'height': a['height']}
    cnt[s['bone']] += 1
    if n == 'QX_mouth_3':
        s.pop('attachment', None)          # 默认隐藏，留给嘴型动画

# ---------------------------------------------------------------- 领带阴影：以身体为遮罩
def body_polygon(step=50):
    a = ORIG['QX_body_01']
    al = np.asarray(Image.open(os.path.join(IMG, 'QX_body_01.png')).convert('RGBA'))[..., 3] > 128
    left, right = [], []
    for r in list(range(0, al.shape[0], step)) + [al.shape[0] - 1]:
        xs = np.nonzero(al[r])[0]
        if len(xs) == 0: continue
        wy = a['y'] + a['height'] / 2 - r
        left.append((a['x'] - a['width'] / 2 + xs.min(), wy)); right.append((a['x'] - a['width'] / 2 + xs.max(), wy))
    return left + right[::-1]
POLY = body_polygon()
def clip_vertices():
    v = []
    for wx, wy in POLY:
        ws = {b: w for b, w in CH['body'](wx, wy).items() if w > 0.0005}
        tot = sum(ws.values()); v.append(len(ws))
        for b, w in sorted(ws.items(), key=lambda kv: BIDX[kv[0]]):
            lx, ly = to_local(b, wx, wy); v += [BIDX[b], round(lx, 3), round(ly, 3), round(w / tot, 5)]
    return v
# 如果领带阴影遮罩无法跟随躯干，检查遮罩与服装使用的坐标空间。

# ---------------------------------------------------------------- 约束
bpL, rL = bend_positive(HIP_L, KNEE_L, ANK_L)
bpR, rR = bend_positive(HIP_R, KNEE_R, ANK_R)
fu_local_y = 300.0                     # face_up 在 face_root 下的 setup y
cons = [
    {'type': 'ik', 'name': 'ik_leg_L', 'bones': ['thigh_L', 'shin_L'], 'target': 'ik_foot_L', 'bendPositive': bpL,
     'stretch': True, 'mix': 0.7},
    {'type': 'ik', 'name': 'ik_leg_R', 'bones': ['thigh_R', 'shin_R'], 'target': 'ik_foot_R', 'bendPositive': bpR,
     'stretch': True, 'mix': 0.7},
    # face_down 反向跟随 face_up（同一父级、本地、叠加，扣掉 setup 位置）
    {'type': 'transform', 'name': 'face_down', 'source': 'face_up', 'bones': ['face_down'],
     'localSource': True, 'localTarget': True, 'additive': True,
     'properties': {'x': {'offset': 0, 'to': {'x': {'scale': -1}}},
                    'y': {'offset': fu_local_y, 'to': {'y': {'scale': -1}}}}, 'mixX': 1, 'mixY': 1},
]
d['constraints'] = cons

# ---------------------------------------------------------------- 动画
def fr(f): return round(f / FPS, 6)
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
def wave(lo, hi, peak):
    mid, amp = (hi + lo) / 2, (hi - lo) / 2
    w = 2 * math.pi / P
    val = lambda t: mid + amp * math.cos(w * (t - peak))
    slope = lambda t: -amp * w * math.sin(w * (t - peak))
    ts, k = set(), math.floor(-peak / (P / 2)) - 1
    while True:
        t = peak + k * P / 2
        if t > LF + 1e-9: break
        if 1e-9 < t < LF - 1e-9: ts.add(round(t, 4))
        k += 1
    return hermite([(0, val(0), slope(0))] + [(t, val(t), 0.0) for t in sorted(ts)] + [(LF, val(LF), slope(LF))])
def blink(f0, closed, open_v):
    f1, f2, f3 = f0 + 3, f0 + 4, f0 + 8
    return [{'time': fr(f0), 'value': open_v, 'curve': [round(fr(f0) + 0.4 * (fr(f1) - fr(f0)), 5), open_v, round(fr(f1) - 0.05 * (fr(f1) - fr(f0)), 5), closed]},
            {'time': fr(f1), 'value': closed},
            {'time': fr(f2), 'value': closed, 'curve': [round(fr(f2) + 0.1 * (fr(f3) - fr(f2)), 5), closed, round(fr(f3) - 0.5 * (fr(f3) - fr(f2)), 5), open_v]},
            {'time': fr(f3), 'value': open_v}]
A = {}
def put(b, prop, keys): A.setdefault(b, {})[prop] = keys
def rot(b, lo, hi, peak): put(b, 'rotate', wave(lo, hi, peak))
def chain_rot(bones, amps, peak0, lag=4):
    for i, (b, a) in enumerate(zip(bones, amps)): rot(b, -a, a, peak0 + i * lag)

# 质心画圆：上下幅度比 v4 +20%（29），横向减小
# 质心上下：只在 setup 以下画圆（上限 0），避免腿骨拉直、IK 搜索切换造成膝盖弹跳
put('center', 'translatey', wave(-48, 0, 0))
put('center', 'translatex', wave(-7.2, 7.2, 15))
rot('abdomen', -0.6, 0.6, 18)
put('chest', 'rotate', wave(-0.9, 0.9, 21))
put('chest', 'scalex', wave(1.0, 1.012, 3))
rot('neck', -0.5, 0.5, 24)
rot('head', -0.8, 0.8, 27)
# 转面：face_up 大幅往斜上（站起时抬头），face_down 由约束反向；实际脸部位移 = 权重 × 行程
put('face_up', 'translatey', wave(-110, 520, 6))
put('face_up', 'translatex', wave(-40, 130, 6))
rot('shoulder_L', -1.2, 1.2, 3); rot('shoulder_R', 1.2, -1.2, 3)
chain_rot(['ribbon_1', 'ribbon_2'], [3.0, 5.0], 24, lag=5)
put('back_ctrl', 'translatex', wave(3, -4, 27))
rot('upper_arm_L', -2.2, 2.2, 6); rot('forearm_L', -1.6, 1.6, 10); rot('hand_L', -2.5, 2.5, 14)
rot('upper_arm_R', -1.4, 1.4, 6); rot('forearm_R', -1.0, 1.0, 10); rot('weapon', -1.4, 1.4, 14)
chain_rot(['ponytail_1', 'ponytail_2', 'ponytail_3'], [2.5, 3.5, 4.5], 26)
chain_rot(['bang_A1', 'bang_A2'], [1.2, 2.0], 26)
chain_rot(['bang_B1', 'bang_B2'], [1.2, 2.0], 28)
chain_rot(['side_L1', 'side_L2', 'side_L3'], [1.6, 2.4, 3.2], 26)
chain_rot(['side_R1', 'side_R2'], [1.6, 2.4], 28)
chain_rot(['hair_back_R1', 'hair_back_R2'], [1.4, 2.2], 30)
chain_rot(['hair_back_M1', 'hair_back_M2'], [1.4, 2.2], 31)
chain_rot(['hair_back_L1', 'hair_back_L2'], [1.4, 2.2], 29)
rot('skirt_M', -0.8, 0.8, 20)
chain_rot(['skirt_L1', 'skirt_L2'], [1.6, 2.2], 20)
chain_rot(['skirt_R1', 'skirt_R2'], [-1.6, -2.2], 22)
chain_rot(['tie_1', 'tie_2'], [3.5, 6.0], 22, lag=6)
rot('wing_L', -2.0, 2.0, 18); rot('wing_R', 2.0, -2.0, 20)
rot('bow_L', -1.8, 1.8, 24); rot('bow_R', 1.8, -1.8, 26)
# 眨眼：80 帧，双眼同帧；up 骨 1→0.05，down 骨 0→0.95（相对运动），位移由权重决定
BF = 80
for sd in EYE:
    put('eye_%s_up' % sd, 'translatey', blink(BF, -BONE_TRAVEL * SEP[sd], 0))
    put('eye_%s_down' % sd, 'translatey', blink(BF, BONE_TRAVEL * SEP[sd], 0))
put('brow_L', 'translatey', blink(BF, -8, 0))
put('brow_R', 'translatey', blink(BF, -8, 0))

d['bones'] = out_bones
d['animations'] = {'idle': {'bones': A}}
d['skeleton']['images'] = './images/'
d['skeleton'].pop('hash', None)
open(OUT, 'w', encoding='utf-8').write(json.dumps(d, ensure_ascii=False))
print('bones', len(out_bones), 'slots', len(d['slots']), 'meshes', nmesh, 'animated', len(A), 'constraints', len(cons))
print('膝盖预弯 L %.1f° bend=%s | R %.1f° bend=%s' % (rL, bpL, rR, bpR))
def slack(hip, knee, ank):
    return math.dist(hip, knee) + math.dist(knee, ank) - math.dist(hip, ank)
print('腿骨余量（越接近上限越容易拉直）: L %.1f  R %.1f' % (slack(HIP_L, KNEE_L, ANK_L), slack(HIP_R, KNEE_R, ANK_R)))
for sd, e in EYE.items():
    print('眼 %s: 开口 %.0f  上睫毛下移 %.0f(中)/%.0f(两端)  骨行程 %.0f  up 权重≤%.2f' % (
        sd, e.omax, 0.95 * e.omax, 0.95 * e.omax * (1 - ARC), BONE_TRAVEL * SEP[sd], 0.95 * e.omax / (BONE_TRAVEL * SEP[sd])))
for nm, (px, py) in [('下巴', (120, 2410)), ('嘴', (6, 2518)), ('鼻', (-28, 2690)), ('眼', (250, 2790)), ('眉', (245, 2900)), ('额头', (150, 3250)), ('头顶', (150, 3600)), ('脸缘', (600, 2600))]:
    fu, fd = facew(px, py)
    print('转面权重 %-4s up %.3f down %.3f  → 抬头时净位移约 %+.0fpx' % (nm, fu, fd, (fu - fd) * 630))
