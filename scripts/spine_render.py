# -*- coding: utf-8 -*-
"""用 Spine CLI 把 .spine 渲染成 PNG 序列，再拼成联络表，供自检。

用法:
  python spine_render.py <工程.spine> <输出目录> [--skeleton 名] [--anim idle]
                         [--scale 20] [--frames 0-123 | --frames 0,30,60] [--bg c8c8c8ff]
                         [--crop x,y,w,h]   # 骨架世界坐标，缺省按 skeleton 尺寸自动加边
导出配置字段照 Spine 4.3 编辑器 Save 出来的 export-png 格式。
"""
import argparse, json, os, subprocess, sys, io, glob, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine_config
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

SPINE = spine_config.find_spine()
if not SPINE:
    raise SystemExit('[config] 没找到 Spine 命令行。在 skill 目录的 config.json 里加 {"spine": "你的/Spine.com"}，或设环境变量 SPINE_EXE。')

ap = argparse.ArgumentParser()
ap.add_argument('project'); ap.add_argument('out')
ap.add_argument('--skeleton'); ap.add_argument('--anim', default='idle')
ap.add_argument('--scale', type=float, default=20)
ap.add_argument('--frames', default=None)
ap.add_argument('--bg', default=None)
ap.add_argument('--crop', default=None)
ap.add_argument('--fps', type=int, default=30)
ap.add_argument('--sheet-cols', type=int, default=8)
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)

# 读工程信息：骨架名、尺寸
info = subprocess.run([SPINE, '-i', a.project], capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
skel = a.skeleton or re.search(r'Skeleton:\s*(.+)', info).group(1).strip()
m = re.search(r'Size:\s*(\d+)\s*x\s*(\d+)', info)
W, H = (int(m.group(1)), int(m.group(2))) if m else (2000, 2000)

if a.crop:
    cx, cy, cw, ch = [float(v) for v in a.crop.split(',')]
else:  # 中心对齐，四周留 8% 边
    cw, ch = W * 1.16, H * 1.08
    cx, cy = -cw / 2, -ch / 2

single = None
if a.frames and '-' in a.frames:
    r0, r1 = [int(v) for v in a.frames.split('-')]
elif a.frames:
    single = [int(v) for v in a.frames.split(',')]
    r0, r1 = min(single), max(single)
else:
    r0, r1 = 0, -1

cfg = {
    "class": "export-png", "exportType": "animation", "skeletonType": "single", "skeleton": skel,
    "animationType": "single", "animation": a.anim, "skinType": "current", "skinNone": False, "skin": None,
    "maxBounds": False, "renderImages": True, "renderBones": False, "renderOthers": False,
    "scale": a.scale, "fitWidth": 0, "fitHeight": 0, "enlarge": False,
    "background": a.bg, "fps": a.fps, "lastFrame": False,
    "cropWidth": int(cw), "cropHeight": int(ch), "rangeStart": r0, "rangeEnd": r1,
    "packAtlas": None, "compression": 1, "bruteForce": False, "quantize": False, "quality": 100,
    "speed": 4, "dither": 0.5, "maxColors": 256, "pad": False, "msaa": 4, "smoothing": 8,
    "renderSelection": False, "cropX": int(cx), "cropY": int(cy), "warmUp": 0,
    "output": os.path.join(a.out, 'f').replace('\\', '/'), "id": -1, "input": a.project, "open": False,
}
cp = os.path.join(a.out, 'render.export.json')
json.dump(cfg, open(cp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

for f in glob.glob(os.path.join(a.out, '*.png')):
    os.remove(f)
r = subprocess.run([SPINE, '-i', a.project, '-e', cp], capture_output=True, text=True, encoding='utf-8', errors='replace')
log = (r.stdout + r.stderr).strip().splitlines()
print('\n'.join(log[-6:]))

pngs = sorted(f for f in glob.glob(os.path.join(a.out, '*.png')) if not os.path.basename(f).startswith('_'))
print('frames rendered:', len(pngs))
if not pngs:
    sys.exit(1)

from PIL import Image, ImageDraw
def idx(p):
    n = re.findall(r'(\d+)', os.path.basename(p))
    return int(n[-1]) if n else 0
pngs.sort(key=idx)
if single:
    keep = set(single)
    base = idx(pngs[0])
    pngs = [p for p in pngs if (idx(p) - base + r0) in keep] or pngs
else:
    step = max(1, len(pngs) // 16)
    pngs = pngs[::step]

ims = []
for p in pngs:
    im = Image.open(p).convert('RGBA')
    bg = Image.new('RGBA', im.size, (200, 200, 200, 255)); bg.alpha_composite(im)
    ims.append((os.path.basename(p), bg.convert('RGB')))
tw = 360
th = int(ims[0][1].height * tw / ims[0][1].width)
cols = min(a.sheet_cols, len(ims)); rows = (len(ims) + cols - 1) // cols
sheet = Image.new('RGB', (cols * tw, rows * (th + 20)), (255, 255, 255))
d = ImageDraw.Draw(sheet)
for i, (n, im) in enumerate(ims):
    x, y = (i % cols) * tw, (i // cols) * (th + 20)
    sheet.paste(im.resize((tw, th)), (x, y + 20)); d.text((x + 4, y + 4), n, fill=(0, 0, 0))
sp = os.path.join(a.out, '_sheet.png'); sheet.save(sp)
print('sheet:', sp, sheet.size, 'frame size:', ims[0][1].size)
