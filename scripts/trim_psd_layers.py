# -*- coding: utf-8 -*-
"""把超大 PSD 逐层裁成贴合内容的 PNG，并输出世界坐标清单（原点=画布底边中点）。

用法:
  python trim_psd_layers.py --psd <PSD路径> [--out <输出目录>] [--start 0 --end 24]
路径默认从 skill 的 config.json / 环境变量取（键: psd / work），也可以命令行直接给。
分批跑：--start 0 --end 24，多进程并行可以同时开几个。
"""
import argparse, os, io, sys, json, time
from psd_tools import PSDImage
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine_config

ap = argparse.ArgumentParser()
ap.add_argument('--psd')
ap.add_argument('--out')
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--end', type=int, default=10 ** 9)
ap.add_argument('--step', type=int, default=1)
a = ap.parse_args()

cfg = spine_config.load()
PSD = a.psd or cfg.get('psd')
if not PSD:
    raise SystemExit('[config] 缺少 PSD 路径：--psd 或 config.json 的 "psd"')
if not os.path.isfile(PSD):
    raise SystemExit('[config] PSD 不存在: %s' % PSD)
OD = a.out or os.path.join(cfg.get('work') or os.path.dirname(PSD), 'trim')
os.makedirs(OD, exist_ok=True)

psd = PSDImage.open(PSD, chunk_size=1)
W, H = psd.width, psd.height
layers = list(psd)
out = []
for i in range(a.start, min(a.end, len(layers)), a.step):
    l = layers[i]
    t0 = time.time()
    c = l.composite(force=True)
    if c is None:
        print('SKIP', i, l.name, 'no pixel', flush=True); continue
    bb = c.convert('RGBA').getbbox()
    if not bb:
        print('EMPTY', i, l.name, flush=True); continue
    p = os.path.join(OD, '%03d_%s.png' % (i, l.name.replace('/', '-')))
    c.crop(bb).save(p, optimize=True)
    cx, cy = (bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0
    out.append({'index': i, 'name': l.name, 'png': p, 'w': bb[2] - bb[0], 'h': bb[3] - bb[1],
                'x': round(cx - W / 2.0, 2), 'y': round(H - cy, 2),
                'opacity': l.opacity, 'visible': l.visible})
    if i % 10 == 0:
        print(i, l.name, bb, '%.1fs' % (time.time() - t0), flush=True)

json.dump(out, open(os.path.join(OD, 'part_%03d.json' % a.start), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done', a.start, a.end, 'items', len(out))
