import json, sys, re
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
from example_paths import BASE, IMG
d = json.loads(BASE.read_text(encoding='utf-8-sig'))
att = d['skins'][0]['attachments']
# overlay.py out x0 y0 x1 y1 scale bone_regex [label]
out = sys.argv[1]; x0, y0, x1, y1 = map(float, sys.argv[2:6]); S = float(sys.argv[6])
brx = sys.argv[7] if len(sys.argv) > 7 else '.'
label = len(sys.argv) > 8 and sys.argv[8] == '1'
wb = json.load(open(sys.argv[9] if len(sys.argv) > 9 else 'bones_world_v3.json'))
Wp, Hp = int((x1 - x0) * S), int((y1 - y0) * S)
cv = Image.new('RGBA', (Wp, Hp), (150, 150, 150, 255))
for s in d['slots']:
    a = att[s['name']][s['attachment']]
    w, h = a['width'], a['height']; L, T = a['x'] - w / 2, a['y'] + h / 2
    if L > x1 or L + w < x0 or T < y0 or T - h > y1: continue
    im = Image.open(IMG / (s['attachment'] + ".png")).convert('RGBA').resize((max(1, int(w * S)), max(1, int(h * S))))
    cv.alpha_composite(im, (int((L - x0) * S), int((y1 - T) * S)))
cv = Image.blend(cv, Image.new('RGBA', cv.size, (150, 150, 150, 255)), 0.35)
dr = ImageDraw.Draw(cv)
import math
P = lambda x, y: ((x - x0) * S, (y1 - y) * S)
for n, (x, y, a, ln) in wb.items():
    if n == 'root' or not re.search(brx, n): continue
    if ln:
        ex, ey = x + math.cos(a) * ln, y + math.sin(a) * ln
        dr.line([P(x, y), P(ex, ey)], fill=(255, 30, 30, 255), width=max(2, int(S * 14)))
        r = max(2, S * 18); px, py = P(x, y)
        dr.ellipse([px - r, py - r, px + r, py + r], outline=(255, 255, 0, 255), width=2)
    else:
        px, py = P(x, y); r = max(3, S * 25)
        dr.rectangle([px - r, py - r, px + r, py + r], outline=(0, 255, 255, 255), width=2)
    if label:
        px, py = P(x, y); dr.text((px + 3, py - 10), n, fill=(255, 255, 255, 255))
cv.convert('RGB').save(out, quality=88)
