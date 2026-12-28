import json, sys, re
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
from example_paths import BASE, IMG
d = json.loads(BASE.read_text(encoding='utf-8-sig'))
att = d['skins'][0]['attachments']
# usage: view.py out.png x0 y0 x1 y1 scale [regex_include] [grid] [highlight_regex]
out = sys.argv[1]
x0, y0, x1, y1 = map(float, sys.argv[2:6])
S = float(sys.argv[6])
inc = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != '-' else None
grid = float(sys.argv[8]) if len(sys.argv) > 8 else 200
hl = sys.argv[9] if len(sys.argv) > 9 else None
Wp, Hp = int((x1 - x0) * S), int((y1 - y0) * S)
cv = Image.new('RGBA', (Wp, Hp), (150, 150, 150, 255))
for s in d['slots']:
    n = s['name']
    if inc and not re.search(inc, n):
        continue
    a = att[n][s['attachment']]
    w, h = a['width'], a['height']
    L, T = a['x'] - w / 2, a['y'] + h / 2
    if L > x1 or L + w < x0 or T < y0 or T - h > y1:
        continue
    im = Image.open(IMG / (s['attachment'] + ".png")).convert('RGBA')
    im = im.resize((max(1, int(w * S)), max(1, int(h * S))))
    if hl and re.search(hl, n):
        r, g, b, al = im.split()
        im = Image.merge('RGBA', (r.point(lambda v: 255), g.point(lambda v: v // 3), b.point(lambda v: v // 3), al))
    cv.alpha_composite(im, (int((L - x0) * S), int((y1 - T) * S)))
dr = ImageDraw.Draw(cv)
import math
gx = math.ceil(x0 / grid) * grid
while gx < x1:
    X = (gx - x0) * S; dr.line([(X, 0), (X, Hp)], fill=(0, 90, 255, 160)); dr.text((X + 2, 2), str(int(gx)), fill=(0, 0, 160, 255)); gx += grid
gy = math.ceil(y0 / grid) * grid
while gy < y1:
    Y = (y1 - gy) * S; dr.line([(0, Y), (Wp, Y)], fill=(0, 90, 255, 160)); dr.text((2, Y + 2), str(int(gy)), fill=(0, 0, 160, 255)); gy += grid
cv.convert('RGB').save(out, quality=88)
