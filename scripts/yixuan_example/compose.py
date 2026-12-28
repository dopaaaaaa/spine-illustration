import json, sys
from PIL import Image
from example_paths import BASE, IMG
d = json.loads(BASE.read_text(encoding='utf-8-sig'))
sk = d['skeleton']
W, H = int(sk['width']), int(sk['height'])
X0, Y0 = sk['x'], sk['y']
att = d['skins'][0]['attachments']
S = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12
only = sys.argv[2].split(',') if len(sys.argv) > 2 and sys.argv[2] not in ('', '-') else None
out = sys.argv[3] if len(sys.argv) > 3 else 'setup.png'
canvas = Image.new('RGBA', (int(W*S), int(H*S)), (128, 128, 128, 255))
lines = []
for s in d['slots']:
    n = s['name']
    if only and not any(n.startswith(p) for p in only):
        continue
    a = att[n][s['attachment']]
    im = Image.open(IMG / (s['attachment'] + ".png")).convert('RGBA')
    w, h = a['width'], a['height']
    im = im.resize((max(1, int(w*S)), max(1, int(h*S))))
    cx, cy = a.get('x', 0), a.get('y', 0)
    px = (cx - w/2 - X0) * S
    py = (H - (cy + h/2 - Y0)) * S
    canvas.alpha_composite(im, (int(px), int(py)))
    lines.append('%-12s c=(%7.1f,%7.1f) wh=(%5d,%5d)' % (n, cx, cy, w, h))
canvas.convert('RGB').save(out)
open('slots.txt', 'w', encoding='utf-8').write('\n'.join(lines))
