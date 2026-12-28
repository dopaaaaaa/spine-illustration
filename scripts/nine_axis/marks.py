"""Portable face-marks I/O. Coordinates stay in original image pixels."""
import base64
import io
import json
import math
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

LABELS = dict(axis='面部中线', outline='脸部轮廓', eyeL='左眼轮廓', irisL='左瞳中心',
              browL='左眉毛', eyeR='右眼轮廓', irisR='右瞳中心', browR='右眉毛',
              nose='鼻尖', mouth='嘴线', chin='下巴', earL='左耳根', earR='右耳根')
DIRECTION = 'source_pixels_top_left_x_right_y_down'
ORDER = ['额头中央', '眉心', '鼻尖', '唇中', '下巴']
FACES = Path(__file__).resolve().parents[2] / 'assets' / 'face-marks.html'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, data, *, pretty=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(data, (str, bytes)):
        data = json.dumps(data, ensure_ascii=False, allow_nan=False,
                          indent=2 if pretty else None, separators=(',', ':'))
    with path.open('xb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf8'))


def rel(p, folder):
    try:
        return Path(os.path.relpath(Path(p).resolve(), Path(folder).resolve())).as_posix()
    except ValueError:
        return Path(p).resolve().as_posix()


def new(image, title, marks=None):
    im = ImageOps.exif_transpose(image).convert('RGBA')
    buf = io.BytesIO()
    im.save(buf, format='PNG')
    return dict(format='face-marks', version=1, name=title,
                image=dict(width=im.width, height=im.height,
                           dataUrl='data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()),
                coordinates=DIRECTION, leftRight='viewer', labels=LABELS, axisOrder=ORDER, active='axis',
                closed=['eyeL', 'eyeR'], marks={k:(marks or {}).get(k, []) for k in LABELS},
                review={'pending':[k for k in LABELS if (marks or {}).get(k)]})


def check_points(marks, size=None):
    if not isinstance(marks, dict):
        raise ValueError('缺少 marks 字典')
    unknown = set(marks) - set(LABELS)
    if unknown:
        raise ValueError('不识别的五官组 ' + ', '.join(sorted(unknown)))
    for key, pts in marks.items():
        if not isinstance(pts, list):
            raise ValueError('需使用点数组 ' + key)
        for p in pts:
            if (not isinstance(p, list) or len(p) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in p)):
                raise ValueError('坐标错误 ' + key)
            if size and not all(0 <= v <= hi for v, hi in zip(p, size)):
                raise ValueError(f'{key} 点 {p} 超出原图 {size}')
    return {k:marks.get(k, []) for k in LABELS}


def average(pts):
    return [sum(col)/len(pts) for col in zip(*pts)]


def validate(data, for_build=False):
    if (data.get('format') != 'face-marks' or data.get('version') not in (1, 2)
            or data.get('leftRight', 'viewer') != 'viewer'
            or data.get('coordinates', DIRECTION) != DIRECTION):
        raise ValueError('请使用原图左上坐标、画面左右的 face-marks JSON')
    pic = data['image']
    fmt, encoded = pic['dataUrl'].split(',', 1)
    if fmt.lower() not in {'data:image/'+f+';base64' for f in ('png','jpg','jpeg','webp','bmp')}:
        raise ValueError('请内嵌 PNG/JPEG/WebP/BMP 原图')
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as source:
        im = ImageOps.exif_transpose(source).convert('RGBA')
    if im.size != (pic['width'], pic['height']):
        raise ValueError(f'截图尺寸不符，解码后为 {im.size}')
    m = check_points(data['marks'], im.size)
    notes, need = [], []
    eyes = []
    for side in 'LR':
        pts = m['iris'+side] or m['eye'+side]
        if not pts:
            need.append('画面' + ('左' if side=='L' else '右') + '瞳心或眼轮廓')
        else:
            eyes.append(average(pts))
        if len(m['eye'+side]) < 3:
            notes.append('缺完整眼外形 ' + side)
    if len(eyes) == 2 and (eyes[0][0] >= eyes[1][0] or math.dist(*eyes) < 1):
        need.append('按画面区分左右，两只眼不能重叠或互换')
    if not (m['chin'] or len(m['outline']) >= 3):
        need.append('下巴点或下颌轮廓')
    if len(m['outline']) < 5:
        notes.append('脸部轮廓较少，请对照两侧脸颊与下颌')
    if for_build and need:
        raise ValueError('需补充或校正：' + '，'.join(need))
    pending = data.get('review', {}).get('pending', [])
    if pending:
        notes.append('模板点待校对 ' + ' '.join(str(x) for x in pending))
    return im, m, {'size':list(im.size), 'points':sum(map(len, m.values())),
                   'groups':{k:len(v) for k,v in m.items()}, 'missing':need, 'notes':notes}


def overlay(im, m):
    im = im.convert('RGBA')
    out = Image.new('RGB', im.size, '#9BAABC')
    out.paste(im, mask=im.getchannel('A'))
    draw = ImageDraw.Draw(out)
    r = max(2, round(min(out.size)/320))
    for k, pts in m.items():
        if not pts:
            continue
        col = ('#40eee0' if k.endswith('L') else '#f8b567' if k.endswith('R')
               else '#fafcff' if k=='outline' else '#ff6b92')
        line = [tuple(p) for p in pts]
        if k in ['eyeL','eyeR'] and len(line)>2:
            line.append(line[0])
        if len(line)>1:
            draw.line(line, '#222638', width=r+2)
            draw.line(line, col, width=r)
        for x,y in pts:
            draw.ellipse([x-r-1,y-r-1,x+r+1,y+r+1], fill=col, outline='#222638')
    return out


def save_image(image, path):
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    write(path, buf.getvalue())


def render_tool(path, seed=None):
    template = FACES.read_text('utf8')
    marker = '<!--TURN9_SEED-->'
    if template.count(marker) != 1:
        raise ValueError('标注台模板版本不匹配')
    if seed is not None:
        validate(seed)
        encoded = json.dumps(seed, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        encoded = encoded.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
        template = template.replace(marker, '<script id="turn9Seed" type="application/json">'+encoded+'</script>')
    write(path, template)


def load_targets(items, root):
    targets = []
    for row in items:
        x,y,wt = float(row['x']),float(row['y']),float(row.get('weight',1))
        if not (-1<=x<=1 and -1<=y<=1 and 0<=wt<=1):
            raise ValueError('参考 xy 须在 [-1,1]，可信度须在 [0,1]')
        if 'file' in row:
            item = read(root/row['file'])
            if item.get('format')=='face-marks':
                _, pts, _ = validate(item)
            else:
                pts = check_points(item.get('marks',item))
        else:
            pts = check_points(row['marks'])
        a,b,c,d,e,f = map(float,row.get('to_source',[1,0,0,0,1,0]))
        if not all(math.isfinite(k) for k in [a,b,c,d,e,f]) or abs(a*e-b*d)<1e-12:
            raise ValueError('参考帧到原画的仿射变换无效')
        mapped = {k:[[a*u+b*v+c,d*u+e*v+f] for u,v in ps] for k,ps in pts.items() if ps}
        if mapped and wt>0 and (x or y):
            targets.append(dict(x=x,y=y,weight=wt,marks=mapped))
    return targets

