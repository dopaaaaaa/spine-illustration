"""Fixed-crop contact sheets. Drawing is confined to separate evidence sheets."""
import math
from pathlib import Path
from PIL import Image, ImageOps, ImageFont, ImageDraw

BG = (31,35,44)
SLATE = (136,136,136)
INK = (241,244,250)
TEAL = (113,232,209)


def font(size):
    for f in ("msyh.ttc", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f,size)
        except OSError:
            pass
    return ImageFont.load_default()


def rgb(source):
    if isinstance(source,Image.Image):
        im = source.convert("RGBA")
    else:
        with Image.open(source) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGBA")
    if not im.getchannel("A").getbbox():
        raise ValueError("整帧透明，不能作为造型证据")
    bg = Image.new("RGB", im.size, SLATE)
    bg.paste(im, mask=im.getchannel("A"))
    return bg


def box(im, frac):
    left,top,right,bottom = frac
    if not 0 <= left < right <= 1 or not 0 <= top < bottom <= 1:
        raise ValueError("局部框需要 [左,上,右,下]，均在 0 到 1 之间")
    result=tuple(round(v*dim) for v,dim in zip(frac,im.size*2))
    if result[2]<=result[0] or result[3]<=result[1]:
        raise ValueError("局部框小于一个像素")
    return result


def board(dst, cells, cols, width=380, height=400, title="", accent=()):
    cells = list(cells)
    nrows = math.ceil(len(cells)/cols)
    top = 48 if title else 4
    pad, band = 6, 35
    out = Image.new("RGB", (cols*(width+pad)+pad, top+nrows*(height+pad+band)+pad), BG)
    draw = ImageDraw.Draw(out)
    if title:
        draw.text((12,5),title, TEAL,font(24))
    small = font(18)
    for i,(label,src) in enumerate(cells):
        x = pad+(i%cols)*(width+pad)
        y = top+(i//cols)*(height+band+pad)
        draw.text((x+6,y),label, TEAL if i in accent else INK, small)
        im = ImageOps.contain(rgb(src), (width,height), Image.Resampling.LANCZOS)
        out.paste(im,(x+(width-im.width)//2,y+band+(height-im.height)//2))
    out.save(dst)


def source_board(root, original, ref, hint):
    cells = [("SOURCE",original)]
    if ref:
        cells.append(("POSE GUIDE",ref))
    if hint:
        cells.append(("PRINCIPLE ONLY",hint))
    board(root/"01-source.png",cells,len(cells),530,545,accent=(0,))


def inspection(root, original, ref, views):
    cells = [("SOURCE",original)]
    if ref:
        cells.append(("POSE GUIDE",ref))
    cells.append(("X   /   PEAK",views["peak"]))
    board(root/"02-overview.png",cells,len(cells),520,555,accent=(len(cells)-1,))
    for group,fn in (("context","03-path"), ("isolate","04-layers"), ("guard","05-check")):
        if views.get(group):
            others = list(views[group].items())
            if group=="isolate":
                others.insert(0,("X   /   PEAK",views["peak"]))
            width = 432 if group=="isolate" else 330
            cols = min(len(others),4 if len(others) in (4,7,8) else 3)
            board(root/(fn+".png"),others,cols,width,int(width*1.1))


def guides(dst, image, crop, lines):
    """Separate technical board: left untouched, right proposed path and anchors."""
    peak = rgb(image)
    x,y,x2,y2 = box(peak,crop)
    clean = peak.crop((x,y,x2,y2))
    scale = 630 / max(clean.size)
    pic = clean.resize(tuple(max(1,round(v*scale)) for v in clean.size),Image.Resampling.LANCZOS)
    marked = pic.copy()
    draw = ImageDraw.Draw(marked)
    for line in lines:
        color = {"move":"#fc485e","lock":"#22d0bd"}[line["kind"]]
        path = [((a*peak.width-x)*scale,(b*peak.height-y)*scale) for a,b in line["points"]]
        if len(path)<2 or not all(0<=u<pic.width and 0<=v<pic.height for u,v in path):
            raise ValueError("每条结构线至少两个点，且须在局部框内。坐标按未裁的定点图归一化")
        draw.line(path,"#21212e",6,joint="curve")
        draw.line(path,color,3,joint="curve")
        if line["kind"]=="move":
            u,v = path[-1]
            angle = math.atan2(v-path[-2][1],u-path[-2][0])
            draw.polygon([(u,v)]+[(u-15*math.cos(angle+a),v-15*math.sin(angle+a)) for a in (-.45,.45)],color)
    board(dst,[("X   /   DETAIL",pic),("RED   move      TEAL   protect",marked)],2,*pic.size)


def compare(folder, original, ref, pair, crop, controls, neutral=False):
    refrow = ([("REST" if neutral else "SOURCE",original)] if original else []) + ([("POSE GUIDE",ref)] if ref else [])
    order = list(pair.items())
    cells = refrow + [(label, item["peak"]) for label,item in order]
    board(folder/"A-full.png",cells,len(cells),440,480,accent=(len(cells)-2,len(cells)-1))
    def zoom(src):
        im = rgb(src)
        return im.crop(box(im,crop))
    cells = [(label,zoom(item["peak"])) for label,item in order]
    board(folder/"B-focus.png",cells,2,690,510)
    for group,fn in (("context","C-path"), ("isolate","D-layers"), ("guard","E-check")):
        keys = list(order[0][1].get(group,{}))
        if not keys:
            continue
        cols = min(4,len(keys))
        cells = []
        for k in range(0,len(keys),cols):
            for label,item in order:
                row = [(f"{label}   /   {j:02d}",item[group][p]) for j,p in enumerate(keys[k:k+cols],k+1)]
                cells.extend(row+[("",Image.new("RGB",(40,40),BG))]*(cols-len(row)))
        dim = 340 if group=="context" else 360
        board(folder/(fn+".png"),cells,cols,dim,int(dim*1.08))
    tests = [(f"{num}   /   {side}",zoom(pair[label]["peak"]))
             for num,labels in enumerate(controls,1) for side,label in zip("LR",labels)]
    board(folder/"F-repeat.png",tests,2,558,355)
