"""Split a clean contact sheet or pick video frames, without assuming registration."""
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
from .marks import save_image, write
from .channels import XY

ORDER=(7,8,9,4,5,6,1,2,3)


def _video(source,frames,count):
    try:
        import cv2
    except ImportError as e:
        raise ValueError('只在抽取视频帧时需 opencv-python，也可先提供已抽好的关键帧') from e
    v=cv2.VideoCapture(str(source))
    if not v.isOpened():
        raise ValueError('无法解码视频，可提供原始关键帧')
    try:
        n=int(v.get(cv2.CAP_PROP_FRAME_COUNT))
        if count:
            if n<1:
                raise ValueError('读不到总帧数，请改用 --frames 指定帧号')
            count=min(n,count)
            frames=[round(i*(n-1)/max(1,count-1)) for i in range(count)]
        if min(frames)<0 or n>0 and max(frames)>=n:
            raise ValueError(f'视频帧号从 0 起算，视频总帧数 {n}')
        # Decode sequentially to avoid imprecise keyframe seeks.
        needed=set(frames)
        pics={}
        for i in range(max(frames)+1):
            if not v.grab():
                raise ValueError(f'未能读取第 {i} 帧')
            if i in needed:
                ok,a=v.retrieve()
                if not ok:
                    raise ValueError(f'未能解码第 {i} 帧')
                p=Image.fromarray(cv2.cvtColor(a,cv2.COLOR_BGR2RGB))
                if count:
                    p.thumbnail((320,310),Image.Resampling.LANCZOS)
                pics[i]=p
        return [pics[i] for i in frames],frames
    finally:
        v.release()


def prepare(source,out,frames=None,count=None):
    source=Path(source).resolve(strict=True)
    if count and not 2<=count<=72:
        raise ValueError('--sample 允许 2 至 72 帧')
    if count or frames:
        pics,indices=_video(source,frames,count)
    else:
        with Image.open(source) as src:
            im=ImageOps.exif_transpose(src).convert('RGBA')
        if min(im.size)<6:
            raise ValueError('参考图不足以分九格')
        x=[round(im.width*i/3) for i in range(4)]
        y=[round(im.height*i/3) for i in range(4)]
        pics=[im.crop((x[i],y[j],x[i+1],y[j+1])) for j in range(3) for i in range(3)]
        indices=[None]*9
    cols=6 if count else 3
    w,h=(240,224) if count else (380,358)
    sheet=Image.new('RGB',(cols*w,((len(pics)+cols-1)//cols)*h),'#1c2734')
    draw=ImageDraw.Draw(sheet)
    targets=[]
    for j,(im,n) in enumerate(zip(pics,indices)):
        x,y=(j%cols)*w,(j//cols)*h
        title=f'frame {n}' if n is not None else ''
        if not count:
            k=ORDER[j]
            title=f'{k}   {title}'
            save_image(im,out/f'pose-{k}.png')
            if k!=5:
                a,b=XY[k-1]
                targets.append(dict(x=a,y=b,weight=.8,marks={},to_source=[1,0,0,0,1,0]))
        draw.text((x+8,y+4),title,fill='#d5f7fe')
        thumb=im.convert('RGBA')
        thumb.thumbnail((w-2,h-23),Image.Resampling.LANCZOS)
        sheet.paste(thumb,(x+(w-thumb.width)//2,y+21),thumb.getchannel('A'))
    if not count:
        write(out/'targets-template.json',targets,pretty=True)
        print('仅拆帧。对当前输出目录运行 track --marks 标注.json --jaw，或量取可信对应点后写入 plan.targets。')
    save_image(sheet,out/'contact.png')
    print('参考拼图',out/'contact.png')
    return 0

