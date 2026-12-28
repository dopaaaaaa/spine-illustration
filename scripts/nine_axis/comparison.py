"""Visually compare the actual reopened rig against independent, registered images."""
from __future__ import annotations
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw
from . import marks
from .channels import XY,motion,order


def register_frames(path,manifest,pics,size):
    """Keep cropped references in the work folder. Never copy them to images/."""
    w,h=size
    pad=.12*max(w,h)
    view=np.array([-pad,-pad,w+pad,h+pad],float)
    zoom=min(1.,620./max(w+2*pad,h+2*pad))
    target=tuple(max(1,round(i*zoom)) for i in (w+2*pad,h+2*pad))
    manifest.update(cropScreen=view.tolist(),sourceSize=[w,h])
    for i,(pic,frame) in enumerate(zip(pics,manifest['frames'])):
        mat=np.asarray(manifest['sourceToCenter'],float).reshape(2,3)
        shift=mat[:,:2]@view[:2]+mat[:,2]+frame.get('driftPx',[0.,0.])
        ratio=(view[2:]-view[:2])/target
        inv=np.column_stack([mat[:,:2]*ratio,shift])
        registered=pic.convert('RGBA').transform(target,Image.Transform.AFFINE,
                             tuple(inv.ravel()),resample=Image.Resampling.BICUBIC)
        file=f'registered/r{i:03d}.png'
        marks.save_image(registered,path/file)
        frame['registered']=file


def attach(raw,info,plan,path,saved):
    """Make exact non-grid probes when the reference video missed the pad corners."""
    root=Path(path).resolve(strict=True)
    f=root/'tracking.json'
    if not f.is_file():
        raise ValueError('对照需要 track 生成的 tracking.json')
    data=marks.read(f)
    if data.get('marksSha256')!=hashlib.sha256(saved.read_bytes()).hexdigest() or not data.get('cropScreen'):
        raise ValueError('对照使用了不同的标注或旧测量结果，请用同一标注重跑 track')
    views=[]
    training={tuple(t['xy']) for t in info.get('fit',{}).get('training',{}).get('views',[])}
    held={tuple(t['xy']) for t in info.get('fit',{}).get('holdout',{}).get('views',[])}
    for i,v in enumerate(data['frames']):
        row=v['view']
        xy=[float(row[k]) for k in ('x','y')]
        if any(not -1.<=z<=1. for z in xy):
            raise ValueError('对照姿态超出控制框')
        file=v.get('registered','')
        actual=(root/file).resolve(strict=True)
        if not actual.is_file() or not actual.is_relative_to(root/'registered') or actual.suffix!='.png':
            raise ValueError('需使用测量目录中已配准的图片')
        views.append(dict(xy=xy,file=file,index=i,
                    label='F'+str(row['frame']) if 'frame' in row else 'P'+str(i+1),
                    holdout=tuple(xy) in held and tuple(xy) not in training,center=(i==data['center'])))
    if not 2<=len(views)<=161:
        raise ValueError('请选择中心和 1 至 160 个对照姿态')
    regular=all(tuple(v['xy']) in XY for v in views)
    if regular:
        for v in views:
            v['index']=XY.index(tuple(v['xy']))+1
            v['label']='P'+str(v['index'])
    else:
        name='检查_参考位置'
        if name in raw['animations']:
            raise ValueError('已有同名动画 '+name)
        route=[(i,*v['xy']) for i,v in enumerate(views)]
        raw['animations'][name]=motion(route,info['extent'],info['fps'],True)
        raw['animations']=dict(sorted(raw['animations'].items(),key=order))
        info['tests'][name]=name
    info['comparison']=dict(views=views,job='nine' if regular else 'reference',
                     manifestSha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                     registeredBox=data['cropScreen'],size=data['sourceSize'])


def sheet(folder,info,plan,pics,jobs,out):
    """Show exactly corresponding pad coordinates. Never realign by moving features."""
    report=info['comparison']
    job=next(j for j in jobs if j['id']==report['job'])
    left,top,right,bottom=plan['box']
    w,h=report['size']
    l,t,r,b=job['box']
    sx,sy=(right-left)/w,(top-bottom)/h
    u0,v0,u1,v1=report['registeredBox']
    unit=min(1.,286./max(u1-u0,v1-v0))
    width,height=[max(1,round(z*unit)) for z in (u1-u0,v1-v0)]
    views=report['views']
    cols=3 if len(views)<=12 else 4
    if len(views)>36:
        # Always show holdouts and the neutral face. Keep the rest for inspection.
        choose=list(dict.fromkeys([i for i,v in enumerate(views) if v['holdout'] or v['center']]+
                                  np.linspace(0,len(views)-1,36,dtype=int).tolist()))[:36]
        views=[views[i] for i in sorted(choose)]
    report['sheetCount']=len(views)
    size=(width,height)
    cw=width*2+13
    ch=height+28
    board=Image.new('RGB',(cw*cols,ch*((len(views)+cols-1)//cols)),'#172331')
    pen=ImageDraw.Draw(board)
    for i,v in enumerate(views):
        x,y=i%cols*cw,i//cols*ch
        with Image.open(Path(folder)/v['file']) as pic:
            ref=pic.convert('RGBA').resize(size,Image.Resampling.LANCZOS)
        with Image.open(pics[report['job']][v['index']]) as pic:
            px,py=pic.width/round(r-l),pic.height/round(t-b)
            delta=(left-round(l)+u0*sx, round(b)+round(t-b)-top+v0*sy)
            actual=pic.convert('RGBA').transform(size,Image.Transform.AFFINE,
               ((u1-u0)*sx*px/width,0,delta[0]*px,0,(v1-v0)*sy*py/height,delta[1]*py),
               resample=Image.Resampling.BICUBIC)
        for j,tile in enumerate((ref,actual)):
            target=(x+j*(width+3),y+21)
            board.paste(tile,target,tile.getchannel('A'))
        tag='HOLD' if v['holdout'] else 'CENTER' if v['center'] else 'REF'
        pen.text((x+4,y+4),f'{tag}  {v["label"]}   ({v["xy"][0]:+.2f}, {v["xy"][1]:+.2f})',
                 fill='#f5b269' if v['holdout'] else '#b5d7ff')
        pen.text((x+width+7,y+4),'SPINE',fill='#83e0ce')
    marks.save_image(board,out/'reference.png')
    report['sheet']='reference.png'

