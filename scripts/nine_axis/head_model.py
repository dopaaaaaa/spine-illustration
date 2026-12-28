"""Orthographic geometry registration for the split bald head and wig. Pure NumPy/Pillow."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from . import marks
from .surface import Surface

def fingerprint(im):
    return hashlib.sha256(im.convert("RGBA").tobytes()).hexdigest()

def obj(path):
    """Read geometry only. No external materials or textures are loaded."""
    if path.suffix.lower()!=".obj":
        raise ValueError("请将光头和假发各自导出为独立、三角化的 OBJ。保留原始模型。")
    pts=[]; triangles=[]
    with path.open(encoding="utf-8-sig",errors="replace") as fp:
        for line in fp:
            row=line.partition("#")[0].split()
            if not row:
                continue
            if row[0]=="v":
                pts.append(list(map(float,row[1:4])))
            elif row[0]=="f":
                ix=[int(x.split("/")[0]) for x in row[1:]]
                if not ix or 0 in ix:
                    raise ValueError("OBJ 顶点下标错误")
                ix=[i-1 if i>0 else len(pts)+i for i in ix]
                triangles.extend([ix[0],b,c] for b,c in zip(ix[1:],ix[2:]))
    v=np.array(pts,float); f=np.array(triangles,int)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or not len(f)
            or f.min()<0 or f.max()>=len(v) or not (np.ptp(v,axis=0)>0).all()):
        raise ValueError("OBJ 需要可用的三维顶点和面 "+path.name)
    return v,f

def raster(v,f,size):
    w,h=size
    front=np.full((h,w),-np.inf,np.float32)
    back=np.full_like(front,np.inf)
    for a,b,c in v[f]:
        lo=np.maximum(np.ceil(np.minimum(np.minimum(a,b),c)[:2]).astype(int),0)
        hi=np.minimum(np.floor(np.maximum(np.maximum(a,b),c)[:2]).astype(int),[w-1,h-1])
        if (hi<lo).any():
            continue
        p,q=b-a,c-a
        det=p[0]*q[1]-p[1]*q[0]
        if abs(det)<1.e-9:
            continue
        left,top=lo; right,bottom=hi+1
        x=np.arange(left,right)-a[0]; y=(np.arange(top,bottom)-a[1])[:,None]
        u=(x*q[1]-y*q[0])/det
        t=(y*p[0]-x*p[1])/det
        ok=(u>=-1e-6)&(t>=-1e-6)&(t+u<=1+1.e-6)
        z=a[2]+u*p[2]+t*q[2]
        s=front[top:bottom,left:right]; r=back[top:bottom,left:right]
        np.maximum(s,z,out=s,where=ok)
        np.minimum(r,z,out=r,where=ok)
    if not np.isfinite(front).any():
        raise ValueError("模型在画面外或退化，请核对轴向、缩放和偏移")
    front[~np.isfinite(front)]=np.nan
    back[~np.isfinite(back)]=np.nan
    return front,back

def smooth(a,rad):
    # Three normalized box filters avoid leaking invalid pixels across the silhouette.
    good=np.isfinite(a)
    z=np.where(good,a,0.).astype(float)
    w=good.astype(float)
    def blur(x):
        for axis in [0,1]*3:
            r=x if axis==0 else x.T
            u=np.pad(r,((rad+1,rad),(0,0))).cumsum(axis=0)
            b=(u[2*rad+1:]-u[:-2*rad-1])/(2*rad+1)
            x=b if axis==0 else b.T
        return x
    count=blur(w)
    return np.where(count>.18,blur(z)/np.maximum(count,.01),np.nan).astype("f4")

def xyz(raw,axes):
    if sorted(k.lstrip("-") for k in axes)!=["x","y","z"] or any(k not in ("x","y","z","-x","-y","-z")for k in axes):
        raise ValueError("axes 按向右、向下、朝观察者填写有符号的三个不同 OBJ 轴")
    return np.column_stack([raw[:,"xyz".index(k[-1])]*(-1 if k[0]=="-" else 1) for k in axes])

def rotation(angles):
    a,b,c=np.radians(angles)
    x,y,z=np.sin([a,b,c]); X,Y,Z=np.cos([a,b,c])
    return (np.array([[Z,-z,0],[z,Z,0],[0,0,1]]) @ np.array([[1,0,0],[0,Y,-y],[0,y,Y]]) @
            np.array([[X,0,x],[0,1,0],[-x,0,X]]))

def aligned(v,t,points):
    q=xyz(v-np.asarray(t["origin"]),t["axes"])@rotation(t["angles"]).T
    sc=np.array(t["scale"],float); pos=np.array(t["offset"],float)
    if sc.shape!=(3,) or pos.shape!=(3,) or (sc<=0).any() or not np.isfinite([sc,pos]).all():
        raise ValueError("scale、offset 需要三项，比例须大于 0")
    v=q*sc+pos
    if not np.isfinite(v).all():
        raise ValueError("无效模型变换")
    report={"vertices":len(v),"matched":0}
    if points:
        # Each pair maps a point on the initial projection to a point on the illustration.
        pairs=np.asarray(points,float)
        if pairs.ndim!=2 or pairs.shape[1]!=4 or len(pairs)<3 or not np.isfinite(pairs).all():
            raise ValueError("pairs 需要至少三对 [模型图x,模型图y,原画x,原画y]")
        a,b=pairs[:,:2],pairs[:,2:]
        x=a-a.mean(0); y=b-b.mean(0)
        if np.linalg.matrix_rank(x)<2 or np.linalg.matrix_rank(y)<2:
            raise ValueError("同名点不能共线")
        u,s,w=np.linalg.svd(x.T@y)
        Q=u@w
        ratio=s.sum()/np.sum(x*x)
        if np.linalg.det(Q)<=0 or not .5<ratio<2:
            raise ValueError("同名点疑似镜像或尺度差过大，请重查朝向和初配")
        v[:,:2]=(v[:,:2]-a.mean(0))@Q*ratio+b.mean(0)
        v[:,2]=(v[:,2]-pos[2])*ratio+pos[2]
        d=np.linalg.norm(x@Q*ratio-y,axis=1)
        report.update(matched=len(d),rmsPx=round(float(np.mean(d*d)**.5),3),maxPx=round(float(d.max()),3))
    return v,report

def shade(z):
    valid=np.isfinite(z)
    low,high=np.nanpercentile(z,[3,97])
    t=np.clip((np.nan_to_num(z,nan=float(low))-low)/max(high-low,1.e-5),0,1)
    u=np.stack([50+197*t,91+143*t,146+71*t],-1)
    u[~valid]=[42,44,50]
    return Image.fromarray(u.astype('uint8'))

def plate(cells,out,columns=3):
    w,h=365,406
    p=Image.new("RGB",(w*columns,h*((len(cells)+columns-1)//columns)),"#292c34")
    draw=ImageDraw.Draw(p)
    for i,(name,img) in enumerate(cells):
        v=ImageOps.contain(img.convert("RGB"),(w-8,h-26))
        x,y=i%columns*w,i//columns*h
        p.paste(v,(x+(w-v.width)//2,y+22+(h-22-v.height)//2))
        draw.text((x+9,y+4),name,fill='white')
    p.save(out)

def load_marks(p):
    im,m,_=marks.validate(marks.read(p),for_build=True)
    return im,Surface(m,{},None)

def prepare(ann,out,head,wig):
    if not head and not wig:
        raise ValueError("请指定分开的 --head 光头 OBJ 或 --wig 假发 OBJ")
    im,s=load_marks(ann)
    cfg={"source":fingerprint(im),"size":list(im.size)}
    options=[["x","-y","z"],["-x","-y","-z"],["-z","-y","x"],["z","-y","-x"],
             ["x","-z","-y"],["-x","-z","y"]]
    shots=[]; seen=set()
    for part,p in (("head",head),("wig",wig)):
        if not p:
            continue
        raw,f=obj(p)
        sig=hashlib.sha256(raw.tobytes()).hexdigest()
        if sig in seen:
            raise ValueError("光头与假发重复，需要两份独立几何体")
        seen.add(sig)
        origin=(raw.min(0)+raw.max(0))*.5
        center=s.origin+np.array([0.,-.19*s.width])@s.R.T
        for axes in options:
            q=xyz(raw-origin,axes)
            ratio=330/max(np.ptp(q[:,:2],axis=0))
            z,_=raster(q*ratio+[180,180,0],f,(360,360))
            shots.append((part+"   "+" ".join(axes),shade(z)))
        scale=s.width*(1.16 if part=='head' else 1.66)/np.ptp(raw[:,0])
        cfg[part]=dict(file=os.path.relpath(p.resolve(),out.resolve()) if p.resolve().drive==out.resolve().drive else str(p.resolve()),
                       axes=options[0],origin=origin.tolist(),angles=[0.,0.,s.roll_deg],
                       scale=[scale]*3,offset=[*center,0.],pairs=[])
    out.mkdir(parents=True,exist_ok=False)
    marks.write(out/"camera.json",cfg,pretty=True)
    plate(shots,out/"views.png")
    print("核对光头与假发在 views.png 的身份及方向，调整 camera.json 后执行 project。")

def project(ann,config,out):
    im,s=load_marks(ann); size=im.size
    cfg=marks.read(config)
    if cfg.get("source")!=fingerprint(im) or cfg.get("size")!=list(size):
        raise ValueError("配准源图已变化，请重做模型配准")
    art=Image.new("RGB",size,"#858890")
    rgba=im.convert("RGBA");art.paste(rgba,mask=rgba.getchannel("A"))
    arrays={"source":np.array(cfg["source"]),"size":np.array(size)}
    info={};shots=[];layers={};signatures=set()
    for part in ("head","wig"):
        if part not in cfg:
            continue
        t=cfg[part]
        path=(config.parent/t["file"]).resolve(strict=True)
        v,f=obj(path)
        sig=hashlib.sha256(v.tobytes()).hexdigest()
        if sig in signatures:
            raise ValueError("光头与假发是相同几何体，请分开提供")
        signatures.add(sig)
        p,stat=aligned(v,t,t.get("pairs"))
        z,back=raster(p,f,size)
        stat.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    depthRange=[float(np.nanmin(back)),float(np.nanmax(z))],
                    projectedPixels=int(np.isfinite(z).sum()))
        if (np.ptp(p[:,2])<.08*s.width or np.ptp(p[:,2])>4.5*s.width or
            stat['projectedPixels']<.015*s.width**2):
            raise ValueError(part+" 投影过小或深度异常，核对轴向、单位与缩放")
        info[part]=stat
        rad=max(1,round(.031*s.width))
        if part=="head":
            # Only use the facing surface for feature relief. The jaw uses actual mesh sections.
            arrays['head']=smooth(np.where(z>.015*s.width,z,np.nan),rad)
            arrays['points']=p.astype("f4")
            arrays['edges']=np.unique(np.sort(np.stack([f.ravel(),np.roll(f,1,axis=1).ravel()],1),axis=1),axis=0)
        else:
            arrays['wig']=smooth(z,rad)
            arrays['rear']=smooth(back,rad)
        model=shade(z)
        layers[part]=model
        shots.extend([(part+"  /  projection",model),(part+"  /  overlay",Image.blend(art,model,.41)),(part+"  /  source",art)])
    if not info:
        raise ValueError("camera.json 缺少模型")
    arrays["meta"]=np.array(json.dumps(info))
    out.mkdir(exist_ok=False,parents=True)
    for part,img in layers.items():
        img.save(out/(part+".png"))
    plate(shots,out/"registration.png")
    np.savez_compressed(out/"geometry.npz",**arrays)
    marks.write(out/"projection.json",info,pretty=True)
    print("已投影",", ".join(info),"。核对 registration.png，确认后在计划中使用 headModel.file。")

def main():
    parser=argparse.ArgumentParser(description="光头 + 假发分别配准到原画。OBJ 只读取几何，不改模型。")
    sub=parser.add_subparsers(required=True,dest="cmd")
    for name in ("prepare","project"):
        p=sub.add_parser(name)
        p.add_argument("--marks",type=Path,required=True)
        p.add_argument("--out",type=Path,required=True)
        if name=="prepare":
            p.add_argument("--head",type=Path)
            p.add_argument("--wig",type=Path)
        else:
            p.add_argument("camera",type=Path)
    a=parser.parse_args()
    if a.cmd=="prepare": prepare(a.marks,a.out,a.head,a.wig)
    else: project(a.marks,a.camera,a.out)
