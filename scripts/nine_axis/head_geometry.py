"""Condition turn9 on measured head sections and low-frequency, separate wig layers."""
from pathlib import Path
import hashlib
import json
import numpy as np
from .head_model import fingerprint
from .surface import Surface, _gate

def load(spec, folder, image, m, opt, inputs):
    if not isinstance(spec,dict) or not isinstance(spec.get('file'),str):
        raise ValueError("headModel.file 需指向 spine_model.py 的 geometry.npz")
    if set(spec)-{"file","jawMix","wigMix","limits","sections","faceMinZ"}:
        raise ValueError("未知 headModel 参数")
    cfg={"jawMix":.52,"wigMix":.52,"sections":148,"faceMinZ":.025,"limits":[.63,1.45],**spec}
    for n in ("jawMix","wigMix","faceMinZ"):
        if type(cfg[n]) not in (int,float) or not 0<=cfg[n]<=1:
            raise ValueError("headModel."+n+" 应在 0 到 1 之间")
    if type(cfg['sections']) is not int or not 24<=cfg["sections"]<=512:
        raise ValueError("sections 取 24 至 512 之间的整数")
    bounds=np.asarray(cfg['limits'],float)
    if bounds.shape!=(2,) or not .25<=bounds[0]<=1<=bounds[1]<=3.0:
        raise ValueError("limits 为覆盖 1 的局部伸缩范围")
    fn=folder/cfg["file"]
    inputs[cfg["file"]]=hashlib.sha256(fn.read_bytes()).hexdigest()
    with np.load(fn,allow_pickle=False) as z:
        if tuple(z['size'])!=image.size or str(z['source'])!=fingerprint(image):
            raise ValueError("头模配准使用了另一张图或裁框。请重做 project，不要拉伸深度图。")
        data={k:z[k] for k in z.files if k in ("head","points","edges","wig","rear")}
        meta=json.loads(str(z["meta"]))
    if not data or not set(meta).intersection({"head","wig"}):
        raise ValueError("没有模型几何数据")
    w=Surface(m,opt,None).width
    for n in ("head","wig","rear"):
        if n not in data:
            continue
        a=data[n]
        if a.shape!=image.size[::-1] or np.isinf(a).any() or not np.isfinite(a).any():
            raise ValueError(n+" 深度尺寸错误或无有效区域")
        data[n]=a/w
    if "head" in data:
        if opt.get('depth') is not None:
            raise ValueError("光头已提供深度，请移除重复的 options.depth")
        opt.update(depth=data["head"])
        opt.setdefault("depth_mix",.58)
    return data,cfg,meta

def _depth_map(z,s):
    # Fit a low-pass depth field rather than imprinting holes and stray tufts onto a card.
    stride=max(1,round(s.width*.017))
    z=z[::stride,::stride]
    ok=np.isfinite(z)
    val=np.stack([np.where(ok,z,0.),ok.astype(float)],-1)
    for ax in (0,1):
        v=val if ax==0 else val.swapaxes(0,1)
        t=np.arange(-7,8)
        w=np.exp(-.5*(t/3.)**2);w/=w.sum()
        p=np.pad(v,[(7,7),(0,0),(0,0)])
        v[:]=sum(q*p[i:i+len(v)]for i,q in enumerate(w))
    def sample(p,ref):
        xy=s.screen(p)/stride
        maxxy=np.array(val.shape[:2][::-1])-1
        inside=((xy>=0)&(xy<maxxy)).all(1)
        xy=np.clip(xy,0,maxxy-1.e-5)
        x,y=xy.astype(int).T
        u,v=(xy-np.stack((x,y),1)).T
        a=val[y,x]*(1-u[:,None])+val[y,x+1]*u[:,None]
        b=val[y+1,x]*(1-u[:,None])+val[y+1,x+1]*u[:,None]
        f,conf=(a*(1-v[:,None])+b*v[:,None]).T
        return ref+inside*_gate((conf-.16)/.52)*.25*np.tanh((f/np.maximum(conf,.05)-ref)/.25)
    return sample

class Model:
    def __init__(self,s,geometry):
        d,c,meta=geometry
        self.settings=c
        self.info={"sources":meta,"jawSections":0,"wigLayers":[],"configuration":c}
        self.s=s
        self.maps={}
        self.moves={}
        self.rows=None
        if 'wig' in d:
            self.maps={"front":_depth_map(d["wig"],s),"back":_depth_map(d["rear"],s)}
            self.info["wigLayers"]=list(self.maps)
        if 'head' in d:
            if s._depth is None and s.depth_mix:
                raise ValueError("光头深度与五官无有效重叠，请重做配准")
            if s.source_jaw is not None and c["jawMix"]>0:
                self.sections(d)
        self.info.update(relief=bool('head'in d and s._depth is not None),wigPrior=bool(self.maps and c['wigMix']))

    def sections(self,data):
        s=self.s; q=s.source_jaw
        v=data['points'];edge=data['edges']
        if v.ndim!=2 or v.shape[1]!=3 or edge.ndim!=2 or edge.shape[1]!=2 or edge.min()<0 or edge.max()>=len(v) or not np.isfinite(v).all():
            raise ValueError("头模顶点或边数据错误")
        p=np.column_stack((s.local(v[:,:2]),v[:,2]/s.width))
        a,b=p[edge].transpose(1,0,2)
        rows=[]; rings=[]
        for y in np.linspace(q[:,1].min(),s.chin[1],self.settings["sections"]):
            cross=(a[:,1]>y)!=(b[:,1]>y)
            u=a[cross]; h=b[cross]-u
            pts=u+h*((y-u[:,1])/h[:,1])[:,None]
            pts=pts[pts[:,2]>=self.settings["faceMinZ"]]
            if len(pts)>=4 and np.ptp(pts[:,0])>.035:
                rows.append(y);rings.append(pts)
        if len(rows)<self.settings["sections"]*.35:
            raise ValueError("头模下颌有效横切面不足。检查光头朝向、下颌遮挡、Z 原点及比例")
        self.rows=np.array(rows)
        self.ind=np.repeat(np.arange(len(rings)),list(map(len,rings)))
        self.p=np.vstack(rings)
        self.initial=self.support(self.p[:,:2])
        self.info["jawSections"]=len(rows)
        self.info["yCoverage"]=[float(min(rows)),float(max(rows))]

    def support(self,q):
        # Newly visible edges slide around the changing section. Use a soft extremum
        # so switching the supporting vertex never makes the outline pop.
        lr=[]
        for direction in (-1.,1.):
            u=direction*q[:,0]
            top=np.full(len(self.rows),-np.inf)
            np.maximum.at(top,self.ind,u)
            w=np.exp((u-top[self.ind])/.009)
            count=np.bincount(self.ind,w)
            lr.append(np.column_stack([np.bincount(self.ind,w*v)/count for v in q.T]))
        return np.array(lr)

    def delta(self,k):
        if k not in self.moves:
            a,b,c,d=k
            x,y,z=self.p.T
            q=np.column_stack([(1+c)*x+a*z,(1+d)*y-b*((1+c)*z-a*x)])
            diff=self.support(q)-self.initial
            t=self.rows
            w=np.exp(-.5*((t-t[:,None])/.023)**2)
            if len(self.moves)>1100:
                self.moves.clear()
            self.moves[k]=(w/w.sum(1,keepdims=True))@diff
        return self.moves[k]

    def jaw(self,p,k,base):
        if self.rows is None or not len(p):
            return base
        s=self.s; q=s.source_jaw
        x,y=p.T
        sides=self.delta(k)
        adjust=np.zeros_like(base)
        # Fade at the tip to keep one shared chin. Do not displace the mouth or irises separately.
        length=max(.1,s.chin[1]-self.rows[0])
        fade=_gate((y-self.rows[0])/.1)*_gate((s.chin[1]-y)/(.26*length))
        for side,c in enumerate((q[:len(q)//2+1],q[len(q)//2:])):
            c=c[np.argsort(c[:,1])]
            edge=np.interp(y,c[:,1],c[:,0])
            support=np.exp(-.5*((x-edge)/.105)**2)
            support*= _gate((y-c[0,1])/.10)*_gate((c[-1,1]-y)/.12)
            target=np.column_stack([np.interp(y,self.rows,v) for v in sides[side].T])
            adjust+=support[:,None]*.135*np.tanh((target-base)/.135)
        return base+fade[:,None]*adjust*self.settings["jawMix"]

    def depth(self,role,p,ref):
        if role not in self.maps or self.settings["wigMix"]<=0:
            return ref
        target=self.maps[role](p,ref)
        # A one-sided wig cannot provide reliable rear depth at a fringe crossing.
        if role=="back":
            target=np.minimum(target,-.012)
        elif role=="front":
            target=np.maximum(target,.10)
        return ref+self.settings["wigMix"]*(target-ref)

    def bound(self,role,p,x,y,raw):
        """Regularize a common screen-space motion field, not each attachment separately."""
        if role not in self.maps or self.settings["wigMix"]<=0 or not (x or y):
            return raw
        s=self.s
        key=(role,float(x),float(y))
        if not hasattr(self,"fields"):
            self.fields={}
            self.step=.057
            yy,xx=np.mgrid[-1.27:1.57:self.step,-1.34:1.38:self.step]
            self.shape=xx.shape
            self.low=np.array([xx.min(),yy.min()])
            self.domain=np.column_stack((xx.ravel(),yy.ravel()))
            self.pin=s._free(self.domain).reshape(self.shape+(1,))
            self.cache={r:s._basis_for(r,self.domain) for r in self.maps}
        if key not in self.fields:
            v=s._evaluate(role,self.domain,x,y,self.cache[role],limit=False)
            v=(v@s.R/s.width).reshape(self.shape+(2,))
            start=v.copy()
            lo,hi=self.settings['limits']
            for _ in range(9):
                p0=v[:-1,:-1]
                J=np.stack((v[:-1,1:]-p0,v[1:,:-1]-p0),-2)/self.step+np.eye(2)
                # Only decompose cells that may violate the singular value bounds.
                a=J[...,0,0]; b=J[...,0,1]; c=J[...,1,0]; d=J[...,1,1]
                m=.5*np.hypot(a+d,b-c); n=.5*np.hypot(a-d,b+c)
                bad=(m-n<lo)|(m+n>hi)
                if not bad.any():
                    break
                u,z,t=np.linalg.svd(J[bad])
                u[np.linalg.det(u@t)<0,:,1]*=-1
                fixed=(u*np.clip(z,lo,hi)[:,None,:])@t
                residual=np.zeros_like(J)
                residual[bad]=(fixed-J[bad])*self.step
                correction=np.zeros_like(v)
                correction[:-1,1:]+=residual[...,0,:]
                correction[1:,:-1]+=residual[...,1,:]
                correction[:-1,:-1]-=residual.sum(-2)
                v+=self.pin*(.21*correction+.032*(start-v))
            if len(self.fields)>1200:
                self.fields.clear()
            field=(v-start)@s.R.T*s.width
            self.fields[key]=field
            name="maxFieldAdjustmentPx"
            self.info[name]=max(self.info.get(name,0.),round(float(np.linalg.norm(field,axis=-1).max()),4))
        z=self.fields[key]
        xy=(p-self.low)/self.step
        ij=np.array(self.shape[::-1])-1
        taper=_gate(np.min(np.minimum(xy,ij-xy),axis=1)/3.)
        uv=np.clip(xy,0,ij-1.e-6)
        i,j=uv.astype(int).T
        dx=(uv[:,0]-i)[:,None];dy=(uv[:,1]-j)[:,None]
        q=(1-dy)*((1-dx)*z[j,i]+dx*z[j,i+1])+dy*((1-dx)*z[j+1,i]+dx*z[j+1,i+1])
        return raw+taper[:,None]*q
