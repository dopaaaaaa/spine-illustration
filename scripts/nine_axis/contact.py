"""Place borrowed artwork behind an occluder, and measure ear attachment on actual alpha edges."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .geometry import Setup,apply
from .covers import _uid
from .mesh_review import _probe,_texture,_select


def borrow(plan,j,cam,notes):
    """A UV mirror is a new setup patch. The original image stays unmodified."""
    source=Setup(j)
    skin=next(s['attachments'] for s in j['skins'] if s['name']=='default')
    out=[]
    if any(a.get('drawOrder') or a.get('draworder') for a in j.get('animations',{}).values()):
        raise ValueError('borrow 遇到原绘制顺序动画，请先在副本逐帧处理槽位偏移')
    for spec in plan['borrow']:
        if set(spec)-{'source','before','rect','quad','mirror','name','bone','role'}:
            raise ValueError('请核对 borrow 的字段')
        uid=_uid(spec['source'])
        _,sn,key=uid
        src=source.items[uid]
        role=spec['role']
        if role not in ('earL','earR','eyeL','eyeR','scalp','front','back','tail','face'):
            raise ValueError('borrow 用于耳、眼尾、发片或脸部补面')
        if src.get('type','region') not in ('mesh','region') or src.get('sequence') or src.get('parent'):
            raise ValueError('borrow 需要独立图片，无法复用序列或链接网格')
        dst=source.slots[spec['before']]
        title=spec['name']
        if not isinstance(title,str) or not title or any(c in title for c in ('/',chr(92),':')):
            raise ValueError('borrow.name 需指定唯一的新短名称')
        name=dst['name'].rpartition('/')[0]+('/' if '/' in dst['name'] else '')+title
        if name in skin or any(v['name']==name for v in j['slots']):
            raise ValueError('borrow 名称重复 '+name)
        bone=spec.get('bone',dst['bone'])
        owner=source.index[bone]
        source.check([owner])
        if ('rect' in spec)==('quad' in spec):
            raise ValueError('borrow.rect 或 quad 选择其中一项')
        if 'rect' in spec:
            l,t,r,b=spec['rect']
            if not l<r or not t<b:
                raise ValueError('borrow.rect 使用截图像素的左、上、右、下')
            p=np.array([[l,t],[r,t],[r,b],[l,b]],float)
        else:
            p=np.array(spec['quad'],float)
        if p.shape!=(4,2) or not np.isfinite(p).all():
            raise ValueError('borrow.quad 需按左上、右上、右下、左下传入四个截图点')
        d=np.roll(p,-1,axis=0)-p
        if (np.linalg.det(np.stack([d,np.roll(d,-1,axis=0)],axis=1))<=1.e-6).any():
            raise ValueError('borrow.quad 需按顺序围成凸四边形')
        verts=apply(cam.world(p),np.linalg.inv(source.mat[owner]))
        mirrored=bool(spec.get('mirror',True))
        uv=[1,0,0,0,0,1,1,1] if mirrored else [0,0,1,0,1,1,0,1]
        path=src.get('path') or src.get('name') or key
        skin[name]={name:dict(type='mesh',path=path,width=src['width'],height=src['height'],
                      hull=4,edges=[0,2,2,4,4,6,6,0],vertices=verts.ravel().tolist(),
                      uvs=uv,triangles=[0,1,2,2,3,0])}
        j['slots'].insert(j['slots'].index(dst),dict(name=name,bone=bone,attachment=name))
        plan['roles'].setdefault(role,[]).append(['default',name,name])
        out.append(dict(slot=name,source=list(uid),role=role,mirror=mirrored,before=dst['name'],quad=p.tolist()))
        notes.append(name+' 复用'+('并水平镜像' if mirrored else '')+key+' 全图，复核中心是否藏好、露出范围与光影方向')
    return out


def _edges(uid,m,setup,root,cam,art,world):
    item=setup.items[uid]
    if art and item.get('path') in art:
        alpha=np.asarray(art[item['path']].getchannel('A'))
    else:
        alpha=_texture(root,item,uid[2])
    if alpha is None:
        raise ValueError('耳根检查需要可读贴图 '+uid[1])
    mask=alpha>155
    h,w=mask.shape
    y=np.flatnonzero(mask.any(1))
    if len(y)<4:
        raise ValueError('耳根检查没有可采样的实色边缘 '+uid[1])
    if len(y)>224:
        y=y[np.linspace(0,len(y)-1,224,dtype=int)]
    l=mask[y].argmax(1)
    r=w-1-mask[y,::-1].argmax(1)
    pts=(np.concatenate([np.c_[l,y],np.c_[r,y]])+.5)/[w,h]
    uvs=np.asarray(item['uvs']).reshape(-1,2)
    ok,iv,weights=_probe(pts,uvs,m.tri)
    if ok.mean()<.78:
        raise ValueError('大部分轮廓无法对应到网格，请核对 UV 或补图 '+uid[1])
    shift=world[uid]/cam.scale
    return np.einsum('ki,abkid->abkd',weights[ok],(cam.screen(m.xy)+shift)[:,:,iv[ok]],optimize=True)


def _blend(values,home,nx,ny):
    if values is None:
        return None
    if not isinstance(values,list) or len(values) not in (3,9):
        raise ValueError('exposure 与 offsetY 需按 456 或 123456789 给出像素数，中心填 null')
    if values[len(values)//2] is not None:
        raise ValueError('中心值填 null，沿用原画实际位置')
    a=np.array([home if v is None else v for v in values],float).reshape(-1,3)
    if not np.isfinite(a).all():
        raise ValueError('耳朵参数含无效数字')
    def weights(n):
        u=np.linspace(-1,1,n)
        return np.maximum(0,1-abs(u[:,None]-np.arange(-1,2)))
    return weights(ny)@np.broadcast_to(a,(3,3))@weights(nx).T


def _depth(face,ear,sign):
    # Measure along screen scanlines at the true displaced ear height.
    # Keep the outer envelope near the temple. A small hook below the jaw
    # must not extrapolate across empty rows.
    xy=face.copy()
    low,high=np.min(xy[:,1]),np.max(xy[:,1])
    valid=(ear[:,1]>=low)&(ear[:,1]<=high)
    if not valid.any():
        raise ValueError('耳朵与脸已上下完全分离，检查画框、位置和 offsetY')
    bins=np.clip(np.rint((xy[:,1]-low)*154./max(1,high-low)).astype(int),0,154)
    edge=np.full(155,-np.inf)
    np.maximum.at(edge,bins,sign*xy[:,0])
    seen=np.isfinite(edge)
    sample=np.interp(ear[valid,1],np.linspace(low,high,155)[seen],edge[seen])
    delta=sign*ear[valid,0]-sample
    return np.percentile(delta,[97,3])*np.array([1.,-1.])


def ear_contacts(plan,setup,groups,cam,s,world,notes,folder,art):
    nx,ny=plan['grid']
    center=(ny//2,nx//2)
    records=[]
    owned=set()
    def get(spec,roles):
        ids=[(u,m,r) for r,parts in groups.items() if r in roles for u,m in parts if _select(u,spec)]
        if len(ids)!=1:
            raise ValueError('earContacts 需要唯一的脸底、耳或配饰 '+str(spec))
        return ids[0]
    for item in plan.get('earContacts',[]):
        if set(item)-{'ear','face','companions','inset','exposure','offsetY','maxShift'}:
            raise ValueError('请核对 earContacts 字段')
        ear,m,role=get(item['ear'],('earL','earR'))
        face,f,_=get(item['face'],('face',))
        targets=[ear]+[get(k,[role])[0] for k in item.get('companions',[])]
        if len(set(targets))!=len(targets) or set(targets)&owned:
            raise ValueError('同一耳附件不可重复校正')
        owned.update(targets)
        root=(Path(folder)/plan['images']).resolve()
        skin=_edges(face,f,setup,root,cam,art,world)
        edge=_edges(ear,m,setup,root,cam,art,world)
        side=-1 if role=='earL' else 1
        vertical=_blend(item.get('offsetY'),0.,nx,ny)
        if vertical is not None:
            edge[:,:,:,1]+=vertical[:,:,None]
        margin=float(item.get('inset',.012*s.width))
        cap=float(item.get('maxShift',.23*s.width))
        if not 0<=margin<.5*s.width or not 0<cap<=s.width:
            raise ValueError('earContacts.inset 或 maxShift 超出合理的脸宽范围')
        depth=np.array([[_depth(a,b,side) for a,b in zip(fs,es)] for fs,es in zip(skin,edge)])
        reach,overlap=depth.transpose(2,0,1)
        expected=_blend(item.get('exposure'),reach[center],nx,ny)
        dx=np.zeros_like(reach) if expected is None else expected-reach
        # Suppress raster noise in the measured contour before the final
        # one-sided constraint. Never move the setup.
        for axis in (0,1):
            idx=np.arange(dx.shape[axis])
            dx=.76*dx+.12*(np.take(dx,idx-1,axis,mode='clip')+np.take(dx,idx+1,axis,mode='clip'))
        dx=np.clip(np.minimum(dx,overlap-margin),-cap,cap)
        dx[center]=0.
        offset=np.stack([side*dx,vertical if vertical is not None else np.zeros_like(dx)],axis=-1)
        for u in targets:
            world[u]+=offset[:,:,None,:]*cam.scale
        remain=overlap-dx
        if remain.min()<margin-.5:
            notes.append(ear[1]+' 耳根接触不足，复核源图、可见范围、Y 位置和位移上限')
        if any(ear[1].rsplit('/',1)[-1]==r.get('name') for r in plan.get('borrow',[])) and reach[center]>1:
            notes.append(ear[1]+' 在中心可能露出，请核对镜像耳在原画的位置')
        records.append(dict(ear=ear,face=face,targets=targets,homeReachPx=round(float(reach[center]),3),
                         minInsetPx=round(float(remain.min()),3),peakShiftPx=round(float(abs(dx).max()),3),
                         nineReachPx=(reach+dx)[::ny//2,::nx//2].round(3).ravel().tolist()))
    return records

