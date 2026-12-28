"""Local material constraints on top of the shared turn, with fixed root locks."""
from __future__ import annotations
import numpy as np
from .spline import Plate
from .geometry import signed
from .observations import pair, weight
from .surface import _gate
from .mesh_review import _select


def _groups(spec,groups):
    owned = set()
    for name,item in spec.items():
        layers = item.get('layers',[])
        if not isinstance(layers,list) or not layers:
            raise ValueError('materials 需指定一组 layers '+name)
        rows = {}
        for ref in layers:
            ids = [(r,u,m) for r,parts in groups.items() for u,m in parts if _select(u,ref)]
            if not ids:
                raise ValueError(f'{name} 无法定位附件 {ref}')
            for role,uid,m in ids:
                if uid in owned:
                    raise ValueError('每个附件只能属于一个局部曲面 '+str(uid))
                if role not in ('front','back','tail','scalp','earL','earR','nose','mouth'):
                    raise ValueError('materials 只用于头发、头饰、耳饰、鼻或嘴，避免破坏同眼及脸线同步')
                owned.add(uid)
                rows[uid] = (role,m)
        yield name,item,rows


def _affine(q,shift,weights,p,limits):
    w=weights/weights.sum()
    u=w@q
    d=w@shift
    xy=q-u
    M=(xy.T*w) @ xy
    slope=np.linalg.solve(M+np.eye(2)*(.0006+.036*np.trace(M)), (xy.T*w) @ (shift-d))
    U,S,V=np.linalg.svd(np.eye(2)+slope)
    if np.linalg.det(U@V)<0:
        raise ValueError('饰品对应点翻转，请核对同一配饰的点序')
    return (p-u) @ (U @ np.diag(np.clip(S,*limits)) @ V - np.eye(2))+d


def material_fields(plan,s,groups,cam,world,notes):
    spec=plan.get('materials',{})
    if not spec:
        return {}
    if not hasattr(s,'training') or not s.training:
        raise ValueError('独立发片或配饰曲面需要有效的多角度观测')
    nx,ny=plan['grid']
    query=np.array([[s.field.weights(x,y) for x in np.linspace(-1,1,nx)]
                    for y in np.linspace(-1,1,ny)])
    report={}
    for name,item,rows in _groups(spec,groups):
        keys=item.get('anchors',[])
        if not keys or not isinstance(keys,list) or set(keys)-set(s.anchors):
            raise ValueError('materials.anchors 需要已登记的原画点名 '+name)
        mode=item.get('mode','sheet')
        if mode not in ('sheet','rigid'):
            raise ValueError('materials.mode 选择 sheet 或 rigid')
        strength=weight(item.get('mix',1.))
        limits=np.asarray(item.get('scale',[.91,1.09]),float)
        if limits.shape!=(2,) or not .35<=limits[0]<=1<=limits[1]<=1.8:
            raise ValueError('materials.scale 需为包含 1 的正数范围')
        root=[k for k in keys if s.anchors[k]['mode']=='root']
        # Solve the whole strip instead of interpolating its tip independently.
        # The original field remains a weak prior away from observed parts.
        p=np.concatenate([s.local(cam.screen(m.xy)) for r,m in rows.values()])
        lo,hi=np.percentile(p,[0,100],axis=0)
        q0=np.array([s.anchors[k]['point'] for k in keys])
        lo=np.minimum(lo,q0.min(0))-.125
        hi=np.maximum(hi,q0.max(0))+.125
        size=np.clip(np.ceil((hi-lo)/.17).astype(int)+3,7,16)
        n=0
        solved=[]
        base=Plate([*lo,*hi],size,.04,.19)
        B=base.basis(p) if mode=='sheet' else None
        # A material without observed points in one view uses the parent
        # volume for that view. Never add unobserved images as data.
        used=[]
        for t in s.training:
            src,dst,w=[],[],[]
            for k in keys:
                a=s.anchors[k]
                confidence=t['confidence'].get(k,1.)*a['weight']
                if k in t['anc'] and confidence>0:
                    src.append(a['point'])
                    dst.append(t['anc'][k])
                    w.append(confidence*(2.35 if k in root else 1.))
            used.append(len(w))
            if not w:
                val=np.zeros_like(p)
            else:
                n+=1
                common=np.concatenate([s.delta(r,cam.screen(m.xy),t['x'],t['y'])
                                       for r,m in rows.values()]) @ s.R/(s.width*max(s.strength,1.e-8))
                src,dst,w=map(np.asarray,(src,dst,w))
                if mode=='rigid':
                    val=_affine(src,dst,w,p,limits)
                else:
                    plate=Plate([*lo,*hi],size,.04,.19)
                    v=np.stack(np.meshgrid(*[np.linspace(a,b,6) for a,b in zip(lo,hi)]),-1).reshape(-1,2)
                    role=next(iter(rows.values()))[0]
                    d=s.delta(role,s.screen(v),t['x'],t['y']) @ s.R / (s.width*max(s.strength,1.e-8))
                    plate.add(v,d,.031)
                    plate.add(src,dst,6.*w)
                    val=B @ plate.solve(.05)
                # Interpolate the residual, preserving manual adjustments,
                # root locks and the continuous volume on unseen directions.
                val-=common
            solved.append(val @ s.R.T * s.width * cam.scale)
        if not n:
            raise ValueError('没有可用的局部参考 '+name)
        target=np.einsum('yxk,kpd->yxpd',query,np.asarray(solved),optimize=True)*s.strength
        blend=np.full(len(p),strength*s.mix)
        if mode=='sheet':
            for k in root:
                # Blend into the common seam, especially between overlapping
                # meshes with very different triangle densities.
                d=np.linalg.norm(p-s.anchors[k]['point'],axis=1)
                blend*=_gate((d-.085)/.346)
        shift=target*blend[None,None,:,None]
        off=0
        for uid,(_,m) in rows.items():
            world[uid]+=shift[:,:,off:off+len(m.xy)]
            off+=len(m.xy)
        if n<.65*len(s.training):
            notes.append(name+' 独立曲面有效参考偏少，检查头发锚点与遮挡。')
        report[name]=dict(mode=mode,layers=[list(u) for u in rows],points=keys,views=n,pointsPerView=used,
                          rootLocks=root,peakPx=round(float(np.linalg.norm(shift/cam.scale,axis=-1).max()),4))
    return report


def redistribute(shifts,uv,role,plan,cam,width):
    """Redistribute late pitch motion while keeping all nine edit poses exact."""
    config=plan.get('easePitch',True)
    if not config or shifts.shape[0]<7 or role not in ('face','front','back','scalp','tail'):
        return 0.
    n=shifts.shape[0]//2
    level=shifts[n].copy()
    slope=(shifts[-1]-shifts[0])*.5
    t=np.linspace(0.,1.,n+1)[:,None,None,None]
    peak=0.
    for direction in (-1,1):
        row=shifts[n::direction]
        end=row[-1]-level
        goal=level+end*(t+.39*t*t*(1.-t))+.55*t*(1.-t)**2*(slope*direction-end)
        travel=np.linalg.norm(np.diff(row,axis=0)/cam.scale,axis=-1)
        total=travel.sum(0)
        # Measure the final 20% even for grids other than 21 x 11.
        last=np.clip(np.arange(1,n+1)-.8*n,0,1)@travel.reshape(n,-1)
        fraction=last.reshape(total.shape)/np.maximum(.0001,total)
        gain=.88*_gate((fraction-.275)/.22)*_gate((total/width-.006)/.023)
        if isinstance(config,list):
            for item in config:
                if role not in item['roles']:
                    continue
                radius=pair(item['radius'],'easePitch.radius')
                if radius.min()<=0:
                    raise ValueError('easePitch.radius 需要正数半径')
                radius_dist=np.linalg.norm((uv-pair(item['point'],'easePitch.point'))/radius,axis=1)
                gain=np.maximum(gain,_gate(1-radius_dist)*weight(item.get('mix',1.)))
        elif config is not True:
            raise ValueError('easePitch 为布尔值或局部调整数组')
        change=(goal-row)*gain[None,:,:,None]
        row[1:-1]+=change[1:-1]
        peak=max(peak,float(np.linalg.norm(change/cam.scale,axis=-1).max()))
    return peak


def stabilize(plan,s,groups,cam,world,notes):
    """Soft signed-area constraints on a common spline for overlapping meshes.

    Never scale the whole turn to save one triangle. Only update a local field
    if the actual exported triangles need it. Reaudit every output afterwards.
    """
    floor=float(plan.get('areaFloor',.29))
    if not np.isfinite(floor) or not 0<=floor<=.6:
        raise ValueError('areaFloor 应在 0 至 0.6 之间')
    if not floor or not hasattr(s,'local'):
        return {}
    report={}
    for role,rows in groups.items():
        offset=0
        tri=[]
        for uid,m in rows:
            if len(m.tri):
                tri.append(m.tri+offset)
            offset+=len(m.xy)
        if not tri:
            continue
        tri=np.concatenate(tri)
        points=np.concatenate([s.local(cam.screen(m.xy)) for uid,m in rows])
        ref=signed(points,tri)
        valid=np.abs(ref)>1.e-10
        tri=tri[valid]
        ref=ref[valid]
        if not len(tri):
            continue
        shift=(np.concatenate([world[uid] for uid,m in rows],axis=2)/cam.scale) @ s.R/s.width
        ratios=signed(points+shift,tri)/ref
        bad=np.argwhere(ratios.min(-1)<floor)
        if not len(bad):
            continue
        # Work in a normalized frame so the same strain threshold holds on
        # full resolution and reduced images. One field includes the mask.
        lo,hi=points.min(0)-.08,points.max(0)+.08
        size=np.clip(np.ceil((hi-lo)/.137).astype(int)+3,7,17)
        surface=Plate([*lo,*hi],size,.025,.15)
        shape=surface.basis(points)
        A=surface.reg+.015*(shape.T@shape)
        pins=[a['point'] for a in s.anchors.values() if a['role']==role or
              (a['mode']=='root' and role in ('scalp','front','back'))]
        if role=='face':
            pins.extend([s.chin,*s.eye.values()])
            if s.source_jaw is not None:
                pins.extend(s.source_jaw[::3])
        if pins:
            P=surface.basis(np.asarray(pins))
            A+=1.5*(P.T@P)
        inv=np.linalg.inv(A)
        worst=float(ratios.min())
        peak=0.
        for iy,ix in bad:
            q0=points+shift[iy,ix]
            q=q0.copy()
            for step in range(6):
                r=signed(q,tri)/ref
                ids=np.flatnonzero(r<floor-1.e-5)
                if not len(ids) or step and r.min()>floor-.002:
                    break
                if len(ids)>112:
                    ids=ids[np.argsort(r[ids])[:112]]
                t=tri[ids]
                a,b=(q[t[:,i]]-q[t[:,0]] for i in [1,2])
                A1,A2=(shape[t[:,i]]-shape[t[:,0]] for i in [1,2])
                dx=(A1*b[:,1:]-A2*a[:,1:])/ref[ids,None]
                dy=(A2*a[:,:1]-A1*b[:,:1])/ref[ids,None]
                hx,hy=inv@dx.T,inv@dy.T
                G=dx@hx+dy@hy
                # Hinge approximation with a weak diagonal barrier. Project
                # successive constraints rather than storing pose-specific fixes.
                nudges=np.linalg.solve(G+np.eye(len(ids))*.04, floor-r[ids])
                coeff=np.column_stack([hx@nudges,hy@nudges])
                change=shape@coeff
                length=np.linalg.norm(change,axis=1).max()
                q+=change*min(1.,.062/max(1.e-9,length))
            d=q-q0
            peak=max(peak,float(np.linalg.norm(d,axis=1).max()))
            shift[iy,ix]+=d
        final=float((signed(points+shift,tri)/ref).min())
        shift=shift @ s.R.T * s.width * cam.scale
        offset=0
        for uid,m in rows:
            world[uid][:]=shift[:,:,offset:offset+len(m.xy)]
            offset+=len(m.xy)
        report[role]=dict(poses=len(bad),before=round(worst,6),after=round(final,6),
                          peakPx=round(peak*s.width,4))
        if peak>.065 or final<floor*.73:
            notes.append(role+' 局部防翻修正偏大或仍受压，核对该区域的参考和网格，见 strain。')
    return report

