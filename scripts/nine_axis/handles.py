"""Small, directly editable pose handles. Never discard existing animation influences."""
from collections import defaultdict, Counter
import numpy as np
from .geometry import Mesh, apply
from .follow import protect_controls

PARTS = dict(eyeL='左眼',eyeR='右眼',browL='左眉',browR='右眉',mouth='嘴',
             nose='鼻尖',earL='左耳',earR='右耳',tail='发束')
PINS = ('左脸颊','左下颌','下巴','右下颌','右脸颊')


def to_uv(surface,p):
    return np.asarray(p) @ surface.R.T * surface.width+surface.origin


def presets(s):
    face = (s.jaw[[3,5,7,9,11]] if s.jaw is not None else np.array(
        [[-.44,.17],[-.27,.34],s.chin,[.27,.34],[.44,.17]]))
    face[2] = s.chin
    face_r = [[.265,.23],[.23,.2],[.265,.19],[.23,.2],[.265,.23]]
    hair = [[-.45,-.39],[0.,-.733],[.45,-.39]]
    zones = {'face':list(zip(PINS,face,face_r)),
             'scalp':list(zip(['左发根','头顶','右发根'],hair,[[.47,.43],[.615,.45],[.47,.43]]))}
    for side,direction,label in [('L',-1,'左'),('R',1,'右')]:
        pts=s.m.get('eye'+side)
        outer=(pts[np.argmax(direction*pts[:,0])] if pts is not None and len(pts)>1
               else s.eye[side]+[direction*.5*s.span[side][0],0])
        zones['eye'+side]=[(label+'眼尾',outer,[s.span[side][0]*.67,s.span[side][1]*1.2])]
    return zones


def choose_controls(plan,setup,groups):
    follows = {}
    for name,role in plan.get('follow',{}).items():
        if name not in setup.index or role not in groups:
            raise ValueError(f'follow 需要现有骨骼名和已分配的部件组：{name} / {role}')
        i = setup.index[name]
        setup.check([i])
        if setup.parents[i]<0:
            raise ValueError('请勿用整个人物的根骨跟随五官')
        follows[i]=role
    if not plan.get('autoFollow',True):
        return follows
    # Only infer a control if it drives no slots outside this group and has no
    # constraint semantics. In particular do not commandeer head or root.
    excluded = set()
    for c in setup.j.get('constraints',[]):
        excluded.update(c.get('bones',[]))
        excluded.update(c.get(k) for k in ('source','target','bone'))
    by_bone=defaultdict(set)
    in_group={u:r for r,rows in groups.items() for u,m in rows}
    for u,att in setup.items.items():
        role=in_group.get(u)
        i=setup.index[setup.slots[u[1]]['bone']]
        by_bone[i].add(role)
        if att.get('type') in ('mesh','clipping') and 'vertices' in att:
            try:
                for b in set(Mesh(att,i,setup).ids):
                    by_bone[b].add(role)
            except (KeyError,ValueError,IndexError):
                excluded.add(setup.j['bones'][i]['name'])
    for i in reversed(range(len(setup.parents))):
        parent=setup.parents[i]
        if parent>=0:
            by_bone[parent].update(by_bone[i])
    for role in PARTS:
        if role in follows.values() or role not in groups:
            continue
        tally=Counter(setup.index[setup.slots[u[1]]['bone']] for u,_ in groups[role])
        if len(tally)!=1:
            continue
        i=next(iter(tally))
        if (i and i not in follows and i not in setup.bad and by_bone[i]=={role}
                and setup.j['bones'][i]['name'] not in excluded):
            follows[i]=role
    return follows


def handle_set(plan,setup,groups,cam,s,notes):
    """Return bone->(role, sample uv). Local movement is computed after rebinding."""
    follow=protect_controls(plan,setup,groups,choose_controls(plan,setup,groups))
    samples={i:(role,cam.screen(setup.mat[i][:2,2])) for i,role in follow.items()}
    report={setup.j['bones'][i]['name']:{'role':r,'existing':True,'anchor':uv.round(3).tolist()}
            for i,(r,uv) in samples.items()}
    if not plan.get('handles',True):
        return samples,report
    overrides=plan.get('pins',{})
    zones=presets(s)
    names={name for zone in zones.values() for name,_,_ in zone}|set(PARTS.values())
    if set(overrides)-names:
        raise ValueError('未知修形点 '+str(set(overrides)-names))
    def add(label,role,parent,p,is_part=False):
        name=('五官_' if is_part else '修形_')+label
        world=cam.world(p)
        mat=setup.mat[parent]
        local=np.linalg.solve(mat[:2,:2],world-mat[:2,2])
        size=float(np.clip(s.width*abs(cam.scale[0])/(320.*np.linalg.norm(mat[:2,0])),.12,9.))
        par=setup.j['bones'][parent]['name']
        bone=setup.append(dict(name=name,parent=par,x=float(local[0]),y=float(local[1]),
                               scaleX=size,scaleY=size,color='00cdeeff' if is_part else 'ff762aff',
                               icon='diamond' if is_part else 'star'))
        samples[bone]=(role,p)
        report[name]={'role':role,'anchor':p.round(3).tolist(),'parent':par,'peak':0.,'layers':0}
        return bone
    def override(label,pos,rad=None):
        item=overrides.get(label,{})
        if item is False:
            return None,None
        uv=np.asarray(item.get('point',to_uv(s,pos)),float)
        if uv.shape!=(2,) or not np.isfinite(uv).all():
            raise ValueError('检查 pins.point '+label)
        if rad is not None:
            rad=np.asarray(item.get('radius',np.array(rad)*s.width),float)
            if rad.shape!=(2,) or not np.isfinite(rad).all() or min(rad)<=0:
                raise ValueError('检查 pins.radius '+label)
        return uv,rad
    # Choose a shared source bone per area. Every split remains a descendant
    # of this exact source. Other influences (including manual hair and lids)
    # keep their original weights and hierarchy.
    for group in ['face','scalp',*PARTS]:
        related=[group] if group!='scalp' else ['scalp','front','back']
        rows=[(uid,m) for r in related for uid,m in groups.get(r,[])]
        if not rows:
            continue
        modifiable=[(uid,m) for uid,m in rows if uid not in setup.animated and uid not in setup.linked]
        if len(modifiable)!=len(rows):
            notes.append(group+' 中已有 deform 或被链接的网格保留原权重，仅叠加转面')
        if not modifiable:
            continue
        rank=Counter()
        for uid,m in modifiable:
            priority=4. if group=='scalp' and uid in {k for k,_ in groups.get('scalp',[])} else 1.
            for i in set(m.ids):
                rank[int(i)]+=float(m.w[m.ids==i].sum())*priority
        source=rank.most_common(1)[0][0]
        parent=source
        full=None
        if group in PARTS and group not in follow.values():
            if group.startswith('eye'):
                center=s.eye[group[-1]]
            elif group in s.anchor:
                center=s.anchor[group]
            else:
                cloud=np.concatenate([cam.screen(m.xy) for u,m in modifiable])
                center=((np.mean(cloud,axis=0)-s.origin)/s.width)@s.R
            uv,_=override(PARTS[group],center)
            if uv is not None:
                full=parent=add(PARTS[group],group,source,uv,True)
        pins=[]
        for label,pos,rad in zones.get(group,[]):
            uv,r=override(label,pos,rad)
            if uv is not None:
                pins.append((add(label,group,parent,uv),uv,r))
        if not pins and full is None:
            continue
        for uid,m in modifiable:
            chosen=(m.ids==source)
            if not chosen.any():
                continue
            uv=cam.screen(m.xy)
            if pins:
                distances=np.stack([np.linalg.norm(((uv-p)@s.R)/r,axis=1) for _,p,r in pins],axis=1)
                q=np.clip((1.-distances)/.91,0,1)
                q=q*q*(3.-2.*q)
                odds=q/np.maximum(1.-q,1.e-7)
                weights=odds/(1.+odds.sum(axis=1,keepdims=True))
                weights[weights<.004]=0.
                if group=='scalp':
                    height=-((uv-s.origin)@s.R)[:,1]/s.width
                    v=np.clip((height-.08)/.18,0.,1.)
                    weights*= (v*v*(3-2*v))[:,None]
            else:
                weights=np.zeros((len(uv),0))
            if full is None and not np.any(weights[m.vid[chosen]]>.001):
                continue
            _rebind(uid,m,setup,source,full,[x[0] for x in pins],weights,report)
    for name,data in report.items():
        if not data.get('existing') and data.get('peak',0.)<.03:
            notes.append(name+' 的对应顶点太少或原骨骼权重偏低，请核对 pins、分组与网格')
    return samples,report


def _rebind(uid,m,setup,source,full,pins,weights,report):
    rows=[[] for _ in m.xy]
    used={}
    targets=[*pins,source if full is None else full]
    local={i:apply(m.local,np.linalg.inv(setup.mat[i])@setup.mat[source]) for i in targets}
    # Mesh.w is normalized for fitting. The source export may sum to 0.99999
    # or 1.00001 per vertex. Divide the original influence, keeping that exact
    # total so the setup and idle poses do not shift in Spine runtime space.
    weights_in=m.w
    if m.weighted:
        src=np.asarray(setup.items[uid]['vertices'],float)
        weights_in=src[4*np.arange(len(m.ids))+m.vid+4]
    for k,(v,b,w) in enumerate(zip(m.vid,m.ids,weights_in)):
        if b!=source:
            rows[v].append((int(b),m.local[k],w))
            continue
        ratios = np.append(weights[v],max(0.,1.-sum(weights[v])))
        ratios[ratios*w<.00001]=0
        if not ratios.any():
            rows[v].append((int(b),m.local[k],w))
            continue
        ratios/=ratios.sum()
        for i,ratio in zip(targets,ratios):
            if not ratio:
                continue
            rows[v].append((i,local[i][k],ratio*w))
            if i!=source:
                used[i]=max(used.get(i,0.),float(ratio*w))
    if not used:
        return
    for i,peak in used.items():
        d=report[setup.j['bones'][i]['name']]
        d['peak']=max(d['peak'],round(peak,6))
        d['layers']+=1
    raw=[]
    for row in rows:
        raw.append(len(row))
        for i,pos,w in sorted(row,key=lambda x:x[0]):
            raw.extend((i,round(float(pos[0]),7),round(float(pos[1]),7),round(float(w),9)))
    att=setup.items[uid]
    att['vertices']=raw
    check=Mesh(att,setup.index[setup.slots[uid[1]]['bone']],setup)
    drift=np.abs(check.xy-m.xy).max()
    if drift>.002:
        raise ValueError(f'重绑导致 setup 漂移 {uid} {drift:.4f}')
    m.__dict__.update(check.__dict__)

