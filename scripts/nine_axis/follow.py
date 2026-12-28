"""Sample original controls on the final exported triangles, before local deform.

No pose-specific names, replacement bones, or changes to idle timelines. A
local slider reading an eyelid must never see the extra turn translation.
"""
from collections import defaultdict
import numpy as np

_HAIR = {'scalp','front','back','tail'}
_PART = {'eyeL','eyeR','browL','browR','mouth','nose','earL','earR'}


def _settings(plan):
    cfg = plan.get('meshFollow',False)
    if type(cfg) is bool:
        return cfg, cfg, {}, .20
    if not isinstance(cfg,dict) or set(cfg)-{'auto','anchors','maxDistance'}:
        raise ValueError('meshFollow 需要布尔值或包含 auto、anchors、maxDistance 的对象')
    auto, anchors, distance = cfg.get('auto',True),cfg.get('anchors',{}),cfg.get('maxDistance',.20)
    if (type(auto) is not bool or not isinstance(anchors,dict)
            or type(distance) not in (int,float) or not 0<distance<=2):
        raise ValueError('检查 meshFollow.auto、anchors 及以脸宽为单位的 maxDistance')
    return True,auto,anchors,float(distance)


def _raw_ids(att,owner):
    """Include unselected weighted attachments, even paths and bounding boxes."""
    v = att.get('vertices',[])
    n = att.get('vertexCount') or len(att.get('uvs',[]))//2
    if not v or len(v)==2*n or not n:
        return {owner}
    ids = set()
    i = 0
    for _ in range(n):
        count = int(v[i])
        i += 1
        for k in range(count):
            if v[i+3]>0:
                ids.add(int(v[i]))
            i += 4
    if i!=len(v):
        raise ValueError('附件权重长度异常，无法排除共用骨骼')
    return ids | {owner}


def _inventory(setup,groups):
    """Capture ownership before editor handles split the original influences."""
    by_uid = {uid:(r,m) for r,rows in groups.items() for uid,m in rows}
    roles = {uid:r for uid,(r,_) in by_uid.items()}
    names = [b['name'] for b in setup.j['bones']]
    direct = defaultdict(set)
    peak = {}
    risk = defaultdict(set)
    blockers = defaultdict(set)
    local = defaultdict(set)
    for uid,att in setup.items.items():
        owner = setup.index[setup.slots[uid[1]]['bone']]
        if uid in by_uid:
            m = by_uid[uid][1]
            ids = {int(i) for i in m.ids[m.w>0]} | {owner}
            for i in ids:
                peak[i,uid] = float(np.max(m.w[m.ids==i],initial=0))
        else:
            ids = _raw_ids(att,owner)
            if att.get('parent'):
                parent = (att.get('skin','default'),uid[1],att['parent'])
                if parent in setup.items:
                    ids.update(_raw_ids(setup.items[parent],owner))
        for i in ids:
            direct[i].add(uid)
    for c in setup.j.get('constraints',[]):
        what = c.get('type','?')
        ids = set(c.get('bones',[]))
        ids.update(c.get(k) for k in ('source','target','bone'))
        if what=='path' and c.get('target') in setup.slots:
            ids.add(setup.slots[c['target']]['bone'])
        for b in ids:
            if b not in setup.index:
                continue
            i = setup.index[b]
            message = what+' '+c.get('name','')
            if what=='physics':
                risk[i].add(message)
            elif what=='slider' and c.get('local'):
                local[i].add(message)
            else:
                blockers[i].add(message)
    for i in setup.bad:
        blockers[i].add('非普通继承或矩阵奇异')
    affected = defaultdict(set,{i:set(uids) for i,uids in direct.items()})
    for i in reversed(range(len(names))):
        parent = setup.parents[i]
        if parent>=0:
            affected[parent].update(affected[i])
            blockers[parent].update(blockers[i])
    for i in local:
        blockers[i].update(local[i])
    return names,roles,direct,affected,peak,risk,blockers


def _unsafe(inv,i,role=None):
    names,roles,direct,affected,_,_,blockers = inv
    driven = {roles[u] for u in affected[i] if u in roles}
    other = sorted({u[1] for u in affected[i] if u not in roles})
    why = sorted(blockers[i])
    if i==0:
        why.append('根骨')
    if other:
        why.append('还带动未分组附件 '+'、'.join(other[:4]))
    if len(driven)>1 and not driven<=_HAIR:
        why.append('同时带动多个部件 '+'、'.join(sorted(driven)))
    if role and driven and role not in driven and not (role in _HAIR and driven<=_HAIR):
        why.append('采样层与骨骼作用范围不符')
    return why


def protect_controls(plan,setup,groups,follows):
    """Keep the legacy path unchanged unless meshFollow was explicitly enabled."""
    enabled,_,anchors,_ = _settings(plan)
    if not enabled:
        return follows
    missing = set(anchors)-set(setup.index)
    if missing:
        raise ValueError('meshFollow.anchors 中骨骼不存在 '+str(sorted(missing)))
    inv = setup._follow_inventory = _inventory(setup,groups)
    selected = {}
    for i,role in follows.items():
        name = inv[0][i]
        why = _unsafe(inv,i,role)
        if anchors.get(name) is False:
            why.append('已明确跳过')
        if why and name in plan.get('follow',{}):
            raise ValueError('follow '+name+' 无法安全跟随 '+'、'.join(why))
        if not why:
            selected[i] = role
    return selected


def _det(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def pivot(m,point):
    """Return triangle indices, barycentric weights, and world distance.

    An off-mesh pivot is projected to a real edge, including concavities and
    holes. Bounding-box clamping would pick the wrong strand at a cutout.
    """
    tri = m.tri
    if not len(tri):
        return None
    pts = m.xy[tri]
    a,b,c = np.moveaxis(pts,1,0)
    det = _det(b-a,c-a)
    ok = abs(det)>1.e-9
    if not ok.any():
        return None
    tri,pts,det = tri[ok],pts[ok],det[ok]
    a,b,c = np.moveaxis(pts,1,0)
    x,y = _det(point-a,c-a)/det, _det(b-a,point-a)/det
    bary = np.stack([1-x-y,x,y],axis=1)
    i = int(bary.min(1).argmax())
    if bary[i].min()>=-1.e-8:
        w = bary[i].clip(0.,1.)
        return tri[i],w/w.sum(),0.
    edges = np.roll(pts,-1,axis=1)-pts
    t = (np.sum((point-pts)*edges,axis=2)/np.sum(edges*edges,axis=2)).clip(0.,1.)
    d = np.linalg.norm(pts+t[:,:,None]*edges-point,axis=2)
    i,k = np.unravel_index(np.argmin(d),d.shape)
    w = np.zeros(3)
    w[k],w[(k+1)%3] = 1.-t[i,k],t[i,k]
    return tri[i],w,float(d[i,k])


def _override(value,bone,cam,roles):
    if isinstance(value,dict):
        if set(value)-{'layer','point'}:
            raise ValueError('meshFollow.anchors 仅支持 layer 和 point '+bone)
        layer,point = value.get('layer'),value.get('point')
    else:
        layer,point = value,None
    if isinstance(layer,str) and '::' in layer:
        layer = ['default',*layer.split('::',1)]
    if not isinstance(layer,list) or len(layer)!=3 or not all(isinstance(v,str) for v in layer) or tuple(layer) not in roles:
        raise ValueError('meshFollow.anchors 需要已分组的 槽::附件 或 [皮肤,槽,附件] '+bone)
    if point is not None:
        p = np.asarray(point,float)
        if p.shape!=(2,) or not np.isfinite(p).all():
            raise ValueError('meshFollow.anchors.point 须为两个截图坐标 '+bone)
        point = cam.world(p)
    return tuple(layer),point


def _motion_risks(setup,groups,world_by_uid,cam,plan,inv):
    """Estimate additional displacement needed by translated lids after a turn.

    This is a local differential on a source triangle, not a runtime blink
    simulation. Only explicit Y keys at the same timestamp are combined.
    """
    anim = setup.j.get('animations',{}).get(plan.get('idle'),{}).get('bones',{})
    if not anim:
        return {}
    names,roles,direct = inv[:3]
    out = {}
    for role in ('eyeL','eyeR'):
        keys = defaultdict(dict)
        for i,name in enumerate(names):
            if not direct[i] or {roles.get(u) for u in direct[i]}!={role}:
                continue
            tracks = anim.get(name,{})
            for k in ('translatey','translate'):
                for frame in tracks.get(k,[]):
                    val = float(frame.get('value' if k=='translatey' else 'y',0))
                    if abs(val)>1.e-6:
                        keys[round(frame.get('time',0),6)][i] = val
        if not keys:
            continue
        time = max(keys,key=lambda t:sum(abs(v) for v in keys[t].values()))
        moves = keys[time]
        stat = dict(time=time,bones=[names[i] for i in moves],estimatedPx=0.,layers=0)
        for uid,m in groups.get(role,[]):
            # Predict the turn x closure term missing from plain additive motion.
            tri = m.tri
            if not len(tri):
                continue
            dy = np.zeros_like(m.xy)
            for i,val in moves.items():
                pick = m.ids==i
                np.add.at(dy,m.vid[pick],m.w[pick,None]*setup.mat[setup.parents[i]][:2,1]*val)
            unit = m.xy[tri[:,1:]]-m.xy[tri[:,:1]]
            ok = (np.abs(np.linalg.det(unit))>1.e-7)&(np.linalg.norm(dy[tri].mean(1),axis=1)>1.e-5)
            if not ok.any():
                continue
            tri = tri[ok]
            uv = np.einsum('ni,nij->nj',dy[tri].mean(1),np.linalg.inv(unit[ok]))
            world = world_by_uid[uid]
            # Restrict this screen estimate to the nine principal directions.
            v = world[::world.shape[0]//2,::world.shape[1]//2]
            d = v[:,:,tri[:,1:]]-v[:,:,tri[:,:1]]
            err = np.linalg.norm(np.einsum('ni,yxnij->yxnj',uv,d)/cam.scale,axis=-1)
            p = np.percentile(err,95,axis=-1)
            stat['layers'] += 1
            if p.max()>stat['estimatedPx']:
                y,x = np.unravel_index(p.argmax(),p.shape)
                stat.update(estimatedPx=round(float(p.max()),4),xy=[int(x)-1,int(y)-1],layer=list(uid))
        if stat['layers']:
            out[role] = stat
    return out


def mesh_follow(plan,setup,groups,cam,s,samples,handles,carry,world_by_uid,notes):
    """Update direct bone shifts in place before rig.local_deform subtracts them."""
    enabled,auto,anchors,max_dist = _settings(plan)
    inv = getattr(setup,'_follow_inventory',None) or _inventory(setup,groups)
    names,roles,direct,affected,peak,risk,_ = inv
    meshes = {uid:m for rows in groups.values() for uid,m in rows}
    width = float(abs(cam.scale[0])*s.width)
    active,skipped,candidates = {},{},{}
    for i,name in enumerate(names):
        if name in handles and not handles[name].get('existing'):
            continue
        own = {u for u in direct[i] if u in roles and len(meshes[u].tri)}
        kinds = {roles[u] for u in own}
        manual = name in anchors
        if manual and anchors[name] is False:
            skipped[name] = ['按配置跳过网格采样']
            continue
        if not manual and (not i or not own or not kinds & (_HAIR|_PART) and i not in samples):
            continue
        point = setup.mat[i][:2,2]
        explicit = name in plan.get('follow',{})
        if manual:
            uid,custom = _override(anchors[name],name,cam,roles)
            if custom is not None:
                point = custom
            own = {uid}
        elif i in samples:
            own = {u for u in own if roles[u]==samples[i][0]}
        why = _unsafe(inv,i,roles[next(iter(own))] if len(own)==1 else None)
        if not own:
            why.append('无可采样三角形')
        if why:
            if manual:
                raise ValueError('meshFollow.anchors '+name+' 无法安全跟随 '+'、'.join(why))
            skipped[name] = why
            continue
        options = []
        for uid in sorted(own):
            m = meshes[uid]
            hit = pivot(m,point)
            if hit is None:
                continue
            ids,w,d = hit
            live = setup.slots[uid[1]].get('attachment')==uid[2] and uid[0]=='default'
            # Prefer a containing, visible attachment with strong influence.
            rank = (d/width+.02*(not live)-.008*peak.get((i,uid),0),-len(m.xy),uid)
            options.append((rank,uid,ids,w,d))
        if not options:
            if manual:
                raise ValueError('meshFollow.anchors 无有效三角形 '+name)
            skipped[name] = ['无有效三角形']
            continue
        _,uid,ids,w,d = min(options,key=lambda v:v[0])
        role = roles[uid]
        anchor = w @ meshes[uid].xy[ids]
        entry = dict(role=role,layer=list(uid),anchor=cam.screen(anchor).round(4).tolist(),
                     distanceWidths=round(d/width,6),candidateLayers=len(options),
                     peak=round(peak.get((i,uid),0.),5),risks=sorted(risk[i]))
        if d/width>max_dist:
            if manual:
                raise ValueError('meshFollow 锚点离网格太远，指定 point 或检查分组 '+name)
            skipped[name] = ['离网格过远，请指定截图 point',entry]
            continue
        if d>1.e-6:
            entry['risks'].append('骨轴在网格外，采用真实边缘最近点')
        if uid in setup.animated:
            entry['risks'].append('原有 deform 可能使锚点偏离，需检查原动作')
        if not (manual or auto):
            candidates[name] = entry
            continue
        val = np.einsum('i,yxij->yxj',w,world_by_uid[uid][:,:,ids,:])
        if not np.isfinite(val).all():
            raise ValueError('网格跟随位移非有限数 '+name)
        entry.update(triangle=ids.tolist(),weights=w.round(8).tolist(),
                     maxTravelPx=round(float(np.linalg.norm(val/cam.scale,axis=-1).max()),4))
        if explicit and samples[i][0]!=role:
            raise ValueError('follow 与 meshFollow.anchors 指向不同分组 '+name)
        carry[i] = val
        samples[i] = role,cam.screen(anchor)
        handles[name] = dict(existing=True,role=role,anchor=entry['anchor'],meshFollow=True)
        active[name] = entry
    blink = _motion_risks(setup,groups,world_by_uid,cam,plan,inv) if enabled else {}
    if enabled and skipped:
        notes.append('部分原骨骼未增加网格跟随，详见 meshFollow.skipped。原绑定和约束仍保留')
    if blink:
        notes.append('原眼部 Y 轨保留。meshFollow.eyeMotion 仅估算转面时局部误差，须实看九点闭眼和单眼操作')
    return dict(enabled=enabled,applied=active,candidates=candidates,skipped=skipped,eyeMotion=blink,
                coverage={'applied':len(active),'candidates':len(candidates),'skipped':len(skipped)})

