"""Compile marked 2-D layers into one 4.3 skeleton, preserving source timelines."""
from collections import defaultdict
from copy import deepcopy
from .clipping import add_clips
from pathlib import Path
import numpy as np

from . import marks, observations
from .geometry import Setup, Camera, Mesh, convert_region, relative_area
from .channels import Channels
from .handles import handle_set
from .plan import select, ROLES
from .surface import Surface
from .volume import Volume


def load_surface(plan,annotation,folder):
    im,m,info=marks.validate(annotation,for_build=True)
    if not plan.get('box'):
        raise ValueError('先设置原图对应的 box 世界框')
    cam=Camera(plan['box'],im.size)
    reg=annotation.get('registration',{})
    if reg.get('box') is not None and not np.allclose(plan['box'],reg['box'],atol=.01,rtol=0):
        raise ValueError('标注时的世界框和当前 plan.box 不同，请重做配准')
    if abs(abs(cam.scale[0]/cam.scale[1])-1.)>.02:
        info['notes'].append('截图和世界框宽高比差异超过 2%，核对原图配准或显式非等比映射')
    opt=dict(plan.get('options',{}))
    allowed={'strength','yaw_deg','pitch_deg','reference_mix','roll_deg','face_width','depth','depth_mix'}
    if set(opt)-allowed:
        raise ValueError('检查 options，未知字段 '+str(set(opt)-allowed))
    geometry = None
    if 'headModel' in plan and plan.get('solver','volume')!='volume':
        raise ValueError("headModel 需要整头 volume 求解器")
    if opt.get('depth') is not None:
        a=np.load(folder/opt['depth'],allow_pickle=False)
        if a.shape!=(im.height,im.width) or np.isinf(a).any():
            raise ValueError('深度 NPY 需要与截图高宽一致，缺测用 NaN')
        opt['depth']=a
    center,anchors,targets,held,notes,inputs=observations.load(plan,folder)
    info['notes'].extend(notes)
    engine=plan.get('solver','volume')
    if engine=='volume':
        if 'headModel' in plan:
            from .head_geometry import load
            geometry=load(plan['headModel'],folder,im,m,opt,inputs)
        s=Volume(m,opt,targets,center,anchors,plan.get('volume'),geometry=geometry)
        if s.model:
            info['headModel']=s.model.info
            if 'head' not in s.model.info['sources']:
                info['notes'].append('缺光头，脸部深度与轮廓仍依赖估算。')
            elif not s.model.info['jawSections']:
                info['notes'].append('未使用光头轮廓切片，检查下颌标注和 jawMix。')
            if 'wig' not in s.model.info['sources']:
                info['notes'].append('缺独立发模，发片深度仍依赖估算。')
    elif engine=='legacy':
        if center or anchors or plan.get('volume') or any(t['confidence'] for t in targets):
            raise ValueError('legacy 仅用于旧计划回归，不支持新观测、体积配置或命名锚点')
        s=Surface(m,opt,targets)
        info['notes'].append('使用旧版简化场，仅供旧工程对照。')
    else:
        raise ValueError('solver 应为 volume 或 legacy')
    if not targets or not s.mix:
        info['notes'].append('尚未使用多角度观测，结果为原画推算的初稿')
    s.reference_rows=targets
    s.held_rows=held
    info.update(solver=getattr(s,'engine','legacy'),referenceInputs=inputs,heldOut=len(held))
    if plan.get('_tracking'):
        info['tracking']=plan['_tracking']
        info['notes'].extend(info['tracking'].get('warnings',[]))
    info.update(faceWidth=round(float(s.width),3),roll=round(float(s.roll_deg),4),
                references=len(targets) if s.mix else 0,depth=opt.get('depth') is not None)
    from .fit_check import analyze
    info['fit']=analyze(s,plan,info['notes'])
    if plan.get('requireReference') and (not info['references'] or
            info['fit']['status'] in ('draft','legacy') or not info['fit']['training']['core']):
        raise ValueError('没有进入整头拟合的有效五官观测。检查参考、中心配准、权重和坐标。仅需原画方向稿可显式加 --draft。')
    return cam,s,info


def groups_for(plan,setup,width):
    selected=select(plan,setup)
    groups=defaultdict(list)
    cell=float(plan.get('cell',width/15.))
    if not np.isfinite(cell) or cell<=0:
        raise ValueError('cell 必须是正的世界单位尺寸')
    saved={}
    for uid,role in selected.items():
        skin,sn,key=uid
        m=setup.items[uid]
        if m.get('type','region')=='region':
            slotbone=setup.index[setup.slots[sn]['bone']]
            pre=np.linalg.norm(setup.mat[slotbone][:2,:2],axis=0).max()
            density=1.8 if role.startswith(('eye','brow','nose','mouth')) else 1.
            grid=convert_region(m,cell/(density*pre))
            m.clear()
            m.update(grid)
        try:
            mesh=Mesh(m,setup.index[setup.slots[sn]['bone']],setup)
        except (ValueError,IndexError,KeyError) as exc:
            raise ValueError(f'{uid} 无法直接绑定，请检查 linked mesh、序列图或继承模式。{exc}') from exc
        groups[role].append((uid,mesh))
        saved[uid]=len(mesh.xy)
    return groups,saved


def draw_order(plan,j):
    pairs=plan.get('behind',[])
    if not pairs:
        return
    if any('drawOrder' in a or 'draworder' in a for a in j.get('animations',{}).values()):
        raise ValueError('原工程带绘制顺序时间线，请先在工作副本重算受影响帧')
    byname={s['name']:s for s in j['slots']}
    for sn,front in pairs:
        if sn==front or sn not in byname or front not in byname:
            raise ValueError('behind 需要两个不同的槽位名')
        j['slots'].remove(byname[sn])
        j['slots'].insert(j['slots'].index(byname[front]),byname[sn])


def sample(s,cam,plan,role,uv):
    """Shared coordinate field, including optional hand-measured landmark nudges."""
    nx,ny=plan['grid']
    if hasattr(s,'grid'):
        grid=s.grid(role,uv,nx,ny)
    else:
        grid=np.array([[s.delta(role,uv,x,y) for x in np.linspace(-1,1,nx)]
                       for y in np.linspace(-1,1,ny)])
    for patch in plan.get('stick',[]):
        if patch.get('layer') not in ROLES or patch.get('follow') not in ROLES:
            raise ValueError('stick 需要已有 layer 和 follow 组名')
        if role!=patch['layer']:
            continue
        center,rad=(np.asarray(patch[k],float) for k in ['point','radius'])
        mix=float(patch.get('mix',.9))
        if (not 0<=mix<=1 or not all(a.shape==(2,) and np.isfinite(a).all() for a in (center,rad))
                or np.min(rad)<=0):
            raise ValueError('stick 的中心、半径或混合值无效')
        t=np.clip(1.-np.linalg.norm((uv-center)/rad,axis=1),0.,1.)
        w=(mix*t*t*(3.-2.*t))[:,None]
        sub=np.flatnonzero(w[:,0]>0)
        if len(sub):
            other=sample(s,cam,{'grid':plan['grid']},patch['follow'],uv[sub])/cam.scale
            grid[:,:,sub]+=w[sub]*(other-grid[:,:,sub])
    for adj in plan.get('adjustments',[]):
        if not adj['roles'] or set(adj['roles'])-set(ROLES):
            raise ValueError('adjustments.roles 包含未知组')
        if role not in adj['roles']:
            continue
        x,y=adj['xy']
        if x not in [-1,0,1] or y not in [-1,0,1] or (x,y)==(0,0):
            raise ValueError('adjustments.xy 选择中心以外的八个方向之一')
        point,r,move=(np.asarray(adj[k],float) for k in ['point','radius','move'])
        if not all(a.shape==(2,) and np.isfinite(a).all() for a in (point,r,move)) or np.min(r)<=0:
            raise ValueError('point、radius、move 需各两个像素值，半径需为正')
        q=np.clip(1-np.linalg.norm((uv-point)/r,axis=1),0.,1.)
        falloff=(q*q*(3.-2.*q))[:,None]*move
        ax=1.-np.minimum(1.,abs(np.linspace(-1,1,nx)-x))
        ay=1.-np.minimum(1.,abs(np.linspace(-1,1,ny)-y))
        grid+=(ay[:,None]*ax[None,:])[:,:,None,None]*falloff
    return grid*cam.scale


def local_deform(m,world,setup,carry):
    # Every influence gets the same requested world displacement. Subtract
    # its inherited follow once; transforming the vertex's own weight twice
    # would compress the eyelids and break multi-bone animation.
    out=np.empty(world.shape[:2]+(len(m.ids),2))
    for b in set(m.ids):
        mask=m.ids==b
        target=world[:,:,m.vid[mask],:]
        if b in carry:
            target=target-carry[b][:,:,None,:]
        out[:,:,mask,:]=target @ np.linalg.inv(setup.mat[b][:2,:2]).T
    return out


def compile_rig(plan,annotation,folder,*,art=None):
    plan=deepcopy(plan)
    folder=Path(folder)
    if plan.get('format')!='turn9-plan-1':
        raise ValueError('需要 prepare 生成的 turn9-plan-1 清单')
    if (len(plan['grid'])!=2 or any(type(n)!=int or n%2==0 or not 3<=n<=41 for n in plan['grid'])):
        raise ValueError('grid 是 [横,纵] 两个 3 至 41 之间的奇数')
    j=marks.read(folder/plan['base'])
    old=list(j.get('animations',{}))
    if not str(plan.get('version','')).startswith('4.3.'):
        raise ValueError('构建仅适用于 Spine 4.3.x')
    cam,s,info=load_surface(plan,annotation,folder)
    notes=info['notes']
    width=float(s.width*abs(cam.scale[0]))
    if width<=0 or not np.isfinite(width):
        raise ValueError('无效脸宽')
    sk=j['skeleton']
    sk.pop('hash',None)
    sk.update(images='./images/',fps=int(plan['fps']),spine=plan['version'])
    if 'audio' in sk and (j.get('events') or any('events' in a for a in j.get('animations',{}).values())):
        notes.append('检查事件关联的音频路径，脚本不会收集音频')
    else:
        sk.pop('audio',None)
    draw_order(plan,j)
    if plan.get('refine'):
        from .refine import apply
        info['refine']=apply(plan,Setup(j),notes)
    if plan.get('borrow'):
        from .contact import borrow
        info['borrow']=borrow(plan,j,cam,notes)
    if plan.get('details'):
        from .details import lift
        info['details']=lift(j,plan,cam,folder,art,notes)
    notes.extend(add_clips(j,plan,cam,s))
    setup=Setup(j)
    groups,counts=groups_for(plan,setup,width)
    absent={'eyeL','eyeR','face'}-set(groups)
    if absent:
        notes.append('缺少 '+', '.join(sorted(absent))+'，核对面部拆分与分组')
    if not set(groups)&{'eyeL','eyeR','face','nose','mouth'}:
        raise ValueError('未分配任何面部部件，请按 layers.json 核对分组')
    if ('front' in groups or 'back' in groups) and 'scalp' not in groups:
        notes.append('没有单独的头皮层，检查刘海与后发根部是否共用轮廓')
    samples,handles=handle_set(plan,setup,groups,cam,s,notes)
    channels=Channels(setup,plan,width,cam)
    carry={}
    for role in set(r for r,p in samples.values()):
        ids=[i for i,(r,uv) in samples.items() if r==role]
        shifts=sample(s,cam,plan,role,np.stack([samples[i][1] for i in ids]))
        for z,i in enumerate(ids):
            carry[i]=shifts[:,:,z,:]
    world_by_uid={}
    for role,rows in groups.items():
        p=np.concatenate([m.xy for uid,m in rows],axis=0)
        world=sample(s,cam,plan,role,cam.screen(p))
        index=0
        for uid,m in rows:
            world_by_uid[uid]=world[:,:,index:index+len(m.xy),:]
            index+=len(m.xy)
    from .follow import mesh_follow
    from .mesh_review import review
    from .materials import material_fields,redistribute,stabilize
    info['materials']=material_fields(plan,s,groups,cam,world_by_uid,notes)
    info['strain']=stabilize(plan,s,groups,cam,world_by_uid,notes)
    info['pitchRedistribution']={}
    if hasattr(s,'training'):
        for role,rows in groups.items():
            peak=max((redistribute(world_by_uid[uid],cam.screen(m.xy),role,plan,cam,s.width)
                      for uid,m in rows),default=0.)
            if peak>1.e-4:
                info['pitchRedistribution'][role]=round(peak,4)
    if info['pitchRedistribution']:
        info['strainAfterPitch']=stabilize(plan,s,groups,cam,world_by_uid,notes)
    if plan.get("lensPlanes"):
        from .attachment_motion import lens_planes
        info["lensPlanes"]=lens_planes(plan,groups,cam,s,world_by_uid)
        for label,lens in info["lensPlanes"].items():
            if lens["contactRatio"]>.025 or lens["maxDistancePx"]>.03*s.width:
                notes.append(f'{label} 镜框接触需目视复核。第 {lens["worstPin"]} 点，姿态 {lens["pose"]}，'
                             f'偏差 {lens["contactErrorPx"]} px，核对发片层级、遮挡和镜桥')
    if plan.get('earContacts'):
        from .contact import ear_contacts
        info['earContacts']=ear_contacts(plan,setup,groups,cam,s,world_by_uid,notes,folder,art)
    info['meshFollow']=mesh_follow(plan,setup,groups,cam,s,samples,handles,carry,world_by_uid,notes)
    info['meshReview']=review(plan,setup,groups,cam,s,world_by_uid,notes,folder=folder,art=art)
    for i,par in enumerate(setup.parents):
        if i in samples:
            move=(carry[i]-carry.get(par,0))@np.linalg.inv(setup.mat[par][:2,:2]).T
            channels.bone(j['bones'][i]['name'],move)
        elif par in carry:
            carry[i]=carry[par]
    rotations={}
    if plan.get("hairChains"):
        from .attachment_motion import chains,compensate
        rotations,info["hairChains"]=chains(plan,setup,groups,cam,s,world_by_uid,carry,channels,handles)
    stats=[]
    for role,rows in groups.items():
        for uid,m in rows:
            shifts=world_by_uid[uid]
            ratio,flips=relative_area(m.xy,shifts,m.tri)
            stats.append(dict(uid=uid,role=role,vertices=len(m.xy),influences=len(m.ids),
                              minArea=round(ratio,6),flips=flips,maxMove=round(float(abs(shifts).max()),4)))
            local=local_deform(m,shifts,setup,carry)
            if rotations:
                local=compensate(m,shifts,setup,rotations,local)
            channels.attachment(uid,local)
    if max(row['maxMove'] for row in stats)<1.e-5:
        raise ValueError('全部位移为零，请检查角度和表面参数')
    clip=[uid for uid,m in setup.items.items() if m.get('type')=='clipping' and uid not in counts]
    if clip:
        notes.append('有未分组的 clipping，核对是否用于脸部或眼白')
    if any(r['minArea']<.1 for r in stats):
        notes.append('存在临界或翻折三角形，请查 report.layers 的 minArea 和 flips')
    info.update(channels.finish())
    notes[:]=list(dict.fromkeys(notes))
    info.update(originalAnimations=old,layers=stats,groups={r:len(v) for r,v in groups.items()},
                ungroupedClips=clip,handles=handles,
                bones=len(j['bones']),constraints=len(j['constraints']),
                totalFlips=sum(r['flips'] for r in stats),minArea=min(r['minArea'] for r in stats))
    return j,info

