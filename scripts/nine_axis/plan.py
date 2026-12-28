"""Propose roles from names, projections and layer bounds. The author reviews plan.json."""
from pathlib import Path
import re
import numpy as np
from .geometry import Setup
from .marks import read, write, rel

ROLES = ('face','eyeL','eyeR','browL','browR','nose','mouth','earL','earR',
         'scalp','front','back','tail')
RULES = (
    ('brow','eyebrow|brow|眉'),
    ('eye','eye|iris|pupil|sclera|lash|lid_|眼|瞳|睫'),
    ('ear',r'(?:(?<![a-z])|left|right)ear(?:ring)?[lr]?(?=$|[^a-z])|耳'),
    ('nose','nose|鼻'),
    ('mouth',r'mouth|(?<![a-z])lips?|teeth|tongue|口腔|嘴|舌|牙|唇'),
    ('face',r'face|cheek|jaw|chin|blush|freckle|(?<![a-z])head(?=$|[\s/])|脸|臉|颊|頬|红晕|腮红|腮紅|雀斑|下巴|面部'),
    ('tail','ponytail|pigtail|马尾|双尾'),
    ('scalp',r'scalp|hairline|(?<![a-z])(?:cap|beret|hat)(?![a-z])|发根|头皮|发际|贝雷帽|帽檐|帽徽|帽子'),
    ('back',r'back.*hair|hair.*back|hair[_ -]b\d|后[髮发]|後髪'),
    ('front','bang|fringe|hair|头发|刘海|鬓|髪|髮')
)


def auto_role(name):
    return next((k for k,r in RULES if re.search(r,name,re.I)),None)


def inspect(base, folder, images=None, box=None, name=None, fps=None, version=None):
    base,folder=Path(base).resolve(),Path(folder).resolve()
    j=read(base)
    setup=Setup(j)
    stats=[]
    for uid,m in setup.items.items():
        skin,sn,key=uid
        kind=m.get('type','region')
        row={'skin':skin,'slot':sn,'key':key,'type':kind,'bone':setup.slots[sn]['bone'],
             'setup':setup.slots[sn].get('attachment')==key,
             'image':m.get('path',m.get('name',key)), 'existingDeform':uid in setup.animated}
        row['role']=auto_role(sn+' '+key+' '+row['image'])
        if kind in ['mesh','region','clipping']:
            try:
                p=setup.points(sn,m)
                if kind=='region':
                    row['corners']=p.round(5).tolist()
                row['visible']=(int((setup.slots[sn].get('color') or 'ffffffff')[-2:],16)>0
                                and int((m.get('color') or 'ffffffff')[-2:],16)>0)
                row['bounds']=[float(v) for v in [*p.min(0),*p.max(0)]]
                row['center']=((p.min(0)+p.max(0))*.5).round(3).tolist()
            except (ValueError,KeyError,IndexError,TypeError) as exc:
                row['review']=str(exc)
        else:
            row['review']='该类型需检查继承关系'
        stats.append(row)
    groups={k:[] for k in ROLES}
    candidates=[r for r in stats if r['skin']=='default' and 'center' in r]
    faces=[r for r in candidates if r['role']=='face']
    def area(r):
        x,y,X,Y=r['bounds']
        return (X-x)*(Y-y)
    if faces:
        x,y,X,Y=max(faces,key=area)['bounds']
        cx=(x+X)/2
        if box is None:
            box=[x-(X-x)*.42,Y+(Y-y)*.48,X+(X-x)*.42,y-(Y-y)*.19]
    elif box is not None:
        cx=(box[0]+box[2])*.5
    else:
        cx=0.
    if box is not None:
        l,t,r,b=map(float,box)
        if not l<r or not b<t:
            raise ValueError('--box 顺序是 世界左 上 右 下')
        box=[int(np.floor(l)),int(np.ceil(t)),int(np.ceil(r)),int(np.floor(b))]
    eyes=[row['center'][0] for row in candidates if row['role']=='eye' and
          (box is None or box[0]<=row['center'][0]<=box[2])]
    if len(eyes)>1:
        a,z=min(eyes),max(eyes)
        for _ in range(6):
            lo=[x for x in eyes if x<=(a+z)*.5];hi=[x for x in eyes if x>(a+z)*.5]
            if not hi:break
            a,z=np.mean(lo),np.mean(hi)
        if z-a>1:cx=(a+z)*.5
    for row in candidates:
        role=row['role']
        if not role: continue
        x,y=row['center']
        if role in ('ear','brow','eye'):
            role+='L' if x<cx else 'R'
        row['role']=role
        if box and (x<box[0] or x>box[2] or y>box[1] or y<box[3]) and role not in ('tail','front','back'):
            row['review']='位置在头部框外'
            continue
        if '::' in row['slot'] or '::' in row['key']:
            row['review']='含 :: ，在 roles 中改用 [skin,slot,key] 数组'
            continue
        groups[role].append(row['slot']+'::'+row['key'])
    unmatched=[]
    if box:
        l,t,r,b=box
        for row in candidates:
            x,y,X,Y=row['bounds']
            if (row['setup'] and row.get('visible') and not row['role'] and
                    min(r,X)>max(l,x) and min(t,Y)>max(b,y)):
                row['review']='头部框内未归类，核对遮挡物、阴影、碎发和配饰'
                unmatched.append(row['slot'])
    source_images = Path(images).resolve() if images else (base.parent/j['skeleton'].get('images','images')).resolve()
    if not source_images.is_dir() and (base.parent/'images').is_dir():
        source_images=base.parent/'images'
    fps=float(fps or j['skeleton'].get('fps',30))
    plan=dict(format='turn9-plan-1',base=rel(base,folder),images=rel(source_images,folder),
              skeleton=name or base.stem, version=version or j['skeleton']['spine'],
              fps=fps, box=box, roles=groups, follow={}, autoFollow=True, handles=True, targets=[], grid=[21,11],
              solver='volume',anchors={},meshFollow=True,requireReference=True,
              options={'strength':1.,'yaw_deg':21,'pitch_deg':16,'reference_mix':1.},
              idle=next((n for n in j.get('animations',{}) if n.casefold() in ['idle','待机']),None))
    info=dict(bones=[b['name'] for b in j['bones']],animations=list(j.get('animations',{})),
              constraints=[c['name'] for c in j.get('constraints',[])],layers=stats,
              unassignedInBox=unmatched,faceCandidates=[r['slot'] for r in faces])
    write(folder/'layers.json',info,pretty=True)
    write(folder/'plan.json',plan,pretty=True)
    print('候选（请核对头皮、刘海、眼影、配饰及画面左右）', {k:len(v) for k,v in groups.items() if v})
    print('世界框 [左, 上, 右, 下]',box,'| 动画',info['animations'][:12])
    if unmatched:
        print('头部框内未分组的可见候选',len(unmatched),unmatched[:12])
    print('清单',folder/'plan.json','| 图层索引',folder/'layers.json')
    return plan


def select(plan, setup):
    selected={}
    for role,parts in plan['roles'].items():
        if role not in ROLES or not isinstance(parts,list):
            raise ValueError('检查角色名或图层列表 ' + role)
        for part in parts:
            if isinstance(part,list) and len(part)==3:
                ids=[tuple(part)]
            elif isinstance(part,str) and '::' in part:
                ids=[('default',*part.split('::',1))]
            elif isinstance(part,str):
                ids=[key for key in setup.items if key[:2]==('default',part)]
            else:
                raise ValueError(f'无效附件 {part}')
            if not ids:
                raise ValueError('找不到槽位 ' + str(part))
            for uid in ids:
                if uid not in setup.items:
                    raise ValueError('找不到附件 '+str(uid))
                if uid in selected:
                    raise ValueError('附件被多次分组 '+str(uid))
                selected[uid]=role
    if not selected:
        raise ValueError('请按 layers.json 在 plan.json 的 roles 中分配头部图层')
    return selected

