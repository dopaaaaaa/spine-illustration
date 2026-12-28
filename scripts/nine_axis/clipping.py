"""Optional eye occlusion. Clip only the requested, contiguous draw-order spans."""
import numpy as np
from .geometry import Setup, apply


def _det(u,v):
    return u[...,0]*v[...,1]-u[...,1]*v[...,0]


def _simple(p):
    """Clockwise on the screenshot, no collapsed or crossing segments."""
    q=np.roll(p,-1,axis=0)
    v=q-p
    if (not np.isfinite(p).all() or _det(p,q).sum()<=0 or
            np.min(np.linalg.norm(v,axis=1))<1.e-6):
        return False
    i,j=np.triu_indices(len(p),2)
    keep=(j-i)<len(p)-1
    i,j=i[keep],j[keep]
    a,b,c,d=p[i],q[i],p[j],q[j]
    nearby=(np.maximum(np.minimum(a,b),np.minimum(c,d))<=
            np.minimum(np.maximum(a,b),np.maximum(c,d))).all(1)
    hit=(_det(b-a,c-a)*_det(b-a,d-a)<=0)&(_det(d-c,a-c)*_det(d-c,b-c)<=0)
    return not np.any(nearby & hit)


def _rim(s):
    """Close the open cheek trace above the eyebrows in the face's tilted frame."""
    if s.jaw is None or len(s.m.get('outline',[]))<3:
        raise ValueError('faceClips 需要从左脸颊经下巴到右脸颊的连续 outline 标注')
    p=np.asarray(s.m['outline'],float)
    if p[0,0]>p[-1,0]:
        p=p[::-1]
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>.001]]
    if len(p)<3 or p[-1,0]-p[0,0]<.35 or p[:,1].argmax() in (0,len(p)-1):
        raise ValueError('faceClips 请补齐双侧太阳穴和下颌的开放轮廓，不要绕头顶闭合')
    if len(p)>32:
        p=s.jaw
    # Continue each outer cheek tangent a short way above the annotated rim.
    # The rest of the cap leaves both eyes and brows clear, including at setup.
    ends=p[[0,-1]]
    tangent=p[[1,-2]]-ends
    slope=np.clip(tangent[:,0]/np.maximum(tangent[:,1],.035),-.46,.46)
    side=ends-np.column_stack([slope,np.ones(2)])*.115
    top=min(-.48,float(ends[:,1].min())-.22)
    for k in ('browL','browR','eyeL','eyeR'):
        if k in s.m:
            top=min(top,float(s.m[k][:,1].min())-.105)
    corners=np.column_stack([side[:,0]+[.05,-.05],[top,top]])
    p=np.vstack([corners[0],side[0],p,side[1],corners[1]])
    # Chord-length cubic Hermite segments avoid overshoot between uneven marks.
    diff=np.diff(p,axis=0)
    length=np.linalg.norm(diff,axis=1)
    unit=diff/length[:,None]
    tangent=np.vstack([unit[0],.5*(unit[1:]+unit[:-1]),unit[-1]])
    curve=[]
    for i,d in enumerate(length):
        t=np.linspace(0.,1.,min(8,max(2,int(np.ceil(d/.04)))),endpoint=False)[:,None]
        curve.append(p[i]+(3-2*t)*t*t*diff[i]+
                     d*t*(1-t)*((1-t)*tangent[i]-t*tangent[i+1]))
    q=np.vstack([*curve,p[-1]])[::-1]
    return q @ s.R.T*s.width+s.origin


def _mask(s,cam,inv,rim,margin):
    # Positive margin retains a little lash past the face. A negative one
    # brings the mask inward. Units refer to the original screenshot.
    v=np.roll(rim,-1,axis=0)-np.roll(rim,1,axis=0)
    normal=np.column_stack([v[:,1],-v[:,0]])/np.maximum(np.linalg.norm(v,axis=1)[:,None],1.e-8)
    path=rim+margin*normal
    for x in (-1.,0.,1.):
        for y in (-1.,0.,1.):
            if not _simple(path+s.delta('face',path,x,y)):
                raise ValueError(f'faceClips 在 ({x:g},{y:g}) 处轮廓相交或塌缩，请核对 outline 与 margin')
    local=apply(cam.world(path),inv)
    return local.round(7).ravel().tolist()


def add_clips(j,plan,cam,s):
    """Run after static ordering, before building Setup and binding face meshes."""
    items=plan.get('faceClips')
    if items is None or items==[]:
        return []
    if not isinstance(items,list):
        raise ValueError('faceClips 需要含 start、end 和可选 margin 的数组')
    if any(a.get('drawOrder') or a.get('draworder') for a in j.get('animations',{}).values()):
        raise ValueError('原动画已有绘制顺序时间线，需先在副本中重算槽位偏移，再启用 faceClips')
    slots=j['slots']
    index={slot['name']:i for i,slot in enumerate(slots)}
    taken=set()
    for skin in j['skins']:
        for sn,attachments in skin.get('attachments',{}).items():
            for m in attachments.values():
                if m.get('type')=='clipping':
                    first=index[sn]
                    last=index.get(m.get('end'),len(slots)-1)
                    taken.update(range(first,last+1 if last>first else len(slots)))
    default=next((skin for skin in j['skins'] if skin['name']=='default'),None)
    if default is None or not isinstance(plan.get('roles',{}).get('face',[]),list):
        raise ValueError('faceClips 需要默认皮肤及可追加的 roles.face 数组')
    # The mask must inherit the same idle motion as the original face.
    # The top-level root is only appropriate when it actually owns that face.
    from .plan import select
    setup=Setup(j)
    faces=[uid for uid,role in select(plan,setup).items() if role=='face']
    def area(uid):
        p=setup.points(uid[1],setup.items[uid])
        return float(np.prod(np.ptp(p,axis=0)))
    parent=plan.get('clipBone')
    if not parent and faces:
        parent=setup.slots[max(faces,key=area)[1]]['bone']
    if parent not in setup.index:
        raise ValueError('faceClips 需要脸底或显式 clipBone 以继承头部运动')
    setup.check([setup.index[parent]])
    inv=np.linalg.inv(setup.mat[setup.index[parent]])
    rim=_rim(s)
    pending=[]
    cache={}
    notes=[]
    for i,item in enumerate(items,1):
        if not isinstance(item,dict) or item.get('start') not in index or item.get('end') not in index:
            raise ValueError(f'faceClips 第 {i} 项的 start 和 end 必须是已有槽位名')
        a,b=index[item['start']],index[item['end']]
        if a>b or not taken.isdisjoint(range(a,b+1)):
            raise ValueError(f'faceClips 第 {i} 项槽序颠倒，或与其他剪裁区间重叠')
        taken.update(range(a,b+1))
        margin=item.get('margin',0)
        if type(margin) not in (int,float) or not np.isfinite(margin):
            raise ValueError('faceClips.margin 需使用有限的画面像素值')
        if margin not in cache:
            cache[margin]=_mask(s,cam,inv,rim,margin)
        # Spine groups slots by folder on import. A root slot splitting a
        # folder changes draw order and can scramble every later deform key.
        stem,sep,_=item['start'].rpartition('/')
        name=stem+sep+f'Turn9_FaceClip_{i:02d}'
        if name in index:
            raise ValueError('已有同名遮罩槽位 '+name)
        slot=dict(name=name,bone=parent,attachment=name)
        mask=dict(type='clipping',end=item['end'],vertexCount=len(rim),vertices=list(cache[margin]))
        pending.append((a,slot,mask))
        notes.append(f"{name} 按脸部轮廓剪裁 {item['start']} 至 {item['end']}，边距 {margin:g} px")
    # No partial mutation if a later interval conflicts or the outline is invalid.
    roles=plan.setdefault('roles',{}).setdefault('face',[])
    attachments=default.setdefault('attachments',{})
    for a,slot,mask in sorted(pending,reverse=True):
        name=slot['name']
        slots.insert(a,slot)
        attachments[name]={name:mask}
        roles.append(['default',name,name])
    return notes

