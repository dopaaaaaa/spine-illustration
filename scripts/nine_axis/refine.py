"""Local resolution for an existing mesh, retaining the source skinning function.

Each new edge midpoint reuses both endpoints' bone-space contributions. Its
world position is the average under every pose before the new turn is added.
"""
import numpy as np
from .geometry import Mesh


def _half(item,m):
    uv=np.asarray(item['uvs'],float).reshape(-1,2)
    h=int(item.get('hull',0))
    n=len(uv)
    if not 3<=h<=n or not len(m.tri):
        raise ValueError('refine 需有带 hull 和三角形的独立网格')
    meshpoints=[{} for _ in range(n)]
    for i,b,p,w in zip(m.vid,m.ids,m.local,m.w):
        if w<=0:
            continue
        v=meshpoints[i]
        b=int(b)
        v[b]=v.get(b,0.)+np.array([w*p[0],w*p[1],w])
    dest=[]
    coords=[]
    vertices=[]
    def append(u,inf):
        coords.extend(u.tolist())
        if m.weighted:
            vertices.append(len(inf))
            for k,(x,y,w) in sorted(inf.items()):
                vertices.extend([int(k),float(x/w),float(y/w),float(w)])
        else:
            x,y,w=next(iter(inf.values()))
            vertices.extend([float(x/w),float(y/w)])
        return len(coords)//2-1
    old={}
    middle={}
    def mid(a,b):
        key=min(a,b),max(a,b)
        if key not in middle:
            left,right=meshpoints[a],meshpoints[b]
            inf={i:.5*(left.get(i,0.)+right.get(i,0.)) for i in set(left)|set(right)}
            middle[key]=append(.5*(uv[a]+uv[b]),inf)
        return middle[key]
    edges={tuple(sorted((i,j))) for a,b,c in m.tri.tolist() for i,j in ((a,b),(b,c),(c,a))}
    if n+len(edges)>12000:
        raise ValueError('refine 细分超过 12000 顶点，请降低层级或分区')
    for i in range(h):
        old[i]=append(uv[i],meshpoints[i])
        j=(i+1)%h
        if tuple(sorted((i,j))) not in edges:
            raise ValueError('refine 检测到不连续外框，请先修复网格')
        mid(i,j)
    for i in range(h,n):
        old[i]=append(uv[i],meshpoints[i])
    for a,b,c in m.tri.tolist():
        ab,bc,ca=mid(a,b),mid(b,c),mid(c,a)
        dest.extend([old[a],ab,ca,ab,old[b],bc,ca,bc,old[c],ab,bc,ca])
    lines=item.get('edges',[])
    if len(lines)%2 or any(i%2 for i in lines):
        raise ValueError('refine 网格边索引异常')
    fixed=[]
    for a,b in zip(lines[::2],lines[1::2]):
        a,b=a//2,b//2
        k=tuple(sorted((a,b)))
        if k in middle:
            fixed.extend([old[a]*2,middle[k]*2,middle[k]*2,old[b]*2])
        else:
            fixed.extend([old[a]*2,old[b]*2])
    item.update(hull=2*h,vertices=vertices,triangles=dest,uvs=coords)
    if lines:
        item['edges']=fixed
    return old,middle


def apply(plan,setup,notes):
    from .plan import select,ROLES
    levels=plan.get('refine',{})
    if not isinstance(levels,dict) or set(levels)-set(ROLES) or any(
                     type(v)!=int or not 0<=v<=2 for v in levels.values()):
        raise ValueError('refine 以组名指定细分 0、1 或 2 次')
    results=[]
    for uid,role in select(plan,setup).items():
        steps=levels.get(role,0)
        item=setup.items[uid]
        if not steps or item.get('type','region') in ('region','clipping'):
            continue
        if (uid in setup.animated or uid in setup.linked or item.get('type')!='mesh'
                or item.get('parent') or item.get('sequence')):
            raise ValueError('refine 不能直接改变原 deform、序列或关联网格的拓扑 '+str(uid))
        owner=setup.index[setup.slots[uid[1]]['bone']]
        m=Mesh(item,owner,setup)
        start=len(m.xy)
        worst=0.
        for _ in range(steps):
            old,mid=_half(item,m)
            new=Mesh(item,owner,setup)
            expected=np.zeros_like(new.xy)
            for i,j in old.items():
                expected[j]=m.xy[i]
            for (a,b),j in mid.items():
                expected[j]=.5*(m.xy[a]+m.xy[b])
            worst=max(worst,float(abs(expected-new.xy).max()))
            m=new
        if worst>1.e-5:
            raise ValueError('refine 原画权重插值偏差过大，未继续 '+str(uid))
        results.append(dict(uid=uid,role=role,levels=steps,source=start,vertices=len(m.xy),
                            maxSetupDifference=round(worst,10)))
    if results:
        notes.append(f'{len(results)} 个原网格按需细分，保留原权重贡献。回读检查中心和原待机。')
    return results

