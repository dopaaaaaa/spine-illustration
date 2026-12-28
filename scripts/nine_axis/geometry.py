"""Spine 4.3 setup-space geometry. Supports normal affine inheritance."""
import math
from collections import defaultdict
import numpy as np


def affine(b):
    x,y = np.radians([b.get('rotation',0)+b.get('shearX',0),
                      90+b.get('rotation',0)+b.get('shearY',0)])
    sx,sy = b.get('scaleX',1),b.get('scaleY',1)
    return np.array([[np.cos(x)*sx,np.cos(y)*sy,b.get('x',0)],
                     [np.sin(x)*sx,np.sin(y)*sy,b.get('y',0)],[0.,0.,1.]])


def apply(points, mat):
    return np.asarray(points) @ mat[:2,:2].T + mat[:2,2]


class Camera:
    def __init__(self, box, size):
        left,top,right,bottom = map(float,box)
        w,h = size
        if not (left<right and bottom<top and np.isfinite(box).all() and w>0 and h>0):
            raise ValueError('box 需要 Spine 世界坐标 [左,上,右,下]，上大于下')
        self.scale = np.array([(right-left)/w,(bottom-top)/h])
        self.origin = np.array([left,top])
        self.size = size

    def screen(self, xy):
        return (xy-self.origin)/self.scale

    def world(self, uv):
        return uv*self.scale+self.origin


class Setup:
    def __init__(self, j):
        if not str(j.get('skeleton',{}).get('spine','')).startswith('4.3.'):
            raise ValueError('请用 Spine 4.3 导出这份工作副本')
        self.j, self.bad = j, set()
        self.index, self.mat, self.parents = {}, [], []
        for i,b in enumerate(j['bones']):
            parent = self.index[b['parent']] if b.get('parent') else -1
            if b.get('inherit','normal') != 'normal' or parent in self.bad:
                self.bad.add(i)
            self.index[b['name']] = i
            self.parents.append(parent)
            self.mat.append((np.eye(3) if parent<0 else self.mat[parent]) @ affine(b))
            if abs(np.linalg.det(self.mat[-1])) < 1e-9:
                self.bad.add(i)
        self.slots = {s['name']:s for s in j['slots']}
        self.items = {}
        for skin in j['skins']:
            for slot,parts in skin.get('attachments',{}).items():
                for key,m in parts.items():
                    self.items[skin['name'],slot,key] = m
        self.animated = set()
        for anim in j.get('animations',{}).values():
            for skin,slots in anim.get('attachments',{}).items():
                for sn,parts in slots.items():
                    for key,t in parts.items():
                        if 'deform' in t:
                            self.animated.add((skin,sn,key))
        self.linked = set()
        for (skin,sn,_),m in self.items.items():
            if m.get('parent'):
                self.linked.add((m.get('skin','default'),sn,m['parent']))
                self.linked.add((skin,sn,m['parent']))

    def check(self, ids):
        bad = set(ids) & self.bad
        if bad:
            names = [self.j['bones'][i]['name'] for i in sorted(bad)]
            raise ValueError('目标使用非普通继承、奇异缩放或相应父骨，须先用 Runtime 解析 setup 矩阵 ' + ', '.join(names))

    def points(self,sn,m):
        base = self.index[self.slots[sn]['bone']]
        if m.get('type','region') == 'region':
            self.check([base])
            corners = np.array([[-.5,.5],[.5,.5],[.5,-.5],[-.5,-.5]]) * [m['width'],m['height']]
            return apply(corners,self.mat[base]@affine(m))
        return Mesh(m,base,self).xy

    def append(self, bone):
        name = bone['name']
        if name in self.index:
            raise ValueError('原工程已有同名骨骼 ' + name)
        i = len(self.mat)
        pid = self.index[bone['parent']]
        self.j['bones'].append(bone)
        self.parents.append(pid)
        self.mat.append(self.mat[pid] @ affine(bone))
        self.index[name] = i
        return i


class Mesh:
    """Each element of ids/local/weight is one influence, not one displayed vertex."""
    def __init__(self, m, base, setup):
        if m.get('type') not in ('mesh','clipping') or 'vertices' not in m:
            raise ValueError('目标仅支持 region、mesh 和 clipping')
        n = m.get('vertexCount') or len(m['uvs'])//2
        raw = m['vertices']
        self.weighted = len(raw)!=2*n
        if not self.weighted:
            index,ids = np.arange(n), np.full(n,base)
            local,weights = np.asarray(raw,float).reshape(n,2),np.ones(n)
        else:
            index,ids,local,weights=[],[],[],[]
            i=0
            for v in range(n):
                count=int(raw[i]); i+=1
                if count<=0:
                    raise ValueError('权重为空')
                for _ in range(count):
                    index.append(v)
                    ids.append(int(raw[i]))
                    local.append(raw[i+1:i+3])
                    weights.append(raw[i+3])
                    i+=4
            if i!=len(raw):
                raise ValueError('加权网格顶点数量不符')
        self.ids,self.vid = np.asarray(ids,int),np.asarray(index,int)
        self.local,self.w = np.array(local,float), np.array(weights,float)
        if self.ids.min()<0 or self.ids.max()>=len(setup.mat):
            raise ValueError('顶点引用无效骨骼')
        setup.check(self.ids)
        sums = np.bincount(self.vid,self.w,minlength=n)
        if (np.max(abs(sums-1))>.002 or min(self.w)<0 or not np.isfinite(self.w).all()
                or not np.isfinite(self.local).all()):
            raise ValueError('无效网格坐标或权重')
        self.w = self.w/sums[self.vid]
        wp = np.empty_like(self.local)
        for b in set(self.ids):
            mask=self.ids==b
            wp[mask] = apply(self.local[mask],setup.mat[b])
        self.xy = np.zeros((n,2))
        np.add.at(self.xy,self.vid,self.w[:,None]*wp)
        self.tri = np.asarray(m.get('triangles',[]),int).reshape(-1,3)
        if self.tri.size and (self.tri.min()<0 or self.tri.max()>=n):
            raise ValueError('三角形索引超出范围')


def convert_region(m, cell):
    if 'sequence' in m or 'parent' in m:
        raise ValueError('序列图或 linked mesh 需单独绑定')
    w,h = m['width'],m['height']
    if w<=0 or h<=0 or abs(np.linalg.det(affine(m)))<1e-9:
        raise ValueError('无效的 region 尺寸或缩放')
    nx,ny = [min(40,max(2,math.ceil(v/max(.1,cell)))) for v in
             [abs(w*m.get('scaleX',1)),abs(h*m.get('scaleY',1))]]
    # Clockwise in image space. Reuse exactly the original attachment transform.
    edge = ([(x,0) for x in range(nx)] + [(nx,y) for y in range(ny)] +
            [(x,ny) for x in range(nx,0,-1)] + [(0,y) for y in range(ny,0,-1)])
    pts = edge + [(x,y) for y in range(1,ny) for x in range(1,nx)]
    lookup = {k:i for i,k in enumerate(pts)}
    uv = np.asarray(pts) / [nx,ny]
    xy = apply((uv-[.5,.5])*[w,-h],affine(m))
    tr = []
    for y in range(ny):
        for x in range(nx):
            a,b,c,d = (lookup[x,y],lookup[x+1,y],lookup[x+1,y+1],lookup[x,y+1])
            tr.extend([a,b,c, a,c,d])
    out = {k:v for k,v in m.items() if k not in ('x','y','rotation','scaleX','scaleY','shearX','shearY')}
    out.update(type='mesh', triangles=tr, hull=len(edge), uvs=uv.round(8).ravel().tolist(),
               vertices=xy.round(7).ravel().tolist(),
               edges=[j*2 for i in range(len(edge)) for j in (i,(i+1)%len(edge))])
    return out


def signed(points,tri):
    a,b,c = (points[...,tri[:,i],:] for i in range(3))
    d,e=b-a,c-a
    return d[...,0]*e[...,1]-d[...,1]*e[...,0]


def relative_area(xy,deltas,tri):
    base=signed(xy,tri)
    valid=np.abs(base)>1.e-7
    if not valid.any():
        return 1., 0
    after=signed(xy+deltas,tri[valid])/base[valid]
    return float(after.min()),int((after<=0).sum())

