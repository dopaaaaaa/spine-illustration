"""Drive three additive editor rows and a separate, zero-at-keys curvature table."""
from copy import deepcopy
import math
import numpy as np

EDIT = '00_九轴造型编辑'
POWER = '00_九轴总开关'
LIMIT = '横向限位'
LPAD = 'Pad_Limit_X'
OFFSET = 'Pad_Edit_Offset'
PAD = 'Turn_Pad'
CONTROL = 'Turn_XY'
YTRACK = '九轴自动/01_纵向混合'
XTRACK = '九轴自动/02_横向限位'
CURVE = '九轴自动/03_弧度补偿'
ROWS = [('平视_456',4,[0,1,0]),('低头_123',1,[1,0,0]),('抬头_789',7,[0,0,1])]
XY = [(x,y) for y in [-1,0,1] for x in [-1,0,1]]
ROUTE = [(0,0,0),(15,-.56,.82),(29,-1,1),(45,.18,.91),(57,1,.99),(74,.98,-.13),
         (90,1,-1),(107,.08,-.72),(119,-1,-1),(136,-.93,.34),(152,.46,.64),
         (166,.96,-.57),(182,-.5,-.88),(200,0,0)]
PERIMETER = [(15*i,x,y) for i,(x,y) in enumerate([(-1,1),(0,1),(1,1),(1,0),
                                                  (1,-1),(0,-1),(-1,-1),(-1,0),(-1,1)])]


def fr(time, value):
    return {'time':round(float(time),8),'value':round(float(value),7)}


def deform(t, flat):
    f = {'time':round(float(t),8)}
    nonzero = np.flatnonzero(flat)
    if len(nonzero):
        i, j = int(nonzero[0]), int(nonzero[-1])+1
        if i:
            f['offset'] = i
        f['vertices'] = flat[i:j].tolist()
    return f


def split(array):
    ny,nx = array.shape[:2]
    endpoints = array[::ny//2,::nx//2]
    def weight(n):
        return np.maximum(1.-abs(np.linspace(0.,2.,n)[:,None]-np.arange(3)),0.)
    interp = np.einsum('ia,jb,ab...->ij...',weight(ny),weight(nx),endpoints,optimize=True)
    diff = array-interp
    if (not np.isfinite(array).all() or abs(endpoints[1,1]).max()>1e-5
            or abs(diff[::ny//2,::nx//2]).max()>1e-6):
        raise ValueError('中心或九点补偿未归零，请检查表面和控制骨')
    return endpoints.reshape((9,)+array.shape[2:]), diff.reshape((-1,)+array.shape[2:])


def motion(samples, extent, fps, stepped=False):
    axes = {}
    for pos,axis in enumerate(('translatex','translatey'),1):
        frames = []
        for i,p in enumerate(samples):
            t, v = p[0]/fps, extent*p[pos]
            f = fr(t,v)
            if stepped:
                f['curve'] = 'stepped'
            elif i+1<len(samples):
                t2,v2 = samples[i+1][0]/fps, extent*samples[i+1][pos]
                f['curve'] = [round(t+(t2-t)/3,8),v,round(t2-(t2-t)/3,8),v2]
            frames.append(f)
        axes[axis] = frames
    return {'bones':{CONTROL:axes}}


def order(entry):
    # Spine resolves slider animation indices after sorting folders.
    parts = entry[0].casefold().split('/')
    return tuple([(1,p) for p in parts[:-1]]+[(0,parts[-1])])


class Channels:
    def __init__(self,setup,plan,width,cam):
        self.j = setup.j
        self.a = self.j.setdefault('animations',{})
        self.nx,self.ny = plan['grid']
        self.fps = fps = float(plan['fps'])
        if not (1<=fps<=240 and fps.is_integer()):
            raise ValueError('fps 必须是 1 到 240 之间的整数')
        self.fps = fps = int(fps)
        self.extent = ext = float(plan.get('extent',max(5, round(width*.255,2))))
        if not math.isfinite(ext) or ext<=0:
            raise ValueError('extent 必须为正数')
        self.idle = plan.get('idle')
        if self.idle and self.idle not in self.a:
            raise ValueError('找不到原待机动画 '+self.idle)
        self.detail = (self.nx,self.ny)!=(3,3)
        self.source, self.fix = {'bones':{},'attachments':{}},{'bones':{},'attachments':{}}
        self.main_t = np.arange(1,10)/fps
        self.fix_t = np.arange(self.nx*self.ny)*3/fps
        self.info = {}
        root = self.j['bones'][0]['name']
        setup.check([0])
        x0,top,x1,bottom = plan['box']
        target = np.asarray(plan.get('pad',[x1+1.8*ext,top-1.05*ext]),float)
        if target.shape!=(2,) or not np.isfinite(target).all():
            raise ValueError('pad 需要世界坐标 [x,y]')
        pos = np.linalg.solve(setup.mat[0][:2,:2],target-setup.mat[0][:2,2])
        setup.append(dict(name=PAD,parent=root,x=float(pos[0]),y=float(pos[1]),icon='circle',color='9ccbd8ff'))
        for name in [OFFSET,LPAD]:
            setup.append(dict(name=name,parent=PAD,color='59657000'))
        size = float(np.clip(width/290.,.45,7.))
        setup.append(dict(name=CONTROL,parent=OFFSET,color='f557c7ff',icon='diamond',scaleX=size,scaleY=size))
        for lab,x,y,deg in [('上',-1,1,0),('右',1,1,-90),('下',1,-1,180),('左',-1,-1,90)]:
            setup.append(dict(name='九轴框_'+lab,parent=PAD,x=x*ext,y=y*ext,length=2*ext,
                              rotation=deg,color='74d7e8bb'))
        self.info.update(pad=target.tolist(),extent=ext,fps=fps,grid=[self.nx,self.ny])

    def bone(self,name,d):
        nine,diff = split(d)
        a, b = {},{}
        for i,axis in enumerate(('translatex','translatey')):
            a[axis] = [fr(0,0)]+[fr(t,v) for t,v in zip(self.main_t,nine[:,i])]
            if self.detail and np.max(abs(diff[:,i]))>1.e-6:
                b[axis] = [fr(t,v) for t,v in zip(self.fix_t,diff[:,i])]
        self.source['bones'][name]=a
        if b:
            self.fix['bones'][name]=b

    def attachment(self,uid,d):
        skin,sn,key = uid
        nine,diff = split(d)
        for track,arr,ts,initial in [(self.source,nine,self.main_t,[{}]),(self.fix,diff,self.fix_t,[])]:
            if track is self.fix and not self.detail:
                continue
            parts = track['attachments'].setdefault(skin,{}).setdefault(sn,{})
            frames = [deform(t,v) for t,v in zip(ts,arr.reshape(len(ts),-1).round(5))]
            parts[key] = {'deform':initial+frames}

    def finish(self):
        a, ext, fps = self.a, self.extent, self.fps
        reserved = [EDIT,XTRACK,YTRACK]+([CURVE] if self.detail else [])
        old = set(a).intersection(reserved)
        if old:
            raise ValueError('原工程已有九轴，请在既有编辑轨上修改或从原始副本新建 '+str(old))
        sliders,mix = [],{}
        sy = (self.ny-1)*max(1,round(2*fps/(self.ny-1)))/fps if self.detail else 2.
        def slider(name, animation, axis, bone, speed, start=0, weights=None):
            c = dict(type='slider',name=name,animation=animation,bone=bone,property=axis,
                     local=True,scale=speed,max=100*speed,to=start,**{'from':-ext})
            if weights is not None:
                c['mix']=0
                if name!=LIMIT:
                    c['additive']=True
                mix[name]={'mix':[fr(i*sy/(len(weights)-1),v) for i,v in enumerate(weights)]}
            sliders.append(c)
        slider(POWER,YTRACK,'y',CONTROL,sy/(2*ext))
        slider(LIMIT,XTRACK,'x',CONTROL,1/ext,weights=[1,1])
        for name,start,samples in ROWS:
            slider(name,EDIT,'x',LPAD,1/(ext*fps),start/fps,samples)
        if self.detail:
            for y in range(self.ny):
                slider(f'弧度_{y:02d}',CURVE,'x',LPAD,(self.nx-1)*3/(2*ext*fps),
                       y*self.nx*3/fps,[int(k==y) for k in range(self.ny)])
        names = {c['name'] for c in sliders}
        clash = names.intersection(c['name'] for c in self.j.get('constraints',[]))
        if clash:
            raise ValueError('已有同名约束 '+str(clash))
        c = self.j.setdefault('constraints',[])
        # Additive head offsets are evaluated before dependent transform/physics constraints.
        i = next((i for i,item in enumerate(c) if item['type']!='ik'),len(c))
        c[i:i] = sliders
        self.source['slider'] = {POWER:{'mix':[fr(0,0)]}}
        self.source['bones'][OFFSET] = {
            'translate'+axis:[fr(k/fps,p[z]*ext) for k,p in enumerate([(0,0)]+XY)]
            for z,axis in enumerate('xy')}
        a[EDIT] = self.source
        a[YTRACK] = {'slider':mix,'bones':{OFFSET:{'translatey':[fr(0,ext),fr(sy,-ext)]}}}
        a[XTRACK] = {'bones':{LPAD:{'translatex':[fr(0,-ext),fr(2,ext)]},
                              OFFSET:{'translatex':[fr(0,ext),fr(2,-ext)]}}}
        if self.detail:
            a[CURVE]=self.fix
        tests = {}
        def add(key,data):
            name=key
            if name in a:
                name='九轴检查_'+key
            if name in a:
                raise ValueError('动画命名冲突 '+name)
            a[name]=data
            tests[key]=name
        add('Manual',{})
        add('Turn',motion(ROUTE,ext,fps))
        add('Edge',motion(PERIMETER,ext,fps))
        add('检查_九个位置',motion([(i,x,y) for i,(x,y) in enumerate([(0,0)]+XY)],ext,fps,True))
        if self.idle:
            add('Idle_Manual',deepcopy(a[self.idle]))
            example=deepcopy(a[self.idle])
            def last_time(node):
                if isinstance(node,list):
                    return max((last_time(v) for v in node if isinstance(v,(list,dict))),default=0)
                if isinstance(node,dict):
                    return max(float(node.get('time',0)),max((last_time(v) for v in node.values()),default=0))
                return 0.
            duration=round(last_time(example)*fps)
            self.info['originalDuration']=duration
            if duration<12:
                duration=200
            run=[(round(t*duration/200),x,y) for t,x,y in ROUTE]
            run=[p for i,p in enumerate(run) if i+1==len(run) or run[i+1][0]>p[0]]
            example.setdefault('bones',{}).update(motion(run,ext,fps)['bones'])
            add('Idle_Turn',example)
            self.info.update(idle=self.idle,idleDuration=duration)
        self.j['animations']=dict(sorted(a.items(),key=order))
        self.info.update(tests=tests,sliders=[s['name'] for s in sliders],editor=EDIT)
        return self.info

