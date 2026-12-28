"""Reference-calibrated turning volume, in a tilted face-width frame.

The camera stays on the drawing. The same yaw/pitch and pose weights drive
all pieces. The scalp is an ellipsoid, not a depth model of the whole face.
"""
from __future__ import annotations

import math
import numpy as np
from .surface import Surface, _center, _gate, _bound
from .spline import Plate, PoseField, arc_pair, smooth_shift
from .observations import HAIR, pair


def face_plate():
    return Plate((-.68,-.75,.68,.86), (13,14), .047,.22)


def hair_plate():
    return Plate((-1.14,-1.53,1.14,1.01), (14,15), .042,.205)


def points(lo, hi, size):
    return np.stack(np.meshgrid(*[np.linspace(a,b,size) for a,b in zip(lo,hi)]),-1).reshape(-1,2)


def center(m,key):
    if key not in m:
        return None
    a = m[key]
    if key in ('chin','irisL','irisR','nose'):
        return a[0]
    if key=='mouth' and len(a)%2:
        return a[len(a)//2]
    return _center(a)


def corners(m,side):
    for key in ('corners'+side, 'eye'+side):
        if key in m and len(m[key])>=2:
            a = m[key]
            return a[[int(a[:,0].argmin()), int(a[:,0].argmax())]]
    return None


def _span(pts):
    return np.ptp(pts,axis=0)


class Volume(Surface):
    engine = 'volume-v2'

    def __init__(self, marks, options, targets, neutral=None, anchors=None, volume=None, geometry=None):
        # Reuse tilt, camera normalization and the low-pass optional depth map.
        # No per-role legacy pose residuals or global pose compression.
        options = dict(options)
        options.setdefault('reference_mix',1.)
        super().__init__(marks, options, None)
        volume = volume or {}
        unknown = set(volume)-{'pivot','radii','eyeDepth','noseDepth','mouthDepth','angleFit'}
        if unknown:
            raise ValueError('未知 volume 字段 '+str(unknown))
        self.pivot = (self.local(pair(volume['pivot'],'volume.pivot')) if 'pivot' in volume
                      else np.array([0.,-.23]))
        self.radii = (np.asarray(volume['radii'],float)/self.width if 'radii' in volume
                      else np.array([.656,.707,.553]))
        if self.radii.shape!=(3,) or not np.isfinite(self.radii).all() or self.radii.min()<.15 or self.radii.max()>2.5:
            raise ValueError('volume.radii 为三个以截图像素计的头部半径，请核对脸宽')
        self.depths = {}
        for key,base in [('eye',self._eye_z),('nose',.548),('mouth',.405)]:
            val = float(volume.get(key+'Depth',base))
            if not .07<=val<=1.5:
                raise ValueError('五官深度以脸宽为单位')
            self.depths[key] = val
        self.m0 = self.normalize(neutral or {})
        self.anchors = {k:dict(item,point=self.local(item['point'])) for k,item in (anchors or {}).items()}
        self.rootPoints = [a['point'] for a in self.anchors.values() if a['mode']=='root' and a['role']!='tail']
        self.socket = next((a['point'] for a in self.anchors.values() if a['mode']=='socket'),None)
        self.source_jaw = arc_pair(self.m.get('outline',[]),self.chin)
        self.model = None
        if geometry is not None:
            from .head_geometry import Model
            self.model = Model(self, geometry)
        self.training = [self.measure(t) for t in targets] if self.mix>0 else []
        self.field = PoseField([[t['x'],t['y']] for t in self.training],[t['weight'] for t in self.training])
        self.calibration = self.calibrate() if volume.get('angleFit',True) else np.zeros((5,2))
        self._pose_cache = {}
        self._face = face_plate()
        self._hair = hair_plate()
        self._solutions = {}
        self._fit_all()

    def local(self,p):
        return ((np.asarray(p,float)-self.origin)/self.width) @ self.R

    def screen(self,p):
        return np.asarray(p) @ self.R.T * self.width + self.origin

    def normalize(self,m):
        return {key:self.local(p) for key,p in m.items() if len(p)}

    def measure(self,t):
        m = self.normalize(t['marks'])
        conf = dict(t.get('confidence',{}))
        # A paired neutral measurement removes systematic AI style offsets.
        # The source drawing and its exact setup center are never replaced.
        shifts = {}
        for k in ('irisL','irisR','mouth','nose','chin','browL','browR','earL','earR'):
            if k in m and k in self.m:
                shifts[k] = center(m,k)-center(self.m0 if k in self.m0 else self.m,k)
        if 'axis' in m and len(m['axis'])==5 and 'axis' in self.m and len(self.m['axis'])==5:
            c = self.m0.get('axis',self.m['axis'])
            if len(c)==5:
                for k,j in [('nose',2),('mouth',3),('chin',4)]:
                    if k not in shifts:
                        shifts[k] = m['axis'][j]-c[j]
                        conf[k] = .58*conf.get('axis',1.)
        for side in 'LR':
            name = 'iris'+side
            key = 'eye'+side
            if name not in shifts and key in m and key in self.m:
                c = self.m0.get(key,self.m[key])
                if len(m[key])==2 and len(c)>2:
                    c = corners(self.m,side)
                if c is not None:
                    shifts[name] = _center(m[key])-_center(c)
                    conf[name] = .78*conf.get(key,1.)
        jaw = arc_pair(m.get('outline',[]),center(m,'chin'))
        jaw0 = arc_pair(self.m0.get('outline',[]),center(self.m0,'chin'))
        jd = None
        if jaw is not None and self.source_jaw is not None:
            jd = jaw - (self.source_jaw if jaw0 is None else jaw0)
        anc = {k:self.local(q)-self.anchors[k]['point'] for k,q in t.get('anchors',{}).items()}
        return dict(t, m=m, shifts=shifts, jaw=jd, anc=anc, confidence=conf)

    def _default(self,x,y):
        return np.array([self.yaw*x*(1.-.8*self.bias*x),self.pitch*y])

    @staticmethod
    def _phi(x,y):
        return np.array([x,y,x*x,y*y,x*y])

    def calibrate(self):
        """Estimate asymmetry and yaw/pitch coupling; absolute degrees are a prior."""
        design,values,wt = [],[],[]
        for t in self.training:
            x,y = t['x'],t['y']
            obs, weights = [], []
            for k in ('irisL','irisR','nose','mouth'):
                if k not in t['shifts']:
                    continue
                z = self.depths['eye' if k.startswith('iris') else k]+.67*(self.radii[2]-.43)
                d = t['shifts'][k]*[1.,-1.]
                obs.append(np.arcsin(np.clip(d/z,-.78,.78)))
                weights.append(t['confidence'].get(k,1.)*(.78 if k=='mouth' else 1.))
            if not obs:
                continue
            measured = np.average(obs,axis=0,weights=weights)
            design.append(self._phi(x,y))
            values.append(np.clip(measured-self._default(x,y),-.44,.44))
            wt.append(t['weight']*min(1.,sum(weights)/2.8))
        if not wt:
            return np.zeros((5,2))
        q = np.asarray(design)
        d = np.array(values)
        w = np.array(wt)
        for _ in range(3):
            a = q.T*w
            c = np.linalg.solve(a @ q + np.diag([.57,.57,1.1,1.1,1.6]),a @ d)
            w = wt*np.minimum(1.,.128/np.maximum(1.e-7,np.linalg.norm(q @ c-d,axis=1)))
        c[1,0] *= .48
        c[0,1] *= .56
        c[2,1] *= .65
        c[3,0] *= .52
        return c*self.mix

    def angles(self,x,y):
        a,b = self._default(x,y) + self._phi(x,y) @ self.calibration
        a,b = float(np.clip(a,-.85,.85)),float(np.clip(b,-.75,.75))
        return math.sin(a),math.sin(b),math.cos(a)-1.,math.cos(b)-1.

    def _cap(self,p,k):
        sx,sy,cx,cy = k
        u = p-self.pivot
        r = u/self.radii[:2]
        rho = (r*r).sum(1)
        h = 1.-rho
        # Reparametrize parallel chords of the ellipsoid. In a unit disk,
        # a -> a + k*(1-b*b-a*a)/(1+k*a) preserves both silhouette ends
        # and is monotone for |k|<1. A softly extended envelope avoids a
        # singular derivative on the grazing side and on transparent mesh
        # margins. A small tangential component carries the crown line.
        g = self.radii[2]*np.array([sx,-sy])/self.radii[:2]
        g *= .63/(1.+.48*float(g@g))
        a = r @ g
        lift = .5*(h+np.hypot(h,.235))
        chord = lift/np.maximum(.38,1.+a)
        tangent = (rho[:,None]*g-a[:,None]*r)/(1.+rho[:,None]**2)
        move = (chord[:,None]*g+.40*tangent)*self.radii[:2]
        return move + np.array([.09*sx,-.063*sy])

    def _prior(self,role,p,k):
        sx,sy,cx,cy = k
        x,y = p.T
        if role=='face':
            z = self._z(p)+self._relief(p)
            v = np.column_stack([sx*z+.56*cx*x-.14*sx*sy*y,
                                 -sy*z+.73*cy*y+.13*sx*sy*x])
            # The jaw and the drawing's forehead are not one ellipsoid.
            edge = _gate((y-.18)/.36)
            v[:,1] += edge*.147*sy
            return self.model.jaw(p,k,v) if self.model else v
        if role in ('nose','mouth'):
            u = self.anchor[role]
            dx,dy = (p-u).T
            z = self.depths[role]
            if self._depth is not None:
                z += .46*float(self._relief(u[None])[0])
            return np.column_stack([sx*z+cx*(u[0]+.7*dx)+.088*sx*dy,
                                    -sy*(z-.034)+cy*u[1]+(.27*sy+.53*cy)*dy-.16*sx*sy*dx])
        if role.startswith(('eye','brow')):
            side = role[-1]
            u = self.eye[side]
            dx,dy = (p-u).T
            w,h = self.span[side]
            z = self.depths['eye']
            hsign = 1 if side=='L' else -1
            ex = sx*z+cx*u[0]
            ey = -sy*z+cy*u[1]
            fx = .7*cx+.31*hsign*sx-.67*self.bias*sx
            fy = .52*cy+.23*sy
            if role.startswith('brow'):
                return np.column_stack([ex+.81*fx*dx+.08*sx*dy,ey+.51*fy*dy-.1*sy*dx])
            # The gradient follows the drawn eyelid axis in the head frame.
            c=corners(self.m,side)
            slope=0. if c is None else np.clip((c[1,1]-c[0,1])/max(.04,c[1,0]-c[0,0]),-.32,.32)
            y0=dy-slope*dx
            d = np.tanh(y0/(.43*h))
            g = .115*math.tanh(sy/.31)*d
            lim = min(1.4*w,2.4*h)
            local = lim*np.tanh(dx/lim)
            return np.column_stack([ex+fx*dx+g*local+.105*sx*dy,
                                    ey+fy*dy+.58*g*y0-.083*sy*dx])
        if role.startswith('ear'):
            u = self.anchor[role]
            dx,dy = (p-u).T
            toward = sx*(-1. if role=='earL' else 1.)
            return np.column_stack([(.65*cx-.485*toward)*dx+.083*sx*dy,
                                    .6*cy*dy-.05*sx*dx])
        if role=='tail':
            if self.socket is not None:
                t = self.socket-self.pivot
                return np.column_stack([-.31*sx+cx*(t[0]+.16*(x-self.socket[0])),
                                         .30*sy+cy*(t[1]+.16*(y-self.socket[1]))])
            return np.column_stack([-.287*sx+.4*cx*x,.275*sy+.42*cy*y])
        if role=='scalp':
            return self._cap(p,k)
        z = (.441-.126*np.tanh(x*2.1)**2 if role=='front' else -.134)
        if self.model is not None:
            z = self.model.depth(role,p,z)
        return np.column_stack([sx*z+.57*cx*x-.085*sx*sy*y,
                                -sy*z+.52*cy*(y+.15)+.1*sx*sy*x])

    def _solve_face(self,t,k):
        patch = face_plate()
        prior = lambda q:self._prior('face',q,k)
        grid = points([-.51,-.49],[.51,.59],10)
        patch.add(grid, [0,0], .011)
        conf = t['confidence']
        shifts = t['shifts']
        if t['jaw'] is not None:
            jaw = self.source_jaw
            d = t['jaw']
            # Reject gross occlusion errors; smooth the shift, never the ink.
            diff = np.linalg.norm(d-smooth_shift(d),axis=1)
            weight = np.minimum(1.,.019/np.maximum(1.e-6,diff))
            clean = .17*d+.83*smooth_shift(d)
            if 'chin' in shifts:
                dist = np.linspace(-1.,1.,len(jaw))
                clean += (shifts['chin']-clean[len(jaw)//2])*_gate(1.-abs(dist)/.35)[:,None]
            patch.add(jaw,clean-prior(jaw),3.7*weight*conf.get('outline',1.))
        if 'chin' in shifts:
            patch.add(self.chin,shifts['chin']-prior(self.chin[None])[0],18.*conf.get('chin',1.))
        if 'axis' in t['m'] and 'axis' in self.m:
            q = self.m['axis']
            r = self.m0.get('axis',q)
            if len(q)==len(r)==len(t['m']['axis'])==5:
                patch.add(q,t['m']['axis']-r-prior(q),conf.get('axis',1.)*np.array([.68,.7,.17,.4,1.1]))
        for side in 'LR':
            key = 'iris'+side
            if key in shifts:
                p = self.eye[side]
                patch.add(p,.79*(shifts[key]-prior(p[None])[0]),.43*conf.get(key,1.))
        for key,w in [('nose',.21),('mouth',.56)]:
            if key in shifts:
                p = self.anchor[key]
                patch.add(p,(shifts[key]-prior(p[None])[0])*(.49 if key=='nose' else 1.),w*conf.get(key,1.))
        for name,d in t['anc'].items():
            a = self.anchors[name]
            if a['role']=='face':
                q = a['point']
                patch.add(q,d-prior(q[None])[0],4.5*a['weight']*conf.get(name,1.))
        return patch.solve()

    def _solve_hair(self,t,k):
        fields = {}
        for role in HAIR:
            plate = hair_plate()
            q = points([-.92,-1.1],[.92,.84],8)
            plate.add(q,[0,0],.019)
            if role=='scalp':
                theta = np.linspace(-1.75,1.75,22)
                rim = self.pivot+np.column_stack([np.sin(theta),-np.cos(theta)])*self.radii[:2]
                plate.add(rim,[0,0],.27)
            if role in t['m']:
                src = self.m0[role]
                plate.add(src,t['m'][role]-src-self._prior(role,src,k),4.*t['confidence'].get(role,1.))
            for name,shift in t['anc'].items():
                a = self.anchors[name]
                if a.get('localOnly'):
                    continue
                src = a['point']
                aim = a['role']
                mode = a['mode']
                if aim in ('front','back','scalp') and mode in ('root','rim'):
                    aim = 'scalp'
                wt = 6.5 if mode in ('root','socket') else 4.5
                if role!=aim:
                    # Transmit the parting to the fringe before the fields diverge.
                    if mode!='root' or role not in ('front','back') or aim!='scalp':
                        continue
                    wt = 2.3
                delta = shift-self._prior(role,src[None],k)[0]
                plate.add(src,delta,wt*a['weight']*t['confidence'].get(name,1.))
            fields[role] = plate.solve(.048) if len(plate.constraints)>(2 if role=='scalp' else 1) else np.zeros((len(plate.reg),2))
        return fields

    def _solve_feature(self,t,k,role):
        # Two affine rows and one displacement at the part pivot. Eyelash,
        # sclera, pupil and highlights share the local perspective gradient.
        c = np.zeros((3,2))
        eye = role.startswith('eye')
        key = 'iris'+role[-1] if eye else role
        side = role[-1]
        u = self.eye[side] if eye else self.anchor[role]
        m = t['m']
        conf = t['confidence']
        if key in t['shifts']:
            # Confidence measures the reliability of a match, not the fraction
            # of its motion to replay. Blend with the weaker depth prior once.
            wc=conf.get(key,1.)
            gain=wc/(wc+.135*(1.-wc))
            c[2] = (t['shifts'][key]-self._prior(role,u[None],k)[0])*gain
        if eye:
            src = corners(self.m0,side)
            if src is None:
                src = corners(self.m,side)
            dst = corners(m,side)
            if dst is not None and src is not None and src[1,0]-src[0,0]>.048:
                v = src[1]-src[0]
                target = dst[1]-dst[0]
                orig = v+self._prior(role,src,k)[1]-self._prior(role,src,k)[0]
                w = conf.get('corners'+side,conf.get(role,1.))
                ratio = target[0]/v[0]
                # Two points give eye corners, not a height. A fully
                # occluded corner cannot shrink the entire painted eye.
                if .38<ratio<1.75:
                    c[0,0] = w*.84*(np.clip(ratio,.61,1.39)-orig[0]/v[0])
                    c[0,1] = w*.68*np.clip((target[1]-orig[1])/v[0],-.223,.223)
                if role in m and role in self.m and len(m[role])>=4:
                    src_shape = self.m0.get(role,self.m[role])
                    if len(src_shape)>=4:
                        h0 = _span(src_shape+self._prior(role,src_shape,k))[1]
                        ht = _span(m[role])[1]
                        c[1,1] = w*.48*np.clip(ht/max(h0,.02)-1.,-.24,.24)
            guide='pupilGuide'+side
            if guide in m:
                # Matching coloured features measure scale and shear, without
                # treating the opaque lash silhouette as the iris width.
                a,b=self.m0[guide],m[guide]
                x0,y0=a[1]-a[0],a[3]-a[2]
                x1,y1=b[1]-b[0],b[3]-b[2]
                if min(x0[0],x1[0],y0[1],y1[1])>.004:
                    initial=a+self._prior(role,a,k)+(a-u)@c[:2]
                    dx,dy=initial[1]-initial[0],initial[3]-initial[2]
                    q=conf.get(guide,1.)
                    c[0,0]+=(.24 if dst is not None else .57)*q*np.clip((x1[0]-dx[0])/x0[0],-.37,.38)
                    c[1,1]+=.38*q*np.clip((y1[1]-dy[1])/y0[1],-.22,.18)
                    c[1,0]+=.67*q*np.clip((y1[0]-dy[0])/y0[1],-.24,.24)
        if role=='mouth' and role in m:
            src = self.m0.get(role,self.m.get(role,[]))
            if len(src)>=2 and len(m[role])>=2:
                a,b = src[-1]-src[0],m[role][-1]-m[role][0]
                if abs(a[0])>.03 and a[0]*b[0]>0:
                    c[0] = np.clip((b-a)/a[0],[-.19,-.15],[.19,.15])*.71*conf.get(role,1.)
        for name,d in t['anc'].items():
            a = self.anchors[name]
            if a['role']==role and not a.get('localOnly'):
                q = a['point']
                off = d-self._prior(role,q[None],k)[0]-(q-u)@c[:2]
                gain = conf.get(name,1.)*a['weight']*(.35 if key in t['shifts'] else 1.)
                c[2] += gain*(off-c[2])
        return c

    def _fit_all(self):
        if not self.training:
            return
        rows = []
        for t in self.training:
            k = self.angles(t['x'],t['y'])
            parts = self._solve_hair(t,k)
            parts['face'] = self._solve_face(t,k)
            for role in ('eyeL','eyeR','nose','mouth','browL','browR','earL','earR'):
                parts[role] = self._solve_feature(t,k,role)
            # Couple the eyes only where both centers were measured. A real
            # change in visible perspective is not independent eyelid drift.
            if all('iris'+side in t['shifts'] for side in 'LR'):
                l,r = parts['eyeL'],parts['eyeR']
                mid = .5*(l[2,1]+r[2,1])
                for mat in (l,r):
                    d = mat[2,1]-mid
                    mat[2,1] = mid+.052*np.tanh(d/.052)
            for side in 'LR':
                brow = 'brow'+side
                if brow not in t['shifts']:
                    c = parts['eye'+side]
                    parts[brow][2] = c[2]+(self.anchor[brow]-self.eye[side])@c[:2]*.62
                    parts[brow][:2] = c[:2]*.66
                ear = 'ear'+side
                pin = self.anchor[ear].copy()
                pin[0] = np.sign(pin[0])*.45
                ref = self._prior('face',pin[None],k)[0]
                face = (self._face.basis(pin[None]) @ parts['face'])[0]
                if ear in t['shifts']:
                    face = .60*(parts[ear][2]-ref)+.40*face
                parts[ear][2] = face
            rows.append(parts)
        self._solutions = {r:np.stack([p[r] for p in rows]) for r in rows[0]}

    def _pose_data(self,x,y):
        key = (float(x),float(y))
        if key not in self._pose_cache:
            k = self.angles(x,y)
            w = self.field.weights(x,y)*self.mix
            val = {r:np.einsum('i,ijk->jk',w,m) for r,m in self._solutions.items()}
            if len(self._pose_cache)>1024:
                self._pose_cache.clear()
            self._pose_cache[key] = (k,val)
        return self._pose_cache[key]

    def _free(self,p):
        # Smoothly share the roots, with optional locks at measured sites.
        t = _gate((p[:,1]+.5)/.435)
        for q in self.rootPoints:
            r = np.linalg.norm((p-q)/[.19,.17],axis=1)
            t *= _gate((r-.28)/.72)
        return t[:,None]

    def _basis_for(self,role,p):
        if role=='face':
            return self._face.basis(p),self._hair.basis(p),_gate((-p[:,1]-.07)/.37)[:,None]
        if role in HAIR:
            return None,self._hair.basis(p),self._free(p) if role in ('front','back') else None
        return None,None,None

    def _evaluate(self,role,p,x,y,bases,limit=True):
        if not (x or y) or not self.strength:
            return np.zeros_like(p)
        k,offset = self._pose_data(x,y)
        face_basis,hair_basis,blend = bases
        v = self._prior(role,p,k)
        if role in ('face',*HAIR):
            if role in offset:
                b = face_basis if role=='face' else hair_basis
                v += b @ offset[role]
            if blend is not None:
                cap = self._cap(p,k)
                if 'scalp' in offset:
                    cap += hair_basis @ offset['scalp']
                v = v+blend*(cap-v) if role=='face' else cap+blend*(v-cap)
        else:
            if role.startswith('ear'):
                pin = self.anchor[role].copy()
                pin[0] = np.sign(pin[0])*.45
                v += self._prior('face',pin[None],k)[0]
            if role in offset:
                c = offset[role]
                origin = self.eye[role[-1]] if role.startswith('eye') else self.anchor[role]
                v += (p-origin) @ c[:2] + c[2]
        raw = (v @ self.R.T)*(self.width*self.strength)
        if limit and self.model is not None:
            return self.model.bound(role,p,x,y,raw)
        return raw

    def delta(self,role,points,x,y):
        p = self.local(points)
        if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or not np.isfinite([x,y]).all():
            raise ValueError('无效的顶点或控制器坐标')
        x,y = np.clip([x,y],-1.,1.)
        return self._evaluate(role,p,x,y,self._basis_for(role,p))

    def grid(self,role,points,nx,ny):
        p = self.local(points)
        bases = self._basis_for(role,p)
        return np.asarray([[self._evaluate(role,p,x,y,bases) for x in np.linspace(-1.,1.,nx)]
                            for y in np.linspace(-1.,1.,ny)])


