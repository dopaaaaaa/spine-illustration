"""Shape prior and reference fitting for a 2-D illustrated head.

All source and reference points live in ONE registered screenshot, x right,
y down. L and R mean screen left and right. The pad has y up. Mapped points
are input + delta(...); a rotated/scaled Spine attachment still needs its own
world-to-local conversion. No file, character, image or skeleton dependencies.
"""
from __future__ import annotations

import math
import numpy as np

ROLES = ('face', 'eyeL', 'eyeR', 'browL', 'browR', 'nose', 'mouth',
         'earL', 'earR', 'scalp', 'front', 'back', 'tail')
_GROUPS = set(ROLES) | {'axis', 'outline', 'chin', 'irisL', 'irisR'}
_ZERO = np.zeros(2)


def _clean(marks):
    if not isinstance(marks, dict):
        raise ValueError('marks must be a face-marks group dictionary')
    out = {}
    for k in _GROUPS:
        if k not in marks or marks[k] is None:
            continue
        p = np.asarray(marks[k], dtype=float)
        if p.size == 0:
            continue
        if p.shape == (2,):
            p = p[None]
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError(f'{k}: expected finite pairs of screenshot coordinates')
        out[k] = p
    return out


def _center(p):
    return .5 * (p.min(0) + p.max(0))


def _span(p):
    return np.ptp(p, axis=0)


def _eye(m, side):
    if 'iris' + side in m:
        return m['iris' + side][0]
    if 'eye' + side in m:
        return _center(m['eye' + side])
    raise ValueError('Need iris or eye on both screen sides')


def _arc(points, n):
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if length[-1] < 1e-6:
        return None
    keep = np.r_[True, np.diff(length) > 1e-8]
    t = np.linspace(0., length[-1], n)
    return np.stack([np.interp(t, length[keep], p[keep]) for p in points.T], axis=1)


def _jaw(m):
    # Both open arcs have an endpoint at the chin. This avoids matching an
    # outer cheek to the chin just because the two visible lengths changed.
    p = m.get('outline')
    if p is None or len(p) < 3:
        return None
    if p[0, 0] > p[-1, 0]:
        p = p[::-1]
    i = (int(np.argmin(np.linalg.norm(p - m['chin'][0], axis=1)))
         if 'chin' in m else int(p[:, 1].argmax()))
    if not 0 < i < len(p) - 1:
        return None
    l, r = _arc(p[:i + 1], 8), _arc(p[i:], 8)
    if l is None or r is None:
        return None
    return np.vstack([l[:-1], r])


def _gate(z):
    t = np.clip(z, 0., 1.)
    return t * t * (3. - 2. * t)


def _bound(q, limit):
    """Soft radial cap. Small residuals retain near-unit gain."""
    q = np.asarray(q, float)
    return q / (1. + (np.sum(q*q, axis=-1, keepdims=True) / limit**2)**2)**.25


def _confidence(d, radius):
    return 1. / (1. + (np.sum(d*d, axis=-1) / radius**2)**2)


def _kernel(q, k):
    # The zero row factors out exactly. A distant direction has little
    # influence, even if only one observed pose exists.
    def features(p):
        x, y = p.T
        return np.stack([x, y, .65*x*x, .65*y*y, .8*x*y], axis=-1)
    scale = np.exp(-.64 * np.sum((q[:, None] - k[None])**2, axis=2))
    return (features(q) @ features(k).T) * scale


def _number(options, key, default, lo, hi):
    v = float(options.get(key, default))
    if not lo <= v <= hi:
        raise ValueError(f'{key} must be in [{lo}, {hi}]')
    return v


class Surface:
    """Construct once per screenshot. All layers in a group share the same map.

    options: strength, yaw_deg, pitch_deg, reference_mix, roll_deg, face_width,
    depth, depth_mix. A depth map is an optional H x W array aligned to the
    original screenshot. Depth is in face widths, positive towards camera,
    zero at the pivot, NaN for missing. It can be sampled from any 3-D mesh.
    targets: iterable of {x, y, marks, weight?} with normalized pad coordinates.
    Each target can be a subset of marks. Outlines may have unequal point counts.
    """

    def __init__(self, marks, options=None, targets=None):
        opt = {} if options is None else options
        self.strength = _number(opt, 'strength', 1., 0., 1.5)
        self.yaw = math.radians(_number(opt, 'yaw_deg', 21., 0., 45.))
        self.pitch = math.radians(_number(opt, 'pitch_deg', 16., 0., 40.))
        self.mix = _number(opt, 'reference_mix', .85, 0., 1.)
        self.depth_mix = _number(opt, 'depth_mix', .35, 0., 1.)
        m = _clean(marks)
        l, r = _eye(m, 'L'), _eye(m, 'R')
        span = float(np.linalg.norm(r-l))
        if span <= 0. or l[0] >= r[0]:
            raise ValueError('Check left/right eye assignment in screenshot space')
        # Derive a roll from paired eyes without forcing the source to a frontal
        # view. An artist's override helps with asymmetric gaze or stylized eyes.
        tilt = math.degrees(math.atan2(*(r-l)[::-1]))
        self.roll_deg = _number(opt, 'roll_deg', float(np.clip(tilt, -35., 35.)), -89., 89.)
        c, s = math.cos(math.radians(self.roll_deg)), math.sin(math.radians(self.roll_deg))
        self.R = np.array([[c, -s], [s, c]])
        origin = .5*(l+r)
        outline = m.get('outline')
        mid, w = 0., span/.415
        if outline is not None and len(outline) >= 3:
            u = (outline-origin) @ self.R[:, 0]
            if np.ptp(u) > span*1.32:
                w = float(np.clip(np.ptp(u), span*1.55, span*3.25))
                mid = .5*(u.max()+u.min())
        self.width = _number(opt, 'face_width', w, 1e-8, math.inf)
        if not math.isfinite(self.width):
            raise ValueError('face_width must be finite')
        self.origin = origin + self.R[:, 0]*np.clip(mid, -.20*self.width, .20*self.width)
        self.m = m = self._normalize(m)
        self.jaw = _jaw(m)
        if 'chin' in m:
            self.chin = m['chin'][0]
        elif self.jaw is not None:
            self.chin = self.jaw[7]
        else:
            self.chin = np.array([0., .48])
        self.height = float(np.clip(self.chin[1], .31, .74))
        self.eye = {a: _eye(m, a) for a in 'LR'}
        self.eye_mid = .5 * (self.eye['L'] + self.eye['R'])
        self.span = {a: (np.clip(_span(m['eye'+a]), [.09, .045], [.43, .31])
                         if 'eye'+a in m else np.array([.255, .14])) for a in 'LR'}
        self.anchor = {}
        for a, sign in [('L', -1.), ('R', 1.)]:
            self.anchor['brow'+a] = self.eye[a] - [0., .119]
            self.anchor['ear'+a] = np.array([.48*sign, .11])
        for n, t in [('nose', .32), ('mouth', .66)]:
            self.anchor[n] = (1.-t)*self.eye_mid + t*self.chin
        for n in self.anchor:
            if n in m:
                self.anchor[n] = _center(m[n])
        self.bias = float(np.clip(.6*self.eye_mid[0]+.4*self.anchor['nose'][0], -.18, .18))
        self.bend = float(np.clip(self.chin[0]-self.eye_mid[0], -.18, .18))
        self._depth = None
        if opt.get('depth') is not None and self.depth_mix:
            self._setup_depth(np.asarray(opt['depth'], float))
        self._eye_z = .432 + (0. if self._depth is None else
                              float(self._relief(np.stack(list(self.eye.values()))).mean()))
        self.knots = self.jaw if self.jaw is not None else self.chin[None]
        self._banks = {}
        self._cache = {}
        if targets is not None and self.mix:
            self._fit(targets)
        self._setup_guard()

    def _normalize(self, groups):
        return {k: ((p-self.origin)/self.width) @ self.R for k, p in groups.items()}

    def _setup_depth(self, depth):
        if depth.ndim != 2 or depth.size == 0:
            raise ValueError('depth must be a nonempty H x W array')
        # Average sampled depths into smooth low-frequency residuals. Holes in
        # eyelids and lips must never become a steep drop into the skull.
        y, x = np.mgrid[-.66:.84:85j, -.72:.72:85j]
        q = np.column_stack([x.ravel(), y.ravel()])
        uv = np.rint(q @ self.R.T*self.width+self.origin).astype(np.int64)
        j, i = uv.T
        valid = (i >= 0) & (i < depth.shape[0]) & (j >= 0) & (j < depth.shape[1])
        vals = np.full(len(q), np.nan)
        vals[valid] = depth[i[valid], j[valid]]
        mask = np.isfinite(vals)
        if not mask.any():
            return
        t = np.clip(vals[mask], -.1, .75) - self._z(q[mask])
        y, x = np.mgrid[-.5:.75:8j, -.6:.6:8j]
        nodes = np.column_stack([x.ravel(), y.ravel()])
        d = np.exp(-np.sum((nodes[:, None]-q[mask])**2, axis=2)/.022)
        self._depth = (nodes, (d @ np.clip(t, -.155, .155))/(12.+d.sum(axis=1)))

    def _relief(self, p):
        if self._depth is None:
            return 0.
        nodes, vals = self._depth
        # Separability avoids allocating an N x 64 x 2 tensor per pose.
        u = np.exp(-((p[:, :1]-nodes[:8, 0])**2)/.048)
        v = np.exp(-((p[:, 1:]-nodes[::8, 1])**2)/.048)
        return self.depth_mix * ((v @ vals.reshape(8, 8))*u).sum(1) / (.55+u.sum(1)*v.sum(1))

    def _z(self, p):
        x, y = p.T
        center = .68*self.eye_mid[0]+self.bend*np.tanh(y/self.height)
        return .065 + .345*np.exp(-6.4*(x-center)**2-.84*y*y)

    def _angles(self, x, y):
        a = self.yaw*x*(1.-.8*self.bias*x)
        b = self.pitch*y
        return math.sin(a), math.sin(b), math.cos(a)-1., math.cos(b)-1.

    def _base(self, role, p, angles):
        sx, sy, cx, cy = angles
        x, y = p.T
        if role == 'face':
            z = self._z(p)+self._relief(p)
            face = np.column_stack([sx*z+.58*cx*x-.105*sx*sy*y,
                                    -sy*z+.72*cy*y+.11*sx*sy*x])
            # Let the covered forehead share the crown's motion. This matters
            # for flat illustrations where the skin extends below the fringe
            # all the way to the top of the skull, with no separate scalp.
            t = _gate((-y-.08)/.335)[:, None]
            if t.any():
                face += t*(self._base('scalp', p, angles)-face)
            return face
        if role in ('eyeL', 'eyeR', 'browL', 'browR'):
            side = role[-1]
            u = self.eye[side]
            dx, dy = (p-u).T
            w, h = self.span[side]
            # Both eyes rotate at one depth and take the same vertical lift.
            # The shallow optical shear is shared by every lash, lid and iris.
            ex = sx*self._eye_z+cx*u[0]
            ey = -sy*self._eye_z + cy*u[1]
            skew = sx*(1. if side == 'L' else -1.)
            fx = cx*.7 + .16*skew - .7*self.bias*sx
            fy = cy*.5 + .17*sy
            if role.startswith('brow'):
                return np.column_stack([ex+.84*fx*dx+.08*sx*dy, ey+.58*fy*dy-.08*sy*dx])
            g = .32*sy*np.tanh(dy/(.4*h))
            lim = min(.68*w, 1.8*h)
            dx2 = lim*np.tanh(dx/lim)
            return np.column_stack([ex+fx*dx+g*dx2+.105*sx*dy,
                                    ey+fy*dy+.53*g*dy-.075*sy*dx])
        if role in ('nose', 'mouth'):
            u = self.anchor[role]
            dx, dy = (p-u).T
            z = (.548 if role == 'nose' else .403)
            if self._depth is not None:
                z += .48*float(self._relief(u[None])[0])
            return np.column_stack([sx*z+cx*(u[0]+.58*dx)+.07*sx*dy,
                                    -sy*(z-.038)+cy*u[1]+(.22*sy+.6*cy)*dy-.1*sx*sy*dx])
        if role.startswith('ear'):
            u = self.anchor[role]
            dx, dy = (p-u).T
            pin = np.array([math.copysign(.448, u[0]), min(.20, max(.0, u[1]))])
            move = self._base('face', pin[None], angles)[0]
            toward = sx*(-1. if role == 'earL' else 1.)
            return np.column_stack([move[0]+(.65*cx-.46*toward)*dx+.085*sx*dy,
                                    move[1]+.64*cy*dy-.05*sx*dx])
        if role == 'tail':
            # Socket follows the posterior volume. Keep the free strands
            # available for the character's own IK / secondary motion.
            return np.column_stack([-.275*sx+.41*cx*x, .262*sy+.41*cy*y])
        # The crown has a rounded interior but a stable silhouette. Fringe
        # and rear strands blend away only below their common root band.
        f = np.maximum(0., 1.-(x/.675)**2-((y+.15)/.64)**2)**2
        z = .026+.341*f
        if role == 'front':
            t = _gate((y+.415)/.395)
            z = z+t*(.413-.125*np.tanh(2.1*x)**2-z)
        elif role == 'back':
            t = _gate((y+.42)/.61)
            z = z+t*(-.108-.058*f-z)
        return np.column_stack([sx*z+.34*cx*x-.055*sx*sy*y,
                                -sy*(z-.046)+.35*cy*(y+.13)+.055*sx*sy*x])
    def _basis(self, q):
        # A smooth partition of unity with a weak outside anchor. Equal
        # displacements stay coherent on cheek, ink and clipping boundaries.
        a = np.exp(-np.sum(q*q, axis=1, keepdims=True)/.073)
        # Use direct differences to remain well conditioned at large offsets.
        d = q[:, :1]-self.knots[:, 0]
        e = q[:, 1:]-self.knots[:, 1]
        b = np.exp(-(d*d+e*e)/.073)
        return b/(b.sum(axis=1, keepdims=True)+.21+.20*a)

    def _face_obs(self, m, angles):
        jaw = _jaw(m)
        qs, ds, ws = [], [], []
        if jaw is not None and self.jaw is not None:
            # Ignore implausible contours, e.g. a hair strand mistakenly
            # traced from one temple all the way back to the mouth.
            move = jaw-self.jaw-self._base('face', self.jaw, angles)
            local = np.pad(move, ((2, 2), (0, 0)), 'edge')
            med = np.median([local[i:i+len(move)] for i in range(5)], axis=0)
            score = _confidence(move, .21)*_confidence(move-med, .055)
            qs.extend(self.jaw)
            ds.extend(.64*move+.36*med)
            ws.extend(score)
        if 'chin' in m:
            v = m['chin'][0]-self.chin-self._base('face', self.chin[None], angles)[0]
            qs.append(self.chin)
            ds.append(v)
            ws.append(3.25*_confidence(v, .22))
        if not qs:
            return None
        design = self._basis(np.asarray(qs))
        B = design.T * np.asarray(ws)[None]
        # Regularize the *offset*, leaving the linework in the source intact.
        eye = np.eye(len(self.knots))
        smooth = np.diff(eye, axis=0)
        lhs = B @ design + .026*eye + .14*smooth.T @ smooth
        coef = np.linalg.solve(lhs, B @ _bound(np.asarray(ds), .24))
        return _bound(coef, .19)

    def _eye_obs(self, m, a, angles):
        eye, iris = 'eye'+a, 'iris'+a
        obs, weight = [], []
        scales = _ZERO
        if iris in m and iris in self.m:
            c = self.eye[a]
            err = m[iris][0]-c-self._base(eye, c[None], angles)[0]
            obs.append(err)
            weight.append(1.7*_confidence(err, .215))
        if eye in m and eye in self.m:
            p, t = self.m[eye], m[eye]
            warped = p + self._base(eye, p, angles)
            err = _center(t)-_center(warped)
            score = _confidence(err, .215)
            if len(t) >= 3 and len(warped) >= 3:
                ratio = _span(t)/np.maximum(_span(warped), .01)
                width_ok = _confidence(ratio-1., .52)
                scales = _bound(ratio-1., .22) * width_ok * score
                score *= width_ok
            obs.append(err)
            weight.append(score)
        if not obs:
            return None
        dx = np.asarray(weight) @ np.asarray(obs)/(.064+sum(weight))
        return np.r_[_bound(dx, .204), scales]

    def _fit(self, targets):
        rows = {}
        for t in targets:
            x = _number(t, 'x', 0., -1., 1.)
            y = _number(t, 'y', 0., -1., 1.)
            w = _number(t, 'weight', 1., 0., 1.)
            if not w or (x == 0. and y == 0.):
                continue
            m = self._normalize(_clean(t.get('marks', {})))
            a = self._angles(x, y)
            def add(role, val):
                if val is not None:
                    rows.setdefault(role, []).append(((x, y), w, val))
            add('face', self._face_obs(m, a))
            for side in 'LR':
                add('eye'+side, self._eye_obs(m, side, a))
            for role in ('browL', 'browR', 'nose', 'mouth', 'earL', 'earR',
                         'scalp', 'back', 'front', 'tail'):
                if role in m and role in self.m:
                    c = _center(self.m[role])
                    e = _center(m[role])-c-self._base(role, c[None], a)[0]
                    add(role, _bound(e, .20)*_confidence(e, .21))
        for role, group in rows.items():
            pos, weights, vals = map(np.asarray, zip(*group))
            K = _kernel(pos, pos) + np.diag(.014/np.maximum(.01, weights))
            V = vals.reshape(len(pos), -1)*weights[:, None]
            self._banks[role] = pos, np.linalg.solve(K, V)
 
    @staticmethod
    def _sym(g):
        # Vectorized symmetric part of the Jacobian of a displacement.
        # g axis order is d/dy, d/dx, then sample, then vector component.
        return np.stack([g[1, :, 0], g[0, :, 1], g[0, :, 0]+g[1, :, 1]])

    def _setup_guard(self):
        # Different layers must get exactly the same safety gain. Sampling
        # these derivatives on the input triangles instead would separate
        # neighboring layers which happen to have different triangulations.
        # The base response is linear in sx, sy, cx, cy and sx*sy.
        self._slices = {}
        fields, count = [], 0
        for role in ROLES:
            if role in ('face', 'scalp', 'front', 'back'):
                y, x = np.mgrid[-1.:1.:41j, -1.:1.:41j]
            elif role.startswith('eye'):
                u, v = self.eye[role[-1]]
                w, h = self.span[role[-1]]
                y, x = np.mgrid[-2.5:2.5:39j, -2.:2.:11j]
                y, x = v+h*y, u+w*x
            else:  # Affine, so the Jacobian is constant.
                y, x = np.mgrid[-.5:.5:2j, -.5:.5:2j]
            q = np.column_stack([x.ravel(), y.ravel()])

            def gradient(f):
                v = f.reshape(*x.shape, -1)
                return np.stack([d.reshape(len(q), -1) for d in
                                 np.gradient(v, y[:, 0], x[0], axis=(0, 1))])

            if role == 'face' and 'face' in self._banks:
                self._guard = gradient(self._basis(q))
            mats = [self._sym(gradient(self._base(role, q, k))) for k in np.eye(4)]
            xy = self._sym(gradient(self._base(role, q, (1., 1., 0., 0.))))
            fields.append(np.stack(mats + [xy-mats[0]-mats[1]]))
            self._slices[role] = slice(count, count+len(q))
            count += len(q)
        self._gradients = np.concatenate(fields, axis=2)

    def _gain(self, angles, corr):
        # Bound compression smoothly before reaching a singular local map.
        # The final mesh still needs a separate signed-area check, especially
        # for long, narrow triangles or clipping polygons spanning the head.
        a = np.asarray((*angles, angles[0]*angles[1]))
        j = np.einsum('i,ijk->jk', a, self._gradients)
        if 'face' in corr:
            j[:, self._slices['face']] += self._sym(self._guard @ corr['face'])
        for role in ('eyeL', 'eyeR'):
            if role in corr:
                j[:2, self._slices[role]] += corr[role][2:, None]
        xx, yy, xy = j
        peak = .5*float(np.max(np.hypot(xx-yy, xy)-xx-yy))
        raw = peak*self.strength
        if raw <= .70:
            return self.strength
        return (.70+.11*math.tanh((raw-.70)/.11))/peak

    def _pose(self, x, y):
        key = (x, y)
        if key in self._cache:
            return self._cache[key]
        corrections = {}
        query = np.array([[x, y]])
        for role, (pos, coeff) in self._banks.items():
            val = self.mix * (_kernel(query, pos) @ coeff)[0]
            if role == 'face':
                val = _bound(val.reshape(-1, 2), .20)
                slope = np.sqrt(np.sum((self._guard @ val)**2, axis=(0, 2))).max()
                val /= max(1., slope/.36)
            elif role in ('eyeL', 'eyeR'):
                val = np.r_[_bound(val[:2], .19), _bound(val[2:], .225)]
            else:
                val = _bound(val, .19)
            corrections[role] = val
        l, r = corrections.get('eyeL'), corrections.get('eyeR')
        if l is not None and r is not None:
            # Suppress vertical drift between eye groups while preserving
            # moderate perspective and leaving their horizontal travel alone.
            common = .5*(l[1]+r[1])
            l[1] = common+.26*(l[1]-common)
            r[1] = common+.26*(r[1]-common)
        if len(self._cache) >= 768:
            self._cache.clear()
        angles = self._angles(x, y)
        pose = angles, corrections, self._gain(angles, corrections)
        self._cache[key] = pose
        return pose

    def delta(self, role, points, x, y):
        """Return Nx2 displacements in source screenshot pixels, not world positions."""
        if role not in ROLES:
            raise ValueError(f'Unknown head role {role!r}. Use {ROLES}')
        p = np.asarray(points, dtype=float)
        if not p.size:
            return np.empty((0, 2), float)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError('points must be a finite N x 2 array')
        x, y = float(x), float(y)
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError('Non-finite controller position')
        x, y = max(-1., min(1., x)), max(-1., min(1., y))
        if self.strength == 0. or (x == 0. and y == 0.):
            return np.zeros_like(p)
        q = ((p-self.origin)/self.width) @ self.R
        angles, corr, gain = self._pose(x, y)
        d = self._base(role, q, angles)
        c = corr.get(role)
        if c is not None:
            if role == 'face':
                d += self._basis(q) @ c
            elif role in ('eyeL', 'eyeR'):
                d += c[:2]+(q-self.eye[role[-1]])*c[2:]
            else:
                d += c
        elif role.startswith('brow') and 'eye'+role[-1] in corr:
            d += corr['eye'+role[-1]][:2]
        elif role.startswith('ear') and 'face' in corr:
            pin = self.anchor[role].copy()
            pin[0] = math.copysign(.448, pin[0])
            d += (self._basis(pin[None]) @ corr['face'])[0]
        return (d @ self.R.T)*(self.width*gain)

