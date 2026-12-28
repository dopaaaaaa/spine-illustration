"""Optional local suggestions for a registered setup image. Always review before use."""
from pathlib import Path
import re
import numpy as np
from PIL import Image
from .geometry import Camera
from .marks import LABELS

_IGNORE = r'highlight|glint|specular|shadow|shine|tear|blush|eyebag|eyeshadow|earring|(?<![a-z])acc(?![a-z])|高光|反光|泪|淚|眼影|眼袋|阴影|腮红|耳[环環坠墜饰釘钉夹]|装饰|飾品'
_PUPIL = r'iris|pupil|瞳|虹膜|眼珠|黑眼球|眼黑'
_WHITE = r'sclera|eye[ _-]*white|white[ _-]*eye|眼白|白眼球'
_EDGE = r'lash|lid|liner|睫|眼[皮线線睑瞼]'


def _selected(plan, row):
    if 'roles' not in plan:
        return row.get('role')
    slot, key = row['slot'], row['key']
    for role, parts in plan['roles'].items():
        if slot in parts or slot+'::'+key in parts or ['default', slot, key] in parts:
            return role


def _png(root, name):
    name = name.replace('\\', '/')
    if not name or name.startswith('/') or ':' in name or '..' in name.split('/'):
        return
    path = root / (name if name.lower().endswith('.png') else name+'.png')
    try:
        path = path.resolve()
        if path.is_relative_to(root) and path.is_file():
            with Image.open(path, formats=['PNG']) as img:
                img.thumbnail((768, 768), Image.Resampling.LANCZOS)
                return np.asarray(img.convert('RGBA'))
    except (OSError, ValueError, Image.DecompressionBombError):
        pass


def _middle(points):
    return (points.min(0)+points.max(0))*.5


def _layer(row, role, name, cam, screen, root, warnings):
    a, b, c, d = row['bounds']
    corners = cam.screen(np.asarray(row.get('corners', [[a,d],[c,d],[c,b],[a,b]]), float))
    if (not np.isfinite(corners).all() or np.any(_middle(corners) < 0)
            or np.any(_middle(corners) > cam.size) or min(np.ptp(corners, axis=0)) < 1):
        return
    data = _png(root, row.get('image') or row['key'])
    if data is None:
        warnings.add('有图层缺少可读 PNG，仅参考可辨识部件的包围框。')
        if role == 'face' or role.startswith('ear'):
            return
        # Do not produce rectangular contours from missing PNGs.
        return name, corners, False
    if row['type'] == 'mesh':
        warnings.add('网格附件按包围框估算贴图位置，请检查旋转、裁边和局部变形。')
    alpha = data[..., 3]
    mask = alpha >= max(16, .27 * alpha.max())
    if mask.sum() < 3 or (role == 'face' and mask.mean() > .97):
        return
    mat = np.array([corners[1]-corners[0], corners[3]-corners[0]])

    def project(mask):
        yy, xx = np.nonzero(mask)
        uv = (np.column_stack((xx, yy))+.5) / mask.shape[::-1]
        return corners[0] + uv @ mat

    if role.startswith('ear'):
        # Skip an ear hidden by hair or only present in a non-visible setup.
        opaque = alpha > 210
        src = data[opaque, :3]
        xy = np.floor(project(opaque)).astype(int)
        ok = ((xy >= 0) & (xy < cam.size)).all(1)
        dst = screen[xy[ok, 1], xy[ok, 0]]
        matched = (dst[:, 3] > 180) & (abs(dst[:, :3].astype(int)-src[ok]).max(1) < 14)
        if matched.sum() < max(6, .12*len(src)):
            return
    # Only the silhouette is needed. This also keeps large face layers small.
    core = np.zeros_like(mask)
    core[1:-1,1:-1] = (mask[1:-1,:-2] & mask[1:-1,2:] & mask[:-2,1:-1] & mask[2:,1:-1])
    return name, project(mask & ~core), True


def _largest(items):
    return max(items, key=lambda item: np.prod(np.ptp(item[1], axis=0)))[1]


def _eye(items, side, put):
    if not items:
        return
    white = [i for i in items if re.search(_WHITE, i[0])]
    pupil = [i for i in items if re.search(_PUPIL, i[0]) and not re.search(_WHITE, i[0])]
    if not pupil and white:
        # Common split: eye = iris, sclera = white, eyelash = outline.
        pupil = [i for i in items if re.search('eye|眼', i[0]) and
                 not re.search(_WHITE+'|'+_EDGE, i[0])]
    base = _largest(white or items)
    center = _middle(base)
    span = np.linalg.norm(np.ptp(base, axis=0))
    if pupil and np.linalg.norm(_middle(_largest(pupil))-center) < span*.6:
        put('iris'+side, [_middle(_largest(pupil))])
    layers = [pts for _, pts, ok in items if ok and np.linalg.norm(_middle(pts)-center) < .95*span
              and np.linalg.norm(np.ptp(pts, axis=0)) < 2.3*span]
    if not layers or not any(not re.search(_PUPIL, i[0]) for i in items):
        return
    points = np.vstack(layers)
    radius = np.ptp(points, axis=0)/2
    if min(radius) < 1 or radius[1] < radius[0]*.07:
        return
    # Intersect successive supporting lines so even sparse lash tips are inside.
    origin = _middle(points)
    t = np.arange(12)*np.pi/6
    normal = np.stack((np.cos(t), np.sin(t)), axis=1)
    extent = np.array([(((points-origin)/radius)*n).sum(1).max() for n in normal])+.02
    ring = []
    for k in range(len(t)):
        ids = [k-1,k]
        pt = origin + radius*np.linalg.solve(normal[ids], extent[ids])
        if not ring or np.linalg.norm(pt-ring[-1]) > .02*span:
            ring.append(pt)
    if len(ring) >= 5:
        put('eye'+side, ring)


def _stroke(points, reverse=False):
    # Trace a brow or lip from the centre of its ink, in the layer's own tilt.
    axis = np.linalg.eigh(np.cov(points.T))[1][:,-1]
    if (axis[0] < 0) != reverse:
        axis = -axis
    t = points @ axis
    norm = (t-t.min()) / max(1.e-6, np.ptp(t))
    return [points[np.argsort(abs(norm-v))[:max(1,len(points)//15)]].mean(0)
            for v in (.04,.5,.96)]


def _jaw(points, axes, eye_mid, eyes, put):
    local = points @ axes
    center = _middle(local)
    width, height = np.ptp(local, axis=0)
    if width < 10 or not .53 < height/width < 2.4:
        return
    # The ray origin lies inside the face close to temple height. For each
    # direction take the outermost ink, ignoring eyes/holes inside the mask.
    if eye_mid is not None:
        center[1] = np.clip((eye_mid @ axes)[1]-.12*height,
                            center[1]-.18*height, center[1]+.2*height)
    q = (local-center)/[width, height]
    chin = np.median(local[q[:,1] >= q[:,1].max()-.004], axis=0)
    if abs(chin[0]-center[0]) > width*.37:
        return
    theta = np.arctan2(q[:,0], q[:,1])
    middle = np.arctan2(*((chin-center)/[width, height]))
    radius = np.linalg.norm(q, axis=1)
    arc = []
    ends = [-np.pi/2,np.pi/2]
    if eye_mid is not None:
        # Prefer the temple beside the upper lash rather than extending the
        # pupil-to-pupil tilt far beyond an asymmetrical three-quarter face.
        for i, eye in enumerate(eyes):
            near = np.where(abs(theta-ends[i]) < .18)[0]
            if len(near) and eye and len(eye) >= 3:
                y = np.min(np.asarray(eye)[:,1])
                edge = abs(points[near,1]-y)/height - .08*radius[near]
                ends[i] = theta[near[np.argmin(edge)]]
    for angle in np.r_[np.linspace(ends[0],middle,8),np.linspace(middle,ends[1],8)[1:]]:
        near = np.where(abs(theta-angle)<.047)[0]
        if len(near):
            score = radius[near]-1.25*abs(theta[near]-angle)
            arc.append(local[near[np.argmax(score)]])
    if len(arc) >= 11:
        put('outline', np.array(arc) @ axes.T)
        put('chin', [chin @ axes.T])


def suggest(plan, layers, image, images):
    """Return sparse face-marks and review notes. Inputs and files are left intact."""
    cam = Camera(plan['box'], image.size)
    screen = np.asarray(image.convert('RGBA'))
    root = Path(images).resolve()
    proposals, warnings = {}, set()
    groups = {r:[] for r in ('face','eyeL','eyeR','browL','browR','nose','mouth','earL','earR')}

    def put(key, points):
        pts = np.asarray(points, float)
        if np.isfinite(pts).all() and (pts >= 0).all() and (pts <= image.size).all():
            proposals[key] = pts.round(2).tolist()

    for row in layers['layers']:
        if (row.get('skin') != 'default' or not row.get('setup') or not row.get('visible', True)
                or row['type'] not in ('mesh','region') or 'bounds' not in row):
            continue
        role = _selected(plan, row)
        name = ' '.join((row['slot'], row['key'], row.get('image',''))).lower()
        if role not in groups or re.search(_IGNORE, name):
            continue
        if role == 'mouth' and re.search('tongue|teeth|牙|舌', name):
            continue
        layer = _layer(row, role, name, cam, screen, root, warnings)
        if layer is not None:
            groups[role].append(layer)
    for side in 'LR':
        _eye(groups['eye'+side], side, put)
        brow, ear = 'brow'+side, 'ear'+side
        if groups[brow]:
            put(brow, _stroke(_largest(groups[brow]), side=='L'))
        if groups[ear]:
            points = _largest(groups[ear])
            # The innermost tip can be the earlobe, especially on a tilted head.
            # Place the root a little inside the face-side edge at mid-height.
            root_pt = _middle(points)
            root_pt[0] += np.ptp(points[:,0]) * (.35 if side=='L' else -.35)
            put(ear, [root_pt])
    if groups['nose']:
        put('nose', [_middle(_largest(groups['nose']))])
    if groups['mouth']:
        lips = [i for i in groups['mouth'] if re.search('line|唇线|嘴线|口线', i[0])]
        points = _largest(lips or groups['mouth'])
        if np.ptp(points[:,0]) >= 1.4*np.ptp(points[:,1]):
            put('mouth', _stroke(points))
        else:
            put('mouth', [_middle(points)])

    axes, eye_mid = np.eye(2), None
    eyes = [proposals.get('iris'+side) or proposals.get('eye'+side) for side in 'LR']
    if all(eyes):
        left, right = [_middle(np.asarray(p)) for p in eyes]
        dx, dy = right-left
        if dx > max(1, abs(dy)):
            axes = np.array([[dx,-dy],[dy,dx]])/np.hypot(dx,dy)
            eye_mid = (left+right)/2
        else:
            warnings.add('眼部左右位置异常，请先核对 plan.json 中按画面左右划分的图层。')
    if groups['face']:
        face = _largest(groups['face'])
        _jaw(face, axes, eye_mid, [proposals.get('eye'+side) for side in 'LR'], put)
        if all(k in proposals for k in ('browL','browR','nose','mouth','chin','outline')):
            brow = np.mean([proposals['browL'][0],proposals['browR'][0]],axis=0)
            crown = np.min(face @ axes[:,1])
            upper = brow-.62*((brow @ axes[:,1])-crown)*axes[:,1]
            put('axis', [upper,brow,proposals['nose'][0],np.mean(proposals['mouth'],axis=0),
                         proposals['chin'][0]])

    notes = sorted(warnings)
    if proposals:
        notes.append('自动预填只作起点，请校对画面左右、睫毛外沿、瞳心、下巴与可见耳根。')
    else:
        notes.append('未找到可预填的部件，请检查默认皮肤的 setup、贴图目录与图层分组。')
    missing = [title for k, title in LABELS.items() if k not in proposals and not k.startswith('ear')]
    if missing:
        notes.append('未预填 ' + '、'.join(missing))
    return proposals, notes

