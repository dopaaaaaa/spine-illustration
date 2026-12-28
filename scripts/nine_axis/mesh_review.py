"""Audit the sampled setup-space mesh before exporting slider channels.

Distances use registered screenshot pixels. These checks cover mesh motion only,
not final draw order, clipping, animated attachments, physics or an idle overlay.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import signed


def _texture(root, item, key):
    if root is None or item.get('sequence'):
        return None
    name = str(item.get('path') or item.get('name') or key).replace('\\', '/')
    p = Path(name)
    if p.is_absolute() or p.drive or '..' in p.parts or not p.name:
        return None
    exts = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
    choices = ([p] if p.suffix.lower() in exts else []) + [Path(name+e) for e in exts]
    for file in choices:
        path = root / file
        if path.is_file() and path.resolve().is_relative_to(root):
            try:
                with Image.open(path) as im:
                    return np.asarray(im.convert('RGBA').getchannel('A'))
            except (OSError, Image.DecompressionBombError):
                return None
    return None


def _opaque(alpha, uv):
    """Sample alpha at material coordinates, not at the tile's bounding box."""
    h, w = alpha.shape
    x, y = (uv * [w, h] - .5).clip([0, 0], [w-1, h-1]).T
    i, j = x.astype(int), y.astype(int)
    u, v = np.minimum(w-1, i+1), np.minimum(h-1, j+1)
    a, b = x-i, y-j
    values = ((1-b)*((1-a)*alpha[j, i]+a*alpha[j, u]) +
              b*((1-a)*alpha[v, i]+a*alpha[v, u]))
    return (values > 127.5) & ((uv >= 0) & (uv <= 1)).all(1)


def _active(slot, item, key):
    def on(obj):
        c = str(obj.get('color', '')).lstrip('#')
        return len(c) != 8 or c[-2:] != '00'
    return slot.get('attachment') == key and on(slot) and on(item)


def _select(uid, spec):
    if isinstance(spec, str):
        return uid[0] == 'default' and spec in (uid[1], uid[1]+'::'+uid[2])
    return isinstance(spec, (tuple, list)) and tuple(spec) == uid


def _number(xy):
    x, y = xy
    return int(5+x+3*y) if x in (-1, 0, 1) and y in (-1, 0, 1) else None


def _screen_grid(nx, ny):
    x, y = np.meshgrid(np.linspace(-1, 1, nx), np.linspace(-1, 1, ny))
    return np.stack([x, y], axis=-1)


def _probe(points, xy, tri):
    """Locate points in actual setup triangles. Never extrapolate across a gap."""
    t = xy[tri]
    near = ((t.max(1) >= points.min(0)-1.e-7) &
            (t.min(1) <= points.max(0)+1.e-7)).all(1)
    ids = np.flatnonzero(near & (abs(signed(xy, tri)) > 1.e-9))
    hit = np.zeros(len(points), bool)
    vertices = np.zeros((len(points), 3), int)
    weights = np.zeros((len(points), 3))
    for start in range(0, len(ids), 256):
        left = np.flatnonzero(~hit)
        if not len(left):
            break
        ix = ids[start:start+256]
        a, b, c = t[ix].transpose(1, 0, 2)
        inv = np.linalg.inv(np.stack([b-a, c-a], axis=-1))
        q = np.einsum('kij,pkj->pki', inv, points[left, None]-a)
        bary = np.concatenate([1-q.sum(-1, keepdims=True), q], axis=-1)
        low = bary.min(-1)
        best = low.argmax(1)
        ok = np.flatnonzero(low[np.arange(len(left)), best] >= -1.e-7)
        target = left[ok]
        hit[target] = True
        vertices[target] = tri[ix[best[ok]]]
        weights[target] = bary[ok, best[ok]]
    return hit, vertices, weights


def _root_specs(plan, width):
    specs = {}
    y, x = np.mgrid[-8:9, -8:9]
    disk = np.c_[x.ravel(), y.ravel()]/8
    norm = np.sum(disk**2, axis=1)
    disk = np.vstack([[0., 0.], disk[(norm > 0) & (norm <= 1.)]])
    for name, anchor in plan.get('anchors', {}).items():
        if anchor.get('mode') != 'root':
            continue
        point = np.asarray(anchor['point'], float)
        radius = float(anchor.get('review_radius', .11*width))
        layers = anchor.get('layers') or []
        if (point.shape != (2,) or not np.isfinite(point).all() or
                not np.isfinite(radius) or radius <= 0 or not isinstance(layers, list)):
            raise ValueError(f'发根 {name} 需要有效的 point、正数 review_radius 和 layers 数组')
        specs[name] = dict(points=point+radius*disk, role=anchor['role'], layers=layers,
                           radius=radius, hits={}, missing=[], candidates=[])
    return specs


def _record_root(spec, uid, role, active, xy, tri, uv, alpha):
    layers = spec['layers']
    if layers:
        if not any(_select(uid, v) for v in layers):
            return
    elif not active or role != spec['role'] or uid[0] != 'default':
        return
    spec['candidates'].append(uid)
    hit, vertices, weights = _probe(spec['points'], xy, tri)
    if not hit.any():
        return
    if alpha is None or uv is None:
        spec['missing'].append(uid)
        # A broad transparent margin can cover the entire head. Never infer
        # automatic material correspondence from geometry alone.
        if not layers:
            return
    else:
        coords = np.einsum('pi,pid->pd', weights, uv[vertices])
        hit &= _opaque(alpha, coords)
    if hit.any():
        spec['hits'][uid] = hit, vertices, weights


def _root_result(spec, world, scale, grid, width):
    hits = spec['hits']
    pairs = []
    for u, v in combinations(hits, 2):
        if u[1] == v[1]:
            continue  # Different attachments in one slot are mutually exclusive.
        valid = hits[u][0] & hits[v][0]
        count = int(valid.sum())
        if not count or (count < 3 and not valid[0]):
            continue

        def trace(uid):
            _, vertices, weights = hits[uid]
            return np.einsum('pi,...pid->...pd', weights[valid],
                             world[uid][:, :, vertices[valid], :])

        slide = np.linalg.norm((trace(u)-trace(v))/scale, axis=-1)
        median = np.median(slide, axis=-1)
        center = slide[:, :, 0] if valid[0] else None
        # Neighbours catch a moving seam even if the exact anchor was pinned.
        worst = median if center is None else np.maximum(median, center)
        iy, ix = np.unravel_index(worst.argmax(), worst.shape)
        xy = grid[iy, ix].round(6).tolist()
        peak = float(worst[iy, ix])
        pairs.append(dict(layers=[u, v], samples=count, atAnchor=bool(valid[0]),
                          alphaChecked=u not in spec['missing'] and v not in spec['missing'],
                          worstXY=xy, pose=_number(xy), peakPx=round(peak, 5),
                          faceRatio=round(peak/width, 6),
                          centerPx=round(float(center[iy, ix]), 5) if valid[0] else None,
                          medianPx=round(float(median[iy, ix]), 5),
                          medianByPosePx=median[::len(grid)//2, ::len(grid[0])//2].round(4).ravel().tolist()))
    pairs.sort(key=lambda r: -r['peakPx'])
    absent = [v for v in spec['layers'] if not any(_select(u, v) for u in spec['candidates'])]
    return dict(point=spec['points'][0].tolist(), radiusPx=round(spec['radius'], 4),
                role=spec['role'], automatic=not spec['layers'], missingLayers=absent,
                missingAlpha=spec['missing'], coveredLayers=list(hits),
                testedPairs=len(pairs), worst=pairs[0] if pairs else None, pairs=pairs[:6])


def _pitch(world, tri, scale, grid, width):
    """Fraction of *path length* in the final fifth, measured on moving triangles."""
    ny, nx = world.shape[:2]
    mid = ny//2
    # Linear integration across partial segments works at 3, 7 or 11 rows.
    tail = np.clip(np.arange(1, mid+1)-.8*mid, 0., 1.)
    best = None
    for sign in (-1, 1):
        ids = mid+sign*np.arange(mid+1)
        for start in range(0, len(tri), 384):
            t = tri[start:start+384]
            track = sum(world[ids[:, None, None], np.arange(nx)[None, :, None], v, :]
                        for v in t.T)/(3*scale)
            length = np.linalg.norm(np.diff(track, axis=0), axis=-1)
            total = length.sum(0)
            last = np.einsum('i,ijk->jk', tail, length)
            moving = total >= max(1.5, .02*width)
            share = np.divide(last, total, out=np.zeros_like(total), where=moving)
            col, j = np.unravel_index(share.argmax(), share.shape)
            ratio = float(share[col, j])
            if ratio > 0 and (best is None or ratio > best['share']):
                best = dict(share=ratio, pathPx=round(float(total[col, j]), 4),
                            tailPx=round(float(last[col, j]), 4),
                            worstXY=grid[ids[-1], col].round(6).tolist(),
                            vertices=t[j].tolist())
    if best is not None:
        best['share'] = round(best['share'], 6)
    return best


def _compression(mesh, world, tri, grid):
    """Exact area minima on linear segments of the perimeter and central axes."""
    ny, nx = world.shape[:2]
    rows = [0, ny//2, ny-1]
    cols = [0, nx//2, nx-1]
    flat = np.arange(ny*nx).reshape(ny, nx)
    paths = [*flat[rows], *flat[:, cols].T]
    indices = np.concatenate([np.column_stack([p[:-1], p[1:]]) for p in paths])
    index = indices[:, 0]
    # Gather only the six paths. Avoid copying the full grid for a sliced layer.
    a = mesh.xy+world[index//nx, index % nx]
    b = mesh.xy+world[indices[:, 1]//nx, indices[:, 1] % nx]
    origin = signed(mesh.xy, tri)
    left, right = signed(a, tri)/origin, signed(b, tri)/origin
    second = signed(b-a, tri)/origin
    first = right-left-second
    # Area(t) = left + first*t + second*t². A positive second derivative
    # can hide a collapse between two entirely valid sampled poses.
    at = np.divide(-first, 2*second, out=np.zeros_like(left), where=second > 1.e-12)
    interior = (at > 0) & (at < 1)
    at = np.where(interior, at, (right < left).astype(float))
    value = left+at*(first+at*second)
    i, j = np.unravel_index(value.argmin(), value.shape)
    t = at[i, j]
    p, q = grid.reshape(-1, 2)[indices[i]]
    xy = ((1.-t)*p+t*q).round(6).tolist()
    inside = ((value <= 1.e-10) & (left > 1.e-10) & (right > 1.e-10))
    return dict(minArea=round(float(value[i, j]), 6), worstXY=xy,
                pose=_number(xy), vertices=tri[j].tolist(),
                betweenSamples=bool(interior[i, j]), hiddenFolds=int(inside.sum()))


def review(plan, setup, groups, cam, s, world_by_uid, notes, *, folder=None,art=None):
    """Return JSON data, append concise diagnostic notes and leave the rig untouched."""
    width = float(s.width)
    nx, ny = plan['grid']
    grid = _screen_grid(nx, ny)
    specs = _root_specs(plan, width)
    image_dir = plan.get('images')
    root = (Path(folder or '.')/image_dir).resolve() if image_dir else None
    pitch, compression, missing, inactive, warnings = [], [], [], [], []
    checked = 0
    for role, rows in groups.items():
        for uid, mesh in rows:
            if uid not in world_by_uid:
                raise ValueError('网格检查缺少世界位移 '+str(uid))
            item = setup.items[uid]
            if item.get('type') == 'clipping' or not len(mesh.tri):
                continue
            world = world_by_uid[uid]
            if world.shape != (ny, nx, len(mesh.xy), 2) or not np.isfinite(world).all():
                raise ValueError('网格检查发现无效的世界位移 '+str(uid))
            active = _active(setup.slots[uid[1]], item, uid[2])
            if not active:
                inactive.append(uid)
                if not any(any(_select(uid, v) for v in a['layers']) for a in specs.values()):
                    continue
            tri = mesh.tri[abs(signed(mesh.xy, mesh.tri)) > 1.e-7]
            if not len(tri):
                continue
            uv = np.asarray(item.get('uvs', ()), float).reshape(-1, 2)
            uv = uv if len(uv) == len(mesh.xy) else None
            if art and item.get('path') in art and uv is not None:
                alpha=np.asarray(art[item['path']].getchannel('A'))
            else:
                alpha = _texture(root, item, uid[2]) if uv is not None else None
            if alpha is None:
                missing.append(uid)
            if specs:
                xy = cam.screen(mesh.xy)
                for spec in specs.values():
                    _record_root(spec, uid, role, active, xy, tri, uv, alpha)
            if not active:
                continue
            if alpha is not None:
                checked += 1
                coords = uv[tri]
                center = coords.mean(axis=1)
                visible = _opaque(alpha, center)
                for v in range(3):
                    visible |= _opaque(alpha, .75*coords[:, v]+.25*center)
                tri = tri[visible]
            if not len(tri):
                continue
            case = dict(uid=uid, role=role, alphaChecked=alpha is not None)
            compression.append(dict(**case, **_compression(mesh, world, tri, grid)))
            peak = _pitch(world, tri, cam.scale, grid, width)
            if peak:
                pitch.append(dict(**case, **peak))
    roots = {k: _root_result(v, world_by_uid, cam.scale, grid, width)
             for k, v in specs.items()}
    pitch.sort(key=lambda r: -r['share'])
    compression.sort(key=lambda r: r['minArea'])
    tested = []
    for name, item in roots.items():
        if not item['worst']:
            warnings.append(f'发根 {name} 未找到两个重叠的有效图层，检查锚点位置、分组、贴图和 layers')
            continue
        hit = item['worst']
        tested.append(hit)
        if hit['peakPx'] > max(1.5, .035*width):
            label = '重叠区' if hit['alphaChecked'] else '几何区，未核实透明度'
            warnings.append(f'发根 {name} 的{label}在 {hit["worstXY"]} 相对滑动 '
                            f'{100*hit["faceRatio"]:.1f}% 脸宽，请核对是否共用发根或应分层')
        if item['missingLayers']:
            warnings.append(f'发根 {name} 有指定图层未匹配，请核对槽名和附件名')
    late = [v for v in pitch if v['share'] > .50]
    folded = [v for v in compression if v['minArea'] <= 0]
    narrow = [v for v in compression if 0 < v['minArea'] < .25]
    folds = sum(v['hiddenFolds'] for v in compression)
    if late:
        h = late[0]
        warnings.append(f'{len(late)} 层存在俯仰末段集中运动，{h["uid"][1]} 在 {h["worstXY"]} '
                        f'最后 20% 行程占路径的 {100*h["share"]:.1f}%')
    if folded:
        h = folded[0]
        warnings.append(f'{len(folded)} 层沿边或中轴有退化或翻折，{h["uid"][1]} 在 '
                        f'{h["worstXY"]} 最小三角形面积比 {h["minArea"]:.3f}')
    if narrow:
        h = narrow[0]
        warnings.append(f'{len(narrow)} 层沿边或中轴有局部压扁风险，{h["uid"][1]} 在 '
                        f'{h["worstXY"]} 最小三角形面积比 {h["minArea"]:.3f}')
    if folds:
        warnings.append(f'发现 {folds} 处采样间三角形折叠，需调整相邻姿态并重新检查')
    if missing:
        warnings.append(f'{len(missing)} 层未读到透明度，自动发根配对已排除，其他检查只代表几何')
    notes.extend(warnings)
    return dict(units='registered screenshot pixels', grid=[nx, ny],
                coverage=dict(alphaChecked=checked, missingAlpha=missing, inactive=inactive,
                              pitchSegmentsPerSide=ny//2, pitchResolved=ny >= 11),
                summary=dict(rootCount=len(roots), rootMeasured=len(tested),
                             rootMaxRatio=max((v['faceRatio'] for v in tested), default=None),
                             rootMaxPx=max((v['peakPx'] for v in tested), default=None),
                             pitchMaxShare=pitch[0]['share'] if pitch else None,
                             edgeMinArea=compression[0]['minArea'] if compression else None,
                             edgeFoldLayers=len(folded), hiddenFolds=folds, warningCount=len(warnings)),
                roots=roots, pitch=pitch, compression=compression, warnings=warnings)
