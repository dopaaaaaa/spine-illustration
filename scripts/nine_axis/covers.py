"""Explicit, topology-identical UV cover layers for exposed scalp seams.

Called only after copying source images to a new build. Coordinates refer to
the source texture's top left, in original PNG pixels, not screenshot pixels.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image

from .channels import EDIT, CURVE
from .marks import save_image


def _uid(source):
    if isinstance(source,str) and '::' in source:
        source = ['default',*source.split('::',1)]
    if (not isinstance(source,(list,tuple)) or len(source)!=3 or source[0]!='default'
            or not all(isinstance(k,str) and k for k in source)):
        raise ValueError('covers.source 需要默认皮肤的 槽::附件 或 [default, 槽, 附件]')
    return tuple(source)


def _texture(images,att,key,files):
    name = (att.get('path') or att.get('name') or key).replace('\\','/')
    p = Path(name)
    if not name or p.is_absolute() or p.drive or '..' in p.parts or ':' in name:
        raise ValueError('covers 需要 images 内的相对贴图路径')
    ext = ('.png','.jpg','.jpeg','.webp','.bmp')
    paths = [p] if p.suffix.lower() in ext else []
    paths += [Path(name+k) for k in ext]
    for path in paths:
        f = images/path
        if not f.is_file():
            continue
        if not f.resolve().is_relative_to(images) or ('images/'+path.as_posix()).casefold() not in files:
            raise ValueError('covers 只能从本次已复制的贴图取色 '+str(path))
        return f
    raise FileNotFoundError('covers 未找到原附件的输出副本 '+name)


def _mask(spec,image):
    """Inward smoothstep feather. Only the original solid interior is reused."""
    if ('box' in spec)==('polygon' in spec):
        raise ValueError('covers 必须选 box 或 polygon 其中一个')
    rectangle = 'box' in spec
    if rectangle:
        box = np.asarray(spec['box'],float)
        if box.shape!=(4,) or not (box[0]<box[2] and box[1]<box[3]):
            raise ValueError('covers.box 需要源贴图像素 [左,上,右,下]')
        l,t,r,b = box
        # Order is left, top, right, bottom, matching the box feather list.
        poly = np.array([[l,b],[l,t],[r,t],[r,b]])
    else:
        poly = np.asarray(spec['polygon'],float)
    if (poly.ndim!=2 or poly.shape[1]!=2 or not 3<=len(poly)<=64 or not np.isfinite(poly).all()
            or (poly<0).any() or (poly>image.size).any()):
        raise ValueError('covers 区域须在源贴图内，凸多边形使用 3 到 64 个顺序顶点，不重复首点')
    feather = np.asarray(spec.get('feather',4.),float)
    if feather.ndim==0:
        feather = np.full(len(poly),float(feather))
    if feather.shape!=(len(poly),) or not np.isfinite(feather).all() or (feather<0).any():
        raise ValueError('covers.feather 需要非负像素数或与边数相同的数组')
    edges = np.roll(poly,-1,axis=0)-poly
    lengths = np.linalg.norm(edges,axis=1)
    if np.min(lengths)<1.e-6 or len(np.unique(poly,axis=0))!=len(poly):
        raise ValueError('covers 不接受重合顶点')
    normals = np.column_stack([-edges[:,1],edges[:,0]])/lengths[:,None]
    sign = np.sign(np.sum((poly.mean(0)-poly)*normals))
    normals *= sign
    dist = np.sum((poly[None,:,:]-poly[:,None,:])*normals[:,None,:],axis=2)
    if sign==0 or dist.min()<-1.e-6 or dist.max()<1.e-6:
        raise ValueError('covers.polygon 要沿凸多边形依次给点，凹形请拆成多块')
    l,t = np.floor(poly.min(0)).astype(int)
    r,b = np.ceil(poly.max(0)).astype(int)
    x = np.arange(l,r,dtype=float)[None,:]+.5
    y = np.arange(t,b,dtype=float)[:,None]+.5
    gain = np.ones((b-t,r-l),float)
    for a,n,f in zip(poly,normals,feather):
        d = (x-a[0])*n[0]+(y-a[1])*n[1]
        if f>0:
            z = (d/f).clip(0.,1.)
            gain *= z*z*(3.-2.*z)
        else:
            gain *= d>=0
    crop = tuple(map(int,[l,t,r,b]))
    data = np.array(image.crop(crop).convert('RGBA'))
    protect = data[:,:,3]!=255
    missing = int(((gain>0)&protect).sum())
    gain[protect] = 0.
    alpha = np.rint(gain*255).astype('uint8')
    count = int((alpha>0).sum())
    if count==0:
        raise ValueError('covers 所选区域没有可复用的不透明像素，请核对区域和羽化宽度')
    data[:,:,3] = alpha
    data[alpha==0] = 0
    result = Image.new('RGBA',image.size)
    result.paste(Image.fromarray(data),(int(l),int(t)))
    return result,dict(bounds=list(crop),pixels=count,solidPixels=int((alpha==255).sum()),
                       excludedNonOpaque=missing,textureSize=list(image.size))


def _check_order(raw,index,si,after,before):
    if after not in index or before not in index or not si<index[after]<index[before]:
        raise ValueError('covers 需要按原绘制顺序指定源发根、after 脸底或脸线、before 前发')
    for skin in raw['skins']:
        for sn,attachments in skin.get('attachments',{}).items():
            for m in attachments.values():
                if m.get('type')!='clipping':
                    continue
                start = index[sn]
                stop = index.get(m.get('end'),len(index))
                if stop<=start:
                    stop = len(index)
                if start<si<=stop or start<=index[after]<stop:
                    raise ValueError('covers 源或目标处在剪裁区间，请先单独处理 '+sn)


def _tracks(raw,slot,key,grid):
    tracks = {}
    for name,a in raw.get('animations',{}).items():
        if a.get('drawOrder') or a.get('draworder'):
            raise ValueError('covers 遇到绘制顺序动画，请先在副本逐帧处理槽位偏移 '+name)
        if a.get('slots',{}).get(slot):
            raise ValueError('covers 源槽含可见性、颜色或换图动画，请单独同步 '+slot)
        src = a.get('attachments',{}).get('default',{}).get(slot,{}).get(key)
        if not src:
            continue
        if name not in (EDIT,CURVE) or set(src)!={'deform'}:
            raise ValueError('covers 源附件有原始 deform 或额外轨道，请单独重映射 '+slot)
        size = 10 if name==EDIT else grid[0]*grid[1]
        if len(src['deform'])!=size:
            raise ValueError('covers 源附件的九轴轨道不完整 '+slot)
        tracks[name] = src
    if EDIT not in tracks or tuple(grid)!=(3,3) and CURVE not in tracks:
        raise ValueError('covers 需要已编译的九轴网格和相应变形轨 '+slot)
    return tracks


def apply_covers(plan,raw,info,out):
    """Inject into the compiled skeleton and write only fresh files in out/images."""
    specs = plan.get('covers',[])
    if not isinstance(specs,list):
        raise ValueError('covers 需要数组，每项指定 source、after、before 和局部区域')
    info['covers'] = []
    if not specs:
        return []
    folder = Path(out).resolve(strict=True)
    images = (folder/'images').resolve(strict=True)
    if images.parent!=folder or not images.is_dir():
        raise ValueError('covers 需要本次构建输出目录内的 images 文件夹')
    files = {str(p).replace('\\','/').casefold() for p in info['images']}
    slots = raw['slots']
    index = {row['name']:i for i,row in enumerate(slots)}
    default = next((s['attachments'] for s in raw['skins'] if s['name']=='default'),{})
    stats = {tuple(row['uid']):row for row in info['layers']}
    used = {n.casefold() for n in index}
    for skin in raw['skins']:
        for sn,parts in skin.get('attachments',{}).items():
            used.add(sn.casefold())
            for key,m in parts.items():
                for n in (key,m.get('name'),m.get('path')):
                    if n:
                        used.add(Path(n.replace('\\','/')).stem.casefold())
    used.update(Path(n).stem.casefold() for n in files)
    pending = []
    serial = 0
    for spec in specs:
        if not isinstance(spec,dict) or set(spec)-{'source','after','before','box','polygon','feather'}:
            raise ValueError('检查 covers 的 source、after、before、box 或 polygon、feather')
        uid = _uid(spec.get('source'))
        _,sn,key = uid
        if sn not in index or uid not in stats or key not in default.get(sn,{}):
            raise ValueError('covers.source 需要已分组的原始九轴附件 '+str(uid))
        source = slots[index[sn]]
        att = default[sn][key]
        after,before = spec.get('after'),spec.get('before')
        _check_order(raw,index,index[sn],after,before)
        if (source.get('attachment')!=key or source.get('blend','normal')!='normal'
                or any(o.get('color','ffffffff')[-2:].lower()!='ff' for o in (source,att))
                or any(sn in skin.get('attachments',{}) for skin in raw['skins'] if skin['name']!='default')):
            raise ValueError('covers 只复用默认皮肤中静态、正常混合且全显的源槽 '+sn)
        if att.get('type')!='mesh' or not att.get('triangles') or att.get('parent') or 'sequence' in att:
            raise ValueError('covers 需要独立网格，序列或链接网格请单独处理 '+sn)
        tracks = _tracks(raw,sn,key,plan['grid'])
        src = _texture(images,att,key,files)
        with Image.open(src) as im:
            patch,data = _mask(spec,im)
        while True:
            serial += 1
            stem = f'Turn9_Cover_{serial:02d}'
            # Keep this slot in the draw-order folder of the destination.
            prefix,sep,_=after.rpartition('/')
            name=prefix+sep+stem
            dest = images/(stem+'.png')
            if stem.casefold() not in used and name.casefold() not in used and not dest.exists() and not dest.is_symlink():
                break
        used.add(stem.casefold())
        used.add(name.casefold())
        new_slot = dict(source,name=name,attachment=name)
        new_mesh = deepcopy(att)
        new_mesh.pop('name',None)
        new_mesh['path'] = stem
        data.update(source=list(uid),slot=name,after=after,before=before,tracks=list(tracks),
                    sourceImage=src.relative_to(folder).as_posix(),image=dest.relative_to(folder).as_posix())
        pending.append((new_slot,new_mesh,tracks,patch,dest,data))
    # Validate the whole batch before emitting images. The original skeleton
    # is only touched in memory after every image was written successfully.
    for _,_,_,patch,dest,_ in pending:
        save_image(patch,dest)
    for new_slot,new_mesh,tracks,_,dest,data in pending:
        name = data['slot']
        default[name] = {name:new_mesh}
        for anim,src in tracks.items():
            raw['animations'][anim]['attachments']['default'][name] = {name:deepcopy(src)}
        row = dict(stats[tuple(data['source'])],uid=['default',name,name],coverOf=data['source'])
        info['layers'].append(row)
        role = row['role']
        info['groups'][role] += 1
        info['totalFlips'] += row['flips']
        info['images'].append(data['image'])
        info['covers'].append(data)
        info['notes'].append(f"{name} 复用 {data['source'][1]} 不透明区，请复核中心、低头和四角的遮挡")
    for new_slot,_,_,_,_,data in reversed(pending):
        # Resolve the current index again when covers use different anchors.
        i = next(i for i,v in enumerate(slots) if v['name']==data['after'])
        slots.insert(i+1,new_slot)
    return info['covers']

