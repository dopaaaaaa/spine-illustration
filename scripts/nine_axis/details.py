"""Lift a painted detail from an opaque, flat-colour base using its actual UVs.

This is a small, explicitly selected patch, never a new drawing or generic
inpainting. Texture compositing at rest must recover every source pixel.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .covers import _uid
from .geometry import Setup,Mesh,convert_region,apply
from .mesh_review import _probe
from .plan import select


def _split(image,box,feather,fill):
    data=np.asarray(box)
    if (data.shape!=(4,) or data.dtype.kind not in 'iu' or min(data)<0 or
        (data[2:]>image.size).any() or (data[2:]-data[:2]<7).any()):
        raise ValueError('details.box 使用源贴图内四个整数像素 [左,上,右,下]，至少 7 × 7')
    l,t,r,b=map(int,data)
    w,h=r-l,b-t
    if not 1<=feather<.45*min(w,h):
        raise ValueError('details.feather 应小于最短边的 45%，至少 1 px')
    pix=np.array(image.crop((l,t,r,b)).convert('RGBA'))
    if (pix[:,:,3]!=255).any():
        raise ValueError('details 区域遇到透明边，先缩小选区或单独补底')
    y,x=np.indices((h,w))
    d=np.minimum(np.minimum(x,w-1-x),np.minimum(y,h-1-y))
    f=np.clip(d/feather,0,1)
    alpha=np.rint(255*f*f*(3.-2.*f)).astype('uint8')
    rgb=pix[:,:,:3].astype(float)
    strip=max(1,min(5,int(feather)))
    if fill=='rows':
        a,b0=rgb[:,:strip].mean(1),rgb[:,-strip:].mean(1)
        frac=x[:,:,None]/(w-1)
        inner=a[:,None,:]*(1-frac)+b0[:,None,:]*frac
    elif fill=='columns':
        a,b0=rgb[:strip].mean(0),rgb[-strip:].mean(0)
        frac=y[:,:,None]/(h-1)
        inner=a[None,:,:]*(1-frac)+b0[None,:,:]*frac
    else:
        col=np.asarray(fill,float)
        if col.shape!=(3,) or not np.isfinite(col).all() or np.min(col)<0 or np.max(col)>255:
            raise ValueError('details.fill 选择 rows、columns 或 RGB 数组')
        inner=np.broadcast_to(col,rgb.shape)
    # Replace only the fully hidden interior. The feather remains exactly
    # over the same paint until the new layer is moved.
    solid=alpha==255
    back=pix.copy()
    paint=np.rint(inner).astype('uint8')
    back[solid,:3]=paint[solid]
    cut=pix.copy()
    cut[:,:,3]=alpha
    cut[alpha==0,:3]=0
    plate=Image.fromarray(back)
    patch=Image.fromarray(cut)
    if not np.array_equal(np.asarray(Image.alpha_composite(plate,patch)),pix):
        raise ValueError('details 贴回原位置有色差，请重新选区')
    new=image.convert('RGBA').copy()
    new.paste(plate,(l,t))
    diff=abs(rgb-paint).max(axis=2)
    return new,patch,dict(centerMaxDifference=0,inkPixels=int((solid&(diff>2)).sum()),
                           rimDifference=round(float(diff[~solid].max()),3))


def lift(j,plan,cam,folder,art,notes):
    specs=plan.get('details',[])
    if not isinstance(specs,list) or art is None:
        raise ValueError('details 需要数组，通过 spine_nine.py build 在新目录生成')
    setup=Setup(j)
    roles=select(plan,setup)
    root=(folder/plan['images']).resolve(strict=True)
    skins=next(s['attachments'] for s in j['skins'] if s['name']=='default')
    busy=set()
    report=[]
    for i,spec in enumerate(specs,1):
        if set(spec)-{'source','box','feather','fill','role','bone','name'}:
            raise ValueError('请核对 details 的可选字段')
        uid=_uid(spec['source'])
        _,sn,key=uid
        if uid in busy or roles.get(uid)!='face':
            raise ValueError('details 每个脸底附件只取一处，先检查分组 '+sn)
        busy.add(uid)
        role=spec['role']
        if role not in ('nose','mouth','browL','browR','face'):
            raise ValueError('details.role 仅支持鼻、嘴、眉毛或面部')
        slot=setup.slots[sn]
        part=setup.items[uid]
        if (uid in setup.animated or uid in setup.linked or part.get('sequence') or
            slot.get('attachment')!=key or slot.get('blend','normal')!='normal' or
            any(v.get('color','ffffffff').lower()!='ffffffff' or v.get('dark') for v in (slot,part)) or
            len(skins[sn])!=1 or any(sn in skin.get('attachments',{}) for skin in j['skins'] if skin['name']!='default')):
            raise ValueError('details 要求独立、静态全显的默认脸底，带换肤或原变形请单独处理')
        for name,anim in j.get('animations',{}).items():
            if anim.get('drawOrder') or anim.get('draworder') or anim.get('slots',{}).get(sn):
                raise ValueError('details 遇到层序或源槽动画，请先单独处理 '+name)
        texture=(part.get('path') or part.get('name') or key).replace(chr(92),'/')
        rawpath=Path(texture)
        if rawpath.is_absolute() or rawpath.drive or '..' in rawpath.parts or ':' in texture:
            raise ValueError('details 需 images 内相对贴图路径')
        p=(root/(texture if texture.lower().endswith('.png') else texture+'.png')).resolve(strict=True)
        if not p.is_relative_to(root):
            raise ValueError('details 贴图路径不在 images 目录内')
        with Image.open(p) as im:
            size=im.size
            base,patch,stat=_split(im,spec['box'],float(spec.get('feather',5)),spec.get('fill','rows'))
        m=part if part.get('type')=='mesh' else convert_region(part,1.e6)
        mesh=Mesh(m,setup.index[slot['bone']],setup)
        uv=np.asarray(m['uvs']).reshape(-1,2)*size
        l,t,r,b=spec['box']
        p0=np.array([[l,t],[r,t],[r,b],[l,b]],float)
        probes=np.vstack([p0,(p0+np.roll(p0,1,axis=0))*.5,p0.mean(0)])
        hit,iv,w=_probe(probes,uv,mesh.tri)
        if not hit.all():
            raise ValueError('details 选区超出原网格 UV，检查源贴图')
        world=np.einsum('ij,ijk->ik',w,mesh.xy[iv])
        uv0=cam.screen(world)
        test=np.vstack([(uv0[:4]+np.roll(uv0[:4],1,axis=0))*.5,uv0[[0,2]].mean(0)])
        err=float(np.linalg.norm(test-uv0[4:],axis=1).max())
        if err>1.25:
            raise ValueError('details 区域已有明显非线性变形，请缩小选区或专门拆层')
        bone=spec.get('bone',slot['bone'])
        owner=setup.index[bone]
        setup.check([owner])
        verts=apply(world[:4],np.linalg.inv(setup.mat[owner]))
        title=spec.get('name',f'Turn9_Detail_{i:02d}')
        if not isinstance(title,str) or not title or any(k in title for k in ('/',chr(92),':')):
            raise ValueError('details.name 为不含路径的唯一新槽名')
        name=sn.rpartition('/')[0]+('/' if '/' in sn else '')+title
        if name in skins or any(v['name']==name for v in j['slots']):
            raise ValueError('details 槽名已存在 '+name)
        path=f'Turn9_detail_{i:02d}'
        for file,pic in [(path+'_base',base),(path,patch)]:
            if file in art or (root/(file+'.png')).exists() or any(
                    (v.get('path') or v.get('name') or k[2]).casefold()==file.casefold()
                    for k,v in setup.items.items()):
                raise ValueError('details 生成文件名已被占用 '+file)
            art[file]=pic
        part['path']=path+'_base'
        j['slots'].insert(j['slots'].index(slot)+1,dict(name=name,bone=bone,attachment=name))
        skins[name]={name:dict(type='mesh',width=r-l,height=b-t,path=path,hull=4,edges=[0,2,2,4,4,6,6,0],
                       vertices=verts.ravel().tolist(),uvs=[0,0,1,0,1,1,0,1],triangles=[0,1,2,2,3,0])}
        plan['roles'].setdefault(role,[]).append(['default',name,name])
        report.append(dict(source=list(uid),slot=name,role=role,bone=bone,box=spec['box'],
                           maxProbeErrorPx=round(err,4),**stat))
        notes.append(f'{name} 从 {sn} 提取并补底，已验证原位像素。复核过渡边、遮挡和中心回读。')
        if stat['rimDifference']>12 or not stat['inkPixels']:
            notes.append(name+' 选框边缘色差偏大或没有独立色块，请核对选区与补色方向')
    return report

