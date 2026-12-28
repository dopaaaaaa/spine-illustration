"""Opt-in normal-inheritance hair chains and two attached lens planes."""
import numpy as np
from .follow import pivot, _inventory, _unsafe
from .geometry import apply, relative_area
from .mesh_review import _select
from .surface import _gate
from .channels import split,fr

def sample(pin,by_uid,cam,world,width):
    uv=np.asarray(pin["point"],float)
    if uv.shape!=(2,) or not np.isfinite(uv).all():
        raise ValueError("接触点需要原图像素坐标 [x,y]")
    ids=[u for u in by_uid if _select(u,pin["layer"])]
    if len(ids)!=1:
        raise ValueError("请指定唯一的采样附件或 [skin,slot,key] "+str(pin["layer"]))
    u=ids[0]
    a=pivot(by_uid[u],cam.world(uv))
    if a is None or a[2]>width*.17:
        raise ValueError("接触点离有效发片过远，请核对原图坐标与分组 "+u[1])
    tri,w,dist=a
    d=np.einsum('i,yxij->yxj',w,world[u][:,:,tri,:])
    return d,u,float(dist)

def hair_meshes(groups):
    return {u:m for role,rows in groups.items() if role in ('front','back','tail','scalp')for u,m in rows}

def lens_planes(plan,groups,cam,s,world):
    meshes=hair_meshes(groups)
    width=s.width*abs(cam.scale[0])
    used=set();stats={}
    forbidden={u for cfg in plan.get("lensPlanes",{}).values() for ref in cfg["layers"] for u in meshes if _select(u,ref)}
    for name,cfg in plan.get("lensPlanes",{}).items():
        pins=cfg["pins"]
        if len(pins)!=5:
            raise ValueError("双镜片需要从左到右五个发面接触点")
        targets=[]
        for ref in cfg["layers"]:
            found=[u for u in meshes if _select(u,ref)]
            if len(found)!=1 or found[0] in used:
                raise ValueError("镜片层不明确或重复 "+str(ref))
            used.add(found[0]);targets.extend(found)
        if not targets:
            raise ValueError("lensPlanes.layers 不能为空")
        anchors=[sample(p,meshes,cam,world,width) for p in pins]
        if any(u in forbidden for d,u,dist in anchors):
            raise ValueError("镜片要挂到发片，不得由镜片本身驱动")
        base=np.array([p["point"] for p in pins],float)
        center=base[2]
        axis=base[-1]-base[0]
        if np.linalg.norm(axis)<.05*s.width:
            raise ValueError("核对镜框左右接触点")
        axis=axis/np.linalg.norm(axis)
        if not np.all(np.diff(base@axis)>0):
            raise ValueError("按镜框方向依次指定五个锚点")
        X=np.column_stack([axis,[-axis[1],axis[0]]])
        d=np.stack([a[0] for a in anchors],-2)/cam.scale
        q=(base-center)@X
        # Fit two low-shear local planes around one moving bridge.
        def project(p):
            u,v=((p-center)@X).T
            result=[]
            for ids in ([0,1],[3,4]):
                local=q[ids]
                moved=base[ids]-center+d[:,:,ids,:]-d[:,:,2:3,:]
                # Fit closest rotation by complex cross and dot products.
                a,b=local.T
                rot=np.stack([(moved[...,0]*a+moved[...,1]*b).sum(-1),
                              (moved[...,1]*a-moved[...,0]*b).sum(-1)],-1)
                norm=np.linalg.norm(rot,axis=-1,keepdims=True)
                if norm.min()<1.e-6:
                    raise ValueError("镜片接触点重合")
                scale=np.clip(norm/np.sum(local*local),.76,1.095)
                e=rot/norm
                h=np.stack([-e[...,1],e[...,0]],-1)
                result.append(e[:,:,None,:]*(u[None,None,:,None]*scale[:,:,None,:])+h[:,:,None,:]*v[None,None,:,None])
            t=_gate(.5+u/(.17*np.ptp(q[:,0])))
            est=result[0]+(result[1]-result[0])*t[None,None,:,None]
            return est+center+d[:,:,2:3,:]-p
        # Balance both rims and the bridge before modifying any hair. All units are original pixels.
        nominal=project(base)
        offset=np.average(d-nominal,axis=-2,weights=[1.,1.4,3.,1.4,1.])
        frame=nominal+offset[...,None,:]
        before=np.linalg.norm(frame-d,axis=-1)
        # Explicit opt-in. Limit the adjustment to the contact patch and use one smooth
        # correction shared by overlapping layers, evaluated at their own mesh vertices.
        linked=[]
        for ref in cfg.get('contactLayers',[]):
            ids=[u for u in meshes if _select(u,ref)]
            if len(ids)!=1 or ids[0] in forbidden or ids[0] in linked:
                raise ValueError("接触发片需独立、唯一，不能包含镜框 "+str(ref))
            linked.extend(ids)
        gain=0.
        if linked:
            if any(u not in linked for _,u,_ in anchors):
                raise ValueError("contactLayers 应包含五个接触点所在的发片")
            radius=np.linalg.norm(base[0]-base[-1])*.29
            def basis(uv):
                z=(uv[:,None,:]-base)/radius
                return np.exp(-.5*np.sum(z*z,axis=-1))
            mats={uid:basis(cam.screen(meshes[uid].xy)) for uid in linked}
            # Match the actual linear interpolation of each exported triangle.
            H=[]
            for pin,(_,u,_) in zip(pins,anchors):
                tri,w,_=pivot(meshes[u],cam.world(np.asarray(pin["point"],float)))
                H.append(w@mats[u][tri])
            H=np.stack(H)
            smooth=np.linalg.solve(H.T@H+.018*np.eye(5),H.T)
            coeff=np.einsum("ij,yxjk->yxik",smooth,frame-d)
            win={u:np.einsum('pi,yxij->yxpj',B,coeff)*cam.scale for u,B in mats.items()}
            # A single gain for all poses keeps the same geometry on the return pass.
            peak=max(float(np.linalg.norm(val/cam.scale,axis=-1).max()) for val in win.values())
            gain=min(.95,.064*s.width/max(peak,1.e-6))
            for u in linked:
                m=meshes[u]
                if not len(m.tri):
                    continue
                low,bad=relative_area(m.xy,world[u],m.tri)
                if bad:
                    gain=0.
                    break
                while gain>.05:
                    trial,flips=relative_area(m.xy,world[u]+gain*win[u],m.tri)
                    if not flips and trial>=min(.27,low*.94):
                        break
                    gain*=.65
                if gain<=.05:
                    gain=0.
                    break
            for u in linked:
                world[u]=world[u]+win[u]*gain
            d=np.stack([sample(p,meshes,cam,world,width)[0] for p in pins],-2)/cam.scale
        error=np.linalg.norm(frame-d,axis=-1)
        for uid in targets:
            world[uid]=(project(cam.screen(meshes[uid].xy))+offset[...,None,:])*cam.scale
        iy,ix,j=np.unravel_index(np.argmax(error),error.shape)
        stats[name]={"contactErrorPx":round(float(error.max()),3),"beforeContactPx":round(float(before.max()),3),
                     "contactGain":round(gain,4),"layers":[list(u)for u in targets],
                     "worstPin":int(j)+1,"pose":[round(2*int(i)/(n-1)-1,4) for i,n in zip([ix,iy],plan["grid"])],
                     "contactRatio":round(float(error.max())/s.width,5),
                     "maxDistancePx":round(max(a[2] for a in anchors)/abs(cam.scale[0]),3)}
    return stats

def add_axes(channels,name,rotation,scale):
    for key,v,base in (("rotate",rotation,0.),("scalex",scale-1.,1.)):
        main,diff=split(v[...,None])
        tracks=channels.source["bones"].setdefault(name,{})
        tracks[key]=[fr(0,base)]+[fr(t,d[0]+base)for t,d in zip(channels.main_t,main)]
        if channels.detail and np.max(np.abs(diff))>1.e-6:
            channels.fix["bones"].setdefault(name,{})[key]=[fr(t,d[0]+base)for t,d in zip(channels.fix_t,diff)]

def chains(plan,setup,groups,cam,s,world,carry,channels,handles):
    """Sample the final surface. Preserve original bind offsets, including mixed influences."""
    specs=plan.get('hairChains',{})
    meshes=hair_meshes(groups)
    inv=getattr(setup,'_follow_inventory',None) or _inventory(setup,groups)
    bones=setup.j['bones']
    matrices={};stats={}
    width=s.width*abs(cam.scale[0])
    for label,spec in specs.items():
        names=spec['bones'];pins=spec['pins']
        if not names or not isinstance(names,list) or len(set(names))!=len(names) or len(pins)!=len(names)+1:
            raise ValueError("一条发链需按根到梢依次给 N 个独立骨名和 N+1 个发面采样点")
        chain=[setup.index[n]for n in names]
        setup.check(chain)
        if set(chain)&set(matrices) or [setup.parents[i]for i in chain[1:]]!=chain[:-1]:
            raise ValueError("发链必须连续且不重叠 "+label)
        if any(p in chain and i not in chain for i,p in enumerate(setup.parents)):
            raise ValueError("此发链带有额外子骨。请先按分支求解父级和受影响附件，不能只驱动一个分支 "+label)
        for i in chain:
            if not i or i>=len(inv[0]):
                raise ValueError("只接受原有发链 "+bones[i]['name'])
            issues=_unsafe(inv,i,"front")
            if issues or not inv[3][i] or not inv[3][i].issubset(meshes):
                raise ValueError("发链作用范围或约束需人工确认 "+bones[i]['name']+" "+"、".join(issues))
            b=bones[i]
            if (min(b.get("scaleX",1),b.get("scaleY",1),b.get("length",0))<=0
                    or b.get("shearX") or b.get("shearY")):
                raise ValueError("发链只支持普通继承、正长度和正缩放且无剪切 "+b["name"])
        support=[sample(pin,meshes,cam,world,width) for pin in pins]
        start=[setup.mat[i][:2,2] for i in chain]
        end=apply([[bones[chain[-1]]['length'],0]],setup.mat[chain[-1]])[0]
        start.append(end)
        targets=[p+d for p,(d,u,dist) in zip(start,support)]
        par=setup.parents[chain[0]]
        A=np.broadcast_to(setup.mat[par][:2,:2],targets[0].shape[:-1]+(2,2))
        O=setup.mat[par][:2,2]+carry.get(par,0)
        checks=[]
        for j,i in enumerate(chain):
            b=bones[i]; n=b['name']; ln=b["length"]
            invA=np.linalg.inv(A)
            def mul(M,p):return (M@p[...,None])[...,0]
            local=mul(invA,targets[j]-O)
            trans=local-[b.get('x',0),b.get('y',0)]
            vector=mul(invA,targets[j+1]-targets[j])
            scale=np.linalg.norm(vector,axis=-1)/(ln*b.get("scaleX",1))
            angle=np.rad2deg(np.arctan2(vector[...,1],vector[...,0]))
            rot=(angle-b.get("rotation",0.)+180)%360-180.
            mid=tuple(n//2 for n in rot.shape)
            if (np.max(abs(trans[mid]))>1.e-4 or abs(rot[mid])>.005 or abs(scale[mid]-1.)>1.e-4):
                raise ValueError("发骨需要首尾相接且中心无偏移，请检查关节长度和方向 "+n)
            if np.min(scale)<.3 or np.max(scale)>2.0 or np.max(abs(rot))>85:
                raise ValueError("关节相对旋转或伸缩过大，请改用更合适的发片锚点 "+n)
            trans[mid]=0.; rot[mid]=0.; scale[mid]=1.
            channels.fix["bones"].pop(n,None)
            channels.bone(n,trans)
            add_axes(channels,n,rot,scale)
            unit=vector/np.linalg.norm(vector,axis=-1,keepdims=True)
            V=np.stack([-unit[...,1],unit[...,0]],-1)*b.get('scaleY',1)
            A=A@np.stack([vector/ln,V],-1)
            O=targets[j]
            matrices[i]=(np.linalg.inv(A),O)
            handles.setdefault(n,{"role":"hairChain","point":pins[j]["point"]})["dualFollow"]=True
            checks.append(dict(bone=n,maxRotation=round(float(np.max(abs(rot))),3),
                        scaleRange=[round(float(scale.min()),4),round(float(scale.max()),4)],
                        physics=sorted(inv[5][i])))
        stats[label]=dict(tracks=checks,sampled=[list(u) for d,u,dist in support],
                          maxDistancePx=round(max(r[2]for r in support)/abs(cam.scale[0]),3))
    return matrices,stats

def compensate(m,world,setup,matrices,local):
    for i in set(m.ids)&matrices.keys():
        mask=m.ids==i
        inv,offset=matrices[i]
        projected=apply(m.local[mask],setup.mat[i])+world[:,:,m.vid[mask],:]
        revised=np.einsum("yxij,yxpj->yxpi",inv,projected-offset[:,:,None,:])
        local[:,:,mask,:]=revised-m.local[mask]
    return local
