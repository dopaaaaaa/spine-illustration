"""Read back a fresh export. Numeric checks supplement visual contact sheets."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .marks import read, write, save_image, rel
from .channels import EDIT, POWER, CONTROL, CURVE, XY, OFFSET


def jobs_for(plan,report,level):
    if level=='none':
        return []
    left,top,right,bottom=plan['box']
    length=max(right-left,top-bottom)
    pad=round(.12*length)
    box=[left-pad,top+pad,right+pad,bottom-pad]
    scale=min(100.,round(56000/(length+pad*2),3))
    tests=report['tests']
    jobs=[]
    def job(id_,anim,end,s=scale):
        jobs.append(dict(id=id_,anim=anim,box=box,scale=s,lo=0,hi=end))
    job('nine',tests['检查_九个位置'],9)
    job('edit',EDIT,9)
    if report.get('comparison',{}).get('job')=='reference':
        job('reference',tests['检查_参考位置'],len(report['comparison']['views'])-1)
    if level=='motion':
        job('turn',tests['Turn'],200,scale*.74)
        job('edge',tests['Edge'],120,scale*.74)
        if 'Idle_Turn' in tests:
            duration=min(400,report['idleDuration'])
            job('idle_turn',tests['Idle_Turn'],duration,scale*.74)
            job('idle_orig',report['idle'],min(duration,report.get('originalDuration',duration)),scale*.74)
    return jobs


def _pose_rows(track):
    for skin,items in track.get('attachments',{}).items():
        for slot,parts in items.items():
            for key,rows in parts.items():
                if 'deform' in rows:
                    yield (skin,slot,key),rows['deform']


def _max(v):
    return max([abs(float(x)) for x in v] or [0.])


def _original_match(a,b):
    """Recognize 4.3 round-off and constant scalar tracks only. Anything else needs review."""
    count=dict(numeric=0,zeroOmitted=0,constantStepped=0,maxAbs=0.)
    def match(x,y,path=(),next_key=None):
        if x==y:
            return True
        if type(x) in (int,float) and type(y) in (int,float):
            d=abs(x-y)
            count['numeric']+=1
            count['maxAbs']=max(count['maxAbs'],float(d))
            return d<=2.e-6+2.e-7*max(abs(x),abs(y))
        if isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
            return all(match(m,n,path,x[i+1] if i+1<len(x) else None)
                       for i,(m,n) in enumerate(zip(x,y)))
        if isinstance(x,dict) and isinstance(y,dict):
            for k in x.keys()|y.keys():
                if k in x and k in y:
                    if not match(x[k],y[k],path+(k,)):
                        return False
                elif (len(path)==3 and path[0]=='bones' and path[-1] in
                      ('translatex','translatey','rotate','shearx','sheary')):
                    if k=='value' and (x if k in x else y)[k]==0:
                        count['zeroOmitted']+=1
                    elif (k=='curve' and y.get(k)=='stepped' and isinstance(next_key,dict)
                          and x.get('value',0)==next_key.get('value',0)):
                        count['constantStepped']+=1
                    else:
                        return False
                else:
                    return False
            return True
        return False
    count['equivalent']=match(a,b)
    return count


def structure(raw,report,reference=None):
    errors=[]
    notes=[]
    original={}
    def expect(ok,text):
        if not ok:
            errors.append(text)
    a=raw.get('animations',{})
    c=raw.get('constraints',[])
    tests=report['tests']
    fps=report['fps']
    nx,ny=report['grid']
    ids={item['name']:item for item in c}
    names=[s['name'] for s in raw['bones']]
    expect(len(ids)==len(c)==report['constraints'],'约束数量或名称变化')
    expect(len(set(names))==len(names)==report['bones'],'骨骼数量或名称变化')
    expect(set(report['handles'])<=set(names),'部分手柄丢失')
    expect(set(tests.values())|{EDIT}<=set(a),'测试或编辑动画丢失')
    expect(set(report['originalAnimations'])<=set(a),'原动画丢失')
    expect(not report['totalFlips'],f"采样网格翻折 {report['totalFlips']} 次")
    expect(not report.get('meshReview',{}).get('summary',{}).get('hiddenFolds',0),
           '相邻样本之间出现网格翻折，请复查 meshReview')
    expect(raw['skeleton'].get('images','').replace('\\','/').strip('/') in ('images','./images'),
           '请确保工程使用相对 images 目录')
    if reference:
        expect({b['name'] for b in reference['bones']}==set(names),'回读骨骼名变化')
        expect([s['name'] for s in reference['slots']]==[s['name'] for s in raw['slots']],'槽位顺序变化')
        expect(set(a)==set(reference['animations']),'回读动画名变化')
        expect([item['name'] for item in c]==[item['name'] for item in reference['constraints']],'约束顺序变化')
        for item in reference['constraints']:
            if item['type']=='slider':
                check=ids.get(item['name'],{})
                for k in ('animation','bone','property'):
                    expect(check.get(k)==item.get(k),'滑块关联错位 '+item['name']+' '+k)
                for k in ('from','to','scale','mix'):
                    default=1. if k in ('scale','mix') else 0.
                    expect(np.isclose(float(check.get(k,default)),float(item.get(k,default)),rtol=.00002,atol=.00001),
                           '滑块数值变化 '+item['name']+' '+k)
        for name in report['originalAnimations']:
            if name in a:
                original[name]=_original_match(reference['animations'][name],a[name])
                if not original[name]['equivalent']:
                    notes.append('回读时原动画序列化有变化，需复核 '+name)
            for group in ('bones','ik','transform','physics','slider','slots','attachments'):
                expect(set(a.get(name,{}).get(group,{}))==set(reference['animations'][name].get(group,{})),
                       '原动画轨道变化 '+name+' '+group)
    for n in report['sliders']:
        expect(n in ids and ids[n].get('animation') in a,'缺少或失效滑块 '+n)
    t=a.get(EDIT,{})
    gate=t.get('slider',{}).get(POWER,{}).get('mix',[])
    expect(bool(gate) and gate[0].get('value',1)==0,'编辑轨未自动关闭驱动')
    for name in [*report['handles'],OFFSET]:
        for i,axis in enumerate(('translatex','translatey')):
            keys=t.get('bones',{}).get(name,{}).get(axis,[])
            ok=len(keys)==10 and all(abs(r.get('time',0)*fps-k)<.001 for k,r in enumerate(keys))
            expect(ok,'编辑键时间错误 '+name+' '+axis)
            if ok and name==OFFSET:
                expect(all(abs(row.get('value',0)-p[i]*report['extent'])<.01
                           for p,row in zip([(0,0)]+XY,keys)),'编辑框反馈方向错误')
    for chain in report.get("hairChains",{}).values():
        for joint in chain["tracks"]:
            for axis,zero in (("rotate",0.),("scalex",1.)):
                frames=t.get("bones",{}).get(joint["bone"],{}).get(axis,[])
                expect(len(frames)==10 and all(abs(r.get('time',0)*fps-i)<.001 for i,r in enumerate(frames))
                       and abs(frames[5].get("value",zero)-zero)<.0005,"发链主键异常 "+joint["bone"]+" "+axis)
    uids={tuple(x['uid']) for x in report['layers']}
    expect(uids=={uid for uid,v in _pose_rows(t)},'编辑轨附件清单发生变化')
    for uid,rows in _pose_rows(t):
        expect(len(rows)==10 and all(abs(row.get('time',0)*fps-i)<.001 for i,row in enumerate(rows)),
               '缺少九个编辑姿态 '+str(uid))
        if len(rows)==10:
            expect(_max(rows[5].get('vertices',[]))<.0005,'中心姿态偏移 '+str(uid))
    if (nx,ny)!=(3,3):
        fix=a.get(CURVE,{})
        expect(uids=={uid for uid,v in _pose_rows(fix)},'补偿附件清单变化')
        test=[y*nx+x for y in (0,ny//2,ny-1) for x in (0,nx//2,nx-1)]
        for uid,rows in _pose_rows(fix):
            ok=len(rows)==ny*nx and all(abs(r.get('time',0)*fps-i*3)<.005 for i,r in enumerate(rows))
            expect(ok,'补偿采样缺失 '+str(uid))
            if ok:
                expect(all(_max(rows[i].get('vertices',[]))<.0005 for i in test),'九点补偿非零 '+str(uid))
        for name,channels in fix.get('bones',{}).items():
            for axis,rows in channels.items():
                default = 1. if axis in ('scalex','scaley') else 0.
                expect(len(rows)==nx*ny and all(abs(rows[i].get('value',default)-default)<.0005 for i in test),
                       '控制骨九点补偿异常 '+name)
    for k in ['Turn','Edge','Idle_Turn','检查_九个位置','检查_参考位置']:
        if k not in tests:
            continue
        for axis in ['translatex','translatey']:
            keys=a.get(tests[k],{}).get('bones',{}).get(CONTROL,{}).get(axis,[])
            expect(len(keys)>1,'缺少框内测试键 '+k+' '+axis)
            values=[f.get('value',0) for f in keys]
            for f in keys:
                if isinstance(f.get('curve'),list):
                    values.extend(f['curve'][1::2])
            expect(_max(values)<=report['extent']+.005,'轨迹越框 '+k+' '+axis)
            if k=='Turn' and keys:
                expect(abs(keys[-1].get('time',0)*fps-200)<.005,'Turn 需为 200 帧')
            if k=='检查_参考位置':
                expected=report['comparison']['views']
                ix=int(axis=='translatey')
                expect(len(keys)==len(expected) and all(
                    abs(f.get('value',0)-v['xy'][ix]*report['extent'])<.01 and
                    abs(f.get('time',0)*fps-i)<.001 for i,(v,f) in enumerate(zip(expected,keys))),
                    '实机对照姿态与测量位置不一致 '+axis)
    return {'errors':errors,'notes':notes,'originalTimelines':original}


def _rgb(path):
    with Image.open(path) as im:
        src=im.convert('RGBA')
    out=Image.new('RGB',src.size,(161,178,193))
    out.paste(src,mask=src.getchannel('A'))
    return out


def sheet(frames,out):
    rows=[]
    if 'nine' in frames:
        for order in ((7,8,9),(4,5,6),(1,2,3)):
            rows.append([('pose '+str(i),frames['nine'][i]) for i in order])
    for kind in ('turn','edge','idle_turn','idle_orig'):
        if kind not in frames:
            continue
        ids=[int(k) for k in np.linspace(0,len(frames[kind])-1,6)]
        rows.append([(kind+' '+str(i),frames[kind][i]) for i in ids])
    if not rows:
        return
    sizes=[500 if len(r)==3 else 250 for r in rows]
    heights=[int(v*.83)+25 for v in sizes]
    result=Image.new('RGB',(1500,sum(heights)),'#1c2734')
    draw=ImageDraw.Draw(result)
    y=0
    for cells,w,h in zip(rows,sizes,heights):
        for k,(title,path) in enumerate(cells):
            im=_rgb(path)
            im.thumbnail((w-4,h-24),Image.Resampling.LANCZOS)
            result.paste(im,(k*w+(w-im.width)//2,y+20))
            draw.text((k*w+10,y+3),title,fill='#def4f8')
        y+=h
    save_image(result,out)


def compare(frames,check):
    if 'nine' in frames and 'edit' in frames:
        diffs=[]
        for x,y in zip(frames['nine'],frames['edit']):
            a,b=(_rgb(p) for p in (x,y))
            diff=np.abs(np.asarray(a,dtype=np.int16)-np.asarray(b,dtype=np.int16))
            diffs.append({'mean':round(float(diff.mean()),6),'max':int(diff.max()),
                          'pixelsOver8':int((diff.max(axis=-1)>8).sum())})
        check['editVsPad']=diffs
        if max(r['mean'] for r in diffs)>.12:
            check['errors'].append('编辑姿态与控制器渲染差异偏大，请检查约束和时间')
        if max(r['pixelsOver8'] for r in diffs)>20:
            check['notes'].append('存在局部编辑差异，检查九点和控制器渲染')
        if not all(np.max(abs(np.array(_rgb(frames['nine'][i]),dtype=np.int16)
                              -np.array(_rgb(frames['nine'][5]),dtype=np.int16)))>4 for i in [2,4,6,8]):
            check['errors'].append('存在主方向渲染没有明显移动，检查贴图或约束')
    for kind in ('turn','edge','idle_turn','idle_orig'):
        if kind not in frames:
            continue
        prev=None
        changes=[]
        for p in frames[kind]:
            a=np.asarray(_rgb(p),dtype=np.int16)
            if prev is not None:
                changes.append(float(abs(a-prev).mean()))
            prev=a
        if changes:
            order=(np.argsort(changes)[::-1][:5]+1).tolist()
            check[kind]=dict(frames=len(frames[kind]),peakFrames=order,
                             mean=round(float(np.mean(changes)),4),peak=round(max(changes),4))
            if max(changes)>max(3.,np.median(changes)*5.5):
                check['notes'].append(f'{kind} 大帧差出现在 {order}，检查眨眼或跳动')
    return check


def verify(build,project_json=None):
    root=Path(build).resolve()
    report=read(root/'report.json')
    reference=read(root/report['compiled'])
    path=Path(project_json) if project_json else root/report.get('readback',report['compiled'])
    data=read(path) if path!=root/report['compiled'] else reference
    check=structure(data,report,reference if data is not reference else None)
    check['fitStatus']=report.get('fit',{}).get('status','unverified')
    check['notes'].extend(n for n in report.get('notes',[]) if '镜框接触需目视复核' in n)
    check['notes'].extend(report.get('fit',{}).get('issues',[]))
    check['notes'].extend(report.get('meshReview',{}).get('warnings',[]))
    check['verifiedFile']=rel(path,root)
    check['sourceChanges']=[]
    import hashlib
    for k,signature in report.get('inputsSha256',{}).items():
        f=root/report[k]
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=signature:
            check['sourceChanges'].append(k)
    for k,signature in report.get('referenceInputs',{}).items():
        f=(root/report['plan']).parent/k
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=signature:
            check['sourceChanges'].append(k)
    if check['sourceChanges']:
        check['notes'].append('构建后输入文件缺失或已改变，请复核来源 '+str(check['sourceChanges']))
    frames={name:[root/p for p in paths] for name,paths in report.get('frames',{}).items()}
    if frames:
        compare(frames,check)
    for p in report.get('images',[]):
        if not (root/p).is_file():
            check['errors'].append('缺少贴图 '+p)
    if 'project' in report and not (root/report['project']).is_file():
        check['errors'].append('缺少 .spine 文件')
    if report.get('comparison',{}).get('sheet') and not (root/'reference.png').is_file():
        check['errors'].append('缺少独立参考对照拼图')
    return check

