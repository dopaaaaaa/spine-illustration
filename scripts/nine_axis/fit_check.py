"""Reference evidence and contour diagnostics. Independent of Spine serialization."""
from __future__ import annotations
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from . import marks
from .observations import HAIR
from .volume import corners


def stats(values):
    if not values:
        return None
    p50,p90,peak = np.percentile(values,[50,90,100])
    return dict(n=len(values),medianPx=round(float(p50),3),p90Px=round(float(p90),3),
                maxPx=round(float(peak),3))


def _errors(s,rows):
    grouped = {}
    views = []
    core = []
    hair = []
    jaw = []
    for t in rows:
        x,y = t['x'],t['y']
        view = dict(id=t['id'],xy=[x,y],errorPx={})
        def add(label,role,p,shift):
            p = np.atleast_2d(p)
            expected = np.atleast_2d(shift)
            diff = s.delta(role,s.screen(p),x,y) - (expected @ s.R.T)*s.width
            err = np.linalg.norm(diff,axis=1)
            if label in ('irisL','irisR','nose','mouth','chin'):
                core.extend(err.tolist())
            if role in HAIR:
                hair.extend(err.tolist())
            if label=='jaw' or label.startswith('anchor/jaw_'):
                jaw.extend(err.tolist())
            grouped.setdefault(label,[]).extend(err.tolist())
            view['errorPx'][label] = round(float(np.median(err)),3)
        for key,d in t['shifts'].items():
            if key=='chin':
                add(key,'face',s.chin,d)
            elif key.startswith('iris'):
                add(key,'eye'+key[-1],s.eye[key[-1]],d)
            else:
                add(key,key,s.anchor[key],d)
        if t['jaw'] is not None:
            add('jaw','face',s.source_jaw,t['jaw'])
        for name,d in t['anc'].items():
            item = s.anchors[name]
            if item.get('localOnly'):
                continue
            role = 'scalp' if item['mode'] in ('rim','root') and item['role']!='tail' else item['role']
            add('anchor/'+name,role,item['point'],d)
        for role in HAIR:
            if role in t['m']:
                add(role,role,s.m0[role],t['m'][role]-s.m0[role])
        views.append(view)
    return dict(core=stats(core),hair=stats(hair),jaw=stats(jaw),
                groups={k:stats(v) for k,v in grouped.items()},views=views)


def analyze(s,plan,notes):
    """An empty template, duplicated key or holdout is never an independent fit."""
    if not hasattr(s,'training'):
        return dict(status='legacy',issues=['legacy 不使用新整头拟合路径'])
    training = s.training
    held = [s.measure(t) for t in s.held_rows]
    keys = np.array([[t['x'],t['y']] for t in training],float).reshape(-1,2)
    unique = np.unique(keys,axis=0)
    issues = []
    if len(keys)!=len(unique):
        notes.append('出现重复的姿态坐标，计数已按方向去重；核对是否同一参考重复使用。')
    coverage,anchor_counts = Counter(),Counter()
    for t in training:
        coverage.update(t['shifts'].keys())
        anchor_counts.update(t['anc'].keys())
        if t['jaw'] is not None or any(k.startswith('jaw_') and s.anchors[k]['role']=='face' for k in t['anc']):
            coverage['jaw'] += 1
        if any(s.anchors[k]['role'] in HAIR and not s.anchors[k].get('localOnly') for k in t['anc']) or set(t['m']).intersection(HAIR):
            coverage['hair'] += 1
        if any(s.anchors[k]['mode']=='root' for k in t['anc']):
            coverage['roots']+=1
        for side in 'LR':
            if corners(t['m'],side) is not None:
                coverage['corners'+side] += 1
            if 'pupilGuide'+side in t['m']:
                coverage['pupilGuide'+side]+=1
    directions = [(x,y) for y in (-1,0,1) for x in (-1,0,1) if x or y]
    limits = []
    for x,y in directions:
        k = s.angles(x,y)
        distance = None if not len(unique) else round(float(np.linalg.norm(unique-[x,y],axis=1).min()),4)
        limits.append(dict(pose=5+x+3*y,nearest=distance,
                           inferredPriorDeg=np.degrees(np.arcsin(k[:2])).round(2).tolist()))
    unseen = [a['pose'] for a in limits if a['nearest'] is None or a['nearest']>.54]
    if not len(keys):
        issues.append('没有有效独立观测，仅能作为方向稿')
    else:
        if unseen:
            issues.append('以下极限依赖外推，须另看参考或补测 '+str(unseen))
        if not all(coverage[k] for k in ('irisL','irisR','chin','nose','mouth')):
            issues.append('缺少部分眼鼻嘴或下巴的对应观测')
        if not coverage['jaw']:
            issues.append('仅点位不足以确定下颌弧度，请复核两侧下颌或补可见弧线')
        if any(plan.get('roles',{}).get(role) for role in HAIR) and not coverage['hair']:
            issues.append('头发只用体积估算，未使用发根、发缝或发饰观测')
        if min(coverage['cornersL'],coverage['cornersR'])==0:
            issues.append('缺少眼角宽度观测，远眼透视主要依赖估算')
        incomplete={k:coverage[k] for k in ('irisL','irisR','chin','nose','mouth','jaw','cornersL','cornersR','hair')
                    if 0<coverage[k]<len(training)}
        if incomplete:
            issues.append('部分方向缺少对应测量，参与拟合的各组帧数 '+str(incomplete)+'，总数 '+str(len(training)))
        partial=[k for k in s.anchors if s.anchors[k]['role'] in HAIR and anchor_counts[k]<len(training)]
        if partial:
            issues.append(f'{len(partial)} 个头发或配饰锚点有缺测方向，请查 anchorViews 与遮挡')
        if plan.get('roles',{}).get('front') and not coverage['roots']:
            issues.append('有前发但无已观测的共用发根，核对分缝及相邻发片接缝')
    check = _errors(s,training)
    validation = _errors(s,held)
    for tag,r in [('拟合点',check),('留出点',validation)]:
        if r['core'] and r['core']['p90Px']>.06*s.width:
            issues.append(tag+'的五官位置 P90 偏差超过脸宽 6%，检查目标、配准和可信度')
        if r['hair'] and (r['hair']['p90Px']>.075*s.width or r['hair']['maxPx']>.17*s.width):
            issues.append(tag+'的发部误差偏大，核对发束归属、配饰和分缝，查看各锚点误差')
        if r['jaw'] and r['jaw']['p90Px']>.04*s.width:
            issues.append(tag+'的下颌 P90 偏差超过脸宽 4%，复核轮廓与遮挡')
    if len(keys) and not held:
        notes.append('没有独立留出姿态。拟合点误差只说明贴合程度，不能证明中间姿态准确。')
    if len(keys) and not check['core']:
        issues.append('没有可用的五官位置观测')
    if any(t['anc'] and not (t['shifts'] or t['jaw'] is not None) for t in training):
        notes.append('有姿态只量到局部锚点，需检查整头与五官覆盖。')
    notes.extend(issues)
    status = 'draft' if not len(keys) else ('partial' if issues else 'measured')
    return dict(status=status,issues=issues,uniquePoses=len(unique),coverage=dict(coverage),
                anchorViews={k:anchor_counts[k] for k in s.anchors},
                unobserved=unseen,limits=limits,training=check,holdout=validation,
                metric='pre-mesh field residuals in original screenshot px, not a visual or runtime score',
                volume=dict(pivot=s.screen(s.pivot).round(3).tolist(),radii=(s.width*s.radii).round(3).tolist(),
                            faceWidth=round(s.width,3),depths=s.depths))


def describe(info):
    r=info['fit']
    print('求形',info['solver'],'| 参与拟合姿态',info['references'],'| 留出',info['heldOut'],
          '| 观测情况',r['status'])
    for group,title in [('training','拟合'),('holdout','留出')]:
        d=r.get(group,{}).get('core')
        if d:
            print(f'{title}五官点 {d["n"]} 个，原截图误差中位数 {d["medianPx"]} px，P90 {d["p90Px"]} px')
    print('求形误差在网格编译前计算，遮挡、墨线、发根和表情另看实机。')


def sheet(s,out):
    """One compact sheet for visual checking of all observed directions."""
    side = 310
    rows = [*s.training,*[s.measure(t) for t in s.held_rows]]
    if not rows:
        rows = [dict(x=x,y=y,id=str(5+x+3*y),shifts={},anc={},jaw=None)
                for y in (1,0,-1) for x in (-1,0,1)]
    cols = 3 if len(rows)<=9 else min(6,int(np.ceil(np.sqrt(len(rows)))))
    sheet = Image.new('RGB',(cols*side,((min(60,len(rows))+cols-1)//cols)*side),'#162330')
    for i,t in enumerate(rows[:60]):
        tile = Image.new('RGB',(side-2,side-2),'#1d3040')
        draw = ImageDraw.Draw(tile)
        x,y = t['x'],t['y']
        kind = 'hold' if i>=len(s.training) and s.held_rows else 'fit' if s.training else 'draft'
        draw.text((8,6),f'{kind} {i+1}   {x:+.2f} {y:+.2f}',fill='white')
        def to_plot(uv):
            return (np.array(uv)-s.origin)/s.width*side*.517+[side*.5,side*.63]
        def line(local,role,close=False):
            p = s.screen(local)
            dest = to_plot(p+s.delta(role,p,x,y)).tolist()
            if len(dest)>=2:
                if close:dest.append(dest[0])
                draw.line(list(map(tuple,dest)),fill='#8cdbf5',width=2)
        def dot(q,col,r=2):
            a,b=to_plot(q)
            draw.ellipse((a-r,b-r,a+r,b+r),fill=col)
        for group,role in [('outline','face'),('eyeL','eyeL'),('eyeR','eyeR'),
                           ('mouth','mouth'),('browL','browL'),('browR','browR')]:
            if group in s.m:
                line(s.m[group],role,group.startswith('eye'))
        if t['jaw'] is not None:
            for v in s.source_jaw+t['jaw']:dot(s.screen(v),'#ffa465',1)
        for key,u in [('irisL',s.eye['L']),('irisR',s.eye['R']),('nose',s.anchor['nose']),
                      ('mouth',s.anchor['mouth']),('chin',s.chin)]:
            role = 'eye'+key[-1] if key.startswith('iris') else 'face' if key=='chin' else key
            p = s.screen(u)
            if key in t['shifts']:dot(s.screen(u+t['shifts'][key]),'#ffa465',4)
            dot(p+s.delta(role,p[None],x,y)[0],'#7ceae9',2)
        for name,d in t['anc'].items():
            item = s.anchors[name]
            p = s.screen(item['point'])
            dot(s.screen(item['point']+d),'#ffa465',3)
            dot(p+s.delta(item['role'],p[None],x,y)[0],'#a2e29b',1.5)
        sheet.paste(tile,(i%cols*side,i//cols*side))
    marks.save_image(sheet,out/'fit.png')

