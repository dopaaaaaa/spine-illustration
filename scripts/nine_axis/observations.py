"""Register independent observations in the original screenshot's pixel space."""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from . import marks
from .surface import ROLES

HAIR = ('scalp','front','back','tail')
EXTRA = set(HAIR) | {'cornersL','cornersR','pupilGuideL','pupilGuideR'}
VALID = set(marks.LABELS) | EXTRA


def weight(value):
    if type(value) not in (float,int) or not 0 <= value <= 1:
        raise ValueError('参考可信度应在 0 到 1 之间')
    return float(value)


def pair(p, label):
    v = np.asarray(p, float)
    if v.shape != (2,) or not np.isfinite(v).all():
        raise ValueError(f'{label} 需要一对有限坐标')
    return v


def load(plan, folder, *, tracking=False):
    """Return neutral measurements, named source anchors, fit and evaluation rows."""
    folder = Path(folder)
    files = {}
    notes = []
    def get(path):
        f = (folder/path).resolve(strict=True)
        files[marks.rel(f,folder)] = hashlib.sha256(f.read_bytes()).hexdigest()
        return marks.read(f)

    src = plan.get('anchors', {})
    if isinstance(src,str):
        src = get(src)
    if not isinstance(src, dict):
        raise ValueError('anchors 应为命名锚点字典或其文件路径')
    anchors = {}
    for name, item in src.items():
        if not name or name in VALID or not isinstance(item,dict) or item.get('role') not in ROLES:
            raise ValueError('锚点需有唯一名称与有效 role，不能与五官组同名 '+name)
        mode = item.get('mode','point')
        if not tracking and item.get('localOnly') and (mode!='point' or item['role'] not in (*HAIR,'earL','earR','nose','mouth') or
                not any(name in m.get('anchors',[]) for m in plan.get('materials',{}).values())):
            raise ValueError('localOnly 只用于已列入 materials 的局部点 '+name)
        if mode not in ('point','root','rim','socket') or mode!='point' and item['role'] not in HAIR:
            raise ValueError('请核对头发锚点 mode '+name)
        anchors[name] = dict(item, point=pair(item['point'],name).tolist(),
                             weight=weight(item.get('weight',1)), mode=mode)
    plan['anchors'] = anchors
    rows = plan.get('targets', [])
    if isinstance(rows,str):
        path = (folder/rows).resolve()
        rows = get(path)
        if isinstance(rows,dict):
            rows = rows['targets']
        # Paths inside a targets file are relative to that file.
        rows = [dict(r,file=str(path.parent/r['file'])) if 'file' in r else r for r in rows]
    if not isinstance(rows,list):
        raise ValueError('targets 需为数组或 JSON 文件路径')
    neutral = plan.get('neutral')
    if neutral is not None:
        if isinstance(neutral,str):
            neutral = {'file':neutral}
        rows = [dict(neutral,x=0,y=0)]+rows
    center = {}
    refs = []
    held = []
    ignored = []
    for idx,row in enumerate(rows):
        if not isinstance(row,dict) or type(row.get('holdout',False))!=bool:
            raise ValueError('每条参考需为对象，holdout 为布尔值')
        x,y = pair([row['x'],row['y']], 'xy')
        if max(abs(x), abs(y)) > 1:
            raise ValueError('参考姿态 xy 必须落在 [-1,1]')
        item = get(row['file']) if 'file' in row else row
        if item.get('format')=='face-marks':
            _,pts,_ = marks.validate(item)
        elif 'marks' in item or 'anchors' in item:
            pts = item.get('marks',{})
        else:
            pts = item
        if not isinstance(pts,dict) or set(pts)-VALID:
            raise ValueError('参考含未知标注组，请将发饰等同名点放入 anchors。'+str(set(pts)-VALID))
        if 'hair' in item:
            notes.append('第 %d 条含未映射的 hair，需将附加点对应到 plan.anchors，未计入拟合。'%(idx+1))
        a = np.asarray(row.get('to_source',item.get('to_source',[1,0,0,0,1,0])),float).reshape(2,3)
        if not np.isfinite(a).all() or abs(np.linalg.det(a[:,:2])) < 1.e-12:
            raise ValueError('参考到原截图的仿射变换无效')
        def warp(q):
            return (np.asarray(q) @ a[:,:2].T + a[:,2]).tolist()
        m = {}
        for key,values in pts.items():
            if not values:
                continue
            v = np.asarray(values, float)
            if v.ndim!=2 or v.shape[1]!=2 or not np.isfinite(v).all():
                raise ValueError('参考需为点对数组 '+key)
            if key.startswith('corners') and len(v)!=2:
                raise ValueError('眼角需按画面从左向右给出两个点')
            if key.startswith('pupilGuide') and len(v)!=4:
                raise ValueError('瞳孔形状参照需四点，按左右色边、上下特征点排列')
            m[key] = warp(v)
        extra = {}
        for name,v in item.get('anchors',{}).items():
            if name not in anchors:
                raise ValueError('参考含未定义锚点 '+name+'，先在 plan.anchors 登记原画对应点')
            extra[name] = warp(pair(v,name))
        confidence = row.get('confidence',item.get('confidence',{}))
        if isinstance(confidence,str):
            # Historical target files may have a free-text measurement note.
            confidence = {}
        if not isinstance(confidence,dict) or set(confidence)-VALID-set(anchors):
            raise ValueError('confidence 应按五官组或已知锚点名给出可信度')
        conf = {k:weight(w) for k,w in confidence.items()}
        m = {k:v for k,v in m.items() if conf.get(k,1)>0}
        extra = {k:v for k,v in extra.items() if conf.get(k,1)>0 and anchors[k]['weight']>0}
        w = weight(row.get('weight',item.get('weight',1)))
        obs = dict(x=float(x),y=float(y),weight=w,marks=m,anchors=extra,confidence=conf,
                   id=str(row.get('id',row.get('frame',idx+1))))
        if not w or not (m or extra):
            ignored.append(obs['id'])
            continue
        if not (x or y):
            if center:
                raise ValueError('发现重复的中心参考，保留一个配准基准')
            center = m
            for k,v in extra.items():
                if np.linalg.norm(np.subtract(v,anchors[k]['point']))>2:
                    raise ValueError('中心锚点与原画位置不符，核对配准 '+k)
        elif row.get('holdout',False):
            held.append(obs)
        else:
            refs.append(obs)
    if ignored:
        notes.append('已排除空白或零权重参考 '+', '.join(ignored))
    if rows and not refs:
        notes.append('有效拟合方向为零，请检查参考是否仍是空模板或全部标为留出。')
    for t in refs+held:
        for k in ('pupilGuideL','pupilGuideR'):
            if k in t['marks'] and k not in center:
                raise ValueError('瞳孔形状参照需要 neutral.marks 的中心对应四点 '+k)
        for k in HAIR:
            if k in t['marks'] and len(t['marks'][k])!=len(center.get(k,[])):
                raise ValueError('头发点组 '+k+' 需要 neutral.marks 中同序的中心点，缺点请改用命名 anchors')
    if any((a['x'],a['y'])==(b['x'],b['y']) for a in refs for b in held):
        notes.append('有留出帧与拟合帧位于同一控制位置，只能验证重复性，不能验证未见角度。')
    return center, anchors, refs, held, notes, files

