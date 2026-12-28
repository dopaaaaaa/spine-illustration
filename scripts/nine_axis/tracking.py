"""Measure landmarks in independent references. No Spine rig or fitted poses are read.

Coordinate contract: one similarity for the original screenshot -> reference center.
Per-view registration is translation only, measured outside the moving head. Only
image matches contribute to targets. Priors guide searches, never fill missing marks.
"""
from pathlib import Path

from . import marks


def register_cli(sub):
    p = sub.add_parser('track', help='独立参考自动配准、局部跟踪和复核拼图，需要 opencv-python')
    p.add_argument('source', type=Path, help='refs 拆图目录，或原始视频')
    p.add_argument('--marks', type=Path, required=True, help='原画已校对的 face-marks')
    p.add_argument('--out', type=Path, required=True, help='新建工作目录')
    p.add_argument('--poses', type=Path, help='非规则姿态 JSON 数组，含 x、y、frame 或 file，须包含中心')
    p.add_argument('--to-source', type=float, nargs=6, metavar=('A','B','C','D','E','F'),
                   help='手动指定参考中心到原画截图的仿射映射')
    p.add_argument('--stable-box', type=float, nargs=4, metavar=('L','T','R','B'),
                   help='参考中心像素坐标中固定肩衣区域，避免头发')
    p.add_argument('--jaw', action='store_true', help='量取可见下颌短弧，与原画附加点合并为 anchors.json')
    p.add_argument('--anchors', type=Path, help='原画附加点，传 plan.json 或其 anchors 字典')


def _load(source, path):
    from .channels import XY
    from .reference import ORDER, _video
    from PIL import Image, ImageOps
    if path:
        rows = marks.read(path)
    elif source.is_dir():
        rows = [dict(x=XY[i-1][0], y=XY[i-1][1], file=f'pose-{i}.png') for i in ORDER]
    else:
        raise ValueError('视频需 --poses，例如 [{"frame":0,"x":0,"y":0},{"frame":34,"x":0.8,"y":0.2}]')
    if not isinstance(rows, list) or not 2<=len(rows)<=161:
        raise ValueError('请提供含中心及 1 至 160 个角度的姿态数组')
    center = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not {'x','y'} <= row.keys():
            raise ValueError('每项需要 x、y')
        if not all(-1 <= float(row[c]) <= 1 for c in 'xy') or not 0 <= float(row.get('weight',1)) <= 1:
            raise ValueError('xy 在 [-1,1]，weight 在 [0,1]')
        if 'holdout' in row and not isinstance(row['holdout'], bool):
            raise ValueError('holdout 必须为布尔值')
        if not float(row['x']) and not float(row['y']):
            center.append(i)
    if len(center) != 1:
        raise ValueError('姿态表需要且只能有一个 (0,0) 对照帧')
    if source.is_dir():
        pics = []
        for row in rows:
            with Image.open(source/row['file']) as im:
                pics.append(ImageOps.exif_transpose(im).convert('RGBA'))
    else:
        frames = [row['frame'] for row in rows]
        if any(type(f) is not int or f < 0 for f in frames) or len(set(frames)) != len(frames):
            raise ValueError('frame 应为不重复的非负整数')
        pics, _ = _video(source, frames, None)
    w,h = pics[center[0]].size
    if any(abs(p.width-w)>2 or abs(p.height-h)>2 for p in pics):
        raise ValueError('请先统一各参考图画布和镜头尺度，保留转面位移')
    return rows, pics, center[0]


def _image(pic):
    from PIL import Image
    pic = pic.convert('RGBA')
    bg = Image.new('RGB',pic.size,(132,132,132))
    bg.paste(pic,mask=pic.getchannel('A'))
    return np.asarray(bg)


def _xy(M, points):
    return np.asarray(points,dtype=float) @ M[:,:2].T + M[:,2]


def _register(pic, neutral, eyes, mapping):
    """Avoid repeated lashes collapsing many source descriptors onto a single feature."""
    if mapping:
        mat = np.asarray(mapping,float).reshape(2,3)
        if not np.isfinite(mat).all() or np.linalg.det(mat[:,:2]) <= 1e-10:
            raise ValueError('--to-source 需要有限、非镜像、可逆的六个数')
        return cv2.invertAffineTransform(mat), dict(method='manual')
    if not hasattr(cv2,'SIFT_create'):
        raise ValueError('当前 OpenCV 缺少 SIFT，请改用 --to-source')
    ref = cv2.cvtColor(neutral, cv2.COLOR_RGB2GRAY)
    raw = cv2.cvtColor(_image(pic), cv2.COLOR_RGB2GRAY)
    d = np.linalg.norm(eyes[1]-eyes[0])
    sift = cv2.SIFT_create(nfeatures=3600, contrastThreshold=.012, edgeThreshold=13, nOctaveLayers=5)
    kt, dt = sift.detectAndCompute(ref,None)
    # A hidden-hair face crop and the reference are frequently at very different scales.
    if dt is not None and len(dt)>=6:
        guesses = np.clip(min(ref.shape)*np.array([.22,.42,.125])/d,
                          min(1.,72/min(raw.shape)), min(1.5,2100/max(raw.shape)))
        best = None
        for f in dict.fromkeys(guesses.round(4)):
            sub = cv2.resize(raw,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_LINEAR)
            ks, ds = sift.detectAndCompute(sub,None)
            if ds is None:
                continue
            pairs = {}
            for x,y in cv2.BFMatcher().knnMatch(ds,dt,k=2):
                if x.distance >= .78*y.distance:
                    continue
                a,b = ks[x.queryIdx].pt, kt[x.trainIdx].pt
                key = tuple(np.round(b))
                if key not in pairs or pairs[key][0] > x.distance:
                    pairs[key] = x.distance, (np.asarray(a)+.5)/f-.5, b
            if len(pairs)<6:
                continue
            _, src, dst = map(np.asarray, zip(*pairs.values()))
            mat, keep = cv2.estimateAffinePartial2D(src,dst,ransacReprojThreshold=max(2.,min(ref.shape)*.004))
            if mat is None:
                continue
            keep = keep.ravel().astype(bool)
            n = int(keep.sum())
            projected = _xy(mat,eyes)
            span = np.linalg.norm(projected[1]-projected[0])
            if n<6 or span<16 or span>ref.shape[1]*.85:
                continue
            spread = np.linalg.svd(dst[keep]-dst[keep].mean(0),compute_uv=False)/np.sqrt(n)
            if spread[0]<.17*span or spread[-1]<.048*span:
                continue
            err = float(np.median(np.linalg.norm(_xy(mat,src[keep])-dst[keep],axis=1)))
            candidate = (n/(1+err/span*10), mat, dict(method='SIFT', inliers=n, matches=len(pairs),
                                                     medianErrorPx=round(err,3)))
            if best is None or best[0] < candidate[0]:
                best = candidate
            if n>=24 and err < .014*span:
                break
        if best:
            return best[1:]
    raise ValueError('无法可靠配准原画与中心帧，请复核中心帧或传 --to-source。未套用默认比例。')


def _offset(peak, x, y):
    """Quadratic subpixel peak in the NCC surface."""
    def refine(a,b,c):
        return np.clip(.5*(c-a)/max(2*b-a-c,1e-8),-.5,.5)
    dx = refine(*peak[y,x-1:x+2]) if 0<x<peak.shape[1]-1 else 0.
    dy = refine(*peak[y-1:y+2,x]) if 0<y<peak.shape[0]-1 else 0.
    return np.array([x+dx,y+dy])


def _camera(A, B, region, d):
    """Consensus of separated texture patches on the shoulder, never on the face."""
    x,y,r,b = np.rint(region).astype(int)
    margin = max(4,round(.105*d))
    pad = max(6,round(.31*d))
    if r-x < 2*margin+4 or b-y < 2*margin+4:
        return np.zeros(2),0
    pts = cv2.goodFeaturesToTrack(A[y+margin:b-margin,x+margin:r-margin],54,.014,
                                  max(4.,.16*d),blockSize=5)
    shifts, origins = [],[]
    if pts is not None:
        for u,v in pts.reshape(-1,2).astype(int) + [x+margin,y+margin]:
            patch = A[v-margin:v+margin+1,u-margin:u+margin+1]
            i,j = max(0,u-margin-pad),max(0,v-margin-pad)
            area = B[j:v+margin+pad+1,i:u+margin+pad+1]
            response = cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
            _,score,_,pos = cv2.minMaxLoc(response)
            if score >= .78:
                shifts.append(_offset(response,*pos)+[i+margin-u,j+margin-v])
                origins.append([u,v])
    if len(shifts)<3:
        return np.zeros(2),0
    shifts = np.asarray(shifts)
    agree = np.linalg.norm(shifts[:,None]-shifts[None,:],axis=2)<max(1.2,d*.035)
    good = agree[agree.sum(1).argmax()]
    if (good.sum()<max(3.,.37*len(good)) or
            np.linalg.norm(np.ptp(np.array(origins)[good],axis=0))<d*.28):
        return np.zeros(2),0
    return np.median(shifts[good],axis=0),int(good.sum())


def _match(A, B, p, prior, radius, half, kind='detail'):
    """Search a small shape family. Contrast, ambiguity, reverse and colour gate the result."""
    w,h = np.maximum(3,np.rint(half).astype(int))
    x,y = np.rint(p).astype(int)
    if x-w<0 or y-h<0 or x+w>=A.shape[1] or y+h>=A.shape[0]:
        return np.zeros(2),0.
    src = A[y-h:y+h+1,x-w:x+w+1]
    if float(src.std(axis=(0,1)).max())<5.:
        return np.zeros(2),0.
    cx,cy = np.rint(np.array([x,y])+prior).astype(int)
    r = max(3,int(round(radius)))
    xx,yy = np.meshgrid(np.arange(-r,r+1),np.arange(-r,r+1))
    penalty = .095*(xx*xx+yy*yy)/(r*r)
    full = np.full((2*r+1,2*r+1),-1.,np.float32)
    scales = [(1.,1.),(.77,.95),(1.21,1.)] if kind in ('eye','mouth','chin') else [(1.,1.)]
    best = (-2.,None)
    for sx,sy in scales:
        rx,ry = round(w*sx),round(h*sy)
        l,t = max(0,cx-r-rx),max(0,cy-r-ry)
        if cy+r+ry<0 or cx+r+rx<0:
            continue
        region = B[t:cy+r+ry+1,l:cx+r+rx+1]
        if region.shape[0]<2*ry+1 or region.shape[1]<2*rx+1:
            continue
        template = cv2.resize(src,(2*rx+1,2*ry+1),interpolation=cv2.INTER_LINEAR)
        response = cv2.matchTemplate(region,template,cv2.TM_CCOEFF_NORMED)
        i,j = l+rx-cx+r,t+ry-cy+r
        q = np.s_[j:j+response.shape[0],i:i+response.shape[1]]
        score = response - penalty[q]
        full[q] = np.maximum(full[q],score)
        _,peak,_,(u,v) = cv2.minMaxLoc(score)
        if peak>best[0]:
            location = _offset(response,u,v)+[l+rx,t+ry]
            best = peak,(location,response[v,u],region[v:v+2*ry+1,u:u+2*rx+1])
    if best[1] is None or best[0] < .42:
        return np.zeros(2),0.
    (u,v),ncc,patch = best[1]
    delta = np.array([u-x,v-y])
    far = (xx+cx-u)**2+(yy+cy-v)**2 > (.75*min(h,w))**2
    margin = best[0]-float(full[far].max(initial=-1.))
    warped = cv2.resize(patch,(2*w+1,2*h+1),interpolation=cv2.INTER_LINEAR)
    color = float(abs(src.astype(float)-warped).mean())
    rev = max(5,round(1.1*min(w,h)))
    i,j = max(0,x-w-rev),max(0,y-h-rev)
    z = cv2.matchTemplate(A[j:y+h+rev+1,i:x+w+rev+1],warped,cv2.TM_CCOEFF_NORMED)
    back = np.linalg.norm(_offset(z,*cv2.minMaxLoc(z)[3])+[i+w-x,j+h-y])
    conf = (np.clip((float(ncc)-.405)*2.05,0,1)*np.clip(.49+margin*4.6,.49,1)*
            np.clip((69.-color)/32.,0,1)*np.clip(1.15-back/(.67*min(h,w)),0,1))
    return delta,float(conf)

def _landmarks(m):
    raw = {}
    for side in 'LR':
        eye,iris = 'eye'+side, 'iris'+side
        p = np.asarray(m[eye],float)
        if m[iris]:
            raw[iris] = np.asarray(m[iris][0],float)
        else:
            raw[eye] = .5*(p.min(0)+p.max(0))

    for k in ('nose','mouth','chin'):
        if m[k]:
            pts = np.asarray(m[k],float)
            raw[k] = pts[len(pts)//2] if len(pts)%2 else .5*(pts.min(0)+pts.max(0))
    axis = raw['irisR' if 'irisR' in raw else 'eyeR'] - raw['irisL' if 'irisL' in raw else 'eyeL']
    # Use the same horizontal eye axis as the local turning model.
    for side in 'LR':
        key = 'eye'+side
        if len(m[key])>=3:
            p = np.asarray(m[key],float)
            raw[key+'0'] = p[(p@axis).argmin()]
            raw[key+'1'] = p[(p@axis).argmax()]
    return raw


def _eye_keys(raw):
    return ['iris'+s if 'iris'+s in raw else 'eye'+s for s in 'LR']



def _palette(A,p,d):
    # Learn chroma near this painted iris; no character-specific colour ranges.
    r = round(.16*d)
    x,y = np.rint(p).astype(int)
    if x<r or y<r or x+r>=A.shape[1] or y+r>=A.shape[0]:
        return None
    Y,X = np.mgrid[-r:r+1,-r:r+1]
    near = X**2+Y**2<(.152*d)**2
    lab = cv2.cvtColor(A[y-r:y+r+1,x-r:x+r+1],cv2.COLOR_RGB2Lab).astype(float)-[0,128,128]
    C = np.linalg.norm(lab[:,:,1:],axis=2)
    thresh = max(21.,np.percentile(C[near],79))
    if (near & (C>thresh)).sum()<.0015*d*d:
        return None
    colors = lab[near & (C>thresh)]
    return colors[::max(1,len(colors)//18)],thresh

def _blob(A,p,d,palette,window=.29):
    if palette is None:
        return None,0
    colors,thresh = palette
    h,w = A.shape[:2]
    x,y = p
    l,r = max(0,round(x-window*d)),min(w,round(x+window*d))
    t,b = max(0,round(y-window*d)),min(h,round(y+window*d))
    if r<=l or b<=t:
        return None,0
    lab = cv2.cvtColor(A[t:b,l:r],cv2.COLOR_RGB2Lab).astype(float)-[0,128,128]
    C = np.linalg.norm(lab[:,:,1:],axis=2)
    dist = np.linalg.norm((lab[:,:,None]-colors)*[.23,1,1],axis=3).min(2)
    weight = np.clip((C-.71*thresh)/11.,0,1)*np.clip((20-dist)/12.,0,1)
    Y,X = np.mgrid[t:b,l:r]
    # Vote for a compact colour peak near the candidate.
    votes = cv2.GaussianBlur(weight,(0,0),.068*d)*np.exp(-((X-x)**2+(Y-y)**2)/(window*d)**2)
    i,j = np.unravel_index(votes.argmax(),weight.shape)
    mask = ((X-X[i,j])**2+(Y-Y[i,j])**2)<(.139*d)**2
    mass = weight[mask].sum()
    if mass<.0015*d*d:
        return None,0
    peak = np.array([(u[mask]*weight[mask]).sum() for u in (X,Y)])/mass
    return peak,mass/(d*d)

def _color_eye(A,B,p,prior,d):
    palette = _palette(A,p,d)
    c0,m0 = _blob(A,p,d,palette,.225)
    if c0 is None or np.linalg.norm(c0-p)>.091*d:
        return None,0
    c1,m1 = _blob(B,c0+prior,d,palette,.365)
    if c1 is None or not .23<=m1/m0<=2.1:
        return None,0
    return c1-c0,min(.96,m1/.005,m1/m0*1.8,m0/m1*1.65)


def _tip(A,p,d,base):
    """Visible lower envelope of the skin component just above the chin."""
    h,w = A.shape[:2]
    x,y=p
    l,r = max(0,round(x-.78*d)),min(w,round(x+.78*d))
    t,b = max(0,round(y-.54*d)),min(h,round(y+.44*d))
    if r<=l or b<=t:
        return None
    crop=A[t:b,l:r].astype(float)
    Y,X=np.mgrid[t:b,l:r]
    diff = np.linalg.norm(crop-base,axis=2)
    skin = np.uint8(diff<39)
    k = max(1,round(.014*d))
    skin = cv2.morphologyEx(skin,cv2.MORPH_OPEN,np.ones((2*k+1,2*k+1),'uint8'))
    n,mask,stats,centers=cv2.connectedComponentsWithStats(skin)
    ranked=[]
    for i in range(1,n):
        if stats[i,4]<d*d*.08:
            continue
        sel = (mask==i)&(abs(X-x)<.22*d)&(abs(Y-y+.21*d)<.15*d)
        ranked.append((sel.sum(),i))
    if not ranked or max(ranked)[0]<.022*d*d:
        return None
    mask = mask==max(ranked)[1]
    edge=(mask*Y).max(0).astype(float)
    valid=edge>0
    if valid.sum()<.45*d:
        return None
    xx=np.arange(l,r)
    smooth = np.interp(xx,xx[valid],edge[valid])
    smooth=cv2.GaussianBlur(smooth[None,:],(0,0),.022*d)[0]
    k=max(2,round(.22*d))
    if len(xx)<=2*k:
        return None
    picks=[]
    for i in range(k,len(xx)-k):
        if abs(xx[i]-x)>.4*d or abs(smooth[i]-y)>.28*d:
            continue
        slope = (smooth[i]-smooth[[i-k,i+k]])/k
        if min(slope)<.05 or max(slope)>2 or slope.sum()<.27:continue
        score= (min(slope)+.4*slope.sum())-.75*abs(xx[i]-x)/d-.85*abs(smooth[i]-y)/d
        picks.append((score,i))
    if not picks:return None
    score,i=max(picks)
    near = abs(xx-xx[i])<.14*d
    gain = np.clip(1.-(smooth[near].max()-smooth[near])/(.015*d),0.,1.)
    apex = np.array([.5*(gain@xx[near]/gain.sum()+xx[i]),smooth[near].max()])
    return apex, min(.94,score*1.7), xx, smooth, valid


def _arc(frame,d):
    """Partial, independently visible arcs. Never carry an occluded side across a hair cut."""
    if frame is None:
        return {}
    (x,y),conf,xx,curve,valid = frame
    out = {}
    for label,sign in [('L',-1),('R',1)]:
        side = np.flatnonzero(xx<x)[::-1] if sign<0 else np.flatnonzero(xx>x)
        pts = np.vstack([[x,y],np.column_stack([xx[side],curve[side]])])
        seg = np.linalg.norm(np.diff(pts,axis=0),axis=1)
        dist = np.r_[0.,seg.cumsum()]
        # Inspect a margin beyond every anchor. Reject abrupt slope changes, missing
        # pixels, neighbouring gloves, steep hair seams or reversed contour tangents.
        grid = np.arange(.0,dist[-1],.045*d)
        if len(grid)<5:
            continue
        sampled = np.stack([np.interp(grid,dist,s) for s in pts.T],axis=1)
        vec = np.diff(sampled,axis=0)
        tangent = np.arctan2(-vec[:,1],sign*vec[:,0])
        kink = abs(np.diff(tangent))
        for i,u in enumerate((.19,.345,.50,.655),1):
            end = int(np.ceil(u/.045))+1
            if (end>len(tangent) or tangent[:end].min()<-.27 or tangent[:end].max()>1.12 or
                    kink[:end-1].max()>.55 or not valid[side[dist[1:]<grid[end]]].all()):
                break
            p = np.array([np.interp(u*d,dist,s) for s in pts.T])
            if p[1]>y+.01*d or y-p[1]>.45*d:
                break
            out[f'jaw_{label}{i}'] = (p,min(conf,.85-.26*u))
    return out


def _jaw_source(A,p,d):
    x,y = np.rint(p).astype(int)
    r = round(.06*d)
    if not r<x<A.shape[1]-r or not 4*r<y<A.shape[0]:
        return None,None
    base = np.median(A[y-3*r:y-r,x-r:x+r],axis=(0,1))
    src = _tip(A,p,d,base)
    if src is None or np.linalg.norm(src[0]-p)>.14*d:
        return None,None
    return src,base


def _jaw_anchors(src,d,scale,M,outline):
    # Project measured reference arcs onto the annotated source ink. Only register
    # the part close enough to that contour to plausibly be the same stroke.
    if len(outline)<3 or src is None:
        return {}
    q = (_xy(M,outline)+.5)*scale-.5
    edge = np.diff(q,axis=0)
    den = np.maximum(1e-9,(edge*edge).sum(1))
    inv = cv2.invertAffineTransform(M)
    anchors = {}
    for k,(pt,conf) in _arc(src,d).items():
        f = np.clip(((pt-q[:-1])*edge).sum(1)/den,0,1)
        nearest = q[:-1]+edge*f[:,None]
        err = np.linalg.norm(nearest-pt,axis=1)
        i = err.argmin()
        if err[i]>.105*d or (nearest[i,0]-src[0][0])*(pt[0]-src[0][0])<=0:
            continue
        orig = _xy(inv,(nearest[i]+.5)/scale-.5)
        anchors[k] = dict(role='face',point=_rounded(orig),weight=round(float(conf),3))
    return anchors


def _lip(A,p,d):
    x,y=np.rint(p).astype(int)
    r=round(.53*d); t=round(.30*d)
    if x-r<0 or y-t<0 or x+r>=A.shape[1] or y+t>=A.shape[0]:
        return None
    gray=cv2.cvtColor(A[y-t:y+t+1,x-r:x+r+1],cv2.COLOR_RGB2GRAY)
    ink=np.uint8(gray<np.percentile(gray,75)-39)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,int(.055*d)),max(2,int(.03*d))))
    _,mask,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(ink,cv2.MORPH_CLOSE,kernel))
    offers=[]
    for i,(l,b,w,h,n) in enumerate(stats[1:],1):
        if not 0<l<l+w<2*r or not 0<b<b+h<2*t:continue
        if not .135*d<w<.67*d or h>.37*d or h>w*.99 or n<.004*d*d:continue
        point=np.array([l+(w-1)*.5+x-r,b+(h-1)*.5+y-t])
        score = np.linalg.norm((point-p)*[1.,1.28])/d+.15*abs(w/d-.34)
        offers.append((score,point,w/d,h/d))
    return min(offers,key=lambda x:x[0]) if offers else None

def _lips(A,B,p,shift,d):
    a=_lip(A,p,d)
    if not a or a[0]>.15:
        return None,0
    b=_lip(B,a[1]+shift,d)
    if not b or b[0]>.25 or not .51<b[2]/a[2]<1.61:
        return None,0
    conf=max(.34,.94-1.2*b[0]-1.5*abs(b[2]-a[2])-abs(b[3]-a[3]))
    return b[1]-a[1],conf



def _highlight(A,point,d,threshold,expected):
    x,y = np.rint(point).astype(int)
    r = round(.43*d)
    l,t = max(0,x-r),max(0,y-r)
    if x+r<0 or y+r<0:
        return None
    crop = A[t:y+r+1,l:x+r+1]
    if crop.size==0:
        return None
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    n,_,stats,centers = cv2.connectedComponentsWithStats(np.uint8(gray>threshold))
    choices = []
    for (i,j,w,h,mass),c in zip(stats[1:],centers[1:]):
        if not .004*d*d<mass<.048*d*d or not .32<h/w<3.8 or max(w,h)>.3*d:
            continue
        if not 0<i<i+w<crop.shape[1] or not 0<j<j+h<crop.shape[0]:
            continue
        offset = c+[l,t]-point
        r = np.linalg.norm(offset)/d
        ratio = mass/expected if expected else 1.
        if .27<=ratio<=2.6:
            choices.append((r+.095*abs(np.log(ratio)),offset,mass))
    if not choices:return None
    best=min(choices,key=lambda a:a[0])
    if sum(int(s[0]-best[0]<.12) for s in choices)>1:
        return None
    return best


def _bright_nose(A,B,p,prior,d):
    x,y = np.rint(p).astype(int)
    r = round(.145*d)
    if x<r or y<r or x+r>=A.shape[1] or y+r>=A.shape[0]:
        return None,0
    lum = cv2.cvtColor(A[y-r:y+r+1,x-r:x+r+1],cv2.COLOR_RGB2GRAY)
    q1,q3 = np.percentile(lum,[30,79])
    if q3-q1<24.:
        return None,0
    level = q3-.18*(q3-q1)
    neutral = _highlight(A,p,d,level,None)
    if not neutral or neutral[0]>.105:
        return None,0
    target = _highlight(B,p+neutral[1]+prior,d,level,neutral[2])
    if not target or target[0]>.36:
        return None,0
    return prior+target[1],.83-1.24*target[0]



def _anchor(A, B, p, prior, d):
    """Fallback for asymmetric ornaments compressed or tilted near the temple."""
    x,y = np.rint(p).astype(int)
    h = round(.27*d)
    if x-h<0 or y-h<0 or x+h>=A.shape[1] or y+h>=A.shape[0]:
        return np.zeros(2),0.
    src = A[y-h:y+h+1,x-h:x+h+1]
    if src.std(axis=(0,1)).max()<17.:
        return np.zeros(2),0.
    # Test independent rotations of the local ornament only.
    seen = []
    for angle in (-24,0,24):
        rotation = cv2.getRotationMatrix2D((h,h),angle,1.)
        rot = cv2.warpAffine(src,rotation,(2*h+1,2*h+1))
        point = np.array([h,h])
        offset = np.array([x,y])-point
        for sx in (.6,1.):
            scale = cv2.resize(rot,None,fx=sx,fy=1)
            origin = point*[sx,1.]
            delta,score = _match(scale,B,origin,offset+prior+point-origin,.8*d,[.15*d*sx,.18*d])
            if score>.39:
                seen.append((score,delta-offset-point+origin))
    if not seen:return np.zeros(2),0.
    seen.sort(reverse=True,key=lambda z:z[0])
    score,u=seen[0]
    if any(np.linalg.norm(u-v)>.17*d and c>score-.12 for c,v in seen[1:]):
        return np.zeros(2),0.
    return u,min(.75,score*.8)

def _track(A,B,P,d,xy,move,anchors,skin,jaw):
    measurements = {}
    def attempt(k,prior,window,size,kind='detail'):
        shift,score = _match(A,B,P[k],prior+move,window*d,np.array(size)*d,kind)
        measurements[k] = [shift-move,score]

    # Pose affects only the broad search centre. Never copy it to a measured displacement.
    prior = np.array([.445,-.325])*xy*d
    eyes = _eye_keys(P)
    for k in eyes:
        attempt(k,prior,.72,(.19,.158),'eye')
    if 'mouth' in P:
        attempt('mouth',prior,.75,(.25,.145),'mouth')
    def common(fallback):
        candidates = [shift for shift,c in measurements.values() if c>=.35]
        return np.median(candidates,axis=0) if candidates else fallback
    median = common(prior)
    for k in list(measurements):
        delta,conf = measurements[k]
        if np.linalg.norm(delta-median)>.38*d or conf<.32:
            kind,size = ('mouth',(.22,.115)) if k=='mouth' else ('eye',(.146,.14))
            attempt(k,median,.32,size,kind)
    center = common(prior)
    for k in measurements:
        delta,conf = measurements[k]
        measurements[k][1] *= float(np.clip((.52-np.linalg.norm(delta-center)/d)/.22,0.,1.))
    for k in eyes:
        if k.startswith('iris'):
            guided = measurements[k][0] if measurements[k][1]>.29 else center
            delta,score = _color_eye(A,B,P[k],move+guided,d)
            if score>.33:
                measurements[k] = [delta-move,score]
    center = common(prior)
    # Reject a pair that collapsed onto the same eye or jumped onto a distant ornament.
    if min(measurements[k][1] for k in eyes)>.33:
        shifts = np.array([measurements[k][0] for k in eyes])
        span = P[eyes[1]]-P[eyes[0]]+shifts[1]-shifts[0]
        if span[0]<.48*d or not .61*d<np.linalg.norm(span)<1.45*d:
            for k in eyes:
                measurements[k][1] = 0.
            center = common(prior)
    if 'mouth' in P:
        delta,score = _lips(A,B,P['mouth'],move+center*[.945,.868],d)
        if score>.33:
            measurements['mouth'] = [delta-move,score]
    if 'nose' in P:
        attempt('nose',center*1.14,.325,(.105,.119))
        if measurements['nose'][1]<.33:
            attempt('nose',center*[1.52,1.16],.48,(.118,.15),'eye')
        delta,score = _bright_nose(A,B,P['nose'],move+center*[1.54,1.14],d)
        if score>.33 and measurements['nose'][1]<.38:
            measurements['nose'] = [delta-move,score]
    if 'chin' in P:
        src,base = skin
        target = _tip(B,src[0]+move+center*[.79,.50],d,base) if src is not None else None
        measurements['chin'] = [np.zeros(2),0.]
        for k in jaw:
            measurements[k] = [np.zeros(2),0.]
        if target is not None:
            measurements['chin'] = [target[0]-src[0]-move,min(src[1],target[1])]
            if jaw:
                arc0,arc1 = _arc(src,d),_arc(target,d)
                for k in jaw:
                    if k in arc1:
                        measurements[k] = [arc1[k][0]-arc0[k][0]-move,arc1[k][1]]
    for side,iris in zip('LR',eyes):
        eye = 'eye'+side
        if eye+'0' not in P or measurements[iris][1]<.35:
            continue
        for i in range(2):
            k = eye+str(i)
            attempt(k,measurements[iris][0],.27,(.146,.13))
            # Under a moving fringe the inner eyelash may match a streak of hair.
            drift = (measurements[k][0]-measurements[iris][0])/d
            plausibility = np.clip((.225-np.linalg.norm(drift*[1.,1.44]))/.15,0.,1.)
            measurements[k][1] *= float(plausibility)
    for k,v in anchors.items():
        if k in jaw:
            continue
        f = {'back':-.27,'tail':-.69,'scalp':.33,'earL':.32,'earR':.32}.get(v['role'],.9)
        attempt(k,center*f,.84,(.19,.17))
        if measurements[k][1]<.33:
            attempt(k,center*f,.85,(.32,.26),'eye')
        if measurements[k][1]<.33:
            delta,score = _anchor(A,B,P[k],move+center*f,d)
            if score>.33:
                measurements[k] = [delta-move,score]
    return measurements

def _rounded(p):
    return np.round(p,4).tolist()


def _result(raw,obs,anchors,inv,row,reliability):
    out = dict(x=float(row['x']),y=float(row['y']),weight=round(reliability*float(row.get('weight',1)),4),
               marks={},confidence={})
    out['id'] = str(row.get('id',row.get('frame',row.get('file'))))
    if row.get('holdout'):
        out['holdout'] = True
    missing = []
    for k in [*_eye_keys(raw),'nose','mouth','chin',*anchors]:
        if k not in raw:
            continue
        delta,score = obs[k]
        if score < (.435 if k in anchors else .33):
            missing.append(k)
            continue
        p = raw[k]+inv@delta
        if k in anchors:
            out.setdefault('anchors',{})[k] = _rounded(p)
        else:
            out['marks'][k] = [_rounded(p)]
        out['confidence'][k] = round(score,3)
    for s in 'LR':
        eye = 'eye'+s
        if eye+'0' not in raw:
            continue
        names = [eye+'0',eye+'1']
        score = min(obs.get(k,(None,0))[1] for k in names)
        if score>=.44:
            pts = np.array([raw[k]+inv@obs[k][0] for k in names])
            width = (pts[1,0]-pts[0,0])/(raw[names[1]][0]-raw[names[0]][0]+1e-7)
            if .51 < width < 1.45:
                out['marks']['corners'+s] = _rounded(pts)
                out['confidence']['corners'+s] = round(score,3)
                continue
        missing.append(eye+'-corners')
    return out,missing



def _review(t, raw, M, span):
    """Flag weak or reversed evidence without inventing stronger displacements."""
    offsets = []
    for key in (*_eye_keys(raw),'nose','mouth'):
        if key in t['marks']:
            offsets.append((np.array(t['marks'][key][0])-raw[key]) @ M[:,:2].T)
    if len(offsets)<2:
        return '可见五官不足两项，检查遮挡和中心配准'
    expected = np.array([t['x'],-t['y']])
    travel = np.median(offsets,axis=0)/span
    if travel@expected < -.07*np.linalg.norm(expected):
        return '多数五官位移与姿态方向相反，请核对画面左右、Y 轴和帧号'
    if np.linalg.norm(travel)<.04*np.linalg.norm(expected):
        return '五官位移很小，请复核是否重复帧或仅有歪头'
    return None


def _tile(pic, points, missing, title, rect=None, size=380):
    from PIL import Image, ImageDraw
    tile = Image.new('RGB',(size,size+30),'#1e2836')
    im = Image.fromarray(_image(pic))
    sf = size/max(im.size)
    im = im.resize((round(im.width*sf),round(im.height*sf)),Image.Resampling.LANCZOS)
    top = 22+(size-im.height)//2
    left = (size-im.width)//2
    tile.paste(im,(left,top))
    draw = ImageDraw.Draw(tile)
    draw.text((5,4),title+('   check '+str(len(missing)) if missing else ''),fill='#ffd488' if missing else '#e0f8ff')
    if rect is not None:
        draw.rectangle((np.array(rect)*sf+[left,top]*2).tolist(),outline='#6be9fa')
    for k,values in points.items():
        for x,y in np.asarray(values).reshape(-1,2)*sf+[left,top]:
            if not left<=x<left+im.width or not top<=y<top+im.height:
                continue
            color = ('#83fff0' if k.startswith(('eye','iris','corners')) else '#ff97c0' if k in marks.LABELS else '#ffe68d')
            draw.ellipse((x-3,y-3,x+3,y+3),fill=color,outline='#14253c',width=1)
    return tile


def _measure(ns):
    from PIL import Image
    source = ns.source.resolve(strict=True)
    if ns.out.exists() or ns.out.is_symlink():
        raise FileExistsError('输出需要新目录 '+str(ns.out))
    pic,m,info = marks.validate(marks.read(ns.marks),for_build=True)
    rows, pics, idx = _load(source,ns.poses)
    raw = _landmarks(m)
    eyes = np.stack([raw[k] for k in _eye_keys(raw)])
    anchors = marks.read(ns.anchors) if ns.anchors else {}
    if not isinstance(anchors,dict):
        raise ValueError('请传锚点字典或带 anchors 的 plan 文件')
    if anchors:
        from .observations import load
        data=anchors.get('anchors',{} if 'format' in anchors else anchors)
        anchors = load(dict(anchors=data),ns.anchors.parent,tracking=True)[1]
    if raw.keys() & anchors.keys():
        raise ValueError('请勿用 eyeL0 等内部眼角名作为锚点名')
    raw.update({k:np.asarray(v['point'],float) for k,v in anchors.items()})
    neutral = _image(pics[idx])
    M, quality = _register(pic,neutral,eyes,ns.to_source)
    H,W = neutral.shape[:2]
    L,R = _xy(M,eyes)
    span = float(np.linalg.norm(R-L))
    if (span < 16 or R[0]<=L[0] or min(L[0],L[1],R[1])<0 or R[0]>=W or max(L[1],R[1])>=H):
        raise ValueError('映射后的双眼太小、越界或左右颠倒，请复核中心和 --to-source')
    if ns.stable_box:
        rect = np.asarray(ns.stable_box,float)
        x,y,r,b = rect
        if not (0<=x<r<=W and 0<=y<b<=H):
            raise ValueError('--stable-box 须为参考中心图内的左上右下像素')
    else:
        chin = _xy(M,raw['chin'])[1] if 'chin' in raw else .5*(L[1]+R[1])+1.17*span
        rect = np.array([0,min(H,max(0.,chin+.19*span)),W,H])
    # Keep matching cost bounded independently of image resolution.
    scale = min(90/span,2.,1850/max(H,W))
    d = span*scale
    if d<20:
        raise ValueError('参考图脸部占比太小，请按统一画幅先裁成头肩特写')
    def prepare(im):
        # 3x3 tiles split from a non-multiple of three may differ by a pixel.
        data = cv2.copyMakeBorder(im[:H,:W],0,max(0,H-len(im)),0,max(0,W-im.shape[1]),cv2.BORDER_REPLICATE)
        return cv2.resize(data,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    A = prepare(neutral)
    gray = cv2.cvtColor(A,cv2.COLOR_RGB2GRAY)
    P = {k:(_xy(M,p)+.5)*scale-.5 for k,p in raw.items()}
    skin = _jaw_source(A,P['chin'],d) if 'chin' in P else (None,None)
    jaw = _jaw_anchors(skin[0],d,scale,M,m['outline']) if ns.jaw and m.get('outline') else {}
    if anchors.keys() & jaw.keys():
        raise ValueError('--jaw 的 jaw_L1 等锚点名与现有锚点重复，请更换原名')
    anchors.update(jaw)
    raw.update({k:np.asarray(v['point'],float) for k,v in jaw.items()})
    inv = np.linalg.inv(M[:,:2])/scale
    targets,tiles = [],[]
    manifest = dict(source=source.name,center=idx,sourceToCenter=_rounded(M),
                    to_source=np.round(cv2.invertAffineTransform(M),7).ravel().tolist(),
                    registration=quality,spanPx=round(span,2),stableBox=_rounded(rect),
                    warnings=info['notes'][:],frames=[])
    import hashlib
    manifest['marksSha256']=hashlib.sha256(ns.marks.read_bytes()).hexdigest()
    h=hashlib.sha256()
    for pic0 in pics:
        h.update(str(pic0.size).encode()+pic0.convert('RGBA').tobytes())
    manifest['sourceSha256']=h.hexdigest()
    if ns.jaw and not jaw:
        manifest['warnings'].append('无法从参考中心识别可见下颌短弧，请核对下巴、原画轮廓与头发遮挡')
    if quality.get('inliers',30)<12:
        manifest['warnings'].append('中心配准特征较少，复核中心叠点或指定 --to-source')
    # Marks and optional extra landmarks are expressed in original screenshot units.
    for i,(row,im) in enumerate(zip(rows,pics)):
        xy = np.array([row['x'],row['y']],float)
        label = 'F'+str(row['frame']) if 'frame' in row else ('#'+str(i+1) if ns.poses else 'P'+str(round(5+xy[0]+3*xy[1])))
        title = f'{label}   ({xy[0]:+.2f}, {xy[1]:+.2f})'
        meta = dict(view=row)
        manifest['frames'].append(meta)
        if i==idx:
            tiles.append(_tile(im,{k:_xy(M,p) for k,p in raw.items()},[],title+'   CENTER',rect))
            continue
        B = prepare(_image(im))
        drift,n = _camera(gray,cv2.cvtColor(B,cv2.COLOR_RGB2GRAY),rect*scale,d)
        if n==0:
            manifest['warnings'].append(f'{title} 缺稳定肩衣特征，未扣镜头位移，复核 --stable-box')
        obs = _track(A,B,P,d,xy,drift,anchors,skin,jaw)
        target,missing = _result(raw,obs,anchors,inv,row,.93 if n else .60)
        meta.update(driftPx=_rounded(drift/scale),stationaryInliers=n,review=missing,
                    confidence=target['confidence'])
        if target['marks'] or target.get('anchors'):
            reason = _review(target,raw,M,span)
            if reason:
                manifest['warnings'].append(f'{title} {reason}')
                title += '  CHECK'
            meta['targetIndex'] = len(targets)
            targets.append(target)
        else:
            manifest['warnings'].append(f'{title} 无可信特征，已排除整帧')
        positions = {k:_xy(M,v)+drift/scale for k,v in {**target['marks'],**target.get('anchors',{})}.items()}
        tiles.append(_tile(im,positions,missing,title+('   HOLD' if row.get('holdout') else '')+('  NO CAM' if not n else '')))
    cols = 3 if len(tiles)<=9 else 4
    w,h = tiles[0].size
    sheet = Image.new('RGB',(cols*w,((len(tiles)+cols-1)//cols)*h),'#1e2836')
    for i,tile in enumerate(tiles):
        sheet.paste(tile,(i%cols*w,i//cols*h))
    ns.out.mkdir(parents=True,exist_ok=False)
    from .comparison import register_frames
    register_frames(ns.out,manifest,pics,pic.size)
    marks.save_image(sheet,ns.out/'overlay.png')
    marks.write(ns.out/'targets.json',targets,pretty=True)
    if ns.jaw or ns.anchors:
        marks.write(ns.out/'anchors.json',anchors,pretty=True)
        print('将 plan.anchors 指向',ns.out/'anchors.json')
    marks.write(ns.out/'tracking.json',manifest,pretty=True)
    print('中心配准',quality,'| 有效及留验帧',len(targets),'/',len(rows)-1)
    print('复核',ns.out/'overlay.png','| 测量',ns.out/'targets.json')
    print('逐格核对叠点。低置信组已略去，见 tracking.json 的 review。脸线、遮挡和未测部件需另行核对。')
    for warning in manifest['warnings']:
        print('·',warning)
    return 0 if any(t['weight'] and not t.get('holdout') for t in targets) else 2


def run(ns):
    global cv2,np
    import numpy as np
    try:
        import cv2
    except ImportError as exc:
        raise ValueError('自动参考跟踪需要 opencv-python，也可使用人工量取的 targets') from exc
    try:
        return _measure(ns)
    except cv2.error as exc:
        raise ValueError('参考图跟踪失败，请核对图像和配准范围。'+str(exc)) from exc

