"""Spine 4.3 edit-pose helper for simple translation timelines and fixed setup scales.
It does not simulate a slider, constraints, dynamic draw order or clipping.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def at(keys, frame, fps):
    found=[k for k in keys if abs(k.get("time",0)*fps-frame)<.001]
    check(len(found)==1,f"第 {frame} 帧缺少唯一的现有键。核对动画、帧率和编辑帧")
    return found[0]


class Pose:
    def __init__(self, data, animation, frame, fps=30, skin="default"):
        self.anim=data["animations"][animation]
        self.frame,self.fps=frame,fps
        self.bones=data["bones"]
        self.index={b["name"]:i for i,b in enumerate(self.bones)}
        self.slots={s["name"]:s for s in data["slots"]}
        self.skin=next(s["attachments"] for s in data["skins"] if s["name"]==skin)
        self.deforms=self.anim.get("attachments",{}).get(skin,{})
        check(all(c.get("type")=="slider" for c in data.get("constraints",[])),
              "工程含其他约束。请用工程自己的世界空间求值器")
        self.cache={}

    def basis(self,i):
        if i in self.cache:
            return self.cache[i]
        b=self.bones[i]
        t=self.anim.get("bones",{}).get(b["name"],{})
        check(not set(t).difference(("translate","translatex","translatey")) and
              not any(b.get(a,0) for a in ("rotation","shearX","shearY")) and
              b.get("inherit","normal")=="normal" and b.get("transform","normal")=="normal",
              f"{b['name']} 含旋转、切变或特殊继承。请用工程自己的世界空间换算")
        px,py,sx,sy=self.basis(self.index[b["parent"]]) if b.get("parent") else (0,0,1,1)
        xy=[b.get("x",0),b.get("y",0)]
        for axis,name in enumerate("xy"):
            if "translate" in t:
                xy[axis]+=at(t["translate"],self.frame,self.fps).get(name,0)
            elif "translate"+name in t:
                xy[axis]+=at(t["translate"+name],self.frame,self.fps).get("value",0)
        result=(px+xy[0]*sx,py+xy[1]*sy,sx*b.get("scaleX",1),sy*b.get("scaleY",1))
        check(min(abs(result[2]),abs(result[3]))>1e-7,"零缩放无法反解")
        self.cache[i]=result
        return result

    def mesh(self,slot,att=None):
        return Net(self,slot,att or self.slots[slot].get("attachment",slot))


class Net:
    def __init__(self, pose, slot, att):
        self.m=pose.skin[slot][att]
        check(self.m.get("type")=="mesh" and "sequence" not in self.m,
              "只支持原生 mesh。链接网格、裁剪和序列需单独检查")
        self.uv=list(zip(*[iter(self.m["uvs"])]*2))
        self.tri=list(zip(*[iter(self.m["triangles"])]*3))
        vertices=self.m["vertices"]
        self.refs=[]
        if len(vertices)==len(self.uv)*2:
            base=pose.index[pose.slots[slot]["bone"]]
            self.refs=[[(pose.basis(base),x,y,1.)] for x,y in zip(*[iter(vertices)]*2)]
        else:
            idx=0
            for _ in self.uv:
                n=int(vertices[idx])
                check(n>0 and n==vertices[idx],"权重格式异常")
                idx+=1
                refs=[]
                for _ in range(n):
                    b,x,y,w=vertices[idx:idx+4]
                    refs.append((pose.basis(int(b)),x,y,w))
                    idx+=4
                check(abs(sum(r[-1] for r in refs)-1)<.003,"权重和异常")
                self.refs.append(refs)
            check(idx==len(vertices),"权重长度不符")
        channel=pose.deforms.get(slot,{}).get(att,{}).get("deform")
        self.key=at(channel,pose.frame,pose.fps) if channel else None
        pos=channel.index(self.key) if channel else 0
        self.prev=channel[pos-1] if pos else {}
        packed=(self.key or {}).get("vertices",[])
        start=(self.key or {}).get("offset",0)
        self.arr=[0.]*(2*sum(len(refs) for refs in self.refs))
        check(0<=start<=len(self.arr)-len(packed),"变形偏移超出范围")
        self.arr[start:start+len(packed)]=packed
        self.points=self.positions()

    def positions(self):
        out=[]
        pos=0
        for refs in self.refs:
            x=y=0.
            for (bx,by,sx,sy),u,v,w in refs:
                x+=(bx+(u+self.arr[pos])*sx)*w
                y+=(by+(v+self.arr[pos+1])*sy)*w
                pos+=2
            out.append((x,y))
        return out

    def move(self, change, box):
        check(self.key is not None,"没有可编辑的现有形变键")
        check(not any(isinstance(k.get("curve"),list) for k in (self.key,self.prev)),"暂不改带手柄的形变曲线")
        check(("uv" in change)!=("region" in change),"请选择 uv 或 region 定义影响区")
        cx,cy,rx,ry=change.get("region",change.get("uv"))
        dx,dy=change["delta"]
        check(all(math.isfinite(v) for v in (cx,cy,rx,ry,dx,dy)) and rx>0 and ry>0 and (dx or dy),
              "请给出有限值、正半径和非零位移")
        coords=self.uv
        if "region" in change:
            l,t,r,b=box
            coords=[((x-l)/(r-l),(t-y)/(t-b)) for x,y in self.points]
        count=pos=0
        for refs,(u,v) in zip(self.refs,coords):
            w=max(0,1-math.hypot((u-cx)/rx,(v-cy)/ry))
            w=w*w*(3-2*w)
            count+=w>0
            for (_,_,sx,sy),*rest in refs:
                self.arr[pos]+=dx*w/sx
                self.arr[pos+1]+=dy*w/sy
                pos+=2
        check(count,"所选部位没有顶点，先确认槽和影响区")
        nxt=self.positions()
        stats=interval(self.points,nxt,self.tri)
        check(stats["crossings"]==0,f"改动过程会使 {stats['crossings']} 个三角形翻面，请减小局部剪切")
        self.key.pop("offset",None)
        self.key["vertices"]=[round(v,6) for v in self.arr]
        return count


def cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1])


def interval(start,end,tri):
    """Exact minimum signed area ratio during linear interpolation of world vertices."""
    result={"triangles":len(tri),"degenerate_at_start":0,"crossings":0,"minimum":1.}
    mid=[((a[0]+b[0])*.5,(a[1]+b[1])*.5) for a,b in zip(start,end)]
    for i,j,k in tri:
        area=lambda pts: cross(pts[i],pts[j],pts[k])
        a=area(start)
        if abs(a)<1e-5:
            result["degenerate_at_start"]+=1
            continue
        m,e=area(mid)/a,area(end)/a
        q=2*(e+1-2*m)
        b=e-1-q
        low=min(1.,e)
        if q>1e-8 and 0< -b < 2*q:
            low=min(low,1.-b*b/(4*q))
        result["minimum"]=min(low,result["minimum"])
        result["crossings"]+=low<=1e-6
    return result


def lookup(net,point):
    for i,j,k in reversed(net.tri):
        a,b,c=net.points[i],net.points[j],net.points[k]
        denom=cross(a,b,c)
        if abs(denom)<1e-5:
            continue
        wa,wb=cross(point,b,c)/denom,cross(point,c,a)/denom
        wc=1-wa-wb
        if min(wa,wb,wc)>=-1e-7:
            return tuple(wa*net.uv[i][d]+wb*net.uv[j][d]+wc*net.uv[k][d] for d in (0,1))
    return None

def locate(data,images,config,animation,frame,points):
    pose=Pose(data,animation,frame,config.get("fps",30))
    left,top,right,bottom=config["box"]
    points=[(left+x*(right-left),top-y*(top-bottom)) for x,y in points]
    hits=[[] for _ in points]
    rejected=[]
    for name,s in pose.slots.items():
        a=s.get("attachment")
        if not a or pose.skin.get(name,{}).get(a,{}).get("type")!="mesh":
            continue
        try:
            net=pose.mesh(name,a)
        except (ValueError,KeyError) as err:
            rejected.append((name,str(err)))
            continue
        tex=Path(images)/(net.m.get("path",a)+".png")
        if not tex.is_file():
            rejected.append((name,"无贴图"))
            continue
        alpha=None
        xvals,yvals=zip(*net.points)
        xmin,xmax,ymin,ymax=min(xvals),max(xvals),min(yvals),max(yvals)
        for j,point in enumerate(points):
            if not (xmin<=point[0]<=xmax and ymin<=point[1]<=ymax):
                continue
            uv=lookup(net,point)
            if uv is None:
                continue
            if alpha is None:
                with Image.open(tex) as img:
                    alpha=img.convert("RGBA").getchannel("A")
            idx=tuple(max(0,min(int(n*t),n-1)) for t,n in zip(uv,alpha.size))
            if alpha.getpixel(idx)>26:
                hits[j].append((name,[round(c,3) for c in uv]))
    return {"approximate_only":True,"back_to_front":hits,"unsupported":rejected}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("skeleton_json","images","config","animation"):
        cli.add_argument(key)
    cli.add_argument("frame",type=int)
    cli.add_argument("xy",nargs="+",help="x,y normalized image coordinates")
    a=cli.parse_args()
    read=lambda p:json.loads(Path(p).read_text(encoding="utf-8-sig"))
    coords=[tuple(map(float,s.split(","))) for s in a.xy]
    result=locate(read(a.skeleton_json),a.images,read(a.config),a.animation,a.frame,coords)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
