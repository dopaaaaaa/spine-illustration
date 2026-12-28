#!/usr/bin/env python3
"""Run a local intervention, check an untouched re-import as control, and make a masked packet."""
import argparse
from pathlib import Path

from PIL import Image

import review
import spine_probe as sp
from mesh_space import Pose, interval, at


def protected(control, candidate, labels):
    logs=[]
    for label in labels:
        group,key=label.split(".",1)
        sp.require(group in ("guard","isolate","context"),"保护项写作 group.label")
        paths=[p/sp.read(p/"frames.json")[group][key] for p in (control,candidate)]
        with Image.open(paths[0]) as a, Image.open(paths[1]) as b:
            equal=a.size==b.size and a.convert("RGBA").tobytes()==b.convert("RGBA").tobytes()
        logs.append({"label":label,"identical_rgba":equal})
        sp.require(equal,"保护帧发生变化。先对照分层和回读数据核实原因 "+label)
    return logs


def audit(control, candidate, labels):
    control,candidate=map(Path,(control,candidate))
    a,b=(sp.read(folder/"audit.json") for folder in (control,candidate))
    sp.require(a.get("control") and not b.get("control") and not b.get("diagnostic_only"),"需要空导入对照和实际试改")
    sp.require(a["source_sha256"]==b["source_sha256"] and a["config"]==b["config"],"输入工程或视图配置不符")
    for doc,folder in ((a,control),(b,candidate)):
        sp.require(sp.digest(folder/"trial.spine")==doc["project_sha256"],"试验工程已改变")
    config=b["config"]
    name=config["skeleton"]
    before,after=[sp.read(folder/"readback"/(name+".json")) for folder in (control,candidate)]
    for section in ("bones","slots","skins","constraints","events"):
        sp.require(before.get(section)==after.get(section),f"未经计划的结构变化 {section}")
    patch=b["edit"]
    anim,frame=patch["animation"],patch["frame"]
    fps=config.get("fps",30)
    paths=[]
    checks=[]
    seen=set()
    for change in patch["changes"]:
        if "bone" in change:
            bone=change["bone"]
            group=after["animations"][anim]["bones"][bone]
            for axis,d in zip("xy",change["delta"]):
                if d:
                    channel="translate" if "translate" in group else "translate"+axis
                    path=("bones",bone,channel)
                    if path not in seen:
                        paths.append(path)
                        seen.add(path)
        else:
            slot=change["slot"]
            skin=change.get("skin","default")
            pose=Pose(after,anim,frame,fps,skin)
            att=change.get("attachment") or pose.slots[slot].get("attachment") or slot
            path=("attachments",skin,slot,att,"deform")
            if path not in seen:
                paths.append(path)
                seen.add(path)
                check={"slot":slot}
                end=pose.mesh(slot,att)
                old=Pose(before,anim,frame,fps,skin).mesh(slot,att)
                check["old_to_trial"]=interval(old.points,end.points,end.tri)
                if "neutral" in patch:
                    start=Pose(after,anim,patch["neutral"],fps,skin).mesh(slot,att)
                    check["neutral_to_trial"]=interval(start.points,end.points,end.tri)
                for k in ("old_to_trial","neutral_to_trial"):
                    if k in check:
                        sp.require(not check[k]["crossings"] and not check[k]["degenerate_at_start"],
                                   f"{slot} 出现退化或翻面，请核对变形区域")
                checks.append(check)
    def pick(sk,path):
        value=sk["animations"][anim]
        for part in path:
            value=value[part]
        return at(value,frame,fps)
    for path in paths:
        akey,bkey=pick(before,path),pick(after,path)
        sp.require(akey!=bkey,"预定键未发生变化 "+"/".join(path))
        for key in ("time","curve"):
            sp.require(akey.get(key)==bkey.get(key),"时间或曲线发生意外变化")
        if path[0]=="bones":
            chan=path[-1]
            axes="xy" if chan=="translate" else chan[-1]
            for axis in axes:
                expected=sum(c["delta"]["xy".index(axis)] for c in patch["changes"] if c.get("bone")==path[1])
                field=axis if chan=="translate" else "value"
                actual=bkey.get(field,0)-akey.get(field,0)
                sp.require(abs(actual-expected)<.002,"回读位移与修改量不符")
        akey.clear()
        bkey.clear()
    sp.require(before["animations"]==after["animations"],"非目标键或其他动画发生变化")
    return {"changed_keys":paths,"frame":frame,"geometry":checks,
            "protected":protected(control,candidate,labels),
            "limit":"只检查指定键、保护帧与简单网格线性区间。必须另看真实驱动、眼神、穿插、轮廓和邻帧。"}


def run(root, edit, out, protect, official=None, control=None, portable=False):
    state=review.open_state(root,"pair")
    folder=root/"private"/state["current"]
    record=review.read(folder/"record.json")
    manifest=Path(record["input"])
    log=sp.read(manifest.parent/"audit.json")
    src=Path(log["project"])
    sp.require(sp.digest(src)==log["project_sha256"],"母版已变化。请重新取样")
    live,_=review.collect(manifest)
    sp.require(live["fingerprint"]==record["fingerprint"] and live["groups"]==record["groups"]
               and live["view"]==record["view"],"母版图像或顺序已变化")
    sp.require(not sp.read(edit).get("hide") and not sp.read(edit).get("control"),"只允许局部试改方案")
    out.mkdir(parents=True,exist_ok=False)
    recipe=out/"config.json"
    sp.write(recipe,log["config"])
    if control is None:
        control=out/"control"
        null=out/"control.json"
        sp.write(null,{"control":True})
        sp.execute(src,recipe,control,official,null,portable)
    candidate=out/"candidate"
    sp.execute(src,recipe,candidate,official,edit,portable)
    result=audit(control,candidate,protect)
    issue=sp.read(review.trial_dir(root,state["round"])/"issue.json")
    def focal(p):
        pic=review.plates.rgb(p/sp.read(p/"frames.json")["peak"])
        return pic.crop(review.plates.box(pic,issue["crop"]))
    old,new=focal(control),focal(candidate)
    from PIL import ImageChops
    spread=max(hi for _,hi in ImageChops.difference(old,new).getextrema())
    sp.require(spread>1,"对照重导入后目标框没有超出 1 色阶的变化。先检查键、槽和控制路径")
    sp.write(out/"technical.json",result)
    review.pair(root,candidate/"frames.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("root","edit","out"):
        p.add_argument(label,type=Path)
    p.add_argument("--official",type=Path)
    p.add_argument("--control",type=Path,help="可复用同一输入和同配置的空导入文件夹")
    p.add_argument("--portable",action="store_true")
    p.add_argument("--protect",nargs="+",required=True,help="应与空导入相同的样本，如 guard.SETUP context.F00")
    try:
        run(**vars(p.parse_args()))
    except (OSError,ValueError,KeyError,StopIteration,RuntimeError,IndexError,TypeError) as e:
        p.exit(2, f"保留母版，先核实 {e}\n")
