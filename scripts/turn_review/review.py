#!/usr/bin/env python3
"""Art review workflow. No model calls, aesthetic scores, or edits to the input files."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import plates

RNG = random.SystemRandom()
GROUPS = ("context", "isolate", "guard")
CHOICES = ("L", "R", "=", "both_bad", "?")


def need(test, why):
    if not test:
        raise ValueError(why)


def fields(data, *keys):
    need(isinstance(data,dict), "需要 JSON 对象")
    for k in keys:
        s = data.get(k)
        need(isinstance(s,str) and s.strip() not in ("", "-", "TODO", "...", "同上"),
             f"请按实际画面补充 {k}")


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p,data):
    with Path(p).open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def trial_dir(root, n):
    return root/f"round-{n:02d}"


def open_state(root, stage=None):
    state = read(root/"state.json")
    for rel,sha in state["sealed"].items():
        need(digest(root/rel)==sha, f"已封存内容改变。请重新开始评审 {rel}")
    if stage:
        need(state["next"] == stage, f"当前步骤为 {state['next']}，不能执行 {stage}")
    return state


def advance(root,state,next_step, *paths):
    for p in paths:
        for f in (p.rglob("*") if p.is_dir() else [p]):
            if f.is_file():
                state["sealed"][f.relative_to(root).as_posix()] = digest(f)
    state["next"] = next_step
    temp = root/".state-next"
    write(temp,state)
    temp.replace(root/"state.json")
    print(f"下一步  {next_step}")


def start(root,original,forecast,pose,reference=None,hint=None,cell=None,limit=3):
    pred = read(forecast)
    fields(pred,"origin","uncertain")
    obs = pred.get("observations",[])
    need(isinstance(obs,list) and len(obs)>=2,"先独立写下两条可被画面推翻的判断")
    for row in obs:
        fields(row,"part","expect","disprove")
    need(len(set(r["part"].strip() for r in obs))>=2,"预判需包含两种关系")
    need(1<=limit<=12 and pose.strip(),"指定目标方向和试改轮数")
    source = plates.rgb(original)
    guide = plates.rgb(reference) if reference else None
    other = plates.rgb(hint) if hint else None
    if cell is not None:
        need(guide is not None and 1<=cell<=9,"--cell 需配合无边距九宫格参考，按九轴编辑帧号，左上为 7")
        w,h = guide.size
        from survey import LAYOUT
        y,x = divmod(LAYOUT.index(cell),3)
        guide = guide.crop((round(x*w/3),round(y*h/3),round((x+1)*w/3),round((y+1)*h/3)))
    root.mkdir(parents=True,exist_ok=False)
    prior=root/"prior"
    prior.mkdir()
    for name,im in (("original",source),("reference",guide),("hint",other)):
        if im:
            im.save(prior/(name+".png"))
    write(prior/"forecast.json",dict(pose=pose,mode="target" if guide else "hypothesis", prediction=pred))
    plates.source_board(prior,source,guide,other)
    advance(root,{"sealed":{}, "round":1,"limit":limit,"history":[],"seen":[],"target":bool(guide)},"inspect",prior)


def sources(root):
    p=root/"prior"
    return p/"original.png", (p/"reference.png" if (p/"reference.png").is_file() else None)


def collect(manifest):
    manifest = Path(manifest).resolve(strict=True)
    raw = read(manifest) if manifest.suffix.lower()==".json" else {"peak":manifest.name}
    need(not raw.get("diagnostic_only"),"临时关槽版本只供诊断，不能当候选")
    fields(raw,"peak")
    entries = {"peak":{"peak":raw["peak"]}}
    for group in GROUPS:
        cells = raw.get(group,{})
        need(isinstance(cells,dict) and len(cells)<=12,"每组限 12 个已挑选的时刻")
        for key in cells:
            need(isinstance(key,str) and 0<len(key)<=32,"标签只能用短的姿态名或帧号")
        entries[group] = cells
    index = {"input":str(manifest),"view":raw.get("view"),"groups":{}, "hashes":{}}
    sizes = {}
    images = []
    for group, items in entries.items():
        index["groups"][group]={}
        for key,rel in items.items():
            file = manifest.parent/rel
            im = plates.rgb(file)
            name = f"{len(images):02d}.png"
            index["groups"][group][key] = name
            index["hashes"][name] = hashlib.sha256(im.tobytes()).hexdigest()
            sizes[name] = im.size
            images.append(im)
    index["sizes"] = sizes
    index["fingerprint"] = hashlib.sha256(json.dumps(index["hashes"],sort_keys=True).encode()).hexdigest()
    return index, images


def bank(root, name, index, images):
    folder=root/"private"/name
    folder.mkdir(parents=True,exist_ok=False)
    write(folder/"record.json",index)
    for i,im in enumerate(images):
        im.save(folder/f"{i:02d}.png",compress_level=2)
    return folder


def views(root,name):
    folder = root/"private"/name
    record=read(folder/"record.json")
    out = {g:{label:folder/file for label,file in group.items()} for g,group in record["groups"].items()}
    out["peak"]=out["peak"]["peak"]
    return out


def prepare(root,state):
    folder=trial_dir(root,state["round"])/"check"
    folder.mkdir(parents=True,exist_ok=False)
    plates.inspection(folder,*sources(root),views(root,state["current"]))
    print(folder)
    return folder


def has_context(index):
    peak=index["hashes"][index["groups"]["peak"]["peak"]]
    frames={index["hashes"][file] for file in index["groups"]["context"].values()}
    return len(frames)>=2 and len(frames|{peak})>=3


def inspect(root,manifest):
    state=open_state(root,"inspect")
    index,images=collect(manifest)
    slot=bank(root,"baseline",index,images)
    state["current"]="baseline"
    state["seen"].append(index["fingerprint"])
    advance(root,state,"diagnose",slot,prepare(root,state))


def diagnose(root,file):
    state=open_state(root,"diagnose")
    data=read(file)
    fields(data,"where","observed","alternative","test","action","protect","reject_if")
    need(data["observed"]!=data["alternative"],"请区分观察到的症状与另一个可能的原因")
    need(data["action"] not in [r["action"] for r in state["history"]],"请验证新的假设，避免重复相同改动")
    folder=trial_dir(root,state["round"])
    out=folder/"06-lines.png"
    lines = data.get("lines",[])
    need({x["kind"] for x in lines}=={"move","lock"},"请标出拟修方向与保护位置")
    plates.guides(out,views(root,state["current"])["peak"],data["crop"],lines)
    write(folder/"issue.json",data)
    print(out)
    advance(root,state,"pair",out,folder/"issue.json")


def pair(root, manifest):
    state=open_state(root,"pair")
    folder=trial_dir(root,state["round"])
    issue=read(folder/"issue.json")
    prev=state["current"]
    old=read(root/"private"/prev/"record.json")
    new,images=collect(manifest)
    need(new["view"]==old["view"],"相机、采样或驱动配置不同")
    need(new["groups"]==old["groups"],"标签、顺序或视图数量不同")
    need(json.loads(json.dumps(new["sizes"]))==old["sizes"],"裁图尺寸不同")
    need(new["fingerprint"] not in state["seen"],"画面完全相同或已试过，不重复评审")
    current=views(root,prev)["peak"]
    crop=issue["crop"]
    clean=plates.rgb(current)
    box=plates.box(clean,crop)
    need(clean.crop(box).tobytes()!=images[0].crop(box).tobytes(),
         "目标区域未发生可见像素变化。先查控制范围、时间、渲染或目标框")
    name=f"trial-{state['round']:02d}"
    new_slot=bank(root,name,new,images)
    state["seen"].append(new["fingerprint"])
    labels=[prev,name]
    RNG.shuffle(labels)
    lookup=dict(zip("LR",labels))
    controls=["RL",RNG.choice(("LL","RR"))]
    RNG.shuffle(controls)
    answers=root/"private"/(name+"-order.json")
    write(answers,dict(labels=lookup,repeat=controls))
    public=folder/"public"
    public.mkdir()
    plates.compare(public,*sources(root),{k:views(root,v) for k,v in lookup.items()},crop,controls)
    print(public)
    advance(root,state,"decide",new_slot,answers,public)


def gate(vote, labels, repeat, candidate, has_context, same_view):
    """Only veto or keep a working comparison. Never award artistic acceptance."""
    fields(vote,"evidence","path","preserved","remaining")
    need(vote["whole"] in CHOICES and vote["focus"] in CHOICES,"选择 L / R / = / both_bad / ?")
    need(type(vote["regression"]) is bool and type(vote["technical"]) is bool,"请提交退步与技术复核结果")
    answers=vote.get("repeat",[])
    need(len(answers)==len(repeat) and all(a in CHOICES for a in answers),"请独立判断每一行复测")
    reasons=[]
    for test, a in zip(repeat,answers):
        if test[0]==test[1] and a != "=":
            reasons.append("相同图被判出差异或无法判断")
        if test[0]!=test[1] and vote["focus"] in ("L","R"):
            if a not in ("L","R") or test["LR".index(a)] != vote["focus"]:
                reasons.append("局部换位复判不一致")
    if vote["focus"] not in labels or labels[vote["focus"]] != candidate:
        reasons.append("局部没有可靠胜出")
    if vote["whole"]!="=" and labels.get(vote["whole"])!=candidate:
        reasons.append("整体不支持试改")
    if vote["regression"]:
        reasons.append("发现退步")
    if not vote["technical"]:
        reasons.append("技术或保护项未通过")
    if not has_context:
        reasons.append("仅有定帧，缺少邻帧复核")
    if not same_view:
        reasons.append("未确认同镜头、同驱动与同裁切")
    return reasons


def decide(root, file):
    state=open_state(root,"decide")
    n=state["round"]
    folder=trial_dir(root,n)
    issue=read(folder/"issue.json")
    vote=read(file)
    from blind import verify_vote
    verify_vote(root,folder,vote)
    name=f"trial-{n:02d}"
    key=read(root/"private"/(name+"-order.json"))
    rec=read(root/"private"/name/"record.json")
    base=read(root/"private"/state["current"]/"record.json")
    reasons=gate(vote,key["labels"],key["repeat"],name,
                 has_context(rec) and has_context(base),vote.get("same_view") is True)
    if vote.get("verification")!=["thread_checked","thread_checked"]:
        reasons.append("缺完整的独立会话回执，仅保留意见供人工复核")
    if not reasons:
        state["current"]=name
    record={"round":n,"action":issue["action"],"result":"rollback" if reasons else "keep_local",
            "reasons":reasons,"vote":vote,"key":key,"retained":state["current"],
            "scope":"仅局部，未验收" if state["target"] else "仅单图推测，未确认目标角度"}
    write(folder/"decision.json",record)
    print(json.dumps(record,ensure_ascii=False,indent=2))
    state["history"].append(record)
    twice=len(state["history"])>=2 and all(v["result"]=="rollback" for v in state["history"][-2:])
    sealed=[folder/"decision.json"]
    next_step="stop"
    if n<state["limit"] and not twice and vote.get("continue",True) is True:
        state["round"]+=1
        next_step="diagnose"
        sealed.append(prepare(root,state))
    advance(root,state,next_step,*sealed)


def report(root):
    state=open_state(root)
    result=read(root/"private"/state["current"]/"record.json") if state.get("current") else {}
    print(json.dumps({"next":state["next"], "step":state["round"],"input_kept":result.get("input"),
                      "mode":"target" if state["target"] else "hypothesis",
                      "history":state["history"]},ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(required=True)
    for f,arg in ((start,None),(inspect,"manifest"),(diagnose,"file"),(pair,"manifest"),(decide,"file"),(report,None)):
        sp=sub.add_parser(f.__name__,help=f.__name__)
        sp.set_defaults(fn=f)
        sp.add_argument("root",type=Path)
        if f is start:
            sp.add_argument("original")
            sp.add_argument("forecast")
            sp.add_argument("--pose",required=True)
            sp.add_argument("--reference")
            sp.add_argument("--cell",type=int,help="九宫格按 789 / 456 / 123 编号")
            sp.add_argument("--hint")
            sp.add_argument("--limit",type=int,default=3)
        elif arg:
            sp.add_argument(arg)
    args=vars(parser.parse_args())
    try:
        args.pop("fn")(**args)
    except (ValueError,KeyError,TypeError,OSError,IndexError) as e:
        parser.exit(2, f"评审暂停，保留上一版。{e}\n")


if __name__=="__main__":
    main()
