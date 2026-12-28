#!/usr/bin/env python3
"""Export self-contained local review panels for the artist. No automatic acceptance or upload."""
import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image, features
import review


def encode(source):
    with Image.open(source) as im:
        if features.check("webp"):
            stream=io.BytesIO()
            im.convert("RGB").save(stream,"WEBP",quality=96,method=4)
            return "data:image/webp;base64,"+base64.b64encode(stream.getvalue()).decode("ascii")
    return "data:image/png;base64,"+base64.b64encode(source.read_bytes()).decode("ascii")


def export(out,sessions):
    cases=[]
    for root in sessions:
        state=review.open_state(root)
        for row in state["history"]:
            n=row["round"]
            folder=review.trial_dir(root,n)
            public=folder/"public"
            issue=review.read(folder/"issue.json")
            images={p.stem[0]:encode(p) for p in sorted(public.glob("*.png"))}
            images["G"]=encode(folder/"06-lines.png")
            key=row["key"]
            new=next(label for label,target in key["labels"].items() if target==f"trial-{n:02d}")
            cases.append(dict(images=images,mode="包含同姿态参考" if state["target"] else "仅原画推演",
                              change=issue["action"],preserve=issue["protect"],observed=issue["observed"],
                              keep=row["result"]=="keep_local",vote=row["vote"],newSide=new,
                              reasons=row["reasons"],rep=key["repeat"]))
    if not cases:
        raise ValueError("没有已完成盲评的记录")
    template=(Path(__file__).resolve().parents[2]/"assets"/"turn-jury.html").read_text(encoding="utf8")
    data=json.dumps(cases,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    data=data.replace("；","。")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf8") as f:
        f.write(template.replace("/*__CASES__*/[]",data))
    print(f"{len(cases)} 组  {out}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("sessions",type=Path,nargs="+")
    args=p.parse_args()
    export(args.out,args.sessions)
