"""Make a local contact sheet of nine unlabelled poses. No auto-alignment or flipping."""
import argparse
from pathlib import Path
from PIL import Image
from plates import board, rgb


LAYOUT = (7,8,9,4,5,6,1,2,3)


def cells(grid):
    im=rgb(grid)
    w,h=im.size
    if min(w,h)<12:
        raise ValueError("九宫格图像尺寸过小")
    return [im.crop((round(x*w/3),round(y*h/3),round((x+1)*w/3),round((y+1)*h/3)))
            for y in range(3) for x in range(3)]


def survey(out,frames=None,grid=None,reference=None,source=None,order=None):
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    if (frames is None)==(grid is None):
        raise ValueError("提供九个定帧或一张九宫格候选")
    candidates=cells(grid) if grid else [rgb(f) for f in frames]
    if len(candidates)!=9:
        raise ValueError("请提供 9 个方向，注意帧号 7 在左上")
    if frames:
        ids = order or '123456789'
        if sorted(ids)!=list('123456789'):
            raise ValueError('请用 1 到 9 的排列标明传入的图片顺序')
        candidates=[candidates[ids.index(str(i))] for i in LAYOUT]
    refs=cells(reference) if reference else [None]*9
    if source:
        refs[4]=rgb(source)
    out.parent.mkdir(parents=True,exist_ok=True)
    items=[]
    for i,guide,candidate in zip(LAYOUT,refs,candidates):
        tag="SOURCE" if i==5 and source else "GUIDE"
        if guide:
            items.append((f"{i}   {tag}",guide))
        elif reference or source:
            items.append((f"{i}   UNSEEN",Image.new("RGB",(120,120),(43,48,57))))
        items.append((f"{i}   X",candidate))
    double=bool(reference or source)
    board(out,items,6 if double else 3,300 if double else 435,332 if double else 470,
          accent=tuple(range(1,18,2)) if double else (4,))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--frames",nargs=9)
    group.add_argument("--grid")
    p.add_argument("--reference",help="九宫格方向参考")
    p.add_argument("--order",help="传入九帧的编号顺序，默认 123456789。按画面阅读顺序传图时写 789456123")
    p.add_argument("--source",help="替换中心参考的原画")
    survey(**vars(p.parse_args()))
