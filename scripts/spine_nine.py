#!/usr/bin/env python3
"""Offline annotation and editable 4.3 head turns. See references/nine-axis.md."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import shutil
import re
import hashlib

sys.dont_write_bytecode=True
if hasattr(sys.stdout,'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')


def parser():
    ap=argparse.ArgumentParser(description='九轴转面工具。所有输出使用新文件或新目录。',
        epilog="同一入口支持 model --help（光头与假发）和 review --help（独立造型评审）。")
    ap.add_argument('--version',action='version',version='turn9-v2')
    sub=ap.add_subparsers(dest='command',required=True)
    def out(p):
        p.add_argument('--out',type=Path,required=True,help='新输出位置')
    def camera(p):
        p.add_argument('--image',type=Path,help='与 box 配准的现成截图，可省去 Spine 截图')
        p.add_argument('--hide-hair',action='store_true',help='临时隐藏已分组的头发')
        p.add_argument('--hide',action='append',default=[],help='额外临时隐藏一个槽，可重复')
        p.add_argument('--no-prefill',action='store_true',help='只装入截图，不推算五官')
    p=sub.add_parser('tool',help='生成空白、带图或带旧标注的独立 HTML')
    p.add_argument('--image',type=Path)
    p.add_argument('--marks',type=Path)
    out(p)
    p=sub.add_parser('check',help='校验 face-marks，列出缺项，按需绘制复核线')
    p.add_argument('marks',type=Path)
    p.add_argument('--overlay',type=Path)
    p=sub.add_parser('prepare',help='扫描图层，生成 plan、索引及预填标注台')
    p.add_argument('source',type=Path)
    p.add_argument('--images',type=Path)
    p.add_argument('--box',nargs=4,type=float,metavar=('LEFT','TOP','RIGHT','BOTTOM'))
    p.add_argument('--skeleton')
    p.add_argument('--version',help='本机已安装的 4.3.x')
    p.add_argument('--fps',type=int)
    p.add_argument('--inspect-only',action='store_true',help='只生成图层清单和计划')
    camera(p)
    out(p)
    p=sub.add_parser('capture',help='修订分组或世界框后，重新生成预填页面')
    p.add_argument('plan',type=Path)
    camera(p)
    out(p)
    p=sub.add_parser('refs',help='拆分无边框九宫格图，或从视频抽帧拼图')
    p.add_argument('source',type=Path)
    choice=p.add_mutually_exclusive_group()
    choice.add_argument('--sample',type=int,choices=range(2,73),metavar='N',help='均匀抽取 2 至 72 帧到一张图')
    choice.add_argument('--frames',type=int,nargs=9,metavar='INDEX',help='依次指定 789 456 123 的九个视频帧号，从零开始')
    out(p)
    from nine_axis import tracking
    tracking.register_cli(sub)
    def observations(p):
        p.add_argument('plan',type=Path)
        p.add_argument('--marks',type=Path,help='校对后的 JSON，省略时使用同目录 draft.json')
        p.add_argument('--measurements',type=Path,help='track 的输出目录，读取 targets.json 和可选 anchors.json')
        group=p.add_mutually_exclusive_group()
        group.add_argument('--require-reference',action='store_true',help='拒绝无有效参考的求形结果')
        group.add_argument('--draft',action='store_true',help='没有参考时允许按原画估算方向稿')
    p=sub.add_parser('fit',help='先核对参考覆盖、留出误差和求形拼图，不编译工程')
    observations(p)
    out(p)
    p=sub.add_parser('build',help='编译九轴，按需生成并重新打开 .spine 和联络表')
    observations(p)
    p.add_argument('--spine',action='store_true',help='用本机 Spine 实际转换并回读验证')
    p.add_argument('--compare',type=Path,help='用 track 的独立参考拼图对照，可配合手工 targets。默认沿用 --measurements')
    p.add_argument('--qa',choices=['none','nine','motion'],default='nine',help='默认检查九姿态，motion 增加沿边与待机测试')
    p.add_argument('--name',help='工作工程文件名，不带后缀')
    out(p)
    p=sub.add_parser('verify',help='重新核对一个已构建目录')
    p.add_argument('build',type=Path)
    p.add_argument('--readback',type=Path,help='可替换为重开的 JSON')
    return ap


def fresh(p):
    dest=p.resolve()
    if p.exists() or p.is_symlink():
        raise FileExistsError(f'保留已有内容，请换新的输出目录 {p}')
    dest.mkdir(parents=True,exist_ok=False)
    return dest


def name_ok(name):
    if (not isinstance(name,str) or not name.strip(' .') or name.startswith('-') or
            re.search(r'[/\\:*?"<>|\x00-\x1f]',name) or name.endswith((' ','.'))):
        raise ValueError('请用不带路径、通配符或扩展名的有效名称')
    return name


def annotate(ns):
    from PIL import Image,ImageOps,ImageChops
    from nine_axis import marks
    if ns.command=='check':
        im,m,info=marks.validate(marks.read(ns.marks))
        print(json.dumps(info,ensure_ascii=False,indent=2))
        if ns.overlay:
            marks.save_image(marks.overlay(im,m),ns.overlay)
        return 2 if info['missing'] else 0
    if ns.out.suffix.lower()!='.html':
        raise ValueError('标注台输出应使用 .html')
    seed=marks.read(ns.marks) if ns.marks else None
    if ns.image:
        with Image.open(ns.image) as f:
            im=ImageOps.exif_transpose(f).convert('RGBA')
        if seed and seed.get('format')=='face-marks':
            other=marks.validate(seed)[0]
            if im.size!=other.size or any(ch.getbbox() for ch in ImageChops.difference(im,other).split()):
                raise ValueError('输入图片与旧标注的底图不一致。换图需重新配准。')
        else:
            raw=(seed or {}).get('marks',seed or {})
            seed=marks.new(im,ns.image.stem,marks.check_points(raw,im.size))
    marks.render_tool(ns.out,seed)
    print('标注台',ns.out.resolve())
    return 0


def prepare(ns):
    from nine_axis import marks,plan,studio
    p=ns.source.resolve(strict=True)
    folder=fresh(ns.out)
    if p.suffix.lower()=='.spine':
        base=studio.export_source(p,folder,ns.version,ns.skeleton)
    elif p.suffix.lower()=='.json':
        base=p
    else:
        raise ValueError('输入为 Spine 工程或 4.3 骨架 JSON')
    images=ns.images
    if images is None:
        img_ref=marks.read(base)['skeleton'].get('images','./images/')
        images=(p.parent/img_ref).resolve()
        if not images.is_dir() and (p.parent/'images').is_dir():
            images=p.parent/'images'
    data=plan.inspect(base,folder,images,ns.box,ns.skeleton,ns.fps,ns.version)
    if ns.inspect_only:
        return 0
    if not data.get('box'):
        print('未识别脸底。先核对 layers.json，填入 plan.box 和 roles 后使用 capture。')
        return 0
    return capture(ns,folder/'plan.json',folder)


def capture(ns,plan_path,out):
    from PIL import Image,ImageOps
    from nine_axis import marks,plan,studio,prefill
    from nine_axis.geometry import Setup
    root=plan_path.resolve().parent
    data=marks.read(plan_path)
    layers=marks.read(root/'layers.json')
    path=(root/data['base']).resolve()
    images=(root/data['images']).resolve()
    if not data.get('box'):
        raise ValueError('在 plan.box 填写 [左,上,右,下] 世界坐标')
    hidden=set(ns.hide)
    if ns.hide_hair:
        setup=Setup(marks.read(path))
        hidden.update(uid[1] for uid,r in plan.select(data,setup).items() if r in {'front','scalp','back','tail'})
    if ns.image and hidden:
        raise ValueError('已有截图无法再隐藏图层，去掉 --image 或隐藏参数')
    imfile=ns.image or studio.setup_shot(path,images,data['skeleton'],out,data['box'],
                                          data['version'],data['fps'],hide=hidden)
    with Image.open(imfile) as src:
        pic=ImageOps.exif_transpose(src).convert('RGBA')
    for item in layers['layers']:
        if item['slot'] in hidden:
            item['visible']=False
    draft,notes=({},[]) if ns.no_prefill else prefill.suggest(data,layers,pic,images)
    seed=marks.new(pic,data['skeleton'],draft)
    seed['registration']={'box':data['box'],'skeleton':data['skeleton'],
                          'space':'spine-world-left-top-right-bottom',
                          'hiddenSlots':sorted(hidden)}
    marks.write(out/'draft.json',seed)
    marks.render_tool(out/'五官标注.html',seed)
    marks.save_image(pic,out/'setup.png')
    marks.save_image(marks.overlay(pic,draft),out/'overlay.png')
    print(f'已预填 {len(draft)} 组，{sum(len(v) for v in draft.values())} 个点')
    for note in notes:
        print('·',note)
    print('预填页',out/'五官标注.html')
    print('请看 overlay.png，校对后导出 JSON。draft.json 为初稿。')
    return 0


def image_files(j,folder,art=None):
    folder=folder.resolve(strict=True)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    # Resolve only textures actually used. Do not copy a whole parent project
    # when skeleton.images points at a general working directory.
    paths=set()
    missing=[]
    for skin in j['skins']:
        for slot,items in skin.get('attachments',{}).items():
            for key,m in items.items():
                if m.get('type','region') not in ('region','mesh','linkedmesh'):
                    continue
                name=m.get('path') or m.get('name') or key
                seq=m.get('sequence')
                names=[name]
                if seq:
                    start=seq.get('start',1)
                    names=[name+str(i).zfill(seq.get('digits',0)) for i in range(start,start+seq['count'])]
                for n in names:
                    if art and n in art:
                        continue
                    n=n.replace('\\','/')
                    f=Path(n)
                    if f.is_absolute() or f.drive or '..' in f.parts or not f.name:
                        raise ValueError('请先在工作副本将附件改为 images 内相对路径 '+n)
                    exts=('.png','.jpg','.jpeg','.webp','.bmp')
                    opts=[f] if f.suffix.lower() in exts else []
                    opts.extend(Path(n+e) for e in exts)
                    found=next((k for k in opts if (folder/k).is_file()),None)
                    if not found:
                        missing.append(n)
                    elif not (folder/found).resolve().is_relative_to(folder):
                        raise ValueError('贴图越出 images 目录 '+str(found))
                    else:
                        paths.add(found)
    if missing:
        raise FileNotFoundError(f'找不到 {len(missing)} 张贴图，核对 images 与 path，前几项 {missing[:8]}')
    if not paths and not art:
        raise ValueError('未找到可复制的图层图片')
    return sorted(paths)


def inputs(ns):
    from nine_axis import marks
    p=ns.plan.resolve(strict=True)
    plan=marks.read(p)
    plan.setdefault('requireReference',True)
    saved=ns.marks or p.parent/'draft.json'
    if not saved.is_file():
        raise FileNotFoundError('请提供校对后的 --marks 路径')
    if ns.draft:
        plan['requireReference']=False
    observations=getattr(ns,'measurements',None)
    if observations:
        if ns.draft:
            raise ValueError('请勿同时使用 --draft 和 --measurements')
        path=observations.resolve(strict=True)
        plan['targets']=str((path/'targets.json').resolve(strict=True))
        history=path/'tracking.json'
        if history.is_file():
            meta=marks.read(history)
            if meta.get('marksSha256') and meta['marksSha256']!=hashlib.sha256(saved.read_bytes()).hexdigest():
                raise ValueError('标注文件与测量时不一致，请用同一份标注重跑 track')
            plan['_tracking']={k:meta[k] for k in ('source','registration','warnings','marksSha256','sourceSha256') if k in meta}
            plan['_tracking']['manifestSha256']=hashlib.sha256(history.read_bytes()).hexdigest()
        if (path/'anchors.json').is_file():
            f=path/'anchors.json'
            prior=plan.get('anchors',{})
            if isinstance(prior,str):
                prior=marks.read(p.parent/prior)
            observed=marks.read(f)
            if not set(prior)<=set(observed):
                raise ValueError('测量未包含原计划锚点，请用 --anchors 传入该计划重新跟踪，或显式整理 targets 和 anchors')
            for key,item in prior.items():
                if item.get('point')!=observed[key].get('point') or item.get('role')!=observed[key].get('role'):
                    raise ValueError('测量与原画锚点位置或分组不符 '+key+'，请重跑 track')
            plan['anchors']=str(f)
        # Tracked coordinates already have the neutral displacement removed.
        plan.pop('neutral',None)
        plan['requireReference']=True
    if getattr(ns,'require_reference',False):
        plan['requireReference']=True
    return p,plan,saved,marks.read(saved)


def provenance(info,p,saved):
    scripts=Path(__file__).resolve().parent
    files=[Path(__file__),*sorted((scripts/'nine_axis').glob('*.py'))]
    h=hashlib.sha256()
    for f in files:
        h.update(f.name.encode()+b'\x00'+f.read_bytes()+b'\x00')
    info['pipeline']=dict(version='turn9-v2',scriptsSha256=h.hexdigest(),
                          planSha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                          marksSha256=hashlib.sha256(saved.read_bytes()).hexdigest())


def fit(ns):
    from nine_axis import marks,rig,fit_check
    p,plan,saved,annotation=inputs(ns)
    _,s,info=rig.load_surface(plan,annotation,p.parent)
    provenance(info,p,saved)
    out=fresh(ns.out)
    marks.write(out/'fit.json',info,pretty=True)
    if hasattr(s,'training'):
        fit_check.sheet(s,out)
    fit_check.describe(info)
    for note in info['notes']:
        print('·',note)
    print('检查目录',out)
    return 0


def build(ns):
    from nine_axis import marks,qa,rig,studio,fit_check
    p,plan,saved,annotation=inputs(ns)
    if ns.compare and (not ns.spine or ns.qa=='none'):
        raise ValueError('--compare 需要 --spine 和 nine 或 motion 渲染')
    art={}
    raw,info=rig.compile_rig(plan,annotation,p.parent,art=art)
    provenance(info,p,saved)
    fit_check.describe(info)
    visual=ns.compare
    if ns.measurements and not visual and ns.spine and ns.qa!='none':
        if (ns.measurements/'tracking.json').is_file() and (ns.measurements/'registered').is_dir():
            visual=ns.measurements
    if visual:
        from nine_axis import comparison
        comparison.attach(raw,info,plan,visual,saved)
    images=(p.parent/plan['images']).resolve()
    files=image_files(raw,images,art)
    name=name_ok(ns.name or plan['skeleton']+'_九轴')
    out=fresh(ns.out)
    info['images']=[]
    for file in files:
        dest=out/'images'/file
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(images/file,dest)
        info['images'].append(dest.relative_to(out).as_posix())
    for key,pic in art.items():
        dest=out/'images'/(key+'.png')
        marks.save_image(pic,dest)
        info['images'].append(dest.relative_to(out).as_posix())
    if plan.get('covers'):
        from nine_axis.covers import apply_covers
        apply_covers(plan,raw,info,out)
    base=out/(name+'.json')
    marks.write(base,raw)
    info['compiled']=base.name
    info['source']=marks.rel(p.parent/plan['base'],out)
    info['plan']=marks.rel(p,out)
    info['marks']=marks.rel(saved,out)
    info['inputsSha256']={k:hashlib.sha256((out/info[k]).read_bytes()).hexdigest() for k in ['plan','source','marks']}
    print('新建',base,'| 图层',len(info['layers']),'| 最小三角形面积比',info['minArea'],flush=True)
    for note in info['notes']:
        print('·',note)
    check=qa.structure(raw,info)
    if ns.spine and not check['errors']:
        project=base.with_suffix('.spine')
        jobs=qa.jobs_for(plan,info,ns.qa)
        rb,pics=studio.roundtrip(base,project,plan['skeleton'],out,plan['version'],plan['fps'],jobs)
        info['project']=project.name
        info['readback']=marks.rel(rb,out)
        info['frames']={k:[marks.rel(f,out) for f in seq] for k,seq in pics.items()}
        if pics:
            qa.sheet(pics,out/'contact.png')
            print('联络表',out/'contact.png')
            if visual:
                comparison.sheet(visual,info,plan,pics,jobs,out)
                print('左侧为独立参考，右侧为实际回读渲染',out/'reference.png')
    info['artReview']={'status':'pending' if info.get('frames') else 'requires_render',
                       'independent':False,'entry':'scripts/spine_review.py',
                       'motion':bool(info.get('frames',{}).get('turn'))}
    marks.write(out/'report.json',info,pretty=True)
    del raw
    return verify(out,None,out/'checks.json')


def verify(out,rb,save=None):
    from nine_axis import marks,qa
    result=qa.verify(out,rb)
    if save:
        marks.write(save,result,pretty=True)
    print('检查文件',result['verifiedFile'])
    for message in result['notes']:
        print('·',message)
    for err in result['errors'][:16]:
        print('错误',err)
    if result['errors']:
        print('未通过，共',len(result['errors']),'项。保留工作文件供定位。')
        return 1
    print('结构校验通过。此项不含造型评审。用 review sample 取真实帧，按 references/turn-review.md 交给独立评审。')
    return 0


def main():
    if len(sys.argv)>1 and sys.argv[1] in ('review','model'):
        import runpy
        entry='spine_'+sys.argv.pop(1)+'.py'
        runpy.run_path(str(Path(__file__).with_name(entry)),run_name='__main__')
        return 0
    ns=parser().parse_args()
    if ns.command in ('tool','check'):
        return annotate(ns)
    if ns.command=='prepare':
        return prepare(ns)
    if ns.command=='capture':
        return capture(ns,ns.plan,fresh(ns.out))
    if ns.command=='refs':
        from nine_axis import reference
        return reference.prepare(ns.source,fresh(ns.out),ns.frames,ns.sample)
    if ns.command=='track':
        from nine_axis import tracking
        return tracking.run(ns)
    if ns.command=='fit':
        return fit(ns)
    if ns.command=='build':
        return build(ns)
    return verify(ns.build,ns.readback)


if __name__=='__main__':
    try:
        sys.exit(main() or 0)
    except ImportError as e:
        sys.exit('请检查 Python 的 numpy、Pillow 及 Skill 脚本目录。'+str(e))
    except (OSError,ValueError,KeyError,RuntimeError,IndexError,TypeError,ArithmeticError) as e:
        sys.exit(f'未完成 | {type(e).__name__} {e}')

