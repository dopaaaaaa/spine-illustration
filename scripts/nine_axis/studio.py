"""Spine 4.3 CLI bridge. All renders and conversions run in fresh work folders."""
import math
from pathlib import Path
import re
import subprocess
from PIL import Image

from .channels import order
from .marks import read, rel, write
if '.' in __package__:
    from ..spine_config import find_spine
else:
    from spine_config import find_spine


def _run(version, *args):
    exe = find_spine()
    if not exe:
        raise FileNotFoundError('找不到 Spine 命令行，请设置 SPINE_EXE 或 Skill 根目录的 config.json')
    cmd = [str(Path(exe).resolve())]
    if version:
        if not re.fullmatch(r'4\.3(?:\.\d+)?', str(version)):
            raise ValueError('请指定本机已安装的 Spine 4.3 版本')
        cmd += ['-u', str(version)]
    result = subprocess.run(cmd + list(map(str, args)), stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf8',
                            errors='replace', check=False)
    log = '\n'.join(line for line in result.stdout.splitlines() if 'licens' not in line.lower())
    if result.returncode or re.search(r'(?im)^\s*(?:error|fatal)\b', log):
        raise RuntimeError(f'Spine CLI 执行失败 ({result.returncode})\n{log[-2400:]}')
    for line in log.splitlines():
        if re.search(r'(?i)\b(?:warning|missing|not found)\b', line):
            print('Spine:', line)


def _new_dir(path):
    path = Path(path).absolute()
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def _select(folder, name):
    paths = sorted(p for p in folder.glob('*.json') if p.is_file() and p.stat().st_size)
    choices = [p for p in paths if name is None or p.stem == name]
    if len(choices) != 1:
        raise ValueError(f'无法唯一确定骨架 {name!r}，请在 {folder} 中核对 {[p.stem for p in paths]}')
    return choices[0]


def export_source(source, folder, version=None, name=None):
    """Return the selected skeleton JSON. Original relative paths refer to source.parent."""
    source = Path(source).resolve(strict=True)
    if source.suffix.lower() != '.spine' or not source.is_file():
        raise ValueError('请输入 .spine 文件')
    dest = _new_dir(Path(folder) / 'source-json')
    _run(version, '-i', source, '-o', dest, '-e', 'json')
    return _select(dest, name)


def _config(dest, name, fps, job):
    left, top, right, bottom = map(float, job['box'])
    scale = float(job.get('scale', 100))
    fps = float(fps)
    if not (left < right and bottom < top and min(top - bottom, right - left) >= 1
            and 0 < scale and 0 < fps and all(map(math.isfinite, [left, top, right, bottom, scale, fps]))):
        raise ValueError('校验世界框 [左,上,右,下]、缩放百分比和帧速率')
    lo, hi = int(job.get('lo', 0)), int(job.get('hi', 0))
    if lo < 0 or hi < lo:
        raise ValueError(f'帧范围无效 {lo}..{hi}')
    cfg = dict(exportType='animation', skeletonType='single', skeleton=name,
               animationType='single', animation=job['anim'], skinType='current',
               skinNone=False, skin=None, maxBounds=False, renderImages=True,
               renderBones=bool(job.get('bones')), renderOthers=False,
               scale=scale, fitWidth=0, fitHeight=0, enlarge=False, background=None,
               fps=fps, lastFrame=True, cropWidth=round(right-left), cropHeight=round(top-bottom),
               rangeStart=lo, rangeEnd=hi, packAtlas=None, compression=1, bruteForce=False,
               quantize=False, quality=100, speed=4, dither=.5, maxColors=256, pad=False,
               msaa=4, smoothing=8, renderSelection=False, cropX=round(left), cropY=round(bottom),
               warmUp=0, output=(dest/'frame').as_posix(), id=-1, open=False)
    cfg['class'] = 'export-png'
    path = dest/'render.json'
    write(path, cfg, pretty=True)
    return path, hi-lo+1


def _frame_number(p):
    seq = re.findall(r'\d+', p.stem)
    return int(seq[-1]) if seq else 0


def roundtrip(base, project, name, folder, version, fps, jobs):
    """Use one import, then one independent re-open for JSON and all PNG jobs."""
    base = Path(base).resolve(strict=True)
    project = Path(project).absolute()
    if base.suffix.lower() != '.json' or project.suffix.lower() != '.spine':
        raise ValueError('需导入 .json 到新的 .spine 文件')
    if project.exists() or project.is_symlink():
        raise FileExistsError(f'保留已有工程，请另选输出文件 {project}')
    if not isinstance(name, str) or not name.strip() or name.startswith('-'):
        raise ValueError('请填写有效的骨架名')
    project.parent.mkdir(parents=True, exist_ok=True)
    dest = _new_dir(Path(folder) / 'readback')
    args = ['-i', project, '-o', dest, '-e', 'json']
    outputs = {}
    for i, job in enumerate(jobs):
        key = job['id']
        if not isinstance(key, str) or not key or key in outputs:
            raise ValueError('渲染任务名需非空且唯一')
        sub = _new_dir(dest / f'render-{i:02d}')
        config, count = _config(sub, name, fps, job)
        args.extend(['-i', project, '-e', config])
        outputs[key] = (sub, count)
    _run(version, '-i', base, '-o', project, '-r', name)
    if not project.is_file() or not project.stat().st_size:
        raise RuntimeError(f'Spine 导入未生成工程 {project}')
    _run(version, *args)
    data = _select(dest, name)
    frames = {}
    for key, (sub, count) in outputs.items():
        files = sorted(sub.glob('*.png'), key=_frame_number)
        if len(files) != count or any(not p.stat().st_size for p in files):
            raise RuntimeError(f'{key} 应有 {count} 帧，实际 {len(files)}，请检查动画名称、长度和导出设置 {sub}')
        numbers = [_frame_number(p) for p in files]
        if any(b != a + 1 for a, b in zip(numbers, numbers[1:])):
            raise RuntimeError(f'{key} 渲染序列帧号不连续，请检查 {sub}')
        frames[key] = files
    return data, frames


def setup_shot(base, images, name, folder, box, version, fps, hide=None):
    """Capture setup without applying the first keyed pose of an existing animation."""
    images = Path(images).resolve(strict=True)
    if not images.is_dir():
        raise NotADirectoryError(images)
    data = read(base)
    if hide:
        names = {hide} if isinstance(hide, str) else set(hide)
        slots = {s['name']: s for s in data['slots']}
        unknown = names - slots.keys()
        if unknown:
            raise ValueError(f'要隐藏的槽不存在 {sorted(unknown)}')
        # Removing only setup attachments also disables any hidden clipping
        # attachment. Source skins, mesh weights and animation keys stay intact.
        for key in names:
            slots[key].pop('attachment', None)
    dest = _new_dir(Path(folder) / 'setup-shot')
    sk = data['skeleton']
    sk.pop('hash', None)
    sk.pop('audio', None)
    sk['images'] = rel(images, dest).rstrip('/') + '/'
    # Keep source animations referenced by slider constraints. Sorting is important
    # for slider animation bindings in Spine's JSON importer.
    anims = data.setdefault('animations', {})
    blank = 'Turn9_Setup'
    while blank in anims:
        blank += '_'
    anims[blank] = {}
    data['animations'] = dict(sorted(anims.items(), key=order))
    path = dest / 'setup.json'
    write(path, data)
    job = dict(id='setup', anim=blank, box=box, lo=0, hi=0, scale=100)
    _, frames = roundtrip(path, dest/'setup.spine', name, dest, version, fps, [job])
    png = frames['setup'][0]
    with Image.open(png) as im:
        if not im.convert('RGBA').getchannel('A').getbbox():
            raise ValueError(f'头部截图为空，请检查世界框、当前皮肤与贴图目录 {images}')
    return png

