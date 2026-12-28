# -*- coding: utf-8 -*-
"""skill 配置读取：优先读环境变量，其次读 skill 目录下的 config.json。

config.json 放在 Skill 根目录。示例见 config.example.json。
支持 SPINE_EXE / SPINE_WORK / SPINE_IMAGES / SPINE_PSD，只需设置要使用的字段。
"""
import argparse
import json
import os
from pathlib import Path

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(SKILL_DIR, 'config.json')

def load():
    cfg = {}
    env = {'spine': 'SPINE_EXE', 'work': 'SPINE_WORK', 'images': 'SPINE_IMAGES', 'psd': 'SPINE_PSD'}
    if os.path.isfile(CFG_PATH):
        try:
            with open(CFG_PATH, encoding='utf-8-sig') as handle:
                data = json.load(handle)
            if not isinstance(data, dict) or any(
                data.get(k) is not None and not isinstance(data.get(k), str) for k in env
            ):
                raise ValueError("invalid path settings")
            cfg = data
        except (OSError, ValueError, RecursionError) as err:
            # Keep filenames, config values and system exception messages out of routine output.
            print('[config] 无法读取 config.json，请检查格式和权限（%s）。' % type(err).__name__)
    for k, v in env.items():
        if os.environ.get(v):
            cfg[k] = os.environ[v]
    return cfg


def example_paths(fallback):
    """Resolve example inputs from configuration or the local project directory."""
    cfg = load()
    work = cfg.get("work") or (Path.cwd() if Path("base.json").is_file() else fallback)
    work = Path(work).expanduser().resolve()
    images = Path(cfg.get("images") or work / "images").expanduser().resolve()
    return work, images


def local_install_roots():
    """Check local fixed drives only. Avoid removable and network locations."""
    if os.name != "nt":
        return
    import ctypes
    kernel = ctypes.windll.kernel32
    if hasattr(os, "listdrives"):
        drives = os.listdrives()
    else:
        mask = kernel.GetLogicalDrives()
        drives = (chr(65 + i) + ":" + os.sep for i in range(26) if mask & (1 << i))
    for drive in drives:
        if kernel.GetDriveTypeW(drive) == 3:
            yield os.path.join(drive, "Spine")


def find_spine(cfg=None):
    """Environment or local config, standard installation, PATH, local drives."""
    if cfg is None:
        cfg = load()
    exe = "Spine.com" if os.name == "nt" else "Spine"
    def candidates():
        if cfg.get("spine"):
            yield os.path.expanduser(cfg["spine"])
        for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            root = os.environ.get(var)
            if root:
                if var == "LOCALAPPDATA":
                    root = os.path.join(root, "Programs")
                yield os.path.join(root, "Spine", exe)
                yield os.path.join(root, exe)
        for root in os.environ.get("PATH", "").split(os.pathsep):
            if root:
                yield os.path.join(root, exe)
        for root in local_install_roots():
            yield os.path.join(root, exe)
            yield os.path.join(root, "Spine", exe)
    for candidate in candidates():
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def require(key, hint):
    """取配置项；缺失就报错并给出怎么配。"""
    v = load().get(key)
    if not v:
        raise SystemExit('[config] 缺少 "%s"。%s\n  在 config.json 里加 {"%s": "路径"}，或设环境变量。' % (key, hint, key))
    return v

def main():
    parser = argparse.ArgumentParser(description="检查本地配置和 Spine 命令行，默认隐藏路径。")
    parser.add_argument("--show-paths", action="store_true", help="显示本机路径，仅供本地排查。")
    args = parser.parse_args()
    cfg = load()
    executable = find_spine(cfg)
    if args.show_paths:
        print("以下输出含本机路径，请勿公开。")
        print("Skill 目录", SKILL_DIR)
        print("配置位置", CFG_PATH)
    print("config.json", "存在" if os.path.isfile(CFG_PATH) else "未创建（可以使用环境变量或自动查找）")
    for key in ('spine', 'work', 'images', 'psd'):
        value = cfg.get(key)
        status = "已配置" if value else "未配置"
        print("  %-7s %s" % (key, value if args.show_paths and value else status))
    if executable:
        print("Spine 命令行", executable if args.show_paths else "已找到")
    else:
        print("未找到 Spine 命令行，请检查 config.json 的 spine 字段或 SPINE_EXE。")


if __name__ == '__main__':
    main()
