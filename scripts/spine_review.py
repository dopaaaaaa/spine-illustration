#!/usr/bin/env python3
"""Blind art checks and optional local Spine trials. No model or network access."""
import runpy
import sys
from pathlib import Path

def main():
    sys.dont_write_bytecode = True
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = Path(__file__).resolve().parent / "turn_review"
    commands = {
        "review": "start inspect diagnose pair decide report",
        "blind": "sample compare packet record conclude",
        "spine_probe": "spine-probe", "iterate": "iterate",
        "mesh_space": "mesh-space", "survey": "survey", "jury": "jury"
    }
    c = sys.argv[1] if len(sys.argv)>1 else "--help"
    if c in ("--help","-h"):
        print("Spine 造型评审。详见 references/turn-review.md。各子命令可加 --help。")
        print("随时审图和盲选    sample  compare  packet  record  conclude")
        print("试改与回退        start  inspect  diagnose  pair  decide  report")
        print("取图与局部试改    spine-probe  iterate  mesh-space  survey")
        print("事后离线复核      jury")
        return
    target=next((k for k,v in commands.items() if c in v.split()),None)
    if target is None:
        raise SystemExit("未知命令。用 --help 查看评审入口。")
    if target not in ("review","blind"):
        del sys.argv[1]
    sys.path.insert(0,str(root))
    runpy.run_path(str(root/(target+".py")),run_name="__main__")
if __name__=="__main__":
    main()
