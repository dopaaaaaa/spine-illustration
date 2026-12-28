"""Input paths for both the installed example and a standalone copy."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE.parent / "spine_config.py").is_file():
    sys.path.insert(0, str(HERE.parent))
    from spine_config import example_paths
    WORK, IMG = example_paths(HERE)
else:
    default = Path.cwd() if Path("base.json").is_file() else HERE
    WORK = Path(os.environ.get("SPINE_WORK") or default).expanduser().resolve()
    IMG = Path(os.environ.get("SPINE_IMAGES") or WORK / "images").expanduser().resolve()

BASE = WORK / "base.json"
if not BASE.is_file() or not IMG.is_dir():
    raise SystemExit("请在工作目录准备 base.json 和 images/，或设置 SPINE_WORK 及 SPINE_IMAGES。")
