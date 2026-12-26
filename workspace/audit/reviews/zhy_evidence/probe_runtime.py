"""复测专用输出；不复用组员的原始证据文件。"""
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
from uuid import uuid4


RUNS = Path(__file__).resolve().parents[1] / "reruns"


def start_run(script):
    # Windows的DataLoader可能重新导入主模块；只在main中创建一次目录。
    sys.dont_write_bytecode = True
    now = datetime.now(timezone.utc)
    out = RUNS / f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    meta = {"probe": Path(script).name, "utc": now.isoformat(),
            "python": platform.python_version(), "platform": platform.platform()}
    for package in ("torch", "torchvision", "numpy", "scikit-learn", "opencv-python"):
        try:
            meta[package] = version(package)
        except PackageNotFoundError:
            meta[package] = None
    with (out / "run.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Run directory: {out}")
    return out
