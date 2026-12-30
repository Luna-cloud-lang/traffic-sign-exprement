"""智路识标。所有入口在导入 Ultralytics 前关闭自动安装、联网检查。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".runtime"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".runtime" / "mpl"))
os.environ.setdefault("MPLBACKEND", "Agg")
