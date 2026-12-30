"""所有训练组共用相同的划分、数据增强、优化策略与评测口径。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
import shutil
import yaml
from algorithm import ROOT
from algorithm.integration import EPWTrainer, VARIANTS, device, local_pt
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from scripts.check_labels import check

DATA = ROOT / "datasets/gtsdb/data.yaml"
RUNS = ROOT / "runs"
KEYS = ["Precision", "Recall", "F1", "mAP50", "mAP50-95", "Params", "GFLOPs", "FPS"]


def dataset(path, split="val"):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}。请先按 README.txt 运行 python -m scripts.prepare")
    cfg = yaml.safe_load(path.read_text("utf-8"))
    if path.name != "data.yaml" or "download" in cfg or split not in cfg:
        raise ValueError(f"仅接受不含 download 的本地配置，必须有 {split} 集")
    info = check(path.parent, verify_pixels=False)
    if info["train"]["有样本的类别"] != 43:
        raise ValueError("训练集缺少类别，请用完整 GTSDB 重新执行 scripts.prepare")
    return str(path)


def options():
    p = argparse.ArgumentParser(description="YOLOv8-EPW 离线训练与对照实验")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cache-ram", action="store_true", help="内存充足时缓存缩放后的图片，避免每轮重复解码")
    p.add_argument("--lr0", type=float, default=.001, help="AdamW 起始学习率")
    p.add_argument("--warmup-bias-lr", type=float, default=.1, help="暖启动时偏置参数的起始学习率")
    p.add_argument("--nbs", type=int, default=64, help="梯度累积的标称批量，短实验可取实际 batch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--initial", help="仅使用显式给出的可信本地 .pt 文件")
    p.add_argument("--split", choices=["val", "test"], default="val")
    return p


def train_one(tag, args, project):
    # 禁用 amp 探针（上游可能自动下载小模型）。方向、数字有语义，禁用水平翻转。
    data = dataset(args.data, args.split)
    init = local_pt(args.initial) if args.initial else None
    trainer = EPWTrainer(tag, init, overrides=dict(
        model="yolov8n.yaml", data=data, pretrained=False, device=device(),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        cache="ram" if args.cache_ram else False,
        project=str(project), name=tag, plots=True, seed=args.seed, deterministic=True,
        optimizer="AdamW", lr0=args.lr0, warmup_bias_lr=args.warmup_bias_lr, nbs=args.nbs, patience=0, amp=False, fliplr=0., flipud=0.,
        hsv_h=.01, hsv_s=.4, hsv_v=.3, translate=.08, scale=.35,
        mosaic=.6, close_mosaic=min(10, args.epochs // 5)))
    # 上游 args.yaml 不包含自定义初始权重和划分明细，额外保存文件指纹便于复核。
    def fingerprint(path):
        if path is None or not path.is_file():
            return None
        with path.open("rb") as file:
            return {"file": path.name, "sha256": hashlib.file_digest(file, "sha256").hexdigest()}

    manifest = dict(variant=tag, initial=fingerprint(init), split=fingerprint(Path(data).with_name("split.csv")),
                    device=str(trainer.device), seed=args.seed, validation=args.split,
                    cache_ram=args.cache_ram, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch)
    (trainer.save_dir / "experiment.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    trainer.train()
    (trainer.save_dir / "variant.yaml").write_text(
        yaml.safe_dump(trainer.model.yaml, sort_keys=False), "utf-8")
    best = local_pt(trainer.best)
    name = "yolov8n" if tag == "base" else f"yolov8-{tag}"
    # 保留已发布的权重，新版使用实验标识，便于切换回旧版本。
    publish = ROOT / "weights" / (name + ".pt")
    if publish.exists():
        publish = publish.with_name(f"{name}-{args.epochs}e-{project.name}.pt")
    shutil.copy2(best, publish)
    print("已复制供网页选择", publish)
    return evaluate(best, data, args.imgsz, args.split, trainer.save_dir, tag)


def evaluate(weights, data, imgsz, split, out, tag):
    data = dataset(data, split)
    model = YOLO(str(local_pt(weights)))
    names = yaml.safe_load(Path(data).read_text("utf-8"))["names"]
    if list(model.names.values()) != names:
        raise ValueError("数据类别顺序和模型不符，拒绝评测")
    params = sum(p.numel() for p in model.model.parameters())
    flops = get_flops(model.model, imgsz) or None
    # batch=1；FPS 使用 Ultralytics 记录的每图预处理 + 推理 + 后处理时间，不含磁盘读写。
    result = model.val(data=data, imgsz=imgsz, split=split, device=device(), batch=1,
                       workers=0, plots=True, project=str(out), name="evaluation")
    p, r = float(result.box.mp), float(result.box.mr)
    ms = sum(result.speed[k] for k in ("preprocess", "inference", "postprocess"))
    row = dict(model=tag, Precision=p, Recall=r, F1=2*p*r/(p+r) if p+r else 0.,
               mAP50=float(result.box.map50), Params=params, GFLOPs=flops,
               FPS=1000/ms if ms > 0 else None, split=split, imgsz=imgsz,
               device=device(), weights=str(weights))
    row["mAP50-95"] = float(result.box.map)
    report([row], out)
    return row


def report(rows, out):
    from matplotlib import pyplot as plt
    from openpyxl import Workbook
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    columns = ["model", *KEYS, "split", "imgsz", "device", "weights"]
    (out / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False), "utf-8")
    book = Workbook()
    book.active.append(columns)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            book.active.append([row[k] for k in columns])
    book.save(out / "metrics.xlsx")
    if len(rows) > 1:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
        for key, ax in zip(KEYS, axes.flat):
            valid = [v for v in rows if v[key] is not None]
            ax.bar([v["model"] for v in valid], [v[key] for v in valid],
                   color=["#007969" if v["model"] == "epw" else "#5487bf" for v in valid])
            ax.tick_params(axis="x", labelrotation=45)
            ax.set_title(key)
        fig.savefig(out / "comparison.png", dpi=160)
        plt.close(fig)


def new_run(prefix):
    return RUNS / (prefix + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
