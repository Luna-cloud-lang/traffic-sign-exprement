"""校验本项目输出的数据目录，拒绝跨集合重名、坏图、漏标文件、非法框和重复行。"""
from pathlib import Path
import sys
import hashlib
import yaml
from scripts.prepare import read_image
from algorithm.catalog import CODES


def check(root, verify_pixels=True):
    cfg = yaml.safe_load((root / "data.yaml").read_text("utf-8"))
    if cfg.get("names") != CODES or "download" in cfg:
        raise ValueError("仅支持本项目转换的 GTSDB 43 类数据")
    if Path(cfg["path"]).resolve() != root.resolve():
        raise ValueError("数据集已移动，请改正 data.yaml 中的 path")
    seen, hashes = set(), {}
    stats = {}
    for part in ("train", "val", "test"):
        if part == "test" and part not in cfg:
            continue
        if cfg.get(part) != "images/" + part:
            raise ValueError("请使用由 scripts.prepare 生成的图片目录")
        images = sorted((root / cfg[part]).glob("*.png"))
        labels = root / "labels" / part
        stems = {p.stem for p in images}
        if not images or stems != {p.stem for p in labels.glob("*.txt")} or seen & stems:
            raise ValueError(f"{part} 图片为空、缺标签、孤立标签或跨集重名")
        seen.update(stems)
        total = 0
        present = set()
        for p in images:
            source = p.stem.removesuffix("_dark")
            if (len(source) != 5 or not source.isdigit() or int(source) >= 900
                    or (int(source) >= 600) != (part == "test")
                    or (source != p.stem and (part != "train" or source not in stems))):
                raise ValueError(f"GTSDB 编号、增强或集合错误 {p}")
            if verify_pixels:
                image = read_image(p)
                digest = hashlib.sha256(image).digest()
                if hashes.setdefault(digest, part) != part:
                    raise ValueError(f"{p} 存在跨集合重复图像")
            txt = labels / (p.stem + ".txt")
            rows = txt.read_text("utf-8").splitlines()
            if len(rows) != len(set(rows)):
                raise ValueError(f"{txt} 重复行")
            for line in rows:
                try:
                    c, *v = line.split()
                    x, y, w, h = map(float, v)
                    if not (0 <= int(c) < len(cfg["names"]) and 0 < w <= 1 and 0 < h <= 1
                            and -.000001 <= x-w/2 < x+w/2 <= 1.000001
                            and -.000001 <= y-h/2 < y+h/2 <= 1.000001):
                        raise ValueError()
                except ValueError as e:
                    raise ValueError(f"非法标签 {txt}: {line}") from e
                present.add(int(c))
                total += 1
        if not total:
            raise ValueError(f"{part} 全部无框，请调整数据或 seed")
        stats[part] = {"图片":len(images), "目标":total, "有样本的类别":len(present), "缺失编号":sorted(set(range(len(CODES)))-present)}
    return stats


if __name__ == "__main__":
    print(check(Path(sys.argv[1] if len(sys.argv) > 1 else "datasets/gtsdb")))
