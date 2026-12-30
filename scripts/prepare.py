"""离线转换。先锁定官方测试图片，再用固定随机种子从训练部分取验证集。"""
import argparse
import csv
from pathlib import Path
import random
from collections import Counter
import cv2
import numpy as np
import yaml
from algorithm.catalog import CODES


def read_image(p):
    a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError(f"图像无法解码 {p}")
    return a


def gtsdb(src):
    # 只枚举根下 5 位编号的道路全图，不取 00/..42/ 下的裁剪样本。
    imgs = {p.name: p for p in sorted(src.glob("?????.ppm")) if p.stem.isdigit()}
    gt = {k: [] for k in imgs}
    with (src / "gt.txt").open(encoding="utf-8-sig") as f:
        for no, row in enumerate(csv.reader(f, delimiter=";"), 1):
            if not row:
                continue
            if len(row) != 6 or row[0] not in gt:
                raise ValueError(f"gt.txt 第 {no} 行文件名或列数错误")
            x1, y1, x2, y2, cls = map(int, row[1:])
            if not 0 <= cls < len(CODES):
                raise ValueError(f"gt.txt 第 {no} 行类别越界")
            box = (cls, x1, y1, x2, y2)
            # 官方包中 00340.ppm 有完全相同的重复行。只移除同类同坐标副本。
            if box in gt[row[0]]:
                print(f"跳过完全重复的标注 gt.txt:{no} {row[0]} {box}")
                continue
            gt[row[0]].append(box)
    return CODES, [(p, gt[k], int(p.stem) >= 600) for k, p in imgs.items()]


def split_images(items, seed, fraction):
    """稀有类优先，按整张图划分。每次取验证图前必须确保训练侧仍有相应类别。"""
    pool = {p:{b[0] for b in boxes} for p, boxes, test in items if not test}
    order = sorted(pool)
    random.Random(seed).shuffle(order)
    left = Counter(c for labels in pool.values() for c in labels)
    size = min(len(pool)-1, max(1, round(len(pool)*fraction)))
    val, covered = set(), set()

    def take(p):
        if p in val or len(val) >= size or any(left[c] <= 1 for c in pool[p]):
            return False
        val.add(p)
        covered.update(pool[p])
        left.subtract(pool[p])
        return True

    for c in sorted(left, key=lambda c: (left[c], c)):
        if c not in covered:
            for p in order:
                if c in pool[p] and take(p):
                    break
    for p in order:
        take(p)
    if len(val) != size:
        raise ValueError("验证比例过高，无法确保训练集类别完整")
    return val


def convert(src, out, seed=42, fraction=.15, augment=False):
    codes, items = gtsdb(src)
    if not codes or not 0 < fraction < 1 or len({p.stem for p, _, _ in items}) != len(items):
        raise ValueError("类别为空、验证比例错误或有重名图片")
    pool = [p for p, _, test in items if not test]
    if len(pool) < 2 or not any(b for _, b, test in items if not test):
        raise ValueError("训练部分没有足够图片或没有标注，请核对解压层级")
    if any(t for _, _, t in items) and not any(b for _, b, t in items if t):
        raise ValueError("测试集全部无标注，请用完整真值文件，禁止将未标注图片当负样本评测")
    val = split_images(items, seed, fraction)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} 非空，请指定新的 --out，避免历史切分污染")
    count = Counter()
    manifest = []
    for p, boxes, test in items:
        split = "test" if test else "val" if p in val else "train"
        img = read_image(p)
        h, w = img.shape[:2]
        labels = []
        for c, x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError(f"{p} 非法标注 {(x1, y1, x2, y2)}")
            v = [(x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h]
            labels.append(str(c) + " " + " ".join(f"{x:.9f}" for x in v))
        variants = [(p.stem, img)]
        if augment and split == "train":
            # 定向标志不做镜像。亮度变化不改变几何位置，原图与增强图始终属于同一集合。
            variants.append((p.stem + "_dark", cv2.convertScaleAbs(img, alpha=.72, beta=3)))
        for stem, image in variants:
            dest = out / "images" / split / (stem + ".png")
            label = out / "labels" / split / (stem + ".txt")
            for file in [dest, label]:
                file.parent.mkdir(parents=True, exist_ok=True)
                if file.exists():
                    raise ValueError(f"文件冲突 {file}")
            cv2.imencode(".png", image)[1].tofile(dest)
            label.write_text("\n".join(labels), "utf-8")
            count[split] += 1
            manifest.append([p.name, dest.name, split, len(labels)])
    cfg = {"path": out.resolve().as_posix(), "names": codes}
    cfg.update({k: "images/" + k for k in count})
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), "utf-8")
    with (out / "split.csv").open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows([["来源", "输出", "集合", "框数"], *manifest])
    print("GTSDB", dict(count), out / "data.yaml")
    return count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--src", type=Path, default=Path("datasets/raw/FullIJCNN2013"))
    cli.add_argument("--out", type=Path, default=Path("datasets/gtsdb"))
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--fraction", type=float, default=.15)
    cli.add_argument("--augment", action="store_true")
    args = cli.parse_args()
    expected = {f"{i:05}.ppm" for i in range(900)}
    if not (args.src / "gt.txt").is_file() or not expected.issubset({p.name for p in args.src.glob("*.ppm")}):
        cli.error("请提供 FullIJCNN2013 全部 900 张 .ppm 和 gt.txt")
    convert(**vars(args))
