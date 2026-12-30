"""只从指定的本地 GTSDB 压缩包提取全图和 gt.txt，不提取裁剪目录。"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import shutil


def unpack(archive, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} 非空，请直接转换或指定新目录")
    with ZipFile(archive) as z:
        files = set(z.namelist())
        prefix = "FullIJCNN2013/" if "FullIJCNN2013/gt.txt" in files else ""
        names = ["gt.txt"]+[f"{i:05}.ppm" for i in range(900)]
        if any(prefix+n not in files for n in names):
            raise ValueError("请使用含 900 张原图和 gt.txt 的 FullIJCNN2013.zip")
        out.mkdir(exist_ok=True, parents=True)
        for name in names:
            member = z.getinfo(prefix+name)
            if member.file_size > 8*1024**2:
                raise ValueError(f"{name} 文件异常")
            with z.open(member) as f, (out/name).open("xb") as stream:
                shutil.copyfileobj(f, stream)
    print("已提取 900 张全图及标注至",out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, default=Path("datasets/raw/FullIJCNN2013"))
    a = p.parse_args()
    unpack(a.archive,a.out)
