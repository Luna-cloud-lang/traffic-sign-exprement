"""在同一进程顺序评测两个已训练的本地模型，不再训练；请在系统空闲时执行。"""
from argparse import ArgumentParser
from algorithm.experiments import evaluate, report, new_run, DATA

if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--base",default="weights/yolov8n.pt")
    cli.add_argument("--epw",default="weights/yolov8-epw.pt")
    cli.add_argument("--data",default=DATA)
    cli.add_argument("--imgsz",type=int,default=640)
    cli.add_argument("--split",choices=["val","test"],default="val")
    a = cli.parse_args()
    out = new_run("benchmark")
    rows = [evaluate(path, a.data, a.imgsz, a.split, out/tag, tag)
            for tag, path in [("base",a.base),("epw",a.epw)]]
    report(rows,out)
    print(out)
