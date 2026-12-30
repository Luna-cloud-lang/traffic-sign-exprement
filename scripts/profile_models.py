"""仅统计结构，不需要样本及权重。GFLOPs 为 THOP 近似值，部分张量操作可能不计。"""
import argparse
import torch
from algorithm.integration import VARIANTS, config, EPWModel
from ultralytics.utils.torch_utils import get_flops

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--imgsz", type=int, default=640)
    size = cli.parse_args().imgsz
    torch.set_num_threads(2)
    print("variant,params,GFLOPs,input")
    for variant in VARIANTS:
        net = EPWModel(config(variant,43))
        print(variant,sum(p.numel() for p in net.parameters()),get_flops(net, size) or "",size,sep=",")
