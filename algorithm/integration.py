"""固定 8.3.221 的本地扩展，既不改 site-packages，也不替换全局 CIoU。"""
from copy import deepcopy
from pathlib import Path
import torch
import yaml
import ultralytics
from ultralytics.nn import tasks
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace, checks
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.data import utils as data_utils
from ultralytics.utils import plotting
from algorithm.layers import C2f_EMA
from algorithm.wiou import WiseBoxLoss

if ultralytics.__version__ != "8.3.221":
    raise RuntimeError("请安装 requirements.txt 固定的 ultralytics==8.3.221")
# 注册可反序列化的类名。上游 parse_model 的 base_modules/repeat_modules 是局部集合，
# 仅添加名字不会自动进行宽深度缩放，下面用原生 C2f 解析再按索引装配。
tasks.C2f_EMA = C2f_EMA
# 训练前库会尝试下载字体。禁用数据检查阶段的远程字体探测。
data_utils.check_font = lambda *args, **kwargs: None
plotting.check_font = lambda *a, **k: "C:/Windows/Fonts/arial.ttf" if Path("C:/Windows/Fonts/arial.ttf").exists() else None
checks.check_pip_update_available = lambda: False
VARIANTS = ("base", "e", "p", "w", "ep", "ew", "pw", "epw")


def config(variant="epw", nc=43):
    if variant not in VARIANTS:
        raise ValueError("未知实验组")
    flags = "" if variant == "base" else variant
    path = Path(__file__).parent / "configs" / "yolov8-epw.yaml"
    cfg = yaml.safe_load(path.read_text("utf-8"))
    if "p" not in flags:
        # 使用官方 YOLOv8 的三尺度拓扑，明确选择 n，避免由任意配置文件名猜测尺度。
        stock = Path(ultralytics.__file__).parent / "cfg/models/v8/yolov8.yaml"
        cfg = yaml.safe_load(stock.read_text("utf-8"))
        cfg["scale"] = "n"
    for layer in cfg["backbone"]:
        if layer[2] in {"C2f", "C2f_EMA"}:
            layer[2] = "C2f_EMA" if "e" in flags else "C2f"
    cfg.update(nc=nc, wiou="w" in flags)
    return cfg


class EPWModel(tasks.DetectionModel):
    def __init__(self, cfg, ch=3, nc=None, verbose=False):
        original = deepcopy(cfg)
        parsed = deepcopy(cfg)
        indices = []
        for i, row in enumerate(parsed["backbone"] + parsed["head"]):
            if row[2] == "C2f_EMA":
                indices.append(i)
                row[2] = "C2f"
        super().__init__(parsed, ch=ch, nc=nc, verbose=verbose)
        for i in indices:
            old = self.model[i]
            # 通道和重复数直接读取缩放后的原生模块。保持节点路由、原生参数名与预训练兼容。
            new = C2f_EMA(old.cv1.conv.in_channels, old.cv2.conv.out_channels,
                          len(old.m), old.m[0].add)
            new.load_state_dict(old.state_dict(), strict=False)
            new.i, new.f, new.type = old.i, old.f, "C2f_EMA"
            new.np = sum(p.numel() for p in new.parameters())
            self.model[i] = new
        self.yaml = {**original, "nc": self.model[-1].nc, "channels": ch}
        self.args = IterableSimpleNamespace(**DEFAULT_CFG_DICT)

    def init_criterion(self):
        loss = v8DetectionLoss(self)
        if self.yaml.get("wiou"):
            loss.bbox_loss = WiseBoxLoss(self.model[-1].reg_max).to(next(self.parameters()).device)
        return loss

    def loss(self, batch, preds=None):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        # v8DetectionLoss 不是 nn.Module，需显式同步 eval，防止验证样本污染滑动均值。
        self.criterion.bbox_loss.train(self.training)
        return self.criterion(preds if preds is not None else self.forward(batch["img"]), batch)


class EPWTrainer(DetectionTrainer):
    def __init__(self, variant, initial=None, **kwargs):
        self.variant, self.initial = variant, initial
        super().__init__(**kwargs)

    def validate(self):
        # 训练器用参数滑动平均副本做验证，criterion 不属于模型 state_dict。
        # 显式复制聚焦所需统计量，避免验证损失始终按初值 1 计算。
        src = getattr(getattr(self.model, "criterion", None), "bbox_loss", None)
        if self.ema and isinstance(src, WiseBoxLoss):
            ema = self.ema.ema
            if getattr(ema, "criterion", None) is None:
                ema.criterion = ema.init_criterion()
            ema.criterion.bbox_loss.iou_mean.copy_(src.iou_mean)
        return super().validate()

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = EPWModel(config(self.variant, self.data["nc"]), ch=self.data["channels"])
        if self.initial:
            # 只接受用户显式提供、已存在的本地文件，禁止模型名触发自动下载。
            from ultralytics import YOLO
            model.load(YOLO(str(local_pt(self.initial))).model)
        elif weights is not None:
            model.load(weights)
        return model


def local_pt(path):
    p = Path(path).resolve()
    if not p.is_file() or p.suffix.lower() != ".pt":
        raise FileNotFoundError(f"没有本地 .pt 权重 {p}，请先按 README.txt 训练")
    return p


def device():
    return "0" if torch.cuda.is_available() else "cpu"
