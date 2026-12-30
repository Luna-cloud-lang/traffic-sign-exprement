"""EMA 指跨空间多尺度注意力，与训练器的参数滑动平均 ModelEMA 无关。"""
import math
import torch
from torch import nn
from ultralytics.nn.modules import C2f


class EMA(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        self.groups = math.gcd(groups, channels)
        d = channels // self.groups
        self.coord = nn.Conv2d(d, d, 1)
        self.local = nn.Conv2d(d, d, 3, padding=1)
        self.norm = nn.GroupNorm(d, d)

    def forward(self, x):
        b, c, h, w = x.shape
        # 把分组放入 batch 维，同一个卷积作用在每一组，控制额外参数。
        g = x.reshape(b * self.groups, c // self.groups, h, w)
        axes = torch.cat((g.mean(3, keepdim=True),
                          g.mean(2, keepdim=True).transpose(2, 3)), dim=2)
        row, col = self.coord(axes).split((h, w), dim=2)
        a = self.norm(g * row.sigmoid() * col.transpose(2, 3).sigmoid())
        b_local = self.local(g)

        # 由一支的全局通道权重，在另一支上计算每个空间位置的响应，双向相加。
        def cross(source, target):
            query = source.mean((2, 3)).softmax(1).unsqueeze(1)
            return torch.bmm(query, target.flatten(2))

        mask = (cross(a, b_local) + cross(b_local, a)).reshape(-1, 1, h, w)
        return (g * mask.sigmoid()).reshape_as(x)


class C2f_EMA(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.attention = EMA(c2)

    def forward(self, x):
        return self.attention(super().forward(x))

    def forward_split(self, x):
        # 导出时 Ultralytics 可能切换到 split 路径，不能因此丢失注意力。
        return self.attention(super().forward_split(x))
