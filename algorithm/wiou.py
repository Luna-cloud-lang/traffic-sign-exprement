"""WIoU v3 只替换正样本框回归项，不改变分类、TAL 匹配或 DFL。"""
import math
import torch
from ultralytics.utils.loss import BboxLoss
from ultralytics.utils.tal import bbox2dist


class WiseBoxLoss(BboxLoss):
    def __init__(self, reg_max=16, alpha=1.9, delta=3.0, half_life=7000):
        super().__init__(reg_max)
        self.alpha, self.delta = alpha, delta
        self.momentum = 1 - math.pow(0.5, 1 / half_life)
        self.register_buffer("iou_mean", torch.ones(()))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    def wise(self, pred, target):
        # xyxy，坐标单位为对应尺度的网格。显式升精度避免半精度面积溢出。
        p1, p2 = pred.float().chunk(2, -1)
        t1, t2 = target.float().chunk(2, -1)

        def area(d):
            return d.clamp_min(0).prod(-1, keepdim=True)

        inter = area(torch.minimum(p2, t2) - torch.maximum(p1, t1))
        union = area(p2 - p1) + area(t2 - t1) - inter
        err = 1 - inter / union.clamp_min(1e-7)
        # 外接框对角线停止梯度，中心距离保留梯度 (WIoU v1)。
        diag = (torch.maximum(p2, t2) - torch.minimum(p1, t1)).square().sum(-1, True)
        rho = ((p1 + p2 - t1 - t2) / 2).square().sum(-1, True)
        distance = (rho / diag.detach().clamp_min(1e-7)).exp()
        # v3 的非单调聚焦系数，仅训练时更新均值，极离群框的权重回落。
        with torch.no_grad():
            if self.training and err.numel():
                self.iou_mean.lerp_(err.detach().mean().to(self.iou_mean), self.momentum)
                self.updates.add_(1)
            beta = err.detach() / self.iou_mean.float().clamp_min(1e-7)
            focus = beta / (self.delta * self.alpha ** (beta - self.delta))
        return distance * err * focus

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        loss = self.wise(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        box = (loss * weight).sum() / target_scores_sum
        dfl = pred_dist.new_zeros(())
        if self.dfl_loss:
            bins = self.dfl_loss.reg_max
            target = bbox2dist(anchor_points, target_bboxes, bins - 1)
            dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, bins), target[fg_mask])
            dfl = (dfl * weight).sum() / target_scores_sum
        return box, dfl
