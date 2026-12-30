"""CUDA 实际前向、WIoU 反向和优化步骤。禁止只根据设备名称宣称 GPU 可用。"""
import torch
from algorithm.integration import EPWModel, config, C2f_EMA, WiseBoxLoss


def verify():
    if not torch.cuda.is_available():
        raise RuntimeError("本解释器不能调用 CUDA，请检查 torch 版本和驱动")
    dev = torch.device("cuda:0")
    net = EPWModel(config("epw")).to(dev).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=.0001)
    img = torch.rand(2,3,160,160,device=dev)
    targets = dict(img=img, batch_idx=torch.tensor([0.,1.], device=dev),
                   cls=torch.tensor([[1.],[5.]],device=dev),
                   bboxes=torch.tensor([[.5,.5,.2,.2],[.4,.6,.32,.35]],device=dev))
    loss, _ = net(targets)
    loss.sum().backward()
    assert isinstance(net.criterion.bbox_loss, WiseBoxLoss)
    assert int(net.criterion.bbox_loss.updates) == 1
    for block in net.modules():
        if isinstance(block, C2f_EMA):
            g = block.attention.local.weight.grad
            assert g.is_cuda and g.isfinite().all() and g.abs().sum() > 0
    optimizer.step()
    torch.cuda.synchronize()
    print("GPU 计算通过", torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)


if __name__ == "__main__":
    verify()
