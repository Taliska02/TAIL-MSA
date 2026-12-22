# -*- coding: utf-8 -*-
"""TAIL 自检脚本（CPU 快速验证，不训练）：
1) KDE 密度归一化与 LDW batch 权重；
2) 手写可微排序 vs torch.sort；
3) BMC 数值稳定与 σ_noise 梯度；
4) 尾部指标 NegIR / Neg-F1；
5) DistLoss 前向。运行：conda run -n dlf python tail/selftest.py"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tail.loss_variants import (label_kde_density, LDWWeighter, BMCLoss,
                                   DistLossTerm, _soft_sort_fallback, HAS_FAST_SOFT_SORT)
from tail.tail_metrics import neg_tail_metrics


def main():
    # 1) KDE + LDW
    rng = np.random.RandomState(0)
    labels = np.concatenate([rng.normal(0.0, 0.8, 1000), rng.normal(-2.0, 0.3, 150), rng.normal(2.5, 0.2, 134)])
    labels = np.clip(labels, -3, 3)
    centers, dens = label_kde_density(labels)
    assert abs(dens.sum() - 1.0) < 1e-6, dens.sum()
    wder = LDWWeighter(labels)
    y = torch.tensor([[-3.0], [-2.0], [-0.5], [0.0], [2.5], [3.0]])
    w = wder.batch_weights(y)
    print('LDW weights:', w.view(-1).tolist())
    assert abs(w.mean().item() - 1.0) < 1e-5
    # 尾部标签权重应明显大于中心标签
    assert w[0].item() > w[3].item(), '尾部权重应更大'

    # 2) 可微排序
    s = torch.tensor([[3.0], [1.0], [2.0], [-1.5]], requires_grad=True)
    sorted_fallback = _soft_sort_fallback(s, 0.1)
    target = torch.sort(s.detach().view(-1)).values
    print('soft_sort(fallback):', sorted_fallback.detach().view(-1).tolist(),
          '| torch.sort:', target.tolist())
    err = (sorted_fallback - target).abs().max().item()
    assert err < 0.2, f'手写软排序误差过大: {err}'
    sorted_fallback.sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    if HAS_FAST_SOFT_SORT:
        from tail.loss_variants import differentiable_sort
        out = differentiable_sort(s.detach(), 0.1)
        err2 = (out - target).abs().max().item()
        print('fast_soft_sort max err:', round(err2, 4))

    # 3) BMC
    torch.manual_seed(0)
    bmc = BMCLoss(init_noise_sigma=1.0, tau=0.2)
    pred = torch.tensor([[1.2], [-0.3], [2.5]], requires_grad=True)
    tgt = torch.tensor([[1.0], [-2.0], [2.8]])
    loss = bmc(pred, tgt)
    loss.backward()
    print('BMC loss:', round(loss.item(), 4),
          '| noise_sigma grad:', round(bmc.noise_sigma.grad.item(), 6))
    assert torch.isfinite(loss)
    assert bmc.noise_sigma.grad is not None
    # 大数值输入下的稳定性
    big = bmc(torch.tensor([[1e4], [-1e4]]), torch.tensor([[0.0], [0.0]]))
    assert torch.isfinite(big), 'BMC 大数值不稳定'
    print('BMC big-value loss:', round(big.item(), 4))

    # 4) 尾部指标
    p = torch.tensor([[0.5], [-0.2], [1.0], [-0.8]])
    t = torch.tensor([[0.3], [-1.0], [2.0], [-0.5]])
    m = neg_tail_metrics(p, t)
    print('neg metrics:', m)
    # 负样本两个：|0.2-1|+|0.8-0.5| 平均 = (0.8+0.3)/2 = 0.55；预测负 2 个与真实负 2 个 → F1=1
    assert abs(m['NegIR'] - 0.55) < 1e-3 and abs(m['Neg-F1'] - 1.0) < 1e-6

    # 5) DistLoss 前向
    dl = DistLossTerm(labels, lam=1.0, reg_strength=0.1)
    pred = torch.tensor([[1.2], [-0.3], [2.5], [0.1]], requires_grad=True)
    tgt = torch.tensor([[1.0], [-2.0], [2.8], [0.2]])
    total = dl(pred, tgt)
    total.backward()
    print('DistLoss total:', round(total.item(), 4), '| pred grad finite:',
          bool(torch.isfinite(pred.grad).all()))
    assert torch.isfinite(total)

    print('\nALL SELFTESTS PASSED | fast_soft_sort available:', HAS_FAST_SOFT_SORT)


if __name__ == '__main__':
    main()
