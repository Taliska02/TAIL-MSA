# -*- coding: utf-8 -*-
"""尾部指标：负样本（y<0）子集评估。四个变体（含 base）统一输出。"""
import numpy as np
from sklearn.metrics import f1_score


def neg_tail_metrics(pred, true, th=-2.0):
    """pred/true: torch.Tensor（[N,1] 或 [N]）。
    NegIR  ：负样本（y<0）子集上的 MAE；
    Neg-F1 ：以 y<0 为正类的二分类 F1（判定阈值 0）。
    th：强负阈值（MOSI/MOSEI=-2.0；SIMS 标签 [-1,1] 用 -0.8）。"""
    p = pred.detach().cpu().view(-1).numpy()
    t = true.detach().cpu().view(-1).numpy()
    neg = t < 0
    if neg.any():
        neg_ir = float(np.mean(np.abs(p[neg] - t[neg])))
    else:
        neg_ir = 0.0                        # 兜底：无负样本时置 0（MOSI/MOSEI 测试集不会出现）
    # 正类 = 真实标签 <0；预测正类 = 预测值 <0（阈值 0）
    neg_f1 = f1_score(neg.astype(int), (p < 0).astype(int), zero_division=0)
    # CIS 用：强负（y<=th）子集 MAE 与 F1（阈值 th）
    sneg = t <= th
    if sneg.any():
        sneg_mae = float(np.mean(np.abs(p[sneg] - t[sneg])))
    else:
        sneg_mae = 0.0
    sneg_f1 = f1_score(sneg.astype(int), (p <= th).astype(int), zero_division=0)
    return {"NegIR": round(float(neg_ir), 4), "Neg-F1": round(float(neg_f1), 4),
            "MAE_sneg": round(sneg_mae, 4), "F1SNeg": round(float(sneg_f1), 4)}
