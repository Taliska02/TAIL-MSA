# -*- coding: utf-8 -*-
"""不平衡回归损失变体（TAIL 模块）：
V1 LDW   —— 标签密度反加权（DLF 最终输出损失 Lf 的逐样本 MAE 乘 1/p̃(y)）
V2 BMC   —— Balanced MSE 的 batch Monte Carlo 形式（CVPR 2022, arXiv 2203.16427），替换 Lf 的 MAE
V3 DistLoss —— 标签 KDE 伪标签 + 预测可微排序 + 分布距离约束（ICLR 2025, arXiv 2411.15216）
仅当 loss_variant 显式指定时才使用本文件；base 路径不经过这里。"""
import numpy as np
import torch
import torch.nn as nn

# 可微排序优先用 fast_soft_sort（pip 安装），装不上走手写兜底实现
try:
    from fast_soft_sort.pytorch_ops import soft_sort as _fss_soft_sort
    HAS_FAST_SOFT_SORT = True
except Exception:
    HAS_FAST_SOFT_SORT = False


# ==================== 标签核平滑密度（LDW / DistLoss 共用） ====================
def silverman_bandwidth(labels):
    """Silverman 经验规则：h = 0.9·min(σ, IQR/1.34)·n^(-1/5)——核宽由标签分布自身
    的尺度与样本量决定（自适应机制），替代人工网格搜索选 h。"""
    x = np.asarray(labels, dtype=np.float64).reshape(-1)
    n = x.size
    sigma = float(np.std(x))
    q75, q25 = np.percentile(x, [75, 25])
    iqr_scale = float(q75 - q25) / 1.34
    scale = min(sigma, iqr_scale) if iqr_scale > 0 else sigma
    return 0.9 * scale * n ** (-0.2)


def label_kde_density(labels, y_min=-3.0, y_max=3.0, num_bins=60, bandwidth=0.5, reflection=False):
    """训练集标签的核平滑密度 p̃(y)：等宽 bin + 高斯对称核。
    - reflection=True（LDW 扩展的反射边界核）：边界处用镜像补全——每个数据点 y_i 在
      2·y_min-y_i 与 2·y_max-y_i 处补镜像点，把泄漏到 [-3,3] 外的核质量镜像收回。
      动机：MSA 标签有界 [-3,3] 且强负堆积在边界（[-3,-2) 占 96 条），原版全域高斯核
      在边界系统性低估密度（泄漏质量不翼而飞）→ 边界样本的 1/p̃ 权重被系统性扭曲，
      直接作用于 F1SNeg 主打的强负段。反射核是 KDE 边界偏差的标准修正（统计学）。
    - reflection=False：无边界处理（核质量允许泄漏，bin 内截断后整体归一化）——
      原实现，作为 LDW 设计的消融对照。
    - bandwidth<=0 时用 Silverman 规则自适应（adaptive）。"""
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    edges = np.linspace(y_min, y_max, num_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])          # 各 bin 中心
    if bandwidth <= 0:
        bandwidth = silverman_bandwidth(labels)
    h = float(bandwidth)
    # 高斯核：p̃(c_k) = (1/(N·h·√2π)) Σ_i exp(-((c_k-y_i)/h)^2 / 2)（分母用原始点数 N）
    src = labels
    if reflection:
        src = np.concatenate([labels, 2.0 * y_min - labels, 2.0 * y_max - labels])
    diff = (centers[:, None] - src[None, :]) / h
    dens = np.exp(-0.5 * diff ** 2).sum(axis=1) / (labels.size * h * np.sqrt(2.0 * np.pi))
    dens = np.maximum(dens, 1e-8)                     # 兜底：防空 bin 密度为 0
    dens = dens / dens.sum()                          # bin 内截断后归一化
    return centers, dens


# ==================== V1 LDW：标签密度反加权 ====================
class LDWWeighter:
    """样本损失乘 1/p̃(y)；权重按 batch 归一化（均值=1）防止整体尺度漂移。"""

    def __init__(self, train_labels, y_min=-3.0, y_max=3.0, num_bins=60, bandwidth=0.5, reflection=False):
        centers, dens = label_kde_density(train_labels, y_min, y_max, num_bins, bandwidth, reflection)
        self.bin_width = (y_max - y_min) / num_bins
        self.inv_density = 1.0 / dens                 # 每 bin 权重 1/p̃
        self.y_min, self.y_max, self.num_bins = y_min, y_max, num_bins

    def _bin_index(self, y):
        # 标签落 bin：floor((y-ymin)/宽度)；y=±3 边界时 clamp 到合法 bin
        idx = np.floor((np.asarray(y) - self.y_min) / self.bin_width).astype(np.int64)
        return np.clip(idx, 0, self.num_bins - 1)

    def batch_weights(self, y_tensor):
        """输入 batch 标签张量，返回同形状权重（batch 内均值=1）。"""
        y = y_tensor.detach().cpu().view(-1).numpy()
        w = self.inv_density[self._bin_index(y)]
        w = torch.tensor(w, dtype=y_tensor.dtype, device=y_tensor.device).view_as(y_tensor)
        return w / w.mean().clamp_min(1e-12)          # batch 归一化


# ==================== V2 BMC：Balanced MSE 的 batch Monte Carlo ====================
class BMCLoss(nn.Module):
    """BMC (CVPR 2022, arXiv 2203.16427)：
    L_i = (y_i-ŷ_i)^2/(2σ²) + log Σ_j exp(-(y_j-ŷ_i)^2/(2σ²))
    用 batch 内目标做 Monte Carlo 估计训练标签分布；softmax 温度 τ；σ_noise 可学习。"""

    def __init__(self, init_noise_sigma=1.0, tau=0.2):
        super().__init__()
        self.noise_sigma = nn.Parameter(torch.scalar_tensor(float(init_noise_sigma)))
        self.tau = float(tau)

    def forward(self, pred, target):
        if pred.dim() == 1:
            pred = pred.view(-1, 1)
        if target.dim() == 1:
            target = target.view(-1, 1)
        noise_var = (self.noise_sigma ** 2).clamp_min(1e-12)
        # logits[i,j] = -(y_j - ŷ_i)^2/(2σ²)：行 i = 样本 i 的预测对全部 batch 目标
        logits = -0.5 * (pred - target.t()).pow(2) / noise_var        # [B, B]
        # 数值稳定：每行减去最大值防溢出（softmax 平移不变，与官方等价）
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        b = pred.size(0)
        diag = torch.arange(b, device=pred.device)
        # 等价官方 F.cross_entropy(logits/τ, arange(B))：-logits_ii/τ + LSE_j(logits_ij/τ)
        lse = torch.logsumexp(logits / self.tau, dim=1)
        loss_i = lse - logits[diag, diag] / self.tau
        # 乘 (2σ²).detach() 为官方梯度尺度归一化，保持 σ 学习稳定
        return (loss_i * (2.0 * noise_var).detach()).mean()


# ==================== 可微排序（DistLoss 用） ====================
def _soft_rank(values, tau=0.1):
    """软排名：r_j = Σ_k sigmoid((s_j-s_k)/τ) - 0.5 ≈ 0 基硬排名，可微。"""
    s = values.reshape(-1)
    comp = torch.sigmoid((s.view(-1, 1) - s.view(1, -1)) / tau)   # [n, n] 两两比较
    return comp.sum(dim=1) - 0.5                                  # 去掉自身项 σ(0)=0.5

def _soft_sort_fallback(values, reg_strength=0.1):
    """手写可微排序兜底（fast_soft_sort 装不上时用）：
    软排名 + 位置软分配（NeuralSort 类思路），返回近似升序排序值。"""
    s = values.reshape(-1)
    n = s.numel()
    rank = _soft_rank(s, tau=0.1)                                 # [n]
    pos = torch.arange(n, dtype=s.dtype, device=s.device).view(-1, 1)
    # A_{m,j} = softmax_m(-|m - r_j|²/T)：行=排序位置，列=元素
    temp = max(reg_strength, 1e-4)
    a = torch.softmax(-(pos - rank.view(1, -1)) ** 2 / temp, dim=0)  # [n, n]
    return a.matmul(s)                                            # 排序位置加权取值


def differentiable_sort(values, reg_strength=0.1):
    """可微排序入口：优先 fast_soft_sort（官方 DistLoss 用法，含 cpu 往返），
    否则手写兜底。values: [B,1] 或 [B]，返回 [B] 升序排序值。"""
    if HAS_FAST_SOFT_SORT:
        sorted_inp = _fss_soft_sort(values.detach().reshape(1, -1).cpu(),
                                    regularization_strength=reg_strength)
        return sorted_inp.reshape(-1).to(values.device)
    return _soft_sort_fallback(values, reg_strength)


# ==================== V3 DistLoss ====================
class DistLossTerm:
    """DistLoss (ICLR 2025, arXiv 2411.15216)：
    (1) 标签 KDE 建模分布，按分位采样伪标签；(2) 预测可微排序构造伪预测；
    (3) 排序后与伪标签的距离作为分布约束；总损失 = 逐样本 MAE + λ·分布距离项。"""

    def __init__(self, train_labels, lam=1.0, reg_strength=0.1,
                 y_min=-3.0, y_max=3.0, num_bins=60, bandwidth=0.5, reflection=False):
        self.grid, self.dens = label_kde_density(train_labels, y_min, y_max, num_bins, bandwidth, reflection)
        self.lam = float(lam)
        self.reg_strength = float(reg_strength)

    def pseudo_labels(self, n, device, dtype):
        """n 个伪标签：由密度 CDF 取等分位点（升序），任意 batch 大小都适用。"""
        cdf = np.cumsum(self.dens)
        cdf = cdf / cdf[-1]
        levels = (np.arange(n) + 0.5) / n              # (i+0.5)/n 分位点
        q = np.interp(levels, cdf, self.grid)
        return torch.tensor(q, dtype=dtype, device=device).view(-1, 1)

    def __call__(self, pred, target):
        """pred/target: [B,1]。返回标量总损失 = 逐样本 MAE 均值 + λ·分布距离项。"""
        b = pred.size(0)
        pseudo = self.pseudo_labels(b, pred.device, pred.dtype)
        sorted_pred = differentiable_sort(pred, self.reg_strength).view(-1, 1)
        dist_term = (sorted_pred - pseudo).abs().mean()            # 分布距离（分位匹配）
        plain_term = (pred - target).abs().mean()                  # 原逐样本 MAE
        return plain_term + self.lam * dist_term
