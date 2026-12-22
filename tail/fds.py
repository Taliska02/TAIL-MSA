# -*- coding: utf-8 -*-
"""FDS 特征分布平滑校准器（TAIL 模块，探索性特征级变体）：
机制来自 DIR (ICML 2021, arXiv 2102.09554) 3.2 节：
  按标签 bin 统计特征分布 → 对称核跨 bin 平滑统计 → 白化-重着色校准 z̃（式 6 思路）。
TAIL 适配（相对原论文的改动）：
  ① 标签轴复用 [-3,3] 有界 60 bin 约定，核宽与 LDW 共用 h=1.0——适配有界连续标签；
  ② 校准对象为 DLF 最终融合特征 last_hs（门控 concat 共享+3 特有表征）——多模态融合位置；
  ③ 统计采用均值+方差的对角形式：last_hs 维度远大于单 bin 样本量，全协方差秩亏求逆病态，
    论文动机示例 Fig.4 本身即 mean+variance 统计；
  ④ 方差比截断 [1/3, 3]：sigmoid 门控特征多维度方差极小，比值不设界会爆尺度；
  ⑤ 统计量跨 epoch EMA（动量 α）、epoch 内固定（原文口径）；校准仅训练期生效，推理走原特征。
仅当 loss_variant='fds' 时使用本文件；base/ldw 等路径不经过这里。"""
import numpy as np
import torch

RATIO_MIN, RATIO_MAX = 1.0 / 3.0, 3.0


class FDSModule:
    """按标签 bin 维护特征均值/方差并做对角校准。统计量累计在特征所在设备上。"""

    def __init__(self, momentum=0.9, y_min=-3.0, y_max=3.0, num_bins=60, bandwidth=1.0):
        self.momentum = float(momentum)
        self.y_min, self.y_max, self.num_bins = y_min, y_max, num_bins
        self.bin_width = (y_max - y_min) / num_bins
        centers = y_min + (np.arange(num_bins) + 0.5) * self.bin_width
        h = float(bandwidth)
        diff = (centers[:, None] - centers[None, :]) / h
        self._kernel = np.exp(-0.5 * diff ** 2)          # [B, B] 高斯核权重，行内按有效 bin 重整
        # 惰性初始化的累计量（首次 update_stats 时按特征维度分配）
        self.count = None                                 # [B]
        self.s1 = None                                    # [B, d]
        self.s2 = None                                    # [B, d]（E[z²] 的累计和）
        # EMA 后的运行统计
        self._mu_run = None                               # [B, d]，无效 bin 为 0
        self._var_run = None                              # [B, d]
        self._valid = None                                # [B] bool
        self._cache = None                                # bin -> (mu_b, mu_smooth_b, ratio_b)
        self._ready = False

    def _bin_index(self, y_np):
        idx = np.floor((y_np - self.y_min) / self.bin_width).astype(np.int64)
        return np.clip(idx, 0, self.num_bins - 1)

    @torch.no_grad()
    def update_stats(self, feats, labels):
        """每个训练 batch 调用：累计各 bin 的一阶矩与二阶矩。feats [B,d]，labels [B,1]。"""
        f = feats.detach()
        if f.dim() > 2:
            f = f.reshape(f.size(0), -1)
        d = f.size(1)
        if self.count is None:
            dev = f.device
            self.count = torch.zeros(self.num_bins, device=dev)
            self.s1 = torch.zeros(self.num_bins, d, device=dev)
            self.s2 = torch.zeros(self.num_bins, d, device=dev)
        y = labels.detach().view(-1).cpu().numpy()
        idx = self._bin_index(y)
        for b in np.unique(idx):
            m = torch.from_numpy(idx == b).to(f.device)
            zb = f[m]
            self.count[b] += zb.size(0)
            self.s1[b] += zb.sum(dim=0)
            self.s2[b] += zb.pow(2).sum(dim=0)

    @torch.no_grad()
    def finalize_epoch(self):
        """epoch 末调用：bin 均值/方差 → EMA 跨 epoch → 核平滑 → 缓存校准参数。"""
        valid = self.count > 0
        if int(valid.sum()) == 0:
            return
        n = self.count.clamp_min(1.0).view(-1, 1)
        mu = self.s1 / n                                                 # [B, d]
        var = (self.s2 / n - mu.pow(2)).clamp_min(1e-8)                  # [B, d]
        # 本 epoch 累计量用完即清零（每 epoch 独立统计，跨 epoch 靠 EMA 融合）
        self.count.zero_()
        self.s1.zero_()
        self.s2.zero_()
        a = float(self.momentum)
        if self._mu_run is None:
            # 首个 epoch：EMA 直接以本轮统计起步（不向 0 收缩）
            self._mu_run = mu.clone()
            self._var_run = var.clone()
        else:
            v = valid.view(-1, 1)
            # 本轮有样本的 bin 用 α·旧 + (1-α)·新；本轮无样本的 bin 保留旧统计
            self._mu_run = torch.where(v, a * self._mu_run + (1 - a) * mu, self._mu_run)
            self._var_run = torch.where(v, a * self._var_run + (1 - a) * var, self._var_run)
        self._valid = (self._valid | valid.cpu().numpy()) if self._valid is not None else valid.cpu().numpy()

        # 核平滑：对每个有效 bin，按有效 bin 的核权重重整后加权平均
        mu_np = self._mu_run.cpu().numpy()
        var_np = self._var_run.cpu().numpy()
        valid_mask = self._valid
        cache = {}
        for b in np.where(valid_mask)[0]:
            w = self._kernel[b][valid_mask]
            w = w / max(w.sum(), 1e-12)
            mu_s = (w[:, None] * mu_np[valid_mask]).sum(axis=0)
            var_s = (w[:, None] * var_np[valid_mask]).sum(axis=0)
            ratio = np.sqrt(var_s / var_np[b])
            ratio = np.clip(ratio, RATIO_MIN, RATIO_MAX)
            cache[int(b)] = (mu_np[b], mu_s, ratio.astype(np.float32))
        self._cache = cache
        self._ready = True

    def ready(self):
        return self._ready

    def calibrate(self, feats, labels):
        """训练期校准（式 6 的对角形式）：z̃ = ratio_b ⊙ (z-µ_b) + µ̃_b。
        无缓存统计的 bin 样本原样通过；系数全部 detach，梯度只经特征本身回传。"""
        f = feats if feats.dim() == 2 else feats.reshape(feats.size(0), -1)
        y = labels.detach().view(-1).cpu().numpy()
        idx = self._bin_index(y)
        out = f.clone()
        for b, (mu_b, mu_s, ratio) in self._cache.items():
            m = idx == b
            if not m.any():
                continue
            mt = torch.from_numpy(ratio).to(device=f.device, dtype=f.dtype)
            mu_t = torch.tensor(mu_b, dtype=f.dtype, device=f.device)
            mu_s_t = torch.tensor(mu_s, dtype=f.dtype, device=f.device)
            out[m] = (f[m] - mu_t) * mt + mu_s_t
        return out
