# -*- coding: utf-8 -*-
"""DLF 训练器（TAIL 变体版）：以 trains/singleTask/DLF.py 为基线复制修改。
改动点（其余逐行保持原样，base 路径行为与原版一致）：
1. 新增 loss_variant: base|ldw|bmc|dist，只替换最终输出损失 Lf（loss_task_all）的算法；
2. do_test 输出尾部指标 NegIR / Neg-F1（base 也输出，供基线尾部指标使用）；
3. 新增可选 tail_max_epochs（快速验证用硬上限），不传则不生效，不影响原训练协议；
4. 模型保存目录改用 args.tail_pt_dir（默认 ./pt_tail），避免覆盖基线 ./pt 下的模型。"""
import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from trains.utils import MetricsTop, dict_to_str
from trains.singleTask.HingeLoss import HingeLoss
from tail.loss_variants import LDWWeighter, BMCLoss, DistLossTerm, label_kde_density
from tail.fds import FDSModule
from tail.tail_metrics import neg_tail_metrics

logger = logging.getLogger('MMSA')


class MSE(nn.Module):
    # 原版同款 MSE（重建/特异性损失用）
    def __init__(self):
        super(MSE, self).__init__()

    def forward(self, pred, real):
        diffs = torch.add(real, -pred)
        n = torch.numel(diffs.data)
        mse = torch.sum(diffs.pow(2)) / n
        return mse


class DLFTrainer():
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss()
        self.cosine = nn.CosineEmbeddingLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.MSE = MSE()
        self.sim_loss = HingeLoss()
        # ---- TAIL：损失变体设置 ----
        self.loss_variant = getattr(args, 'loss_variant', 'base')
        self.hier_lambda = float(getattr(args, 'hier_lambda', 0.25))  # ldw_disc 用
        self.fds = None               # fds 用（惰性初始化）
        self.fds_momentum = float(getattr(args, 'fds_momentum', 0.9))
        self.fds_start = int(getattr(args, 'fds_start', 1))  # epoch > fds_start 后启用校准（需先有一轮统计）
        self.cl_lambda = float(getattr(args, 'cl_lambda', 1.0))   # cl 用
        self.cl_tau = float(getattr(args, 'cl_tau', 0.1))          # cl 对比温度
        self.cl_sigma = float(getattr(args, 'cl_sigma', 1.0))      # cl 标签亲和带宽
        self.unc_on = bool(str(getattr(args, 'unc_mode', '') or ''))  # C3 TAME 不确定性门控开关
        self.mix_alpha = float(getattr(args, 'mixup_alpha', 0.0) or 0.0)  # C4 mixup Beta(α,α)
        self.noise_sigma = float(getattr(args, 'noise_sigma', 0.0) or 0.0)  # D4 噪声注入
        self.moddrop_p = float(getattr(args, 'moddrop_p', 0.0) or 0.0)  # D5 ModDrop
        # 组件删除：删除 DLF 的部分监督组件（逗号分隔，可多选）
        # hetero=三模态层级头监督(3l+v+a) / c=共享头监督 / recon=重构 / sr=specific重构 / sim=triplet / ort=正交
        # 删除 = 该损失项置零（对应分支参数无梯度，预测路径前向无函数依赖，安全）；
        # 空串 = 完整 A，逐位不变
        self.drop_set = set(s.strip() for s in str(getattr(args, 'drop_components', '') or '').split(',') if s.strip())
        if self.drop_set:
            logger.info(f"TAIL: 删除组件 {sorted(self.drop_set)}")
        # D3 R-Drop：rdrop_alpha>0 时同 batch 双前向（dropout 随机性不同），
        # task 损失取两次前向均值 + 对称 stop-grad MSE 一致性项（仅作用最终 logit，
        # 自监督 recon/sr/sim/ort 保持单次前向——最小扰动）。
        # 与 LDW 的通路完全正交：不碰权重分布、不碰特征流、不碰融合。
        self.rdrop_alpha = float(getattr(args, 'rdrop_alpha', 0.0))
        if self.rdrop_alpha > 0:
            logger.info(f"TAIL D3 R-Drop: alpha={self.rdrop_alpha}（双前向一致性）")
        # LDW 扩展：ldw_reflection=True 时 LDWWeighter 用反射边界核；ldw_adaptive=True 时
        # bandwidth 传 -1 触发 Silverman 自适应（两者只影响训练期权重分布，eval 路径不变）
        if self.loss_variant in ('ldw', 'ldw_hier', 'ldw_disc', 'sampler') and bool(getattr(args, 'ldw_reflection', False)):
            logger.info("TAIL: reflection boundary kernel ON")
        if self.noise_sigma > 0:
            logger.info(f"TAIL noise-inject: sigma={self.noise_sigma}（训练期音/视特征高斯噪声）")
        if self.moddrop_p > 0:
            logger.info(f"TAIL moddrop: p={self.moddrop_p}（训练期模态级置零）")
        self.focal_gamma = float(getattr(args, 'focal_gamma', 0.0) or 0.0)  # D2 focal-R 误差幂
        if self.focal_gamma > 0:
            logger.info(f"TAIL focal-R: gamma={self.focal_gamma}（逐样本误差幂 |e|^(1+γ)，密度权重不变）")
        # SNBA：强负边界锚定（Strong-Negative Boundary Anchor）——对 y<-2 样本罚单边上吸
        # relu(pred-(y+m))：只对抗「强负预测被吸向弱负区」的系统性收缩，允许向下过冲，
        # 带死区 m（小误差不罚）。几何约束而非密度修正/再加权，不碰特征流与保护伞监督。
        self.snba_lambda = float(getattr(args, 'snba_lambda', 0.0) or 0.0)
        self.snba_margin = float(getattr(args, 'snba_margin', 0.3))
        if self.snba_lambda > 0:
            logger.info(f"TAIL SNBA: lambda={self.snba_lambda} margin={self.snba_margin}（强负单边边界锚定）")
        if self.mix_alpha > 0:
            logger.info(f"TAIL mixup: alpha={self.mix_alpha}（音/视输入凸混合+标签同步混合，文本锚定不动）")
        self.lf_weighter = None      # ldw 用
        self.dist_term = None        # dist 用（do_train 里用训练集标签初始化）
        if self.loss_variant == 'bmc':
            self.bmc = BMCLoss(init_noise_sigma=getattr(args, 'bmc_sigma', 1.0),
                               tau=getattr(args, 'bmc_tau', 0.2)).to(args.device)

    # ---- TAIL：最终输出损失 Lf（base 走原始 nn.L1Loss，行为不变） ----
    def _lf_loss(self, logit, labels):
        if self.loss_variant in ('ldw', 'ldw_hier', 'ldw_disc', 'sampler'):
            # 逐样本 MAE 乘 1/p̃(y)，权重按 batch 归一化
            return self._wmae(logit, labels)
        if self.loss_variant == 'bmc':
            return self.bmc(logit, labels)
        if self.loss_variant == 'dist':
            return self.dist_term(logit, labels)
        return self.criterion(logit, labels)          # base：原始行为

    def _wmae(self, logit, labels):
        """TAIL：LDW 加权 MAE（1/p̃(y)，batch 归一化），ldw/ldw_hier 共用。
        focal_gamma>0 时误差项做幂变换 |e|^(1+γ)（D2 focal-R，误差驱动下调易样本梯度，
        与密度驱动的 w 机制正交；γ=0 精确还原纯 LDW 加权）。"""
        per = (logit - labels).abs().view(-1)
        if self.focal_gamma > 0:
            per = per.pow(1.0 + self.focal_gamma)
        w = self.lf_weighter.batch_weights(labels).view(-1)
        return (w * per).mean()

    def _wmae_lam(self, logit, labels, lam):
        """TAIL：ldw_disc 层级项专用——逐样本权重 = (1-λ)·1 + λ·w_LDW(y)。
        λ=0 层级项退为普通 MAE，λ=1 精确等于 ldw_hier。"""
        per = (logit - labels).abs().view(-1)
        w = self.lf_weighter.batch_weights(labels).view(-1)
        w = (1.0 - lam) + lam * w
        return (w * per).mean()

    def _snba_loss(self, logit, labels):
        """SNBA 强负边界锚定——y<-2 样本的单边 hinge relu(pred-(y+m))。
        仅罚「预测高于 真值+m」的上吸（收缩方向），向下过冲不罚，死区 m 内不罚。"""
        y = labels.reshape(-1)
        mask = y < -2.0
        if mask.sum() == 0:
            return logit.new_zeros(())
        p = logit.reshape(-1)[mask]
        yt = y[mask]
        return F.relu(p - (yt + self.snba_margin)).mean()

    def _final_head(self, net, feat):
        """TAIL：复现 model.forward 末段投影头（proj1→relu→dropout→proj2→残差→out_layer），
        供 fds 变体用校准后的特征重算最终输出。仅 fds 路径调用，base 不经过。"""
        hs_proj = net.proj2(
            F.dropout(F.relu(net.proj1(feat), inplace=True),
                      p=net.output_dropout, training=net.training))
        hs_proj = hs_proj + feat
        return net.out_layer(hs_proj)

    def _cl_loss(self, feat, labels):
        """TAIL：连续标签亲和度加权对比损失（cl 变体，C1 候选）。
        分类 SupCon 的连续版适配：样本 i 的正类权重
        w_ij = exp(-(y_i-y_j)²/(2σ²))，损失 = -Σ_i Σ_j w_ij·log softmax_j(z_i·z_j/τ) / Σ_j w_ij。
        出自 DashFusion(TNNLS'25)/InstMoE/BC-MLF(FTCL，连续情感亲和同款) 的多源同类模块。"""
        z = F.normalize(feat.reshape(feat.size(0), -1), dim=1)
        b = z.size(0)
        if b < 2:
            return z.new_zeros(())
        y = labels.view(-1)
        sim = z.matmul(z.t()) / self.cl_tau                                  # [B, B]
        eye = torch.eye(b, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(eye, -1e9)
        aff = torch.exp(-((y.view(-1, 1) - y.view(1, -1)) ** 2) / (2 * self.cl_sigma ** 2))
        aff = aff.masked_fill(eye, 0)
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        loss = -(aff * log_prob).sum(dim=1) / aff.sum(dim=1).clamp_min(1e-8)
        return loss.mean()

    def do_train(self, model, dataloader, return_epoch_results=False):

        # ---- TAIL：sampler 变体（S3 采样级）——训练集按 (1/p̃(y))^τ 重采样，epoch 大小不变；
        # 堆叠形式：Lf 保持 LDW 加权（A+LDW+CIS），重采样只改 batch 构成；valid/test 不变 ----
        if self.loss_variant == 'sampler':
            from torch.utils.data import DataLoader, WeightedRandomSampler
            old = dataloader['train']
            train_labels = old.dataset.labels['M'].reshape(-1)
            centers, dens = label_kde_density(
                train_labels,
                num_bins=int(getattr(self.args, 'ldw_bins', 60)),
                bandwidth=float(getattr(self.args, 'ldw_bandwidth', 0.5)))
            width = (centers[1] - centers[0])
            bin_idx = np.clip(np.floor((train_labels + 3.0) / width), 0, len(centers) - 1).astype(np.int64)
            w_bin = (1.0 / dens) ** float(getattr(self.args, 'sampler_tau', 1.0))
            weights = torch.tensor(w_bin[bin_idx], dtype=torch.double)
            sampler = WeightedRandomSampler(weights, num_samples=len(train_labels), replacement=True)
            dataloader['train'] = DataLoader(old.dataset, batch_size=old.batch_size, sampler=sampler,
                                             num_workers=old.num_workers)
            logger.info(f"TAIL sampler: rebuilt train loader with tau="
                        f"{getattr(self.args, 'sampler_tau', 1.0)}, weight range "
                        f"[{w_bin.min():.2f}, {w_bin.max():.2f}]")

        # 0: DLF model
        params = model[0].parameters()

        optimizer = optim.Adam(params, lr=self.args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, verbose=True, patience=self.args.patience)

        epochs, best_epoch = 0, 0
        if return_epoch_results:
            epoch_results = {
                'train': [],
                'valid': [],
                'test': []
            }
        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else 0

        # ---- TAIL：依赖训练集标签离线统计的变体初始化（base 跳过，不消耗随机数） ----
        if self.loss_variant in ('ldw', 'ldw_hier', 'ldw_disc', 'sampler'):
            train_labels_np = dataloader['train'].dataset.labels['M'].reshape(-1)
            if self.loss_variant in ('ldw', 'ldw_hier', 'ldw_disc', 'sampler'):
                _bw = -1.0 if bool(getattr(self.args, 'ldw_adaptive', False)) else float(getattr(self.args, 'ldw_bandwidth', 0.5))
                if bool(getattr(self.args, 'ldw_adaptive', False)):
                    logger.info("TAIL b-full: Silverman adaptive bandwidth ON")
                _ymin, _ymax = (-1.0, 1.0) if str(getattr(self.args, 'dataset_name', '')).startswith('sims') else (-3.0, 3.0)
                self.lf_weighter = LDWWeighter(
                    train_labels_np,
                    y_min=_ymin, y_max=_ymax,
                    num_bins=int(getattr(self.args, 'ldw_bins', 60)),
                    bandwidth=_bw,
                    reflection=bool(getattr(self.args, 'ldw_reflection', False)))
            else:
                self.dist_term = DistLossTerm(
                    train_labels_np,
                    lam=float(getattr(self.args, 'dist_lambda', 1.0)),
                    reg_strength=float(getattr(self.args, 'dist_reg', 0.1)),
                    num_bins=int(getattr(self.args, 'ldw_bins', 60)),
                    bandwidth=float(getattr(self.args, 'ldw_bandwidth', 0.5)),
                    reflection=bool(getattr(self.args, 'ldw_reflection', False)))

        net = []
        net_DLF = model[0]
        net.append(net_DLF)
        model = net

        while True:
            epochs += 1
            y_pred, y_true = [], []
            for mod in model:
                mod.train()

            train_loss = 0.0
            left_epochs = self.args.update_epochs
            with tqdm(dataloader['train']) as td:
                for batch_data in td:

                    if left_epochs == self.args.update_epochs:
                        optimizer.zero_grad()
                    left_epochs -= 1
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)

                    # ---- TAIL：mixup 变体（C4，S1 数据级）——文本锚定的多模态凸混合。
                    # 仅训练期对音/视输入做 λ~Beta(α,α) 凸混合（文本为 token id 无法线性混合，
                    # 且保持语言主导叙事），标签同步混合，后续全部损失项对混合标签计算；
                    # mixup_alpha=0 时逐位关闭。valid/test 不经过此路径 ----
                    if self.mix_alpha > 0:
                        lam = float(np.random.beta(self.mix_alpha, self.mix_alpha))
                        perm = torch.randperm(labels.size(0), device=labels.device)
                        audio = lam * audio + (1.0 - lam) * audio[perm]
                        vision = lam * vision + (1.0 - lam) * vision[perm]
                        labels = lam * labels + (1.0 - lam) * labels[perm]

                    # ---- TAIL：D4 噪声注入——训练期对音/视输入特征加高斯噪声
                    #（与 mixup 不同：不混合样本、不稀释尾部，仅输入扰动练鲁棒；
                    # 文本 token 不加噪。noise_sigma=0 逐位关闭）----
                    if self.noise_sigma > 0:
                        audio = audio + self.noise_sigma * torch.randn_like(audio)
                        vision = vision + self.noise_sigma * torch.randn_like(vision)

                    # ---- TAIL：D5 ModDrop——训练期以概率 p 将整个模态特征置零
                    #（per-sample 独立伯努利，练融合层对模态缺失的鲁棒；
                    # 与模型内部 token 级 embed_dropout 不同层不同机制。文本不 drop
                    #（保语言主导）。moddrop_p=0 逐位关闭）----
                    if self.moddrop_p > 0:
                        _bv = labels.size(0)
                        _mv = (torch.rand(_bv, 1, 1, device=labels.device) > self.moddrop_p).float()
                        _ma = (torch.rand(_bv, 1, 1, device=labels.device) > self.moddrop_p).float()
                        vision = vision * _mv
                        audio = audio * _ma

                    output = model[0](text, audio, vision)
                    # ---- TAIL：D3 R-Drop 双前向（dropout 随机性提供两次随机视角）----
                    output2 = model[0](text, audio, vision) if self.rdrop_alpha > 0 else None

                    # task loss
                    # ---- TAIL：Lf 按变体计算（base 为原始 MAE，逐位一致） ----
                    if self.loss_variant == 'fds':
                        # fds：先累计本 batch 特征统计；统计就绪后用校准特征重算 Lf
                        if self.fds is None:
                            self.fds = FDSModule(momentum=self.fds_momentum,
                                                 num_bins=int(getattr(self.args, 'ldw_bins', 60)),
                                                 bandwidth=float(getattr(self.args, 'ldw_bandwidth', 0.5)))
                        self.fds.update_stats(output['feat_final'], labels)
                        if self.fds.ready() and epochs > self.fds_start:
                            feat_cal = self.fds.calibrate(output['feat_final'], labels)
                            loss_task_all = self.criterion(self._final_head(model[0], feat_cal), labels)
                        else:
                            loss_task_all = self.criterion(output['output_logit'], labels)
                    else:
                        loss_task_all = self._lf_loss(output['output_logit'], labels)
                        if output2 is not None:
                            loss_task_all = 0.5 * (loss_task_all + self._lf_loss(output2['output_logit'], labels))

                    # ---- SNBA：叠加在 Lf 之上的强负单边边界锚定（任意 loss_variant 可组合） ----
                    if self.snba_lambda > 0:
                        _snba = self._snba_loss(output['output_logit'], labels)
                        if output2 is not None:
                            _snba = 0.5 * (_snba + self._snba_loss(output2['output_logit'], labels))
                        loss_task_all = loss_task_all + self.snba_lambda * _snba

                    # ---- TAIL：ldw_hier 将层级回归损失（common + 三模态层级，监督标签同 Lf）
                    # 同样按 LDW 1/p̃(y) 加权；ldw_disc 为折扣版（层级项乘 hier_lambda，Lf 全强度）；
                    # 其余变体保持原始 nn.L1Loss，路径逐位不变 ----
                    if self.loss_variant == 'ldw_hier':
                        loss_task_l_hetero = self._wmae(output['logits_l_hetero'], labels)
                        loss_task_v_hetero = self._wmae(output['logits_v_hetero'], labels)
                        loss_task_a_hetero = self._wmae(output['logits_a_hetero'], labels)
                        loss_task_c = self._wmae(output['logits_c'], labels)
                    elif self.loss_variant == 'ldw_disc':
                        _lw = self.hier_lambda
                        loss_task_l_hetero = self._wmae_lam(output['logits_l_hetero'], labels, _lw)
                        loss_task_v_hetero = self._wmae_lam(output['logits_v_hetero'], labels, _lw)
                        loss_task_a_hetero = self._wmae_lam(output['logits_a_hetero'], labels, _lw)
                        loss_task_c = self._wmae_lam(output['logits_c'], labels, _lw)
                    else:
                        loss_task_l_hetero = self.criterion(output['logits_l_hetero'], labels)
                        loss_task_v_hetero = self.criterion(output['logits_v_hetero'], labels)
                        loss_task_a_hetero = self.criterion(output['logits_a_hetero'], labels)
                        loss_task_c = self.criterion(output['logits_c'], labels)
                        if output2 is not None:
                            # 层级/c 头同为强负保护项，task 侧一致训练（各取两前向均值）
                            loss_task_l_hetero = 0.5 * (loss_task_l_hetero + self.criterion(output2['logits_l_hetero'], labels))
                            loss_task_v_hetero = 0.5 * (loss_task_v_hetero + self.criterion(output2['logits_v_hetero'], labels))
                            loss_task_a_hetero = 0.5 * (loss_task_a_hetero + self.criterion(output2['logits_a_hetero'], labels))
                            loss_task_c = 0.5 * (loss_task_c + self.criterion(output2['logits_c'], labels))

                    # ---- TAIL：组件删除——被删项置零（分支参数失去梯度来源） ----
                    _zero = torch.zeros(1, device=labels.device)
                    if 'hetero' in self.drop_set:
                        loss_task_l_hetero = loss_task_v_hetero = loss_task_a_hetero = _zero
                    if 'c' in self.drop_set:
                        loss_task_c = _zero

                    # total MSA loss L_msa
                    loss_task = 1* (1 * loss_task_all + 1*loss_task_c  + 3 * loss_task_l_hetero + 1*loss_task_v_hetero + 1*loss_task_a_hetero)

                    # ---- TAIL：cl 变体在共享头特征上加标签亲和对比项（C1），其余变体零改动 ----
                    if self.loss_variant == 'cl':
                        loss_task = loss_task + self.cl_lambda * self._cl_loss(output['feat_c'], labels)

                    # ---- TAIL：unc 变体（C3）——Prophet Heads GNLL 辅助损失（TAME 式 8/14，
                    # 权重 (1/3)Σ 即均值），同时校准 s 并给各模态表征辅助梯度；其余变体零改动 ----
                    if self.unc_on:
                        mu_p, s_p = output['prophet_mu'], output['prophet_s']
                        loss_ph = (0.5 * torch.exp(-s_p) * (labels - mu_p) ** 2 + 0.5 * s_p).mean()
                        loss_task = loss_task + loss_ph

                    # ---- TAIL：D3 R-Drop 一致性项——对称 stop-grad MSE（仅最终 logit）----
                    if self.rdrop_alpha > 0:
                        _cons = 0.5 * (output['output_logit'] - output2['output_logit'].detach()) ** 2 \
                              + 0.5 * (output2['output_logit'] - output['output_logit'].detach()) ** 2
                        loss_task = loss_task + self.rdrop_alpha * _cons.mean()

                    # reconstruction loss L_r
                    if 'recon' in self.drop_set:
                        loss_recon = _zero
                    else:
                        loss_recon_l = self.MSE(output['recon_l'], output['origin_l'])
                        loss_recon_v = self.MSE(output['recon_v'], output['origin_v'])
                        loss_recon_a = self.MSE(output['recon_a'], output['origin_a'])
                        loss_recon = loss_recon_l + loss_recon_v + loss_recon_a

                    # specific loss L_s
                    if 'sr' in self.drop_set:
                        loss_s_sr = _zero
                    else:
                        loss_sl_slr = self.MSE(output['s_l'].permute(1, 2, 0), output['s_l_r'])
                        loss_sv_slv = self.MSE(output['s_v'].permute(1, 2, 0), output['s_v_r'])
                        loss_sa_sla = self.MSE(output['s_a'].permute(1, 2, 0), output['s_a_r'])
                        loss_s_sr = loss_sl_slr + loss_sv_slv + loss_sa_sla

                    # ort loss L_o
                    if 'ort' in self.drop_set:
                        loss_ort = _zero
                    else:
                        if self.args.dataset_name in ('mosi', 'simsv2'):
                            num = 50
                        elif self.args.dataset_name == 'mosei':
                            num = 10

                        cosine_similarity_s_c_l = self.cosine(output['s_l'].reshape(-1, num), output['c_l'].reshape(-1, num), torch.tensor([-1]).cuda())
                        cosine_similarity_s_c_v = self.cosine(output['s_v'].reshape(-1, num), output['c_v'].reshape(-1, num), torch.tensor([-1]).cuda())
                        cosine_similarity_s_c_a = self.cosine(output['s_a'].reshape(-1, num), output['c_a'].reshape(-1, num), torch.tensor([-1]).cuda())

                        loss_ort = cosine_similarity_s_c_l + cosine_similarity_s_c_v + cosine_similarity_s_c_a

                    # triplet margin loss L_m
                    if 'sim' in self.drop_set:
                        loss_sim = _zero
                    else:
                        c_l, c_v, c_a = output['c_l_sim'], output['c_v_sim'], output['c_a_sim']
                        ids, feats = [], []
                        for i in range(labels.size(0)):
                            feats.append(c_l[i].view(1, -1))
                            feats.append(c_v[i].view(1, -1))
                            feats.append(c_a[i].view(1, -1))
                            ids.append(labels[i].view(1, -1))
                            ids.append(labels[i].view(1, -1))
                            ids.append(labels[i].view(1, -1))
                        feats = torch.cat(feats, dim=0)
                        ids = torch.cat(ids, dim=0)
                        loss_sim = self.sim_loss(ids, feats)

                    #overall loss L_DLF
                    combined_loss = loss_task + (loss_s_sr + loss_recon + (loss_sim+loss_ort) * 0.1) * 0.1

                    combined_loss.backward()

                    if self.args.grad_clip != -1.0:
                        params = list(model[0].parameters())

                        nn.utils.clip_grad_value_(params, self.args.grad_clip)

                    train_loss += combined_loss.item()

                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())
                    if not left_epochs:
                        optimizer.step()
                        left_epochs = self.args.update_epochs
                if not left_epochs:
                    # update
                    optimizer.step()

            # ---- TAIL：fds 每 epoch 末固化统计（EMA 跨 epoch、epoch 内固定，式 6 口径） ----
            if self.loss_variant == 'fds' and self.fds is not None:
                self.fds.finalize_epoch()

            train_loss = train_loss / len(dataloader['train'])
            pred, true = torch.cat(y_pred), torch.cat(y_true)
            train_results = self.metrics(pred, true)
            logger.info(
                f">> Epoch: {epochs} "
                f"TRAIN -({self.args.model_name}) [{epochs - best_epoch}/{epochs}/{self.args.cur_seed}] "
                f">> total_loss: {round(train_loss, 4)} "
                f"{dict_to_str(train_results)}"
            )
            # validation
            val_results = self.do_test(model[0], dataloader['valid'], mode="VAL")
            test_results = self.do_test(model[0], dataloader['test'], mode="TEST")
            # TAIL：逐 epoch 机制分析 dump（val 主档 vs test 尾部 decoupling 曲线），
            # 开关 TAIL_DUMP_EPOCH=1 生效；只写 jsonl，不影响训练行为与确定性
            if os.environ.get('TAIL_DUMP_EPOCH', '0') == '1':
                _dump_dir = getattr(self.args, 'tail_dump_dir', './result/tail')
                os.makedirs(_dump_dir, exist_ok=True)
                _dump_path = os.path.join(
                    _dump_dir,
                    f"epochdump_{getattr(self.args, 'tail_tag', 'x')}_s{getattr(self.args, 'seed_value', 0)}.jsonl")
                _rec = {'epoch': epochs,
                        'val': {k: v for k, v in val_results.items()},
                        'test': {k: v for k, v in test_results.items()}}
                with open(_dump_path, 'a') as _f:
                    _f.write(json.dumps(_rec) + '\n')
            cur_valid = val_results[self.args.KeyEval]
            # ---- CIS：val-best 复合选择标准——主档 MAE + α·强负 MAE。
            # 动机：base/LDW-only 配置的强负收缩系统性存在（F1SNeg 多种子=0），val 主档 Loss 主导
            # checkpoint 选择，强负崩塌时刻也可能被选中；α=0 逐位还原现行为 ----
            _val_alpha = float(getattr(self.args, 'cis_alpha', 0.0))
            if _val_alpha > 0:
                cur_valid = val_results['MAE'] + _val_alpha * val_results.get('MAE_sneg', 0.0)
            scheduler.step(val_results['Loss'])
            # save each epoch model（TAIL：保存到 tail_pt_dir，不覆盖基线 ./pt）
            pt_dir = getattr(self.args, 'tail_pt_dir', './pt_tail')
            os.makedirs(pt_dir, exist_ok=True)
            # TAIL：文件名带 变体/标签/seed 后缀，防并行或顺序训练互相覆盖
            _tag = getattr(self.args, 'tail_tag', '')
            _suffix = (('_' + _tag) if _tag else '') + ('_s%d' % getattr(self.args, 'seed_value', 0))
            # TAIL 磁盘保护：per-epoch checkpoint 默认完全不保存；
            # val-best 与 final 模型保存不受影响。如确需 per-epoch 快照，设 TAIL_SAVE_EPOCH=1
            if os.environ.get('TAIL_SAVE_EPOCH', '0') == '1':
                epoch_ckpt = os.path.join(pt_dir, f"{self.args.dataset_name}_{epochs}{_suffix}.pth")
                torch.save(model[0].state_dict(), epoch_ckpt)
            # TAIL：磁盘保护——默认滚动删除上一个 epoch 的 checkpoint，只留最近一轮与最优模型；
            # 文件清理不影响训练过程与结果；如需与原版一致完整保留，设 args.tail_keep_epoch_ckpts=True
            if not getattr(self.args, 'tail_keep_epoch_ckpts', False):
                prev_ckpt = os.path.join(pt_dir, f"{self.args.dataset_name}_{epochs - 1}{_suffix}.pth")
                if epochs > 1 and os.path.exists(prev_ckpt):
                    os.remove(prev_ckpt)
            # save best model
            isBetter = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if isBetter:
                best_valid, best_epoch = cur_valid, epochs
                # save model（TAIL：best 文件名带变体/标签/seed 后缀，防覆盖）
                model_save_path = os.path.join(pt_dir, f"DLF{self.args.dataset_name}_{self.loss_variant}{_suffix}.pth")
                torch.save(model[0].state_dict(), model_save_path)

            if return_epoch_results:
                train_results["Loss"] = train_loss
                epoch_results['train'].append(train_results)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode="TEST")
                epoch_results['test'].append(test_results)
            # early stop
            if epochs - best_epoch >= self.args.early_stop:
                return epoch_results if return_epoch_results else None
            # ---- TAIL：快速验证用硬性 epoch 上限（不传 tail_max_epochs 则不生效） ----
            if getattr(self.args, 'tail_max_epochs', 0) and epochs >= int(self.args.tail_max_epochs):
                logger.info(f">> TAIL: 达到 max_epochs={self.args.tail_max_epochs}，提前结束训练")
                return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode="VAL", return_sample_results=False):

        model.eval()
        y_pred, y_true = [], []

        eval_loss = 0.0
        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                "Feature_t": [],
                "Feature_a": [],
                "Feature_v": [],
                "Feature_f": [],
            }

        with torch.no_grad():
            with tqdm(dataloader) as td:
                for batch_data in td:
                    vision = batch_data['vision'].to(self.args.device)
                    audio = batch_data['audio'].to(self.args.device)
                    text = batch_data['text'].to(self.args.device)
                    labels = batch_data['labels']['M'].to(self.args.device)
                    labels = labels.view(-1, 1)
                    output = model(text, audio, vision)
                    loss = self.criterion(output['output_logit'], labels)
                    eval_loss += loss.item()
                    y_pred.append(output['output_logit'].cpu())
                    y_true.append(labels.cpu())

        eval_loss = eval_loss / len(dataloader)
        pred, true = torch.cat(y_pred), torch.cat(y_true)

        eval_results = self.metrics(pred, true)
        eval_results["Loss"] = round(eval_loss, 4)
        # ---- TAIL：尾部指标 NegIR / Neg-F1（所有变体包括 base 都输出） ----
        _sneg_th = -0.8 if str(self.args.dataset_name).startswith('sims') else -2.0
        eval_results.update(neg_tail_metrics(pred, true, th=_sneg_th))
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results["Ids"] = ids
            eval_results["SResults"] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
