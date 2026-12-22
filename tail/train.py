# -*- coding: utf-8 -*-
"""TAIL 训练入口（在 DLF 根目录运行）：
python tail/train.py --loss_variant base|ldw|bmc|dist --dataset mosi --seed 1111 [--max_epochs 3]"""
import os
import sys
import argparse

# 保证能 import DLF 根目录下的 config/data_loader/trains 等模块
_DLF_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DLF_ROOT not in sys.path:
    sys.path.insert(0, _DLF_ROOT)

from tail.run import DLF_run


def parse_args():
    ap = argparse.ArgumentParser(description='DLF TAIL 不平衡回归损失变体训练')
    ap.add_argument('--loss_variant', choices=['base', 'ldw', 'bmc', 'dist', 'ldw_hier', 'ldw_disc', 'fds', 'sampler', 'cl'], default='base',
                    help='base=原始行为（仅加尾部指标），ldw/ldw_hier/bmc/dist/ldw_disc/fds/sampler/cl 为各变体')
    ap.add_argument('--dataset', default='mosi', choices=['mosi', 'mosei', 'simsv2'])
    ap.add_argument('--seed', type=int, default=1111)
    ap.add_argument('--max_epochs', type=int, default=0, help='快速验证用硬上限，0 表示不启用')
    ap.add_argument('--ldw_bandwidth', type=float, default=0.5, help='LDW/Dist 核宽')
    ap.add_argument('--ldw_bins', type=int, default=60, help='[-3,3] 等宽 bin 数')
    ap.add_argument('--bmc_tau', type=float, default=0.2, help='BMC softmax 温度')
    ap.add_argument('--bmc_sigma', type=float, default=1.0, help='BMC 噪声尺度初值')
    ap.add_argument('--dist_lambda', type=float, default=1.0, help='DistLoss 分布距离项权重')
    ap.add_argument('--dist_reg', type=float, default=0.1, help='可微排序正则强度')
    ap.add_argument('--tag', default='', help='实验标签（如带宽 h025/h10），拼入输出文件名防覆盖')
    ap.add_argument('--hier_lambda', type=float, default=0.25, help='ldw_disc：层级损失的 LDW 加权折扣系数')
    ap.add_argument('--fds_momentum', type=float, default=0.9, help='fds：统计量跨 epoch EMA 动量')
    ap.add_argument('--fds_start', type=int, default=1, help='fds：epoch 数大于该值后启用特征校准')
    ap.add_argument('--sampler_tau', type=float, default=1.0, help='sampler：重采样权重 (1/p̃)^τ 的温度')
    ap.add_argument('--cl_lambda', type=float, default=1.0, help='cl：对比损失权重')
    ap.add_argument('--cl_tau', type=float, default=0.1, help='cl：对比温度')
    ap.add_argument('--cl_sigma', type=float, default=1.0, help='cl：标签亲和带宽')
    ap.add_argument('--molan_mode', choices=['', 'raw', '01'], default='',
                    help='molan（C2）：块级动态去噪强度形式，空=关闭；raw=式(5)原样 σ∈[-1,1]，01=(1+σ)/2∈[0,1]')
    ap.add_argument('--molan_gamma', type=float, default=1.0,
                    help='molan：编辑强度 γ（σ_eff=1-γ+γ·σ；1=原式全强度）')
    ap.add_argument('--molan_scope', choices=['all', 'lfa'], default='all',
                    help="molan：缝合范围（all=源头上编辑；lfa=仅 LFA/预测路径编辑，重构/解耦保留原始特征）")
    ap.add_argument('--unc_mode', choices=['', 'on'], default='',
                    help='unc（C3）：TAME 不确定性门控，空=关闭')
    ap.add_argument('--unc_lambda', type=float, default=1.0, help='unc：不确定性先验对静态门的调制强度 λ')
    ap.add_argument('--mixup_alpha', type=float, default=0.0, help='mixup（C4）：Beta(α,α) 混合强度，0=关闭')
    ap.add_argument('--focal_gamma', type=float, default=0.0, help='focal-R（D2）：误差幂指数 γ（Lf=|e|^(1+γ) 密度加权），0=关闭')
    ap.add_argument('--noise_sigma', type=float, default=0.0, help='D4 噪声注入：训练期音/视特征高斯噪声 σ，0=关闭')
    ap.add_argument('--moddrop_p', type=float, default=0.0, help='D5 ModDrop：训练期模态级置零概率 p，0=关闭')
    ap.add_argument('--calib_head', action='store_true', help='C7 残差校准头：zero-start 加法模块（tan门控 MLP 叠加在最终 logit）')
    ap.add_argument('--drop_components', type=str, default='', help='删除的 DLF 监督组件（逗号分隔：hetero,c,recon,sr,sim,ort），空=完整 DLF')
    ap.add_argument('--ldw_reflection', action='store_true', help='LDW 扩展：反射边界核（镜像补全边界泄漏，修正强负堆积边界的密度偏差）')
    ap.add_argument('--ldw_adaptive', action='store_true', help='LDW 扩展：Silverman 自适应核宽（bandwidth 被忽略，h=0.9·min(σ,IQR/1.34)·n^(-1/5)）')
    ap.add_argument('--rdrop_alpha', type=float, default=0.0, help='D3 R-Drop：双前向一致性权重（0=关闭；建议 1.0）')
    ap.add_argument('--transformers', type=str, default='bert', help='文本编码器族（bert/roberta）')
    ap.add_argument('--pretrained', type=str, default='bert-base-uncased', help='文本 backbone（如 roberta-base）')
    ap.add_argument('--feature_path', type=str, default='', help='覆盖数据 pkl 路径（如 roberta 版 aligned_50_roberta.pkl）')
    ap.add_argument('--learning_rate', type=float, default=0.0, help='覆盖学习率（0=用 config 默认；roberta 微调建议 2e-5）')
    ap.add_argument('--cis_alpha', type=float, default=0.0, help='CIS：val-best 复合选择标准 alpha（主档MAE+alpha*强负MAE，0=还原 Loss 标准）')
    ap.add_argument('--snba_lambda', type=float, default=0.0, help="SNBA：强负单边边界锚定权重（0=关闭；建议 0.5）")
    ap.add_argument('--snba_margin', type=float, default=0.3, help="SNBA：死区 margin m（pred-(y+m) 的 relu 罚）")
    ap.add_argument('--gpu_ids', type=int, nargs='+', default=[0])
    return ap.parse_args()


if __name__ == '__main__':
    a = parse_args()
    config = {
        'loss_variant': a.loss_variant,
        'ldw_bandwidth': a.ldw_bandwidth,
        'ldw_bins': a.ldw_bins,
        'bmc_tau': a.bmc_tau,
        'bmc_sigma': a.bmc_sigma,
        'dist_lambda': a.dist_lambda,
        'dist_reg': a.dist_reg,
        'hier_lambda': a.hier_lambda,
        'fds_momentum': a.fds_momentum,
        'fds_start': a.fds_start,
        'sampler_tau': a.sampler_tau,
        'cl_lambda': a.cl_lambda,
        'cl_tau': a.cl_tau,
        'cl_sigma': a.cl_sigma,
        'molan_mode': a.molan_mode,
        'molan_gamma': a.molan_gamma,
        'molan_scope': a.molan_scope,
        'unc_mode': a.unc_mode,
        'unc_lambda': a.unc_lambda,
        'mixup_alpha': a.mixup_alpha,
        'focal_gamma': a.focal_gamma,
        'noise_sigma': a.noise_sigma,
        'moddrop_p': a.moddrop_p,
        'calib_head': a.calib_head,
        'drop_components': a.drop_components,
        'ldw_reflection': a.ldw_reflection,
        'ldw_adaptive': a.ldw_adaptive,
        'rdrop_alpha': a.rdrop_alpha,
        'transformers': a.transformers,
        'pretrained': a.pretrained,
        'tail_tag': a.tag,
        'tail_pt_dir': './pt_tail',
    }
    if a.feature_path:
        config['featurePath'] = a.feature_path
    if a.learning_rate > 0:
        config['learning_rate'] = a.learning_rate
    config['cis_alpha'] = a.cis_alpha
    config['snba_lambda'] = a.snba_lambda
    config['snba_margin'] = a.snba_margin
    if a.max_epochs > 0:
        config['tail_max_epochs'] = a.max_epochs
    DLF_run(dataset_name=a.dataset, config=config, seeds=[a.seed], gpu_ids=a.gpu_ids,
               model_save_dir="./pt", res_save_dir="./result", log_dir="./log/tail",
               mode='train', is_training=True)
