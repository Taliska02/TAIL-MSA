#!/bin/bash
# 训练/评估命令存档（远端脚本跑完即删，此处按执行记录重建，供复现）
# 环境：AutoDL 4090D，conda env dlf，代码 /root/autodl-tmp/DLF，数据 /root/autodl-tmp/data
# 并行训练须设 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4（容器 cgroup 16 核配额）

# 基线复现（MOSI/MOSEI，官方协议）
# cd /root/autodl-tmp/DLF && /root/miniconda3/envs/dlf/bin/python train.py

# 三种子 + 带宽敏感性（base 与 LDW 变体）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
$P tail/train.py --loss_variant base --dataset mosi --seed 1111
$P tail/train.py --loss_variant base --dataset mosi --seed 1112
$P tail/train.py --loss_variant base --dataset mosi --seed 1113
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1111 --ldw_bandwidth 0.5 --ldw_bins 60
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1112 --ldw_bandwidth 0.5 --ldw_bins 60
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1113 --ldw_bandwidth 0.5 --ldw_bins 60
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1111 --ldw_bandwidth 0.25 --ldw_bins 60 --tag h025
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1111 --ldw_bandwidth 1.0 --ldw_bins 60 --tag h10
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1112 --ldw_bandwidth 1.0 --ldw_bins 60 --tag h10
$P tail/train.py --loss_variant ldw --dataset mosi --seed 1113 --ldw_bandwidth 1.0 --ldw_bins 60 --tag h10

# 层级 LDW（ldw_hier）
$P tail/train.py --loss_variant ldw_hier --dataset mosi --seed 1111 --ldw_bandwidth 1.0 --ldw_bins 60

# 评估（新尾部指标 + 分桶 MAE + 逐样本预测）
# $P tail/evaluate.py --variant base_s1112 --ckpt pt_tail/DLFmosi_base_s1112.pth
# （evaluate.py 参数名以代码为准，--variant/--ckpt 两段式命名防覆盖）
