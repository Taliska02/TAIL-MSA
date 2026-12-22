#!/bin/bash
# MOSEI base 三种子补齐：s1112 + s1113 双跑并行（与 s1111 探路同协议）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
ROB="--dataset mosei --transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl --learning_rate 2e-5"
ALPHA="--cis_alpha 0.3"

$P tail/train.py --loss_variant base $ROB $ALPHA --tag mosei_robb --seed 1112 > log_TAIL_mosei_robb_s1112.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant base $ROB $ALPHA --tag mosei_robb --seed 1113 > log_TAIL_mosei_robb_s1113.log 2>&1 &
PB=$!
wait $PA $PB
echo TRAIN_ALL_DONE
$P tail/evaluate.py --variant base_mosei_robb --ckpt pt_tail/DLFmosei_base_mosei_robb_s1112.pth --dataset mosei --transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl
$P tail/evaluate.py --variant base_mosei_robb --ckpt pt_tail/DLFmosei_base_mosei_robb_s1113.pth --dataset mosei --transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl
echo SEEDS_DONE
