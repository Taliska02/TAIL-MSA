#!/bin/bash
# robA（val-best 复合标准 α=0.3）三种子补全：s1112/1113
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
ROB="--transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl"

$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 $ROB --learning_rate 2e-5 --cis_alpha 0.3 --tag robA --dataset mosi --seed 1112 > log_TAIL_robA_s1112.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 $ROB --learning_rate 2e-5 --cis_alpha 0.3 --tag robA --dataset mosi --seed 1113 > log_TAIL_robA_s1113.log 2>&1 &
PB=$!
wait $PA $PB
echo EVAL_MARK_S1112
$P tail/evaluate.py --variant ldw_robA --ckpt pt_tail/DLFmosi_ldw_robA_s1112.pth --transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
echo EVAL_MARK_S1113
$P tail/evaluate.py --variant ldw_robA --ckpt pt_tail/DLFmosi_ldw_robA_s1113.pth --transformers roberta --pretrained roberta-base --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
echo SEEDS_DONE
