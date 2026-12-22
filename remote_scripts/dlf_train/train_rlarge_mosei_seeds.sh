#!/bin/bash
# MOSEI roberta-large 三种子补齐：s1112+s1113 双跑并行（s1111 已完成）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python

$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 --cis_alpha 0.3 --tag mosei_rlarge --seed 1112 > log_TAIL_mosei_rlarge_s1112.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 --cis_alpha 0.3 --tag mosei_rlarge --seed 1113 > log_TAIL_mosei_rlarge_s1113.log 2>&1 &
PB=$!
wait $PA $PB
echo TRAIN_ALL_DONE
$P tail/evaluate.py --variant ldw_mosei_rlarge --ckpt pt_tail/DLFmosei_ldw_mosei_rlarge_s1112.pth --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl
$P tail/evaluate.py --variant ldw_mosei_rlarge --ckpt pt_tail/DLFmosei_ldw_mosei_rlarge_s1113.pth --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl
echo SEEDS_DONE
