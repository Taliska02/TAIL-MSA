#!/bin/bash
# MOSI roberta-large 三种子补齐：s1112+s1113 串行（与 MOSEI 探路并行，控制显存）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python

$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 --cis_alpha 0.3 --tag rlarge --seed 1112 > log_TAIL_rlarge_s1112.log 2>&1
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 --cis_alpha 0.3 --tag rlarge --seed 1113 > log_TAIL_rlarge_s1113.log 2>&1
echo TRAIN_ALL_DONE
$P tail/evaluate.py --variant ldw_rlarge --ckpt pt_tail/DLFmosi_ldw_rlarge_s1112.pth --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
$P tail/evaluate.py --variant ldw_rlarge --ckpt pt_tail/DLFmosi_ldw_rlarge_s1113.pth --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
echo SEEDS_DONE
