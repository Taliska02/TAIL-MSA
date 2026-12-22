#!/bin/bash
# MOSI roberta-large 消融：纯净版(base,无LDW无CIS) vs LDW无CIS，各三种子
# 对照：纯净版 vs 全链（LDW+CIS）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
FP=/root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl

# batch1: pure s1111 + pure s1112
$P tail/train.py --loss_variant base --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_pure --seed 1111 > log_TAIL_rlarge_pure_s1111.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant base --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_pure --seed 1112 > log_TAIL_rlarge_pure_s1112.log 2>&1 &
PB=$!
wait $PA $PB

# batch2: pure s1113 + ldw0 s1111
$P tail/train.py --loss_variant base --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_pure --seed 1113 > log_TAIL_rlarge_pure_s1113.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_ldw0 --seed 1111 > log_TAIL_rlarge_ldw0_s1111.log 2>&1 &
PB=$!
wait $PA $PB

# batch3: ldw0 s1112 + ldw0 s1113
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_ldw0 --seed 1112 > log_TAIL_rlarge_ldw0_s1112.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_ldw0 --seed 1113 > log_TAIL_rlarge_ldw0_s1113.log 2>&1 &
PB=$!
wait $PA $PB
echo TRAIN_ALL_DONE

$P tail/evaluate.py --variant rlarge_pure --ckpt pt_tail/DLFmosi_rlarge_pure_s1111.pth --transformers roberta --pretrained roberta-large --feature_path $FP
$P tail/evaluate.py --variant rlarge_pure --ckpt pt_tail/DLFmosi_rlarge_pure_s1112.pth --transformers roberta --pretrained roberta-large --feature_path $FP
$P tail/evaluate.py --variant rlarge_pure --ckpt pt_tail/DLFmosi_rlarge_pure_s1113.pth --transformers roberta --pretrained roberta-large --feature_path $FP
$P tail/evaluate.py --variant rlarge_ldw0 --ckpt pt_tail/DLFmosi_rlarge_ldw0_s1111.pth --transformers roberta --pretrained roberta-large --feature_path $FP
$P tail/evaluate.py --variant rlarge_ldw0 --ckpt pt_tail/DLFmosi_rlarge_ldw0_s1112.pth --transformers roberta --pretrained roberta-large --feature_path $FP
$P tail/evaluate.py --variant rlarge_ldw0 --ckpt pt_tail/DLFmosi_rlarge_ldw0_s1113.pth --transformers roberta --pretrained roberta-large --feature_path $FP
echo SEEDS_DONE
