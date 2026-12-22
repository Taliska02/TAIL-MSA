#!/bin/bash
# 崩塌机理 per-epoch dump 重训：pure rlarge s1112/s1113（崩塌种子）
# TAIL_DUMP_EPOCH=1 逐 epoch 写 val+test 全指标 jsonl；训练行为与三十七节一致（确定性复现）
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
export TAIL_DUMP_EPOCH=1
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
FP=/root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
# 原三级证据 ckpt 改名备份（新跑 ckpt 独立生成；逐位一致后删 bak）
mv pt_tail/DLFmosi_base_rlarge_pure_s1112.pth pt_tail/DLFmosi_base_rlarge_pure_s1112.pth.bak
mv pt_tail/DLFmosi_base_rlarge_pure_s1113.pth pt_tail/DLFmosi_base_rlarge_pure_s1113.pth.bak
$P tail/train.py --loss_variant base --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_pure --seed 1112 > log_TAIL_dump_pure_s1112.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant base --cis_alpha 0.0 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path $FP --learning_rate 1e-5 --tag rlarge_pure --seed 1113 > log_TAIL_dump_pure_s1113.log 2>&1 &
PB=$!
wait $PA $PB
echo TRAIN_ALL_DONE
