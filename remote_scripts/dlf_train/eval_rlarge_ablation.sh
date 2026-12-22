#!/bin/bash
# 消融 eval 补跑：ckpt 实际命名含 variant 段（base_/ldw_）
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
FP=/root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
for s in 1111 1112 1113; do
  $P tail/evaluate.py --variant rlarge_pure --ckpt pt_tail/DLFmosi_base_rlarge_pure_s$s.pth --transformers roberta --pretrained roberta-large --feature_path $FP > eval_rlarge_pure_$s.log 2>&1
  $P tail/evaluate.py --variant rlarge_ldw0 --ckpt pt_tail/DLFmosi_ldw_rlarge_ldw0_s$s.pth --transformers roberta --pretrained roberta-large --feature_path $FP > eval_rlarge_ldw0_$s.log 2>&1
done
grep -h EVAL_RESULT eval_rlarge_pure_*.log eval_rlarge_ldw0_*.log
echo SEEDS_DONE
