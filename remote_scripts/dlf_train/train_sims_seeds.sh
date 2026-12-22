#!/bin/bash
# SIMS v2(s) 三种子训练：全链（ldw h=1.0 + cis_alpha 0.3）3seed 并行 → 纯净 base 3seed 并行 → eval preds
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
FP=/root/autodl-tmp/dataset/SIMS/Processed/sims_aligned50_wwm.pkl
rm -f pt_tail/DLFsimsv2_base_sims_smoke_s1111.pth

# 第一组：全链 ldw h=1.0 + cis_alpha 0.3，三种子并行
for s in 1111 1112 1113; do
  $P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.3 \
    --dataset simsv2 --transformers bert --pretrained hfl/chinese-roberta-wwm-ext-large \
    --feature_path $FP --learning_rate 1e-5 --tag sims_wwm --seed $s > log_TAIL_sims_ldw_s$s.log 2>&1 &
done
wait
echo SIMS_FULLCHAIN_DONE

# 第二组：纯净 base，三种子并行
for s in 1111 1112 1113; do
  $P tail/train.py --loss_variant base --cis_alpha 0.0 \
    --dataset simsv2 --transformers bert --pretrained hfl/chinese-roberta-wwm-ext-large \
    --feature_path $FP --learning_rate 1e-5 --tag sims_wwm_pure --seed $s > log_TAIL_sims_pure_s$s.log 2>&1 &
done
wait
echo SIMS_PURE_DONE

# eval preds（逐样本预测，供代价实验/显著性检验）
for s in 1111 1112 1113; do
  $P tail/evaluate.py --variant ldw_sims_wwm_s$s --ckpt pt_tail/DLFsimsv2_ldw_sims_wwm_s$s.pth \
    --dataset simsv2 --transformers bert --pretrained hfl/chinese-roberta-wwm-ext-large --feature_path $FP > eval_sims_ldw_s$s.log 2>&1
  $P tail/evaluate.py --variant base_sims_wwm_s$s --ckpt pt_tail/DLFsimsv2_base_sims_wwm_pure_s$s.pth \
    --dataset simsv2 --transformers bert --pretrained hfl/chinese-roberta-wwm-ext-large --feature_path $FP > eval_sims_base_s$s.log 2>&1
done
echo SIMS_ALL_DONE
