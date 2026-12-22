#!/bin/bash
# backbone tier-up 探路：roberta-large s1111 双库并行（tokenizer 同 roberta，数据不重做）
# lr 1e-5（355M 模型防过拟合），其余协议与 robA 一致
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_ENDPOINT=https://hf-mirror.com
cd /root/autodl-tmp/DLF
P=/root/miniconda3/envs/dlf/bin/python
ALPHA="--cis_alpha 0.3"

$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosi --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 $ALPHA --tag rlarge --seed 1111 > log_TAIL_rlarge_s1111.log 2>&1 &
PA=$!
$P tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl --learning_rate 1e-5 $ALPHA --tag mosei_rlarge --seed 1111 > log_TAIL_mosei_rlarge_s1111.log 2>&1 &
PB=$!
wait $PA $PB
echo TRAIN_ALL_DONE
$P tail/evaluate.py --variant ldw_rlarge --ckpt pt_tail/DLFmosi_ldw_rlarge_s1111.pth --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
$P tail/evaluate.py --variant ldw_mosei_rlarge --ckpt pt_tail/DLFmosei_ldw_mosei_rlarge_s1111.pth --dataset mosei --transformers roberta --pretrained roberta-large --feature_path /root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl
echo SEEDS_DONE
