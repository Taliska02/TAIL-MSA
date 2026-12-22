#!/bin/bash
# V1 LDW 重训（best checkpoint 文件名修复后）：MOSI seed 1111，协议与上次完全一致
cd /root/autodl-tmp/DLF
/root/miniconda3/envs/dlf/bin/python tail/train.py --loss_variant ldw --dataset mosi --seed 1111 --ldw_bandwidth 0.5 --ldw_bins 60
