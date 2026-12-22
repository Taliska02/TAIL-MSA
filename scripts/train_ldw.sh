#!/bin/bash
# V1 LDW 完整训练：MOSI seed 1111，协议与基线一致（不设 max_epochs，走 early_stop=10）
cd /root/autodl-tmp/DLF
/root/miniconda3/envs/dlf/bin/python tail/train.py --loss_variant ldw --dataset mosi --seed 1111
