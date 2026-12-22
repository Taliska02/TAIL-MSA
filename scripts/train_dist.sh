#!/bin/bash
cd /root/autodl-tmp/DLF
/root/miniconda3/envs/dlf/bin/python tail/train.py --loss_variant dist --dataset mosi --seed 1111
