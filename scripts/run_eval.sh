#!/bin/bash
# TAIL 重评估：base 用原始基线 best（./pt/DLFmosi.pth，base 变体重跑与其逐位一致），
# dist 用 TAIL 留存的 best（pt_tail/DLFmosi.pth）。ldw/bmc 的 best 已被后续运行覆盖丢失。
cd /root/autodl-tmp/DLF
PY=/root/miniconda3/envs/dlf/bin/python
echo "===== EVAL base ====="
$PY tail/evaluate.py --variant base --ckpt /root/autodl-tmp/DLF/pt/DLFmosi.pth
echo "EXIT_BASE=$?"
echo "===== EVAL dist ====="
$PY tail/evaluate.py --variant dist --ckpt /root/autodl-tmp/DLF/pt_tail/DLFmosi.pth
echo "EXIT_DIST=$?"
echo "===== EVAL_ALL_DONE ====="
