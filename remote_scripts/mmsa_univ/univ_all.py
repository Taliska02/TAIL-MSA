# -*- coding: utf-8 -*-
"""普适性实验驱动：9 组 (3 模型 x 3 种子) 顺序执行，带断点续跑标记。
用法: nohup python univ_all.py > univ_all.log 2>&1 &
"""
import os
import subprocess
import sys
import time

ONE = '/root/autodl-tmp/mmsa_univ/univ_one.py'
DONE_DIR = '/root/autodl-tmp/mmsa_univ/done'
MODELS = ['self_mm', 'mmim', 'cenet']
SEEDS = [1111, 1112, 1113]

os.makedirs(DONE_DIR, exist_ok=True)
combos = [(m, s) for m in MODELS for s in SEEDS]
t_all = time.time()
for model, seed in combos:
    marker = f'{DONE_DIR}/{model}_s{seed}'
    if os.path.exists(marker):
        print(f'[all] SKIP {model} {seed}', flush=True)
        continue
    t0 = time.time()
    print(f'[all] LAUNCH {model} {seed}', flush=True)
    r = subprocess.run([sys.executable, ONE, '--model', model, '--seed', str(seed)])
    if r.returncode == 0:
        with open(marker, 'w') as f:
            f.write('done')
        print(f'[all] DONE {model} {seed} elapsed={time.time() - t0:.0f}s', flush=True)
    else:
        print(f'[all] FAIL {model} {seed} rc={r.returncode}', flush=True)
print(f'[all] SEEDS_DONE_ALL total={time.time() - t_all:.0f}s', flush=True)
