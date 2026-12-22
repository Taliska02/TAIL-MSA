# -*- coding: utf-8 -*-
"""代价敏感分析：非对称代价下各模型的最低期望代价（最优工作点扫描）。

检测规则：预测强负 = yhat <= τ，τ 在 [-3, 0] 扫描。
代价设定：漏检强负（y<=-2 但 yhat>τ）代价 C_FN=k；误报（y>-2 但 yhat<=τ）代价 C_FP=1。
期望代价（每样本）= (k*FN + FP) / N。k ∈ {3, 5, 10}。
"""
import glob
import json
import os

import numpy as np

DLF_DIR = r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\dlf_preds'
UNIV_DIR = r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\univ_results'
TAUS = np.round(np.arange(-3.0, 0.0001, 0.1), 2)
KS = [3.0, 5.0, 10.0]


def load_pairs(path):
    with open(path) as f:
        header = f.readline().strip().lower()
    arr = np.loadtxt(path, delimiter=',', skiprows=1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if 'yhat' in header:          # idx,y,yhat
        return arr[:, 1], arr[:, 2]
    return arr[:, 0], arr[:, 1]   # y_true,y_pred


def min_cost(t, p):
    sneg = t <= -2.0
    n = t.size
    out = {}
    # strict 固定阈值（论文检测口径 p<=-2）：崩塌机理的下游代价证据
    hit = p <= -2.0
    fn = float(np.sum(sneg & (~hit)))
    fp = float(np.sum((~sneg) & hit))
    out['strict'] = [round((5.0 * fn + fp) / n, 4), -2.0]
    for k in KS:
        best = None
        for tau in TAUS:
            hit = p <= tau
            fn = float(np.sum(sneg & (~hit)))
            fp = float(np.sum((~sneg) & hit))
            c = (k * fn + fp) / n
            if best is None or c < best[0]:
                best = (round(c, 4), float(tau))
        out[f'k={int(k)}'] = best
    return out


groups = {}

# published 模型（3seed 各自算，再按组均值）
for f in sorted(glob.glob(os.path.join(UNIV_DIR, '*_preds.csv'))):
    name = os.path.basename(f).replace('_preds.csv', '')
    if 'smoke' in name:
        continue
    t, p = load_pairs(f)
    groups.setdefault(name.rsplit('_s', 1)[0], []).append(min_cost(t, p))

# DLF 各配置（3seed 渐进补齐）
dlf_groups = {
    'dlf_fullchain': ['preds_ldw_rlarge.csv', 'preds_ldw_rlarge_s1112.csv', 'preds_ldw_rlarge_s1113.csv'],
    'dlf_ldw0': ['preds_ldw0_s1111.csv', 'preds_ldw0_s1112.csv', 'preds_ldw0_s1113.csv'],
    'dlf_pure': ['preds_rlarge_pure_s1111.csv', 'preds_rlarge_pure_s1112.csv', 'preds_rlarge_pure_s1113.csv'],
}
for name, files in dlf_groups.items():
    runs = []
    for fn in files:
        path = os.path.join(DLF_DIR, fn)
        if os.path.exists(path):
            t, p = load_pairs(path)
            runs.append(min_cost(t, p))
    if runs:
        groups[name] = runs

print(f'{"group":28s} {"strict tau=-2 (k=5)":>22s} {"k=3 mincost@tau":>20s} {"k=5 mincost@tau":>20s} {"k=10 mincost@tau":>20s}')
for g in sorted(groups):
    runs = groups[g]
    row = []
    for k in ['strict', 'k=3', 'k=5', 'k=10']:
        costs = [r[k][0] for r in runs]
        taus = [r[k][1] for r in runs]
        row.append(f'{np.mean(costs):.4f}@{np.mean(taus):.1f}(n={len(runs)})')
    print(f'{g:28s} {row[0]:>22s} {row[1]:>20s} {row[2]:>20s} {row[3]:>20s}')

with open(r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\cost_experiment.json', 'w') as f:
    json.dump({g: runs for g, runs in groups.items()}, f, indent=1)
print('\nsaved cost_experiment.json')
