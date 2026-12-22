# -*- coding: utf-8 -*-
"""预览崩塌 decoupling：逐 epoch val Loss / val MAE vs test F1SNeg / test MAE"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\epochdump_s1112.jsonl'
rows = [json.loads(l) for l in open(path, encoding='utf-8')]

# 复现 val 选择逻辑（KeyEval=Loss, early_stop=8）
best_ep, best_val, picked = 0, 1e9, None
print(f'{"ep":>3} {"valLoss":>8} {"valMAE":>7} {"testMAE":>8} {"testAcc2":>8} {"tF1SNeg":>8} {"tMaeSNeg":>8}')
for r in rows:
    e = r['epoch']
    v, t = r['val'], r['test']
    better = v['Loss'] <= best_val - 1e-6
    if better:
        best_val, best_ep = v['Loss'], e
        picked = t
    flag = ' <== picked' if better else ''
    print(f'{e:>3} {v["Loss"]:>8.4f} {v["MAE"]:>7.4f} {t["MAE"]:>8.4f} {t["acc_2"]*100:>8.2f} {t["F1SNeg"]:>8.4f} {t["MAE_sneg"]:>8.4f}{flag}')

print(f'\nval Loss 最优 epoch = {best_ep}')
print(f'该 epoch 的 test F1SNeg = {picked["F1SNeg"]}, test MAE = {picked["MAE"]}, MaeSNeg = {picked["MAE_sneg"]}')
print(f'全程 test F1SNeg max = {max(r["test"]["F1SNeg"] for r in rows)} @ epoch',
      max(rows, key=lambda r: r["test"]["F1SNeg"])["epoch"])
