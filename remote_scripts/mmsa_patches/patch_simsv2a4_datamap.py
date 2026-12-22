# -*- coding: utf-8 -*-
"""补丁四：DATASET_MAP 注册 simsv2a + text_out 768->1024（wwm-ext-large hidden）"""
import json
import re
import shutil

CFG = '/root/autodl-tmp/MMSA/src/MMSA/config/config_regression.json'
DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'

# ---- 1: DATASET_MAP ----
s = open(DL).read()
m = re.search(r"DATASET_MAP\s*=\s*\{[^}]*\}", s)
assert m, 'DATASET_MAP not found'
block = m.group(0)
if "'simsv2a'" not in block and '"simsv2a"' not in block:
    if "'simsv2'" in block:
        new_block = block.replace("'simsv2'", "'simsv2a', 'simsv2'", 1)
    else:
        new_block = block[:-1].rstrip().rstrip(',') + ", 'simsv2a': MMDataset}"
    s = s.replace(block, new_block)
    open(DL, 'w').write(s)
    print('DATASET_MAP patched')
    print(new_block[:200])
else:
    print('DATASET_MAP already has simsv2a')

# ---- 2: text_out 1024 ----
shutil.copy(CFG, CFG + '.pre_textout.bak')
cfg = json.load(open(CFG))
for mn in ['self_mm', 'mmim', 'cenet']:
    b = cfg[mn]['datasetParams'].get('simsv2a', {})
    if 'text_out' in b:
        b['text_out'] = 1024
        print(mn, 'text_out -> 1024')
json.dump(cfg, open(CFG, 'w'), indent=4)
print('config text_out patched')
