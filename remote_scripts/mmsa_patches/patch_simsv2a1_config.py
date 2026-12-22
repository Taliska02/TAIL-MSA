# -*- coding: utf-8 -*-
"""SIMS v2(s) univ 基线适配补丁：
1. config_regression.json 加 simsv2a 数据集预设（aligned50_wwm 数据，wwm-ext-large）
2. self_mm/mmim/cenet 的 datasetParams 复制 simsv2 -> simsv2a + pretrained 覆盖
3. univ_one.py FEATURE 加 simsv2a
4. pkl 补 audio_lengths/vision_lengths 键（定长 50，无 padding）
"""
import json
import pickle
import shutil

CFG = '/root/autodl-tmp/MMSA/src/MMSA/config/config_regression.json'
PKL = '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl'
UNIV_ONE = '/root/autodl-tmp/mmsa_univ/univ_one.py'
PRETRAINED = 'hfl/chinese-roberta-wwm-ext-large'

# ---- 1+2: config ----
shutil.copy(CFG, CFG + '.pre_simsv2a.bak')
cfg = json.load(open(CFG))

cfg['datasetCommonParams']['simsv2a'] = {'unaligned': {
    'featurePath': PKL,
    'seq_lens': [50, 50, 50],
    'feature_dims': [1024, 25, 177],
    'train_samples': 2722,
    'num_classes': 3,
    'language': 'cn',
    'KeyEval': 'Loss',
}}

for m in ['self_mm', 'mmim', 'cenet']:
    dp = cfg[m]['datasetParams'] if 'datasetParams' in cfg[m] else cfg[m]
    if 'simsv2' not in dp:
        print(f'WARN: {m} has no simsv2 block, skip')
        continue
    b = json.loads(json.dumps(dp['simsv2']))  # deep copy
    b['transformers'] = 'bert'
    b['pretrained'] = PRETRAINED
    dp['simsv2a'] = b

json.dump(cfg, open(CFG, 'w'), indent=4)
print('config patched: simsv2a dataset + 3 model blocks')

# ---- 3: univ_one.py ----
s = open(UNIV_ONE).read()
if "simsv2a" not in s:
    anchor = "'mosei': '/root/autodl-tmp/dataset/MOSEI/Processed/unaligned_50.pkl',"
    add = anchor + "\n    'simsv2a': '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl',"
    assert anchor in s, 'anchor not found in univ_one.py'
    open(UNIV_ONE, 'w').write(s.replace(anchor, add))
    print('univ_one.py patched')
else:
    print('univ_one.py already patched')

# ---- 4: pkl lengths ----
d = pickle.load(open(PKL, 'rb'))
changed = False
for split in ['train', 'valid', 'test']:
    if split not in d:
        continue
    if 'audio_lengths' not in d[split]:
        d[split]['audio_lengths'] = [50] * len(d[split]['vision'])
        d[split]['vision_lengths'] = [50] * len(d[split]['vision'])
        changed = True
if changed:
    pickle.dump(d, open(PKL, 'wb'))
print('pkl lengths keys:', 'ADDED' if changed else 'already present')
