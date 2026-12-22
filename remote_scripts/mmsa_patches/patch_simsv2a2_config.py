# -*- coding: utf-8 -*-
"""补丁二：numpy2 pkl 兼容加载 + lengths 键补齐 + mmim simsv2a 块兜底"""
import json
import pickle
import shutil
import sys

# numpy 2 -> 1 反序列化 shim（与 DLF data_loader 同源做法）
try:
    import numpy  # noqa
    import numpy.core as _nc
    sys.modules.setdefault('numpy._core', _nc)
    for sub in ('multiarray', 'umath', '_multiarray_umath', 'numeric'):
        if hasattr(_nc, sub):
            sys.modules.setdefault('numpy._core.%s' % sub, getattr(_nc, sub))
except Exception as e:
    print('shim warn:', e)

CFG = '/root/autodl-tmp/MMSA/src/MMSA/config/config_regression.json'
PKL = '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl'
PRETRAINED = 'hfl/chinese-roberta-wwm-ext-large'

# ---- mmim simsv2a 块（结构探测式） ----
cfg = json.load(open(CFG))
mmim = cfg.get('mmim', {})
dp = mmim.get('datasetParams', mmim)
if 'simsv2' in dp and 'simsv2a' not in dp:
    b = json.loads(json.dumps(dp['simsv2']))
    b['transformers'] = 'bert'
    b['pretrained'] = PRETRAINED
    dp['simsv2a'] = b
    if 'datasetParams' in mmim:
        mmim['datasetParams'] = dp
    json.dump(cfg, open(CFG, 'w'), indent=4)
    print('mmim simsv2a added')
else:
    print('mmim simsv2a skip (missing=%s)' % ('simsv2' not in dp))

# ---- pkl lengths ----
d = pickle.load(open(PKL, 'rb'))
changed = False
for split in ['train', 'valid', 'test']:
    if split not in d:
        continue
    if 'audio_lengths' not in d[split]:
        n = len(d[split]['vision'])
        d[split]['audio_lengths'] = [50] * n
        d[split]['vision_lengths'] = [50] * n
        changed = True
if changed:
    pickle.dump(d, open(PKL, 'wb'))
print('pkl lengths keys:', 'ADDED' if changed else 'already present')
print('train keys sample:', sorted(d['train'].keys())[:12])
