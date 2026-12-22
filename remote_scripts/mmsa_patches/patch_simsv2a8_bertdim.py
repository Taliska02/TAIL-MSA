# -*- coding: utf-8 -*-
"""补丁八：feature_dims[0] 动态化 + pkl 补 id 键"""
import pickle
import sys

sys.modules.setdefault('numpy._core', __import__('numpy.core', fromlist=['']))
for sub in ('multiarray', 'umath', '_multiarray_umath', 'numeric'):
    import numpy.core as _nc
    if hasattr(_nc, sub):
        sys.modules.setdefault('numpy._core.%s' % sub, getattr(_nc, sub))

DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'
PKL = '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl'

# ---- 1: use_bert 分支 768 硬编码 -> 动态 ----
s = open(DL).read()
bad = "            self.args['feature_dims'][0] = 768"
good = "            self.args['feature_dims'][0] = self.text.shape[2]"
if bad in s:
    s = s.replace(bad, good, 1)
    open(DL, 'w').write(s)
    print('feature_dims[0] dynamic patch applied')
else:
    print('feature_dims already dynamic')

# ---- 2: pkl id 键 ----
d = pickle.load(open(PKL, 'rb'))
changed = False
for split in ['train', 'valid', 'test']:
    if split in d and 'id' not in d[split]:
        n = len(d[split]['vision'])
        d[split]['id'] = ['sims_%d' % i for i in range(n)]
        changed = True
if changed:
    pickle.dump(d, open(PKL, 'wb'))
print('pkl id keys:', 'ADDED' if changed else 'already present')
