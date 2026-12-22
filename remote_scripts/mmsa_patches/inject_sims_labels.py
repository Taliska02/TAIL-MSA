# -*- coding: utf-8 -*-
"""远端注入模态标签：sims_aligned50_wwm.pkl 补 id/T/A/V/annotations"""
import pickle
import sys

try:
    import numpy.core as _nc
    sys.modules.setdefault('numpy._core', _nc)
    for sub in ('multiarray', 'umath', '_multiarray_umath', 'numeric'):
        if hasattr(_nc, sub):
            sys.modules.setdefault('numpy._core.%s' % sub, getattr(_nc, sub))
except Exception as e:
    print('shim warn:', e)

PKL = '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl'
PATCH = '/root/sims_labels_patch.pkl'

d = pickle.load(open(PKL, 'rb'))
p = pickle.load(open(PATCH, 'rb'))
changed = False
for split in ['train', 'valid', 'test']:
    if split not in d or split not in p:
        continue
    tgt, src = d[split], p[split]
    assert len(tgt['raw_text']) == len(src['id']), split
    if 'regression_labels_T' not in tgt:
        for k, v in src.items():
            tgt[k] = v
        changed = True
if changed:
    pickle.dump(d, open(PKL, 'wb'))
print('labels injected:', changed)
print('final keys:', sorted(d['train'].keys()))
