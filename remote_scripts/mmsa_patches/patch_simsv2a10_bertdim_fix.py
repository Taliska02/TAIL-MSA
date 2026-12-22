# -*- coding: utf-8 -*-
"""补丁十：修复 feature_dims[0] —— 用 bert_hidden 数据键（默认 768），simsv2a=1024
并回补之前错误的动态行。"""
import json

DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'
CFG = '/root/autodl-tmp/MMSA/src/MMSA/config/config_regression.json'

s = open(DL).read()
bad = "            self.args['feature_dims'][0] = self.text.shape[2]"
good = "            self.args['feature_dims'][0] = self.args.get('bert_hidden', 768)"
assert bad in s, 'dynamic line not found'
open(DL, 'w').write(s.replace(bad, good, 1))
print('data_loader patched: bert_hidden driven')

cfg = json.load(open(CFG))
cfg['datasetCommonParams']['simsv2a']['unaligned']['bert_hidden'] = 1024
json.dump(cfg, open(CFG, 'w'), indent=4)
print('simsv2a bert_hidden = 1024')
