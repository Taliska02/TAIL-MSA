# -*- coding: utf-8 -*-
"""补丁三：mmim simsv2a 块（从 sims v1 块复制 + wwm-ext-large）"""
import json

CFG = '/root/autodl-tmp/MMSA/src/MMSA/config/config_regression.json'
PRETRAINED = 'hfl/chinese-roberta-wwm-ext-large'

cfg = json.load(open(CFG))
dp = cfg['mmim']['datasetParams']
if 'simsv2a' not in dp:
    b = json.loads(json.dumps(dp['sims']))
    b['transformers'] = 'bert'
    b['pretrained'] = PRETRAINED
    dp['simsv2a'] = b
    json.dump(cfg, open(CFG, 'w'), indent=4)
    print('mmim simsv2a added from sims block')
else:
    print('mmim simsv2a exists')
print('mmim simsv2a pretrained =', dp['simsv2a'].get('pretrained'))
