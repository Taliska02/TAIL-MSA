# -*- coding: utf-8 -*-
"""补丁九：MetricsTop 注册 SIMSV2A（复制 SIMSV2 条目）"""
import re

MT = '/root/autodl-tmp/MMSA/src/MMSA/utils/metricsTop.py'
s = open(MT).read()

m = re.search(r"metrics_dict\s*=\s*\{", s)
assert m
# 找 SIMSV2 条目（值为函数名），在其后插入 SIMSV2A
pat = re.compile(r"(['\"])(SIMSV2A?)\1\s*:")
hits = pat.findall(s)
print('existing dataset metric keys:', [h[1] for h in hits])
if 'SIMSV2A' not in [h[1] for h in hits]:
    if 'SIMSV2' in [h[1] for h in hits]:
        # 定位 SIMSV2 行
        line_re = re.compile(r"(['\"])SIMSV2\1\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)\s*,?")
        mm = line_re.search(s)
        assert mm, 'SIMSV2 entry not found'
        orig = mm.group(0)
        if orig.rstrip().endswith(','):
            add = orig.rstrip() + "\n            'SIMSV2A': " + mm.group(2) + ','
        else:
            add = orig.rstrip() + ",\n            'SIMSV2A': " + mm.group(2) + ','
        s = s.replace(orig, add, 1)
        open(MT, 'w').write(s)
        print('SIMSV2A registered:', mm.group(2))
    else:
        raise SystemExit('no SIMSV2 entry to copy')
else:
    print('SIMSV2A already registered')
import ast
ast.parse(open(MT).read())
print('syntax OK')
