# -*- coding: utf-8 -*-
"""补丁七：修复 shim 插入后的孤立 as np 行"""
DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'
lines = open(DL).read().split('\n')
print('--- current head ---')
for i, l in enumerate(lines[:15]):
    print(i, repr(l))

# 找孤立 ' as np' 行并改为完整 import
for i, l in enumerate(lines):
    if l.strip() == 'as np':
        lines[i] = 'import numpy as np'
        print('fixed orphan line', i)
open(DL, 'w').write('\n'.join(lines))
import ast
ast.parse(open(DL).read())
print('syntax OK')
