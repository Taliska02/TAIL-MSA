# -*- coding: utf-8 -*-
"""修复 data_loader.py DATASET_MAP 语法错误"""
DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'
s = open(DL).read()
bad = "            'simsv2a', 'simsv2':self.__init_simsv2,\n"
good = "            'simsv2': self.__init_simsv2,\n            'simsv2a': self.__init_simsv2,\n"
assert bad in s, 'bad line not found:\n' + s[s.find('DATASET_MAP'):s.find('DATASET_MAP')+300]
open(DL, 'w').write(s.replace(bad, good))
print('fixed')
import ast
ast.parse(open(DL).read())
print('syntax OK')
