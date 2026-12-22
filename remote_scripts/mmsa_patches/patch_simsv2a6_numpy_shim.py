# -*- coding: utf-8 -*-
"""补丁六：MMSA data_loader.py 加 numpy2 -> 1 反序列化 shim"""
DL = '/root/autodl-tmp/MMSA/src/MMSA/data_loader.py'
s = open(DL).read()
if 'numpy._core' in s:
    print('shim already present')
else:
    anchor = 'import numpy'
    assert anchor in s, 'import numpy not found'
    shim = (
        'import numpy\n'
        'import sys as _sys\n'
        'import numpy.core as _npcore\n'
        "_sys.modules.setdefault('numpy._core', _npcore)\n"
        "for _sub in ('multiarray', 'umath', '_multiarray_umath', 'numeric'):\n"
        '    if hasattr(_npcore, _sub):\n'
        "        _sys.modules.setdefault('numpy._core.%s' % _sub, getattr(_npcore, _sub))\n"
    )
    # 替换第一个独立 import numpy 行
    idx = s.find(anchor)
    s2 = s[:idx] + shim + s[idx + len(anchor):]
    open(DL, 'w').write(s2)
    print('shim inserted')
import ast
ast.parse(open(DL).read())
print('syntax OK')
