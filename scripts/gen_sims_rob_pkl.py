# -*- coding: utf-8 -*-
"""生成 SIMS v2(s) wwm 版数据：
- 文本：chinese-roberta-wwm-ext-large tokenizer 重编码 text_bert 三通道 (ids,mask,0)，len 50
- 音频/视觉：官方 unaligned 变长序列，在有效长度内均匀时间重采样到 50，float32
  （SIMS v2 官方仅发布 unaligned 特征；均匀重采样覆盖整段utterance，协议差异论文注明）
- 标签 regression_labels 原样保留（[-1,1]）
输出：sims_aligned50_wwm.pkl（预计 <400MB）
"""
import os

import numpy as np
import pickle
from transformers import BertTokenizerFast

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

SRC = r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\sims_unaligned.pkl'
DST = r'C:\Users\Administrator\AppData\Local\Temp\TAIL_count\sims_aligned50_wwm.pkl'
MAXLEN = 50
TOK_NAME = 'hfl/chinese-roberta-wwm-ext-large'

print('loading tokenizer', TOK_NAME, flush=True)
TOK = BertTokenizerFast.from_pretrained(TOK_NAME)

print('loading pkl...', flush=True)
with open(SRC, 'rb') as f:
    data = pickle.load(f)


def resample_to(x, lengths, out_len=MAXLEN):
    """在每条样本的有效长度内均匀取 out_len 个位置（float32）"""
    n, seq, dim = x.shape
    out = np.zeros((n, out_len, dim), dtype=np.float32)
    for i in range(n):
        L = int(min(lengths[i], seq))
        L = max(L, 1)
        idx = np.unique(np.round(np.linspace(0, L - 1, out_len)).astype(int))
        out[i, :idx.size] = x[i][idx]
    return out


out = {}
for split in ['train', 'valid', 'test']:
    d = data[split]
    texts = [str(t) for t in d['raw_text']]
    enc = TOK(texts, padding='max_length', truncation=True, max_length=MAXLEN, return_tensors='np')
    ids = enc['input_ids'].astype(np.float32)
    mask = enc['attention_mask'].astype(np.float32)
    seg = np.zeros_like(ids)
    tb = np.stack([ids, mask, seg], axis=1)
    aud = resample_to(d['audio'], d['audio_lengths'])
    vis = resample_to(d['vision'], d['vision_lengths'])
    lens = np.full(len(texts), MAXLEN, dtype=np.int64)
    out[split] = {
        'text_bert': tb,
        'audio': aud,
        'vision': vis,
        'raw_text': np.array(texts, dtype=object),
        'regression_labels': np.array(d['regression_labels'], dtype=np.float32),
        'audio_lengths': lens,
        'vision_lengths': lens,
    }
    y = out[split]['regression_labels']
    print(f'{split}: n={len(texts)} tb={tb.shape} aud={aud.shape} vis={vis.shape} '
          f'y[-0.8]={float((y<=-0.8).mean()):.4f} 截断句数={int((enc["input_ids"]==TOK.sep_token_id).sum() and ((enc["input_ids"][:, -1]!=0).sum()))}', flush=True)

with open(DST, 'wb') as f:
    pickle.dump(out, f)
print('OK ->', DST, os.path.getsize(DST), flush=True)
print('ALL_DONE', flush=True)
