"""生成 roberta 版 MOSEI aligned 数据：text_bert 三通道按 RoBERTa 语义重建
ch0=input_ids(roberta vocab) ch1=attention_mask ch2=0(占位，roberta 无 token_type)
其余字段(audio/vision/labels/...)原样复制。
与 MOSI 版同逻辑（raw_text .lower() 后编码，防 case-sensitive 分布外崩坏）。
注意：MOSEI 4.4G，只用 aligned_50（对齐版），输出预计 ~4G，磁盘余量需 >6G。"""
import pickle
import numpy as np
from transformers import RobertaTokenizer

TOK = RobertaTokenizer.from_pretrained('roberta-base')
MAXLEN = 50

src = '/root/autodl-tmp/dataset/MOSEI/Processed/aligned_50.pkl'
dst = '/root/autodl-tmp/dataset/MOSEI/Processed/aligned_50_roberta.pkl'
with open(src, 'rb') as f:
    data = pickle.load(f)
out = {}
for split in ['train', 'valid', 'test']:
    raw = [str(t).lower() for t in data[split]['raw_text']]
    enc = TOK(raw, padding='max_length', truncation=True, max_length=MAXLEN, return_tensors='np')
    ids = enc['input_ids'].astype(np.float32)                    # (N,50)
    mask = enc['attention_mask'].astype(np.float32)
    seg = np.zeros_like(ids)
    tb = np.stack([ids, mask, seg], axis=1)                      # (N,3,50)
    out[split] = dict(data[split])
    out[split]['text_bert'] = tb
    # 防呆：确认长度一致
    assert tb.shape == data[split]['text_bert'].shape, (tb.shape, data[split]['text_bert'].shape)
    print(split, 'done', tb.shape, flush=True)
with open(dst, 'wb') as f:
    pickle.dump(out, f)
print('OK ->', dst, flush=True)
print('ALL_DONE', flush=True)
