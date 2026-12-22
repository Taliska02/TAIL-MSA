"""生成 roberta 版 MOSI 数据：text_bert 三通道按 RoBERTa 语义重建
ch0=input_ids(roberta vocab) ch1=attention_mask ch2=0(占位，roberta 无 token_type)
其余字段(audio/vision/labels/...)原样复制。
关键修复：MOSI raw_text 全大写（如 'A LOT OF SAD PARTS'），bert-uncased 内部自动
lowercase 而 RobertaTokenizer case-sensitive——必须 .lower() 后编码，否则全大写
对 roberta 是分布外输入，表征质量崩坏。"""
import pickle
import numpy as np
from transformers import RobertaTokenizer

TOK = RobertaTokenizer.from_pretrained('roberta-base')
MAXLEN = 50

for name in ['aligned_50', 'unaligned_50']:
    src = f'/root/autodl-tmp/dataset/MOSI/Processed/{name}.pkl'
    dst = f'/root/autodl-tmp/dataset/MOSI/Processed/{name}_roberta.pkl'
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
    with open(dst, 'wb') as f:
        pickle.dump(out, f)
    print(name, 'OK ->', dst, {s: out[s]['text_bert'].shape for s in out})
print('ALL_DONE')
