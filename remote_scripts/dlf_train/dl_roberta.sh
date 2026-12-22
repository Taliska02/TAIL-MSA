#!/bin/bash
# roberta-base 下载诊断 + 重试（hf-mirror + 禁 offline）
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
/root/miniconda3/envs/dlf/bin/python - <<'EOF'
import traceback
try:
    from transformers import RobertaModel, RobertaTokenizer
    print('downloading tokenizer...')
    RobertaTokenizer.from_pretrained('roberta-base')
    print('downloading model...')
    RobertaModel.from_pretrained('roberta-base')
    print('ROBERTA_OK')
except Exception:
    traceback.print_exc()
EOF
