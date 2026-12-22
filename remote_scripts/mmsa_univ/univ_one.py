# -*- coding: utf-8 -*-
"""MMSA 普适性实验：单组合 (model, seed) 训练 -> tail-eval -> 删 ckpt。
用法: python univ_one.py --model self_mm --seed 1111 [--epochs 2] [--dataset mosi]
"""
import os
import sys
import json
import argparse
import gc
import time

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
sys.path.insert(0, '/root/autodl-tmp/MMSA/src')

import numpy as np
import torch

BASE = '/root/autodl-tmp/mmsa_univ'
FEATURE = {
    'mosi': '/root/autodl-tmp/dataset/MOSI/Processed/unaligned_50.pkl',
    'mosei': '/root/autodl-tmp/dataset/MOSEI/Processed/unaligned_50.pkl',
    'simsv2a': '/root/autodl-tmp/data/SIMS/Processed/sims_aligned50_wwm.pkl',
}


def tail_metrics(y_true, y_pred, thr=0.0, sneg=-2.0, spos=2.0):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    res = {}
    res['MAE_all'] = float(np.mean(np.abs(y_true - y_pred)))
    nz = y_true != 0
    res['Acc2'] = float(np.mean((y_pred[nz] < 0) == (y_true[nz] < 0)) * 100)

    def f1(cls_mask, hit_mask):
        tp = float(np.sum(cls_mask & hit_mask))
        fp = float(np.sum((~cls_mask) & hit_mask))
        fn = float(np.sum(cls_mask & (~hit_mask)))
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        return 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0

    res['F1SNeg'] = f1(y_true <= sneg, y_pred <= thr)
    res['F1SPos'] = f1(y_true >= spos, y_pred >= thr)
    m = y_true <= sneg
    res['MaeSNeg'] = float(np.mean(np.abs(y_true[m] - y_pred[m]))) if m.sum() else None
    m = y_true >= spos
    res['MaeSPos'] = float(np.mean(np.abs(y_true[m] - y_pred[m]))) if m.sum() else None
    m = (y_true <= sneg) | (y_true >= spos)
    res['MaeT'] = float(np.mean(np.abs(y_true[m] - y_pred[m]))) if m.sum() else None
    res['Corr'] = float(np.corrcoef(y_true, y_pred)[0, 1])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', default='mosi')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=0, help='0 = 模型默认轮数')
    a = ap.parse_args()

    model = a.model.lower()
    seed = a.seed
    tag = f'{model}_s{seed}' + ('_smoke' if a.epochs else '')
    ckpt_dir = f'{BASE}/ckpt'
    res_dir = f'{BASE}/results'
    log_dir = f'{BASE}/logs'
    for d in (ckpt_dir, res_dir, log_dir):
        os.makedirs(d, exist_ok=True)
    ckpt_path = f'{ckpt_dir}/{model}-{a.dataset}.pth'

    from MMSA.run import MMSA_run
    override = {'featurePath': FEATURE[a.dataset]}
    if a.epochs:
        override['num_epochs'] = a.epochs
    print(f'[univ] START {tag}', flush=True)
    t0 = time.time()
    MMSA_run(model, a.dataset, config=override, seeds=[seed],
             model_save_dir=ckpt_dir, res_save_dir=res_dir, log_dir=log_dir,
             num_workers=2, gpu_ids=[0])
    print(f'[univ] TRAIN_DONE {tag} elapsed={time.time() - t0:.0f}s', flush=True)

    assert os.path.exists(ckpt_path), f'ckpt missing: {ckpt_path}'

    from MMSA.config import get_config_regression
    from MMSA.data_loader import MMDataLoader
    from MMSA.models import AMIO
    from MMSA.trains import ATIO

    args = get_config_regression(model, a.dataset)
    args['featurePath'] = FEATURE[a.dataset]
    args['custom_feature'] = None
    args['feature_T'] = ''
    args['feature_A'] = ''
    args['feature_V'] = ''
    args['device'] = torch.device('cuda:0')
    args['model_save_path'] = ckpt_path
    args['train_mode'] = 'regression'

    dl = MMDataLoader(args, 0)
    net = AMIO(args).to(args['device'])
    net.load_state_dict(torch.load(ckpt_path, map_location=args['device']))
    net.eval()

    if model == 'cenet':
        preds, labels = [], []
        with torch.no_grad():
            for bd in dl['test']:
                text = bd['text'].to(args['device'])
                audio = bd['audio'].to(args['device'])
                vision = bd['vision'].to(args['device'])
                out = net(text, audio, vision)
                preds.append(out[0].squeeze(-1).cpu().numpy())
                labels.append(bd['labels']['M'].view(-1).numpy())
        preds = np.concatenate(preds)
        labels = np.concatenate(labels)
    elif model == 'mmim':
        # MMIM 的 do_test 未实现 return_sample_results（死代码），走自定义循环
        preds, labels = [], []
        with torch.no_grad():
            for bd in dl['test']:
                text = bd['text'].to(args['device'])
                audio = bd['audio'].to(args['device'])
                vision = bd['vision'].to(args['device'])
                out = net(text, (audio, bd['audio_lengths']),
                          (vision, bd['vision_lengths']))['M']
                preds.append(out.view(-1).cpu().numpy())
                labels.append(bd['labels']['M'].view(-1).numpy())
        preds = np.concatenate(preds)
        labels = np.concatenate(labels)
    else:
        trainer = ATIO().getTrain(args)
        trainer.model = net  # MMIM 等 trainer 的 do_test 引用 self.model
        r = trainer.do_test(net, dl['test'], mode='TEST', return_sample_results=True)
        preds = np.asarray(r['SResults'], dtype=np.float64).reshape(-1)
        labels = np.asarray(r['Labels'], dtype=np.float64).reshape(-1)

    m = tail_metrics(labels, preds)
    m['model'] = model
    m['dataset'] = a.dataset
    m['seed'] = seed
    with open(f'{res_dir}/{tag}_tail.json', 'w') as f:
        json.dump(m, f, indent=2)
    np.savetxt(f'{res_dir}/{tag}_preds.csv', np.stack([labels, preds], axis=1),
               delimiter=',', header='y_true,y_pred', comments='')

    del net
    torch.cuda.empty_cache()
    gc.collect()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f'[univ] COMBO_DONE {model} {seed} ' + json.dumps(m), flush=True)


if __name__ == '__main__':
    main()
