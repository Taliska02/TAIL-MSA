# -*- coding: utf-8 -*-
"""TAIL 运行入口：由 DLF 原版 run.py 的 DLF_run/_run 逻辑修改而来。
差异点：
1. trainer 用 tail.trainer.DLFTrainer（支持 loss_variant 与尾部指标）；
2. 结果 CSV 写到 res_save_dir/tail/{dataset}_{loss_variant}.csv，不覆盖基线 result/normal；
3. 最优/每轮模型存到 args.tail_pt_dir（默认 ./pt_tail），不覆盖基线 ./pt；
4. 其余（数据、配置、seed、训练协议）与原版一致。"""
import gc
import logging
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from config import get_config_regression
from data_loader import MMDataLoader
from utils import assign_gpu, setup_seed
from trains.singleTask.model import DLF
from trains.singleTask.distillnets import get_distillation_kernel, get_distillation_kernel_homo
from trains.singleTask.misc import softmax
from tail.trainer import DLFTrainer

from datetime import datetime
now = datetime.now()
format = "%Y/%m/%d %H:%M:%S"
formatted_now = now.strftime(format)
formatted_now = str(formatted_now) + " - "

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"

logger = logging.getLogger('MMSA')


def _set_logger(log_dir, model_name, dataset_name, verbose_level):
    log_file_path = Path(log_dir) / f"{model_name}-{dataset_name}-{time.strftime('%H%M%S')}.log"
    logger = logging.getLogger('MMSA')
    logger.setLevel(logging.DEBUG)
    fh = logging.FileHandler(log_file_path)
    fh_formatter = logging.Formatter('%(asctime)s - %(name)s [%(levelname)s] - %(message)s')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fh_formatter)
    logger.addHandler(fh)
    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level[verbose_level])
    ch_formatter = logging.Formatter('%(name)s - %(message)s')
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)
    return logger


def DLF_run(
    dataset_name, config=None, seeds=[], is_tune=False,
    model_save_dir="", res_save_dir="", log_dir="",
    gpu_ids=[0], num_workers=1, verbose_level=1, mode='', is_training=False
):
    dataset_name = dataset_name.lower()
    if model_save_dir == "":
        model_save_dir = Path.home() / "MMSA" / "saved_models"
    Path(model_save_dir).mkdir(parents=True, exist_ok=True)
    if res_save_dir == "":
        res_save_dir = Path.home() / "MMSA" / "results"
    Path(res_save_dir).mkdir(parents=True, exist_ok=True)
    if log_dir == "":
        log_dir = Path.home() / "MMSA" / "logs"
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds != [] else [1111, 1112, 1113, 1114, 1115]
    logger = _set_logger(log_dir, 'DLF', dataset_name, verbose_level)

    # 与原版 run.py 一致：显式使用 DLF 根目录下的 config/config.json
    config_file = Path(__file__).resolve().parent.parent / "config" / "config.json"
    args = get_config_regression('DLF', dataset_name, config_file=str(config_file))
    args.is_training = is_training
    args.mode = mode  # train or test
    args['model_save_path'] = Path(model_save_dir) / f"DLF-{args['dataset_name']}.pth"
    args['device'] = assign_gpu(gpu_ids)
    args['train_mode'] = 'regression'
    args['feature_T'] = ""
    args['feature_A'] = ""
    args['feature_V'] = ""
    if config:
        args.update(config)

    # TAIL：结果与模型都写到独立目录，不碰基线
    res_save_dir = Path(res_save_dir) / "tail"
    res_save_dir.mkdir(parents=True, exist_ok=True)
    loss_variant = getattr(args, 'loss_variant', 'base')
    # TAIL：命名后缀 = 变体 + 实验标签（如带宽 h025）+ seed，防多实验互相覆盖
    _tag = getattr(args, 'tail_tag', '')
    _suffix = (('_' + _tag) if _tag else '') + ('_s%d' % seeds[0] if len(seeds) == 1 else '')
    model_results = []
    for i, seed in enumerate(seeds):
        setup_seed(seed)
        args['cur_seed'] = i + 1
        args['seed_value'] = seed  # TAIL：真实 seed 传入 trainer，用于 checkpoint 命名
        result = _run(args, num_workers, is_tune)
        model_results.append(result)
    if args.is_training:
        criterions = list(model_results[0].keys())
        # TAIL：csv 文件名带 变体/标签/seed，避免互相覆盖
        csv_file = res_save_dir / f"{dataset_name}_{loss_variant}{_suffix}.csv"
        if csv_file.is_file():
            df = pd.read_csv(csv_file)
        else:
            df = pd.DataFrame(columns=["Time"] + ["Model"] + criterions)
        res = [f"DLF-{loss_variant}{_suffix}"]
        for c in criterions:
            values = [r[c] for r in model_results]
            mean = round(np.mean(values) * 100, 2)
            std = round(np.std(values) * 100, 2)
            res.append((mean, std))
        res = [formatted_now] + res
        df.loc[len(df)] = res
        df.to_csv(csv_file, index=None)
        logger.info(f"Results saved to {csv_file}.")


def _run(args, num_workers=4, is_tune=False, from_sena=False):
    dataloader = MMDataLoader(args, num_workers)

    # TAIL：large 级文本 backbone（如 roberta-large）隐层 1024；
    # loader 会按 pkl text 通道把 feature_dims[0] 回填为 768，须在模型构建前覆盖
    if 'large' in str(args.get('pretrained', '') or ''):
        args['feature_dims'][0] = 1024
        print("TAIL: feature_dims[0] -> 1024 (large text backbone)")

    if args.is_training:
        print("training for DLF (TAIL variant)")

        args.gd_size_low = 64
        args.w_losses_low = [1, 10]
        args.metric_low = 'l1'

        args.gd_size_high = 32
        args.w_losses_high = [1, 10]
        args.metric_high = 'l1'

        to_idx = [0, 1, 2]
        from_idx = [0, 1, 2]
        assert len(from_idx) >= 1

        model = []
        model_DLF = getattr(DLF, 'DLF')(args)

        model_distill_homo = getattr(get_distillation_kernel_homo, 'DistillationKernel')(n_classes=1,
                                                                                         hidden_size=
                                                                                         args.dst_feature_dim_nheads[0],
                                                                                         gd_size=args.gd_size_low,
                                                                                         to_idx=to_idx, from_idx=from_idx,
                                                                                         gd_prior=softmax([0, 0, 1, 0, 1, 0], 0.25),
                                                                                         gd_reg=10,
                                                                                         w_losses=args.w_losses_low,
                                                                                         metric=args.metric_low,
                                                                                         alpha=1 / 8,
                                                                                         hyp_params=args)

        model_distill_hetero = getattr(get_distillation_kernel, 'DistillationKernel')(n_classes=1,
                                                                                      hidden_size=
                                                                                      args.dst_feature_dim_nheads[0] * 2,
                                                                                      gd_size=args.gd_size_high,
                                                                                      to_idx=to_idx, from_idx=from_idx,
                                                                                      gd_prior=softmax([0, 0, 1, 0, 1, 1], 0.25),
                                                                                      gd_reg=10,
                                                                                      w_losses=args.w_losses_high,
                                                                                      metric=args.metric_high,
                                                                                      alpha=1 / 8,
                                                                                      hyp_params=args)

        model_DLF = model_DLF.cuda()

        model = [model_DLF]
    else:
        print("testing phase for DLF")
        model = getattr(DLF, 'DLF')(args)
        model = model.cuda()

    # TAIL：使用变体版 trainer
    trainer = DLFTrainer(args)

    if args.mode == 'test':
        pt_dir = getattr(args, 'tail_pt_dir', './pt_tail')
        # TAIL：best 文件名带 变体/标签/seed 后缀，与 trainer 保存逻辑一致
        _variant = getattr(args, 'loss_variant', 'base')
        _tag = getattr(args, 'tail_tag', '')
        _load_suffix = (('_' + _tag) if _tag else '') + ('_s%d' % getattr(args, 'seed_value', 0))
        model.load_state_dict(torch.load(Path(pt_dir) / f"DLF{args.dataset_name}_{_variant}{_load_suffix}.pth"), strict=False)
        results = trainer.do_test(model, dataloader['test'], mode="TEST")
    else:
        epoch_results = trainer.do_train(model, dataloader, return_epoch_results=from_sena)
        # TAIL：从 tail_pt_dir 载入最优模型（best 文件名带 变体/标签/seed 后缀，与保存逻辑一致）
        pt_dir = getattr(args, 'tail_pt_dir', './pt_tail')
        _variant = getattr(args, 'loss_variant', 'base')
        _tag = getattr(args, 'tail_tag', '')
        _load_suffix = (('_' + _tag) if _tag else '') + ('_s%d' % getattr(args, 'seed_value', 0))
        model[0].load_state_dict(torch.load(Path(pt_dir) / f"DLF{args.dataset_name}_{_variant}{_load_suffix}.pth"))

        results = trainer.do_test(model[0], dataloader['test'], mode="TEST")

        del model
        torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)
    return results
