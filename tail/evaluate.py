# -*- coding: utf-8 -*-
"""TAIL 评估脚本（只推理，不重训练）：
加载指定变体的 best checkpoint，在 MOSI test 集上推理，输出：
  常规指标：Acc-2（非负 vs 负）、F1、Corr、MAE —— 复用 DLF 的 MetricsTop，与训练期 do_test / result CSV 同口径
  新尾部指标：MaeSNeg(y<=-2 子集 MAE)、MaeSPos(y>=2 子集 MAE)、F1SNeg(以 y<=-2 为正类的二分类 F1)、MaeT(|y|>=2 子集 MAE)
  分桶 MAE：6 个标签桶 [-3,-2) [-2,-1) [-1,0) [0,1) [1,2) [2,3] 各自 MAE 与样本数
  旧指标对账：NegIR/Neg-F1（旧定义 y<0，已弃用，仅用于与旧 CSV 行核对，验证 eval 管道正确性）
输出文件：result/tail/preds_{variant}.csv（idx,y,yhat）、result/tail/eval_{variant}.json
用法：python tail/evaluate.py --variant base --ckpt /root/autodl-tmp/DLF/pt/DLFmosi.pth"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch

_DLF_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _DLF_ROOT not in sys.path:
    sys.path.insert(0, _DLF_ROOT)

from config import get_config_regression
from utils import assign_gpu, setup_seed
from data_loader import MMDataLoader
from trains.singleTask.model import DLF
from trains.utils import MetricsTop


def sub_mae(y, yhat, mask):
    """掩码子集的 MAE；子集为空返回 nan。"""
    if int(mask.sum()) == 0:
        return float('nan')
    return float(np.mean(np.abs(yhat[mask] - y[mask])))


def bin_f1(true_pos, pred_pos):
    """由正类掩码计算二分类 F1（含 0 除保护）。"""
    tp = int((true_pos & pred_pos).sum())
    fp = int(((~true_pos) & pred_pos).sum())
    fn = int((true_pos & (~pred_pos)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0


def dataset_thresholds(dataset):
    """强负/强正/双尾阈值：SIMS 标签 [-1,1] 用 0.8，MOSI/MOSEI 用 2.0。"""
    if str(dataset).startswith('sims'):
        return -0.8, 0.8, 0.8
    return -2.0, 2.0, 2.0


def tail_metrics(y, yhat, sneg_th=-2.0, spos_th=2.0, tail_th=2.0):
    """新尾部指标：强负段 y<=sneg_th、强正段 y>=spos_th、双尾 |y|>=tail_th。
    F1SNeg：正类=真实 y<=sneg_th，预测正类=ŷ<=sneg_th。"""
    m_sneg = y <= sneg_th
    m_spos = y >= spos_th
    m_tail = np.abs(y) >= tail_th
    return {
        "MaeSNeg": round(sub_mae(y, yhat, m_sneg), 4),
        "MaeSPos": round(sub_mae(y, yhat, m_spos), 4),
        "F1SNeg": round(float(bin_f1(m_sneg, yhat <= sneg_th)), 4),
        "MaeT": round(sub_mae(y, yhat, m_tail), 4),
        "n_sneg": int(m_sneg.sum()),
        "n_spos": int(m_spos.sum()),
        "n_tail": int(m_tail.sum()),
    }


def legacy_tail_metrics(y, yhat):
    """旧定义尾部指标（已弃用，仅用于与旧 CSV 行对账验证管道）：
    NegIR = y<0 子集 MAE；Neg-F1 = 以 y<0 为正类的 F1（阈值 0）。"""
    m = y < 0
    return {
        "NegIR_legacy": round(sub_mae(y, yhat, m), 4),
        "NegF1_legacy": round(float(bin_f1(m, yhat < 0)), 4),
        "n_neg": int(m.sum()),
    }


def bucket_mae(y, yhat, dataset="mosi"):
    """按真实标签分桶统计 MAE 与样本数。SIMS：[-1,1] 每 0.2 一桶（对齐离散标注）；
    MOSI/MOSEI：6 桶 [-3,-2)...[2,3]。前桶含下界不含上界，末桶双闭。"""
    out = {}
    if str(dataset).startswith('sims'):
        edges = np.round(np.arange(-1.0, 1.0001, 0.2), 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (y >= lo) & (y < hi)
            out[f"[{lo:g},{hi:g})"] = {"n": int(m.sum()), "MAE": round(sub_mae(y, yhat, m), 4)}
        m = y >= 1.0
        out["[1]"] = {"n": int(m.sum()), "MAE": round(sub_mae(y, yhat, m), 4)}
        return out
    for lo, hi in [(-3.0, -2.0), (-2.0, -1.0), (-1.0, 0.0), (0.0, 1.0), (1.0, 2.0)]:
        m = (y >= lo) & (y < hi)
        out[f"[{lo:g},{hi:g})"] = {"n": int(m.sum()), "MAE": round(sub_mae(y, yhat, m), 4)}
    m = (y >= 2.0) & (y <= 3.0)
    out["[2,3]"] = {"n": int(m.sum()), "MAE": round(sub_mae(y, yhat, m), 4)}
    return out


def evaluate(variant, ckpt_path, dataset="mosi", molan_mode="", molan_gamma=1.0, molan_scope="all", unc_mode="", unc_lambda=1.0, calib_head=False, transformers="bert", pretrained="bert-base-uncased", feature_path=""):
    # 与训练一致的确定性设置（推理本身确定，这里保证 dataloader 行为一致）
    setup_seed(1111)
    config_file = os.path.join(_DLF_ROOT, "config", "config.json")
    # 模型构建参数与训练时完全一致：DLF aligned（feature_dims 等 config.json 按 dataset 取）
    args = get_config_regression("DLF", dataset, config_file=config_file)
    args["device"] = assign_gpu([0])
    args["train_mode"] = "regression"
    args["feature_T"] = args["feature_A"] = args["feature_V"] = ""
    args["mode"] = "test"
    args["is_training"] = False
    args["cur_seed"] = 1
    # molan/unc 变体：结构与超参须与训练一致（改变 forward 与 state_dict 键集）
    args["molan_mode"] = molan_mode
    args["molan_gamma"] = molan_gamma
    args["molan_scope"] = molan_scope
    args["unc_mode"] = unc_mode
    args["calib_head"] = calib_head
    if unc_mode:
        args["unc_lambda"] = unc_lambda
    # TAIL：backbone 覆盖须与训练一致（roberta 权重形状/vocab 与 bert 不同）
    args["transformers"] = transformers
    args["pretrained"] = pretrained
    if feature_path:
        args["featurePath"] = feature_path

    loader = MMDataLoader(args, 1)
    # TAIL：large 级文本 backbone 隐层 1024，与训练侧 run.py 覆盖一致
    if 'large' in str(args.get('pretrained', '') or ''):
        args["feature_dims"][0] = 1024
    model = getattr(DLF, "DLF")(args)
    model = model.cuda()
    # checkpoint 只含 state_dict（训练时 torch.save(model.state_dict())），配置由 config.json 重建
    state = torch.load(ckpt_path, map_location=args["device"])
    model.load_state_dict(state)
    model.eval()

    dev = args["device"]
    ys, yhats = [], []
    with torch.no_grad():
        for batch in loader["test"]:
            vision = batch["vision"].to(dev)
            audio = batch["audio"].to(dev)
            text = batch["text"].to(dev)
            out = model(text, audio, vision)
            yhats.append(out["output_logit"].cpu())
            ys.append(batch["labels"]["M"].cpu())
    pred = torch.cat(yhats)
    true = torch.cat(ys)

    # 常规指标：与训练期 do_test 完全同一函数 → 可与 result CSV 行直接对账
    metric_fn = MetricsTop("regression").getMetics(dataset)
    std = metric_fn(pred, true)

    y = true.view(-1).numpy().astype(np.float64)
    yhat = pred.view(-1).numpy().astype(np.float64)

    # 保存逐样本预测（test loader 不 shuffle，idx 即测试集顺序）
    res_dir = os.path.join(_DLF_ROOT, "result", "tail")
    os.makedirs(res_dir, exist_ok=True)
    preds_csv = os.path.join(res_dir, f"preds_{variant}.csv")
    pd.DataFrame({"idx": np.arange(y.size), "y": y, "yhat": yhat}).to_csv(preds_csv, index=False)

    std_clean = {}
    for k, v in std.items():
        try:
            std_clean[str(k)] = round(float(v), 6)
        except Exception:
            std_clean[str(k)] = str(v)

    sneg_th, spos_th, tail_th = dataset_thresholds(dataset)
    result = {
        "variant": variant,
        "dataset": dataset,
        "ckpt": ckpt_path,
        "n_test": int(y.size),
        "std": std_clean,
        "MAE_check": round(float(np.mean(np.abs(yhat - y))), 4),  # 自算 MAE，与 MetricsTop 的 MAE 互验
        "tail": tail_metrics(y, yhat, sneg_th, spos_th, tail_th),
        "buckets": bucket_mae(y, yhat, dataset),
        "legacy": legacy_tail_metrics(y, yhat),
        "preds_csv": preds_csv,
    }
    with open(os.path.join(res_dir, f"eval_{variant}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("EVAL_RESULT " + json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TAIL 变体评估（不训练）")
    ap.add_argument("--variant", required=True, help="变体名（用于输出文件命名）")
    ap.add_argument("--ckpt", required=True, help="best checkpoint 路径")
    ap.add_argument("--dataset", default="mosi", choices=["mosi", "mosei", "simsv2"], help="数据集（决定 config 与指标口径）")
    ap.add_argument("--molan_mode", default="", choices=["", "raw", "01"],
                    help="molan 变体须与训练一致（空=普通变体）")
    ap.add_argument("--molan_gamma", type=float, default=1.0, help="molan：与训练一致的编辑强度 γ")
    ap.add_argument("--molan_scope", default="all", choices=["all", "lfa"], help="molan：与训练一致的缝合范围")
    ap.add_argument("--unc_mode", default="", choices=["", "on"],
                    help="unc 变体须与训练一致（空=普通变体）")
    ap.add_argument("--unc_lambda", type=float, default=1.0, help="unc：与训练一致的 λ")
    ap.add_argument("--calib_head", action="store_true", help="C7：与训练一致的残差校准头开关")
    ap.add_argument("--transformers", default="bert", help="与训练一致的文本编码器族（bert/roberta）")
    ap.add_argument("--pretrained", default="bert-base-uncased", help="与训练一致的文本 backbone")
    ap.add_argument("--feature_path", default="", help="与训练一致的数据 pkl 路径覆盖")
    a = ap.parse_args()
    evaluate(a.variant, a.ckpt, a.dataset, a.molan_mode, a.molan_gamma, a.molan_scope, a.unc_mode, a.unc_lambda, a.calib_head, a.transformers, a.pretrained, a.feature_path)
