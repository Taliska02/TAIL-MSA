# TAIL-MSA

Official code and training/evaluation pipeline for the paper

**TAIL: Tail-Aware Reweighting and Selection for Imbalanced Multimodal Sentiment Regression**

TAIL targets the label-imbalance problem in Multimodal Sentiment Analysis (MSA) regression, where strongly negative sentiment is rare and systematically under-predicted. It operates on top of the DLF fusion backbone (AAAI 2025) through two components, adding **no trainable parameters**:

- **LDW** (Label-Density reWeighting): a KDE-based inverse-density weighted L1 loss on the fused prediction.
- **CIS** (Collapse-Immune Selection): a training-free validation criterion `MAE + alpha * MAE_sneg` that replaces the loss-based checkpoint selection and repairs tail collapse.

Pre-trained checkpoints for all reported configurations: https://huggingface.co/Taliska/TAIL-checkpoints (CC-BY-NC 4.0).

## Repository layout

```
tail/            core TAIL package (losses, trainer, training/eval entry points, self-test)
patched/         minimal drop-in replacements for the upstream DLF repo files
config/          DLF-style config/config.json (adds SIMS v2(s) entry)
scripts/         feature generation, cost experiment, archived training commands
remote_scripts/  scripts as executed on the training server (sh, archived for reproduction)
```

## Installation

Python 3.9.13 / PyTorch 2.1.2 (CUDA 12.1 wheel) were used for all reported results.

```bash
conda create -n dlf python=3.9.13 -y
conda activate dlf
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Notes:
- Parallel training on a CPU-quota-limited container requires `export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`.
- If you are behind the GFW, `export HF_ENDPOINT=https://hf-mirror.com` for HuggingFace downloads.

## Code deployment (overlay on DLF)

TAIL is released as an overlay on the official DLF repository ([pwang322/DLF](https://github.com/pwang322/DLF), MIT): clone DLF, then copy the following files from this repo into the DLF root, overwriting where names collide:

| from this repo | to DLF root |
|---|---|
| `tail/` | `tail/` |
| `config/config.json` | `config/config.json` |
| `patched/data_loader.py` | `data_loader.py` |
| `patched/DLF_model.py` | `trains/singleTask/model/DLF_model.py` |
| `patched/metricsTop.py` | `trains/utils/metricsTop.py` (or the file providing `MetricsTop`) |

The patched files are otherwise identical to upstream; all TAIL additions are disabled by default (`--loss_variant base` reproduces the original DLF behaviour plus tail metrics).

```bash
git clone https://github.com/pwang322/DLF.git
cd DLF
# copy the overlay files as per the table above
python tail/selftest.py          # CPU self-test, no data required
```

## Data

| File | Source |
|---|---|
| `MOSI/Processed/aligned_50.pkl`, `MOSEI/Processed/aligned_50.pkl` | official MMSA release (see [thuiar/MMSA](https://github.com/thuiar/MMSA) data links) |
| `MOSI/Processed/aligned_50_roberta.pkl` | generate with `remote_scripts/dlf_train/gen_roberta_pkl.py` (RoBERTa re-encoding of the `text` channel; raw text is lower-cased — MOSI raw text is all-caps and RoBERTa is case-sensitive) |
| `MOSEI/Processed/aligned_50_roberta.pkl` | generate with `remote_scripts/dlf_train/gen_mosei_rob_pkl.py` |
| `SIMS/Processed/sims_aligned50_wwm.pkl` | generate with `scripts/gen_sims_rob_pkl.py` from the official CH-SIMS v2 unaligned pkl (text re-encoded with `hfl/chinese-roberta-wwm-ext-large`, length 50; audio/video sequences uniformly resampled to 50 frames — see the paper for the protocol note) |

Point `dataset_root_dir` / `featurePath` in `config/config.json` to your data location, or pass `--feature_path` explicitly as in the commands below.

## Training

All commands are run from the DLF root. `--tag` controls the output-file suffix; best checkpoints are written to `./pt_tail/` as `DLF{dataset}_{loss_variant}[_{tag}]_s{seed}.pth`.

**MOSI, full TAIL (LDW + CIS, RoBERTa-large):**

```bash
python tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 \
  --dataset mosi --transformers roberta --pretrained roberta-large \
  --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl \
  --learning_rate 1e-5 --cis_alpha 0.3 --tag rlarge --seed 1111
```

**MOSEI, full TAIL:** same as above with `--dataset mosei` and the MOSEI RoBERTa pkl.

**SIMS v2(s), full TAIL (Chinese-RoBERTa-wwm-ext-large):**

```bash
python tail/train.py --loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.3 \
  --dataset simsv2 --transformers bert --pretrained hfl/chinese-roberta-wwm-ext-large \
  --feature_path /root/autodl-tmp/dataset/SIMS/Processed/sims_aligned50_wwm.pkl \
  --learning_rate 1e-5 --tag sims_wwm --seed 1111
```

**Ablations (MOSI, RoBERTa-large):**

| config | flags |
|---|---|
| backbone only (no LDW / CIS) | `--loss_variant base --cis_alpha 0.0 --tag rlarge_pure` |
| LDW only (no CIS) | `--loss_variant ldw --ldw_bandwidth 1.0 --ldw_bins 60 --cis_alpha 0.0 --tag rlarge_lds0` |

Three seeds (1111/1112/1113) per configuration. `remote_scripts/dlf_train/` contains the complete training/evaluation scripts as executed, and `scripts/train_commands.sh` archives the remaining command grid.

## Evaluation

`tail/evaluate.py` reloads a checkpoint (state_dict only; the model is rebuilt from `config/config.json` + the flags below, which must match training), runs the test set, and reports standard metrics, strong-negative metrics (threshold auto-selected per dataset: MOSI/MOSEI -2.0, SIMS -0.8), per-bucket MAE, and per-sample predictions:

```bash
python tail/evaluate.py --variant ldw_rlarge \
  --ckpt pt_tail/DLFmosi_lds_rlarge_s1111.pth \
  --dataset mosi --transformers roberta --pretrained roberta-large \
  --feature_path /root/autodl-tmp/dataset/MOSI/Processed/aligned_50_roberta.pkl
```

## Pre-trained checkpoints

Download from https://huggingface.co/Taliska/TAIL-checkpoints . Each file is a `state_dict`; evaluate with the same flags used for training. Naming follows the training outputs; **released filenames keep the historical variant prefix `lds`, which corresponds to LDW in the paper**:

| dataset | backbone | config | files (× seeds 1111/1112/1113) |
|---|---|---|---|
| MOSI | roberta-large | TAIL (LDW+CIS) | `DLFmosi_lds_rlarge_s*.pth` |
| MOSI | roberta-large | backbone only | `DLFmosi_base_rlarge_pure_s*.pth` |
| MOSI | roberta-large | LDW only | `DLFmosi_lds_rlarge_lds0_s*.pth` |
| MOSI | roberta-base | TAIL | `DLFmosi_lds_robA_s*.pth` |
| MOSI | bert-base | base + CIS | `DLFmosi_base_robb_s*.pth` |
| MOSEI | roberta-large | TAIL | `DLFmosei_lds_mosei_rlarge_s*.pth` |
| MOSEI | roberta-base | TAIL | `DLFmosei_lds_mosei_robA_s*.pth` |
| MOSEI | bert-base | base + CIS | `DLFmosei_base_mosei_robb_s*.pth` |
| SIMS v2(s) | chinese-wwm-ext-large | TAIL | `DLFsimsv2_lds_sims_wwm_s*.pth` |
| SIMS v2(s) | chinese-wwm-ext-large | backbone only | `DLFsimsv2_base_sims_wwm_pure_s*.pth` |

Checkpoint-loading note: `--variant` only controls the output file name; `--ckpt` is the path, so any file name works.

## Baselines (MMSA framework)

Universal baselines (SELF-MM, MMIM, CENET) on MOSI and SIMS v2(s) are driven through a fork of the [MMSA](https://github.com/thuiar/MMSA) framework; `remote_scripts/mmsa_univ/` contains the drivers and `remote_scripts/mmsa_patches/` the (numbered, self-documenting) patches that add `simsv2a` support. The SIMS tail metrics must be recomputed with threshold -0.8 from per-sample predictions (`tail/evaluate.py` output), since the default MOSI threshold (-2.0) yields an empty strong-negative subset on the [-1,1] SIMS label range.

## Troubleshooting (reproduction pitfalls)

1. **MOSI raw text is all-caps** — RoBERTa tokenization requires `.lower()` before encoding (handled in `gen_roberta_pkl.py`).
2. **Large text backbones** — the data loader restores `feature_dims[0]=768` from the pkl; `tail/run.py` overrides it to 1024 for `*-large` pretrained names automatically.
3. **SIMS tail metrics** — always use threshold -0.8 on SIMS (see above).
4. **numpy 2.x pickles under numpy 1.21** — `patched/data_loader.py` contains a `numpy._core` shim.
5. **CPU-quota containers** — limit `OMP_NUM_THREADS`/`MKL_NUM_THREADS` or the DataLoader may hang.
6. **Per-epoch checkpoints are not written by default** (disk protection); set `TAIL_SAVE_EPOCH=1` if you need them.

## License

- Code: MIT (see [LICENSE](LICENSE)). TAIL builds on [DLF](https://github.com/pwang322/DLF) (AAAI 2025), also MIT-licensed.
- Checkpoints: [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) on HuggingFace.

## Citation

```bibtex
@article{tail2026,
  title={TAIL: Tail-Aware Reweighting and Selection for Imbalanced Multimodal Sentiment Regression},
  author={...},
  journal={...},
  year={2026}
}
```
