# LoTE

Code for the paper "LoTE: Low-Rank Tail Expert Trained on Diffusion-Generated Scenes for Long-Tail Trajectory Prediction" (draft v11, 2026-12-18). The method was named LoCE up to draft v10, and the result files keep that name.

## Layout

| Folder | Content |
|---|---|
| `tutr/` | TUTR: chain (`s300_tutr_cx.py`), fusion library (`tutr_cx_lib.py`), tail mining, dump and m-selection scripts (`ours_v1_scripts/`), trainer and low-rank module (`trainer/`) |
| `qcnet/` | QCNet: trainer (`qcnet_cx_trainer.py`), fusion library (`cx_lib.py`), chain and setting files (`spec/`) |
| `rhp/` | RHP: chain scripts, trainer (`trainer/rhp_v7_train_cx.py`) |
| `analysis/` | Scripts that compute the numbers of the paper (`paper_v5_table2_check.py`, `mk_index.py`, ablation scripts) |
| `results/` | `OURS_V1_registry.json` (key `paper_v5`: the nine runs of Table 2, slot numbers, code files with md5) and result files |

## What was checked

`results/abl_paper_v5_table2_check.json`: the Vanilla and LoTE rows of Table 2 (nine backbone-dataset pairs, four metrics, 72 numbers) and the nine slot numbers m were recomputed from the stored Val and Test outputs and equal the paper to three decimals.

## Not included

Datasets, checkpoints, model outputs, and the original code of TUTR, QCNet, RHP, and the GAL generator. The scripts use absolute paths of the training server and do not run as they are on another machine.
