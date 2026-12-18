# LoTE

Code for the paper "LoTE: Low-Rank Tail Expert Trained on Diffusion-Generated Scenes for Long-Tail Trajectory Prediction" (draft v15, 2026-12-18). The method was named LoCE up to draft v10, and the result files keep that name.

## Layout

| Folder | Content |
|---|---|
| `tutr/` | TUTR: chain (`s300_tutr_cx.py`), fusion library (`tutr_cx_lib.py`), tail mining, dump and m-selection scripts (`ours_v1_scripts/`), trainer and low-rank module (`trainer/`) |
| `qcnet/` | QCNet: trainer (`qcnet_cx_trainer.py`), fusion library (`cx_lib.py`), chain and setting files (`spec/`) |
| `rhp/` | RHP: chain scripts, trainer (`trainer/rhp_v7_train_cx.py`) |
| `analysis/` | Scripts that compute the numbers of the paper (`paper_v5_table2_check.py`, `mk_index.py`, ablation scripts) |
| `results/` | `OURS_V1_registry.json` (key `paper_v5`: the nine runs of Table 2, slot numbers, code files with md5) and result files |

## Paper to code

Equation numbers follow draft v15. Line numbers refer to the files of this repository. In the code the method is called `cx`, the predictor is `theta0` (θ0), the harm is `L`, and the gain is `G`.

| Paper | TUTR | QCNet | RHP |
|---|---|---|---|
| Low-rank update, Eq. (3): `W0 + (alpha / r) B A`, `B = 0` at the start, all other parameters fixed | `tutr/trainer/o13_lora.py`: `_LoRA` (line 13), `apply_lora` (line 37) | in the QCNet base trainer, which is not in this repository | `apply_lora` of the module `rhp_lora`, called at `rhp/trainer/rhp_v7_train_cx.py` line 85; the module file is not in this repository |
| Stored expert = merged weight `W0 + ΔW` | `o13_lora.py`: `merged_state` (line 70) | `qcnet/cx_merge.py` | `rhp_v7_train_cx.py` line 351 |
| θ0 output inside the expert model (low-rank scale set to 0) | `tutr_cycle_trainer.py`: `cx_cands` (line 1205) | `qcnet/qcnet_cx_trainer.py` lines 34-41 | `rhp_v7_train_cx.py`: `cx_theta0` (line 276) |
| Tail scene mining with the fused error | `tutr/cx_mine_tutr.py` | `qcnet/cx_step1_predict.py` | `rhp/trainer/port_step1_mine_cx.py` |
| Candidate fusion, Eqs. (10)-(12): threshold of a slot, first expert candidate that passes, slot kept otherwise | `tutr/ours_v1_scripts/msel.py`: `fuse_seq` (line 15, NumPy, used for all reported numbers); `tutr/tutr_cx_lib.py`: `cx_fuse_seq` (line 26, PyTorch, used in training) | evaluation uses `msel.fuse_seq` on the stored outputs | evaluation uses `msel.fuse_seq` on the stored outputs |
| Errors a, b, c, e0, r and gain / harm, Eqs. (13)-(15) | `tutr_cx_lib.py`: `cx_terms_traj` (line 46, one slot), `cx_terms_traj_m` (line 69, m slots) | `qcnet_cx_trainer.py`: `cx_terms` (line 65) | `rhp_v7_train_cx.py`: `cx_terms` (line 288) |
| Score target mixed toward the used expert candidate, Eq. (18), `--cx_beta` | `tutr_cycle_trainer.py` line 2404 | `qcnet_cx_trainer.py` lines 218-221 | `rhp_v7_train_cx.py` lines 415-417 |
| Harm term, Eq. (17), `--cx_lamL` | `tutr_cycle_trainer.py` lines 2419-2422 (one slot), 2431-2441 (m slots) | `qcnet_cx_trainer.py` lines 223-228 | `rhp_v7_train_cx.py` line 421 |
| Re-sampling by the fused error r | `tutr_cycle_trainer.py`: `cx_mine_r` (line 1250), used at line 2979; `tutr/trainer/galtraj_resampling.py`: `TailResampler` (line 44) | | |
| Fused error on Val after every epoch | `tutr_cycle_trainer.py`: `cx_val_eval` (line 1222), `cx_log` (line 1240) | | `rhp_v7_train_cx.py` line 312 (`BEST_KEY = "val_cx_r"`) |
| Slot number m selected on Val, metrics of Table 2 | `analysis/paper_v5_table2_check.py` | same script | same script |

Empty cells were not located for this table. The QCNet and RHP trainers compute the training terms with one expert slot (`cx_terms` uses the first four candidates of θ0 and the fifth slot); the TUTR trainer has both the one-slot and the m-slot form (`--cx_m`).

Files that are not the method of the paper: names containing `_col`, `_col2`, `_col3grad`, or `_box` (collision-loss trials), `amend/` and `*fend*` (baselines), `*_fr*` (full-rank ablation), `*ex1r*` (expert trained on its own error, the row without C3). In scripts written before 2026-12-17, "C2" means the fusion-aware training (C3 of the paper) and "C3" means the fusion (C2 of the paper).

## What was checked

`results/abl_paper_v5_table2_check.json`: the Vanilla and LoTE rows of Table 2 (nine backbone-dataset pairs, four metrics, 72 numbers) and the nine slot numbers m were recomputed from the stored Val and Test outputs and equal the paper to three decimals.

## Not included

Datasets, checkpoints, model outputs, and the original code of TUTR, QCNet, RHP, and the GAL generator. The scripts use absolute paths of the training server and do not run as they are on another machine.
