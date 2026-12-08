# Where the Recording Ends: a boundary shortcut in the HMS EEG benchmark

Code, executed notebooks and result tables for the paper *"Where the Recording Ends: A Boundary Shortcut in the HMS EEG Benchmark Inflates Long-Context Gains and Leaderboard Scores"* (H. Singhal and Sukriti; prepared for submission to IEEE JBHI).

**Finding.** HMS expert labels were propagated across stationary periods, so how much raw EEG surrounds a labelled window depends on the annotation round, and the rounds differ in label mix. Every model we trained with 200 s windows (Mamba-2, GRU, CNN, Transformer, pretrained CBraMod) learned to read where the recording ends instead of the EEG. The same cue enters standard 50 s pipelines through ±20 s window-shift augmentation with zero padding. Mirror filling with random truncation removes it for models trained from scratch; the genuine long-context benefit is 2–3%.

## Notebooks

All notebooks ran on Kaggle (GPU T4 unless noted) with the HMS competition data attached. They are stored **with outputs**, so every number can be checked without rerunning. Model checkpoints and out-of-fold predictions are in the outputs of the Kaggle versions linked below.

| # | Notebook | What it does | Kaggle version |
|---|---|---|---|
| 01 | `01_train_base.ipynb` | 50 s and 200 s models for all four mixers (5 folds, seed 42); GRU at 100/200 s; causal vs bidirectional Mamba; pooled out-of-fold statistics | [notebook86c832275b](https://www.kaggle.com/code/beakedjungle90/notebook86c832275b), Version 5 |
| 01b | `01b_train_base_v3_run.ipynb` | The run that trained the Mamba, causal Mamba, Transformer and CNN models reused by 01 (6 h 15 min) | notebook86c832275b, Version 4 ("v3") |
| 01c | `01c_efficiency_benchmark.ipynb` | Latency and memory vs context length; streaming benchmark to 72 h (KV cache vs recurrent state) | notebook86c832275b, early version ("v2") |
| 02 | `02_shortcut_check.ipynb` | Reflect / truncate interventions on the original 200 s models; boundary-only predictor | [notebookd13836b6e5](https://www.kaggle.com/code/beakedjungle90/notebookd13836b6e5) |
| 03 | `03_ba_mitigation.ipynb` | Boundary-agnostic (BA) training at 200 s, reweighting ablation, 10 min spectrogram audit | [notebookbb6726eb71](https://www.kaggle.com/code/beakedjungle90/notebookbb6726eb71) |
| 04 | `04_seeds_ba.ipynb` | BA without reweighting, seeds 42–3042 | [notebook22e15f591d](https://www.kaggle.com/code/beakedjungle90/notebook22e15f591d) |
| 05 | `05_seeds_50s.ipynb` | Extra seeds for the 50 s benchmark | [notebook92c60ba812](https://www.kaggle.com/code/beakedjungle90/notebook92c60ba812) |
| 06 | `06_cbramod.ipynb` | Pretrained CBraMod at 50 s, 200 s original and 200 s BA | [notebookdcb82b4ee1](https://www.kaggle.com/code/beakedjungle90/notebookdcb82b4ee1) |
| 07 | `07_shift_augmentation.ipynb` | 50 s training with no shift, ±20 s zero-filled shift and ±20 s mirror-filled shift; edge probe; shift TTA | [notebookda41823fab](https://www.kaggle.com/code/beakedjungle90/notebookda41823fab) |
| 08 | `08_hidden_test_submission.ipynb` | Hidden-test inference with temperature calibration and prior shift (one of 37 submissions; set `SUBMIT`, `PRIOR_SHIFT`, `CONSTANT`) | [notebookc56ce56913](https://www.kaggle.com/code/beakedjungle90/notebookc56ce56913) |
| 09 | `09_final_stats.ipynb` | CPU only. Recomputes every table and figure from saved out-of-fold predictions (cross-fitted temperatures, shared patient-level cluster bootstrap, Holm correction), including the extra seeds from 11, 12 and 14 | [notebook395c7d1943](https://www.kaggle.com/code/beakedjungle90/notebook395c7d1943) |
| 10 | `10_prior_correction.ipynb` | CPU only. Compares five label-prior corrections on test-like training recordings (all seeds) and selects one by a rule fixed before the run; EM sensitivity variants; per-class KL contributions (20,000 resamples); Seizure alarm rates; vote counts; fold assignments; package versions | [notebook7f5dbd3c11](https://www.kaggle.com/code/beakedjungle90/notebook7f5dbd3c11) |
| 11 | `11_seeds_original_200s.ipynb` | Original 200 s models, seeds 1042/2042 with reflect/truncate views; causal GRU; Transformer learning-rate check | [notebookaf63d6a691](https://www.kaggle.com/code/beakedjungle90/notebookaf63d6a691) |
| 12 | `12_shift_augmentation_seeds.ipynb` | Window-shift experiment (07) with seeds 1042/2042; seed-averaged tests | [notebook27e9b723d5](https://www.kaggle.com/code/beakedjungle90/notebook27e9b723d5) |
| 13 | `13_mechanism_probe_fill.ipynb` | Linear probe of the learned representations; BA training with spliced-EEG and noise fills | [notebook5da7aea52b](https://www.kaggle.com/code/beakedjungle90/notebook5da7aea52b) |
| 14 | `14_cbramod_ba_seeds.ipynb` | CBraMod boundary-agnostic 200 s model, training seed 1042; residual shortcut per seed and seed-averaged | [notebook86ca90702e](https://www.kaggle.com/code/beakedjungle90/notebook86ca90702e) |
| 15 | `15_transformer_long_training.ipynb` | 50 s Transformer and Mamba with 15 instead of 6 stage-1 epochs (seed 42; Transformer also at LR 5e-4); per-epoch validation curves | [notebook0a6544c5d9](https://www.kaggle.com/code/beakedjungle90/notebook0a6544c5d9) |
| 16 | `16_cbramod_splice_fill.ipynb` | CBraMod boundary-agnostic 200 s model with spliced-EEG fill instead of mirror fill (seed 42); residual asymmetry against the mirror-filled model | [notebooka38a0d34ff](https://www.kaggle.com/code/beakedjungle90/notebooka38a0d34ff) |
| 17 | `17_public_model_probe.ipynb` | Edge probe on a published HMS model without retraining: cell A (first) builds a probe set of 495 full-context recordings × 3 views and redirects the notebook's test-data reads to it; cell B (last) computes probability shifts. Run inside a copy of the VIPEEGNet notebook (`kaggle.com/code/sunyuri/hms-vipeegnet`, the authors' code and weights, not redistributed here). VIPEEGNet's training shift, clipped to the recording, is quoted in the notebook's first cell | Kaggle copy of sunyuri/hms-vipeegnet |

Model checkpoints and out-of-fold predictions are in the outputs of the Kaggle notebook versions linked above (make them public before review). Checkpoints for the v6 seeds used by 08 are also in the Kaggle dataset [hms-v6-ckpts](https://www.kaggle.com/datasets/beakedjungle90/hms-v6-ckpts).

**Run order.** 01b → 01 → 02 → 03 → 04 → 05 → 06 → 07 → 11 → 12 → 13 → 14 → 15 → 16, then 10 (prior correction) and 08 (hidden-test submissions), and finally 09 for the statistics. Each notebook's first cell lists the outputs it needs as inputs (Kaggle: Add Input → Your Work → Notebooks). 01c is independent.

## Paper ↔ source

| Paper | Source |
|---|---|
| Fig. 1 (mechanism schematic) | `scripts/fig1_mechanism.py` |
| Table II, shortcut signatures (three seeds) | 09 → `T4_shortcut_signatures.csv`, `T5_matched_input_asymmetry.csv`, `T5b_truncation_shift_per_class.csv` (seeds from 11) |
| Context availability and label mix (Sec. IV-A) | 09 → `T1a_context_by_votes.csv`, `T1b_label_priors.csv` |
| Boundary-only predictor (Sec. IV-A) | 02 |
| Embedding probe (Sec. IV-A) | 13 |
| Spectrogram audit (Sec. IV-B) | 03 |
| Table III and Fig. 2, hidden test | 08 (each Kaggle version = one row) → `results/hidden_test_scores.csv`; 09 → `T9a`–`T9c`, `fig_hidden_test` |
| Prior-correction proxy and EM diagnosis (Sec. IV-C) | 10 → `T10a`–`T10d`, `primary_method.json` |
| Seizure alarm rates (Sec. V) | 10 → `T12_alarm_rates.csv` |
| Vote counts (Sec. III-A) | 10 → `T13_vote_counts.csv` |
| Table IV, window-shift augmentation (three seeds) | 12 (seed 42 also in 07) |
| Fig. 3, matched-input asymmetry | 09 → `fig_asymmetry` |
| Fig. 4, class-probability shift | 09 → `fig_truncation_shift` |
| Published-model edge probe (Sec. IV-D) | 17 → `v14_probe_vipeegnet.csv` |
| BA residual checks, CBraMod, fill types (Sec. IV-E) | 09 → `T5`; 06; 14 (CBraMod seeds); 13; 16 → `v13_cbramod_splice.csv` (CBraMod spliced fill) |
| Table V, real context effect; per-class effects | 09 → `T6_real_context_effect.csv`; 10 → `T11a`, `T11b` |
| Table VI and Fig. 5, architectures and seeds | 09 → `T2`, `T3`, `fig_architecture_seeds`; Transformer learning rates in 11; training length in 15 → `v12_long_training.csv`, `v12_epoch_curves.csv` |
| Reweighting, calibration (Sec. IV-H) | 09 → `T7`, `T8` |
| Causal Mamba and causal GRU (Sec. IV-H) | 11 (pooled out-of-fold table) |
| Streaming memory and latency (Sec. IV-H) | 01c |
| Fold assignment of every training row | `results/folds/fold_assignments.csv` (from 10) |


## Supplementary tables ↔ files

| Supplementary table | File |
|---|---|
| S1 hidden-test submissions | `results/hidden_test_scores.csv` |
| S2 causal models, streaming | `results/tables/v10_causal.csv`, `results/tables/streaming_benchmark.csv` |
| S3 pairwise architecture tests, Transformer learning rates and training length | `T3_architecture_pairwise.csv`, `v10_transformer_lr.csv`, `v12_long_training.csv`, `v12_epoch_curves.csv` |
| S4 per-seed shortcut signatures and residual checks | `T4_shortcut_signatures.csv`, `T5_matched_input_asymmetry.csv`, `T5b_truncation_shift_per_class.csv` |
| S5 hyper-parameters | `supplementary/build_supp.py` |
| S6 per-class KL | `T11b_per_class_differences.csv` |
| S7 prior corrections on the proxy test set | `T10a_proxy_kl.csv`, `T10d_em_estimated_priors.csv` |
| S8 alarm rates | `T12_alarm_rates.csv` |
| S9 vote counts | `T13_vote_counts.csv` |

The supplementary file (`supplementary/supplementary.pdf`, 3 pages; JBHI counts it towards the 14-page limit) is built with `python supplementary/build_supp.py results/tables results/tables results/tables out/` (Markdown) and `python supplementary/make_docx.py out <reference.docx> portrait` (Word, then PDF). It shows compact versions of each table; the CSV files listed above are the full versions.

Kaggle notebook versions missing from `hidden_test_scores.csv` (1, 3, 4, 7, 27, 30, 31, 37, 40, 42, 45, 48) were never submitted to the competition.

## Data

HMS – Harmful Brain Activity Classification (Kaggle, 2024): https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification. The data are not redistributed here; accept the competition rules on Kaggle to use them.

## Licence

MIT (see `LICENSE`). `06_cbramod.ipynb` adapts the CBraMod module from braindecode under BSD-3-Clause (see `THIRD_PARTY_NOTICES.txt`).

## Citation

To be added on publication.
