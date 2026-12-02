# Head-to-head benchmark against recent published CTG models

Written on 2026-12-02, **before any benchmark model was trained or the held-out set was scored**. Every result is logged in `results/benchmark/holdout_runs.log`.

## Why re-implement instead of copying numbers

Published CTU-UHB results can't be compared with each other or with ours. Studies use different pH thresholds (< 7.05, 7.15 or 7.20), different splits and different signal segments, and usually report one small test split without confidence intervals.

The strongest recent claim is a self-supervised PatchTST "foundation model" (Fridman & Ben Shachar, arXiv 2601.06149, 2026), which reports AUC 0.83 at pH < 7.15. That figure comes from:
- one test split of 55 recordings (11–12 acidemic), with no confidence interval;
- pretraining on all 552 CTU-UHB recordings, **including its own test recordings**;
- added training "positives" that were caesarean cases from another dataset.

No code or weights were released. The fair comparison is to train each published approach on **our 386 development labours only**, then score it **once** on **our locked 166 held-out labours**, with the same label, bootstrap CIs, and a paired test against CTG-Escalate.

## Models (architectures follow the cited papers; hyperparameters fixed in advance, no tuning)

| ID | Approach | Source | Input |
|---|---|---|---|
| M1 | Multimodal CNN (separate FHR and UC conv branches, fused) | Petrozziello et al., IEEE Access 2019 (MCNN; about 0.75 reported on CTU-UHB) | last 60 min, FHR + UC, 1 Hz |
| M2 | 1-D ResNet (3 residual blocks, 64/128/128 filters, kernels 8/5/3), FHR only | Wang et al. 2017; best model in the cross-database CTG study, IEEE JTEHM 2025 | last 60 min, FHR, 1 Hz |
| M3 | PatchTST, channel-independent, trained from scratch | Nie et al., ICLR 2023 | 7.5-min windows (1,800 samples at 4 Hz), patch 48, stride 24 |
| M4 | **PatchTST + channel-asymmetric masked pretraining** (mask 40% of FHR patches in groups of ≥ 2, never UC; MSE on masked FHR) | Fridman & Ben Shachar 2026 | as M3; pretrained on our merged corpus |

M4 differences from the paper, stated up front:
1. **Pretraining corpus.** M4 pretrains only on recordings with `pretrain_ok = True` in `data/ctg_corpus/`: CTU-UHB development, JNU-CTG development and FHRMA, about 7,986 hours. The paper used 2,444 hours that included its test set. Neither held-out set is ever seen.
2. **No SPaM caesarean "positives".** We don't have SPaM, and relabelling caesareans as acidemic would change the label.
3. **Unstated hyperparameters** take PatchTST defaults: d_model 128, 8 heads, 3 layers, feed-forward 256, dropout 0.2.
4. **Recording score** = the mean window probability over the last 60 minutes (15 windows, stride 3.75 min). The paper's segment-level logistic regression is under-specified.

## Shared protocol (all of M1–M4)

- **Label:** cord artery pH < 7.15 (primary), as in the main project.
- **Preprocessing:** FHR outside 50–210 bpm becomes missing, then linear interpolation (edges use the nearest value), then ÷ 160. UC is clipped to 0–100, then ÷ 100, with missing set to 0. This is the CTGDL / Fridman recipe.
- **Training:**
  - 5-fold stratified CV on the 386 development labours, seed 20261204.
  - Each fold: AdamW (lr 1e-3 for CNNs and PatchTST from scratch, 1e-4 for fine-tuning M4), weight decay 1e-2, BCE with positive-class weight equal to neg/pos.
  - At most 40 epochs, with early stopping on that fold's validation AUROC (patience 8).
  - Training augmentation: the 60-minute window ends at a random point 0–5 minutes before delivery.
- **Development CV AUROC** comes from the out-of-fold predictions. It is reported, but used to choose nothing.
- **Held-out score** = the mean probability of the 5 fold models. The held-out set is scored once.
- **Comparison:** AUROC with 95% bootstrap CI (1,000 resamples), and a paired AUROC difference against CTG-Escalate's frozen held-out scores. Every model scores all 166 records; there is no gate, matching `discrimination_all` in `results/holdout/results.json`.

**Addendum, set before any held-out scoring.**
- **M4 pretraining:** 4,000 Adam steps (lr 1e-4) of 128 windows, which is 512,000 windows (about 64,000 window-hours, roughly 8 passes over the eligible corpus). Windows with more than 30% of FHR missing are rejected. The budget was fixed in advance.
- **Training details:** CNN batch 32. PatchTST batch 64, with 8 random windows per labour per epoch.
- **Smoke test:** 2 folds × 2 epochs on development data only. It was a code check, not used for any choice.

## Expectations (written before running)

With 386 training labours, deep models are expected to land around 0.6–0.75. They should not clearly beat a 29-feature logistic regression, and every confidence interval will be wide (32 positives). M4 vs M3 is the real question: does pretraining on about 8,000 unlabelled hours help when labels are scarce? Antepartum-heavy pretraining data may limit how much it helps.

## Results (one held-out run, logged in `results/benchmark/holdout_runs.log`; full numbers in `results/benchmark/results.json`)

Held-out set: 166 labours, 32 acidemic (pH < 7.15). Every model was trained only on the 386 development labours.

| Model | Dev CV AUROC (out-of-fold) | Held-out AUROC (95% CI) | Paired difference vs CTG-Escalate (95% CI) |
|---|---|---|---|
| **CTG-Escalate (ours, frozen 2026-12-02)** | (see main README) | **0.739 (0.628–0.834)** | — |
| B0 computerized FIGO rule | — | 0.639 (0.537–0.734) | −0.099 (−0.182 to −0.018) |
| B1 LR, 7 FIGO features | — | 0.728 (0.622–0.830) | −0.010 (−0.088 to +0.062) |
| B2 GBM, 29 features | — | 0.788 (0.693–0.873) | +0.050 (−0.015 to +0.128) |
| M1 Multimodal CNN (Petrozziello-style) | 0.682 | 0.728 (0.627–0.817) | −0.011 (−0.091 to +0.079) |
| M2 1-D ResNet, FHR only | 0.646 | 0.733 (0.631–0.830) | −0.006 (−0.087 to +0.089) |
| M3 PatchTST, from scratch | 0.534 | 0.660 (0.539–0.767) | −0.078 (−0.202 to +0.045) |
| M4 PatchTST + masked pretraining (Fridman 2026 recipe, leak-free) | 0.545 | 0.688 (0.572–0.792) | −0.050 (−0.144 to +0.048) |

**Reading it.**
- **No recent deep model beat CTG-Escalate.** The CNN and the ResNet tied it (difference ≈ 0.01, CI spanning zero). The PatchTST models were worse, though not significantly. Only the FIGO rule is significantly worse than ours.
- **Pretraining did not deliver.** On our 386 labels it gave +0.03 held-out AUROC and +0.01 in development CV over the same model trained from scratch. Both differences are within noise, and both PatchTST variants were the weakest models.
  - The pretraining data were 94% antepartum hours (JNU-CTG), whereas the task is intrapartum.
  - The reconstruction loss fell steadily (MSE 0.054 → 0.005), so the encoder did learn to fill in heart-rate gaps. It just did not turn into acidemia signal.
- **We could not reproduce the paper's AUC 0.83.** Its number differs from ours in three ways:
  - (a) it came from one 55-recording test split (11–12 positives), whose 95% CI would be roughly ±0.15;
  - (b) its pretraining included its own test recordings;
  - (c) it added caesarean "positives" from SPaM.
  We avoided all three. The 0.83 may still be achievable with their unpublished hyperparameters, but nothing here supports it.
- **The same caveat applies to us.** The CIs (about ±0.10) overlap across everything except B0. These results show "no better than", not "worse than".

## Published CTU-UHB results, for context only (not comparable: different splits, thresholds, training data)

| Study | Setting | Reported AUC on CTU-UHB |
|---|---|---|
| Fridman & Ben Shachar 2026, arXiv 2601.06149 | PatchTST + masked pretraining; pH < 7.15; one 55-recording test split; pretraining saw the test set | 0.83 (0.853 on uncomplicated vaginal deliveries) |
| Petrozziello et al. 2019, as cited by Fridman 2026 | MCNN trained on > 35,000 Oxford births | ≈ 0.75 |
| Ben M'Barek et al. 2023 (DeepCTG 1.0) | LR on FIGO-type features; pH < 7.15 | 0.74 |
| McCoy et al. 2024, PMC11499302 | Deep model trained elsewhere; pH < 7.05; external, without / with fine-tuning | 0.72 / 0.76 |
| Ogasawara et al. (CTG-net), as cited | Trained on 2,116 Keio records; external | 0.68 |
| Cross-database study, IEEE JTEHM 2025 | ResNet trained on 9,887 private recordings, tested on CTU-UHB | 0.81 (0.65 in the reverse direction) |
| **This project, CTG-Escalate** | 29-feature LR; pH < 7.15; locked 166-labour held-out set, 32 positives, scored once | **0.739 (0.628–0.834)** |

The models that score highest on CTU-UHB were trained on **thousands to tens of thousands of private labours**. With 386 open training labours, a careful feature pipeline matches the deep models.

## Run notes (2026-12-02)

- The held-out run scored once: one entry in `results/benchmark/holdout_runs.log` (16:45 UTC). Results are in `results/benchmark/results.json`.
