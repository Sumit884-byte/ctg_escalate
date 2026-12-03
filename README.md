# CTG-Escalate
https://huggingface.co/spaces/wqerer/ctg-escalate

**A second reader for labour-ward CTG that flags traces for senior review, says "fix the signal first" when a trace is unreadable instead of guessing, and reports exactly how many acidemic births it would miss per 100 labours.**

> ⚠️ Research prototype built on retrospective data from one Czech hospital (2010–2012). **Not a medical device. Not for clinical use.**

## Result in one paragraph

On a held-out set of **166 CTU-UHB recordings** from one Czech hospital (2010–2012), locked before any modelling, CTG-Escalate ranked acidemic births (umbilical artery pH < 7.15) above non-acidemic ones with **AUROC 0.739 (95% CI 0.628–0.834)**. A computerized FIGO-style rule scored **0.639 (0.537–0.734)** on the same records, a paired difference of **+0.099 (95% CI +0.018 to +0.182)**. At its pre-selected threshold, CTG-Escalate raised **18.1 escalations per 100 labours** and **missed 15 of 32 acidemic births (9.0 per 100 labours)**. The FIGO rule raised 13.9 escalations per 100 and missed 23 of 32 (13.9 per 100). For severe acidemia (pH < 7.05), CTG-Escalate missed 3 of 13 and the rule missed 8 of 13. CTG-Escalate declined to score 7.8% of traces because of signal loss. **It did not beat** a logistic regression on 7 FIGO features (0.728) or gradient boosting (0.788, the model I rejected during development); all confidence intervals overlap.

## Why it matters

- **Nearly 900,000 babies a year die during labour** (intrapartum stillbirths, 46% of all stillbirths in 2023), and UNICEF says most could be prevented with high-quality care during childbirth. ([UNICEF / UN IGME](https://data.unicef.org/topic/child-survival/stillbirths/))
- **CTG is read by eye, and experts disagree.** Nine expert obstetricians reading 634 recordings from this same CTU-UHB database agreed on the overall classification only 48% of the time. ([Hruban et al., J Eval Clin Pract 2015](https://pubmed.ncbi.nlm.nih.gov/26011725/))
- **Errors cut both ways.** Compared with intermittent auscultation, continuous CTG halved neonatal seizures (RR 0.50) but raised caesarean rates (RR 1.63), with no difference in perinatal death. ([Alfirevic et al., Cochrane CD006066, 2013](https://pubmed.ncbi.nlm.nih.gov/23728657/)) Under-reading the trace harms babies; over-reading it harms mothers.

## What it does

| | |
|---|---|
| **Input** | The last 60 minutes of fetal heart rate (FHR) and uterine contractions (UC), 4 Hz, before delivery |
| **Output** | One of: 🔴 **Escalate for senior review** · 🟢 **Continue routine monitoring** · ⚠️ **Signal inadequate: check transducer** |
| **User** | A midwife or junior obstetrician in a busy labour ward, as a *second reader*. Never the decision-maker. |
| **Outcome predicted** | Umbilical artery pH < 7.15 at birth (primary); pH < 7.05 (secondary, same scores) |

## Quick start: reproduce every number from a clean clone

```bash
uv venv .venv --python 3.12 && uv pip install -p .venv -r requirements.txt   # or: python -m venv .venv && pip install -r requirements.txt
source .venv/bin/activate
bash scripts/download_data.sh            # ~41 MB from PhysioNet, no login; verifies PhysioNet SHA-256 checksums
python scripts/build_features.py         # -> data/features.csv (deterministic, ~6 s)
python evaluate.py --split holdout --seed 20261204 --rerun-reason "reproduction"   # scores the frozen models
python error_analysis.py                 # plots every missed acidemic birth and every abstained trace
python app.py                            # demo at http://127.0.0.1:7860
python video/make_video.py               # 170 s narrated demo video (Kokoro neural TTS + ffmpeg; model setup in video/narrated_video.py)
```

The repository ships the frozen models (`models/models.pkl`) and configuration (`config.yaml`). `evaluate.py` checks both against the SHA-256 hashes recorded at freeze time and refuses to run if either has changed. To rebuild the models from scratch, run `python develop.py` before `evaluate.py`. I checked this in a clean copy of the repository: it produces a byte-identical `models.pkl` (same SHA-256) and identical `results/holdout/results.json`.

## Split discipline (the timeline)

All times are 2 Dec 2026, IST (UTC+5:30), from file modification times and `results/holdout_runs.log`.

| Time | Step |
|---|---|
| 18:10:21 | `scripts/make_split.py` wrote `splits/holdout_ids.txt` before any feature or model code existed. The split is a stratified 30% (label × delivery mode) with seed 20261204. **SHA-256 `144842a89a80cc200c73ff94b7ec86102f846a1a5b00e5f709c23eb9b7cc23f6`** |
| 18:10–18:15 | All feature design, sanity plots, baselines, model selection, calibration, abstention cut-off and threshold were done **on the 386 development records only** (`develop.py` asserts no overlap with the held-out set) |
| 18:15:04 | `config.yaml` and `models/models.pkl` frozen (models SHA-256 `0bc360a4…0962`) |
| 18:16:30 | **Single held-out run** (`evaluate.py --split holdout`). The log shows exactly one run, with no reruns. |

Decisions I changed during development, all before the held-out run and visible in the code:
1. **Variability amplitude:** max−min per minute → 5th–95th percentile band. Single-sample spikes were making 39% of minutes look like "increased variability".
2. **FIGO baseline:** a 60-minute mean → 10-minute segments. Dev record 1017 (pH 7.00) had 20 minutes of tachycardia at about 178 bpm and then terminal bradycardia at about 78 bpm, and the hourly mean of 135 hid both.
3. **Model:** my first design was the mean of logistic regression and gradient boosting. In development CV it scored 0.668 against 0.700 for logistic regression alone, so the pre-stated rule "highest dev-CV AUROC wins" picked logistic regression. The decision is logged under `model_selection` in `config.yaml`.

## How it works

### 1. Data
[CTU-UHB Intrapartum Cardiotocography Database v1.0.0](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/): 552 recordings selected from 9,164 labours at the University Hospital in Brno, Czech Republic, 2010–2012. Each recording has up to 90 minutes of FHR and UC at 4 Hz, ending at delivery, and every header carries umbilical artery pH. 105 have pH < 7.15 and 40 have pH < 7.05 (both strict "<"; with "≤" the counts are 113 and 44). 46 were caesarean deliveries.

| Split | Records | pH < 7.15 | pH < 7.05 | Caesarean |
|---|---|---|---|---|
| Development | 386 | 73 | 27 | 32 |
| Held out | 166 | 32 | 13 | 14 |

### 2. Preprocessing (`ctg/signal.py`)
Every step is a fixed transform with no fitted parameters, so it cannot leak information between records.
- Take the **last 60 minutes**.
- FHR samples that are 0, below 50 or above 210 bpm become *missing*.
- **Spike removal:** samples more than 25 bpm from a 15-second running median become missing.
- Gaps of **15 s or less are linearly interpolated**; longer gaps stay missing.
- **Signal loss** is the fraction of the hour with no usable FHR after these steps. It is used **only by the abstention gate, never as a model feature**, so the model cannot learn "noisy trace ⇒ acidemia".
- **Baseline:** iterative 5-minute moving average that excludes samples more than 20, then 15, then 10 bpm from the current estimate, so accelerations and decelerations don't drag it (in the spirit of Mantel et al., 1990).
- **Contractions:** peaks in the 20-second-smoothed UC signal, at least 60 s apart, with prominence of 10 or more.

### 3. Features (`ctg/features.py`): 29 model features
- **Baseline:** mean; last 15 min; drift; lowest and highest 10-minute segment; time tachycardic or bradycardic.
- **FHR distribution:** 5th percentile; standard deviation; time below 100 bpm.
- **Variability:** per-minute amplitude (5th–95th percentile, outside decelerations); fraction of minutes with reduced (< 5 bpm) or increased (> 25 bpm) variability; Dawes-style short-term variability on 3.75-second epochs.
- **Events:** accelerations and decelerations are departures of more than 15 bpm from baseline lasting over 15 s, all normalized per hour of *valid* signal.
- **Deceleration measures:** rate; area (bpm·s) over the hour and over the last 30 minutes; depth; duration; number of prolonged decelerations (> 3 min).
- **Late-type decelerations:** nadir more than 20 s after a contraction peak, with a gradual onset of 30 s or more to the nadir.
- **Contractions:** rate; share of contractions with any deceleration, and with a late deceleration; mean nadir lag after the contraction peak.

### 4. Methods compared

| | Method | Details |
|---|---|---|
| **B0** | Computerized FIGO-style rule | An approximation of FIGO 2015 on the 60-minute window. **Pathological:** any 10-minute baseline below 100; reduced variability for 50+ min; increased variability in more than half the minutes; late or prolonged decelerations (3 or more) spread over more than 30 min; or a single deceleration longer than 5 min. **Normal:** all 10-minute baselines within 110–160, variability amplitude 5–25, and no repetitive decelerations (decelerations with 50% or more of contractions). **Suspicious:** everything else. Escalate = pathological. AUROC uses the 0/1/2 class. |
| **B1** | Logistic regression, 7 FIGO features | Lowest and highest 10-minute baseline, variability amplitude, reduced-variability fraction, decelerations per hour, prolonged decelerations, late-deceleration share of contractions |
| **B2** | Gradient boosting, 29 features | sklearn `HistGradientBoostingClassifier` (depth 3, 200 iterations, learning rate 0.05, min leaf 20, L2 1.0) |
| **CTG-Escalate** | L2 logistic regression (C = 0.1), 29 features → Platt calibration → signal-loss gate | Hyperparameters fixed in advance, with no tuning. The calibrator is fitted on out-of-fold dev scores. |

### 5. Decision policy, frozen in `config.yaml`
- **Check transducer** if FHR signal loss is above **45%**. The rule, stated in advance: among cut-offs that set aside no more than 15% of dev traces, choose the one with the highest out-of-fold dev AUROC on answered traces, breaking ties toward abstaining less.
- **Escalate** if calibrated risk is above **0.286**. This is the threshold that matches the FIGO rule's specificity on dev (0.859), so the comparison asks: *at the same false-alarm burden, who misses fewer acidemic births?* On dev, out-of-fold sensitivity at this threshold was 0.42, against 0.31 for the rule.
- **Continue** otherwise.

## Evaluation

### Development (5-fold CV repeated 5 times, 386 records, 73 positives)

| Method | Dev-CV AUROC (mean ± SD over repeats) |
|---|---|
| B0 FIGO rule | 0.641 (no fitting) |
| B1 LR, 7 FIGO features | 0.681 ± 0.007 |
| B2 gradient boosting | 0.607 ± 0.015 |
| LR + GBM mean (first design, rejected) | 0.668 ± 0.014 |
| **CTG-Escalate (LR, 29 features)** | **0.700 ± 0.007** |

### Held out (166 records, 32 positives at pH < 7.15; one run; 1,000-sample bootstrap 95% CIs)

| Method | AUROC | AUPRC | AUROC on the 153 answered traces |
|---|---|---|---|
| **CTG-Escalate** | **0.739 (0.628–0.834)** | 0.473 | 0.724 |
| B0 FIGO rule | 0.639 (0.537–0.734) | 0.275 | 0.657 |
| B1 LR, 7 FIGO features | 0.728 (0.622–0.830) | 0.519 | 0.749 |
| B2 gradient boosting | 0.788 (0.693–0.873) | 0.484 | 0.774 |

Paired bootstrap differences in AUROC, all 166 records:
- CTG-Escalate − B0: **+0.099 (+0.018 to +0.182)**
- CTG-Escalate − B1: +0.010 (−0.062 to +0.088)
- CTG-Escalate − B2: −0.050 (−0.128 to +0.015)

For context, published CTU-UHB results under proper evaluation fall between AUROC 0.68 and 0.75 (arXiv:2601.06149). Those studies used different splits and definitions, so this is context, not a head-to-head comparison.

#### In clinical units, per 100 labours (all 166 held-out records)

| | CTG-Escalate | FIGO rule |
|---|---|---|
| Escalations | 18.1 | 13.9 |
| "Check transducer" (not scored) | 7.8 | — |
| Continue | 74.1 | 86.1 |
| **Missed acidemic births** (pH < 7.15, called "continue") | **9.0 (15 of 32)** | **13.9 (23 of 32)** |
| Acidemic births routed to "check transducer" | 2.4 (4 of 32) | — |
| Missed severe acidemia (pH < 7.05) | **3 of 13** (+2 routed to check transducer) | **8 of 13** |
| Sensitivity / specificity (answered traces) | 0.46 / 0.86 | 0.32 / 0.89 |
| PPV (answered traces) | 0.43 | 0.39 |

The threshold was matched to the rule's specificity **on dev**. On held-out data, CTG-Escalate's specificity came out a little lower (0.864 vs 0.888), so part of its extra sensitivity comes from raising more alerts. At *exactly* the rule's held-out specificity, its sensitivity is 0.43 against the rule's 0.32. B1 reaches 0.57 at that point.

#### Secondary label, calibration, subgroups

- **pH < 7.05** (13 positives; same scores, no retraining). The CIs are very wide.

  | Method | AUROC (95% CI) |
  |---|---|
  | CTG-Escalate | 0.820 (0.664–0.930) |
  | B0 | 0.712 (0.550–0.838) |
  | B1 | 0.758 (0.560–0.923) |
  | B2 | 0.899 (0.840–0.949) |

- **Calibration:** mean predicted risk 19.2% against an observed rate of 19.3%; ECE (10 quantile bins) 0.064. See `results/holdout/roc_calibration.png`.
- **Vaginal deliveries** (152 records, 27 acidemic): CTG-Escalate AUROC 0.702 against the rule's 0.606; 14 misses.
- **Caesarean deliveries** (14 records, 5 acidemic): AUROC 1.00 against 0.87; 1 miss. **This sample is far too small to mean anything.**

#### The abstention gate: an honest finding
The gate set aside 13 held-out traces (7.8 per 100), 4 of them acidemic. When I scored them anyway, the model ranked them well (AUROC 0.83 on 13 traces) and would have escalated 5. The same pattern held in development: across the eligible cut-offs (35–60% loss), out-of-fold AUROC on answered traces moved only between 0.695 and 0.721, against 0.705 with no gate at all. **On this dataset, scattered signal loss did not measurably degrade the model.** The gate is a safety and workflow feature: it refuses to score a trace that is more than 45% blank. I haven't shown that it improves accuracy, and it adds workload.

### Error analysis (`python error_analysis.py` → `results/holdout/error_cases.md`, `results/holdout/cases/*.png`)
- **11 of the 15 missed acidemic births are borderline** (pH 7.10–7.14, just under the 7.15 cut-off). Their traces mostly look unremarkable: FIGO class 0 or 1, few decelerations.
- **3 severe misses:** records 2009 (pH 6.96), 1029 (6.97) and 1425 (7.03).
- **Record 2009 is the instructive one** (`results/holdout/cases/false_negative_2009.png`). The baseline is tachycardic at 173–182 bpm, with eight deep decelerations to 60–100 bpm in 40 minutes, which any clinician would escalate. The model gave it risk 0.19 against a threshold of 0.29. Two things failed:
  1. The UC channel is weak, so the decelerations were never linked to contractions. Neither the late-deceleration features nor the FIGO "repetitive" criterion fired.
  2. **The final 17 minutes had no signal at all**, yet total loss was only 31%, under the 45% gate. The gate measures *total* loss, and a trailing gap at the end of labour is far more dangerous than scattered dropouts. This is the first thing I would fix (see "Another month").
- 5 of the 15 misses had 20–40% signal loss: below the gate, but enough to hide decelerations.

### Scaling test on a 12,606-pregnancy dataset (JNU-CTG)

No public *intrapartum* CTG dataset with cord pH is larger than CTU-UHB. The largest open CTG dataset is JNU-CTG (2026, CC BY 4.0): 20,769 **antepartum** 30-minute recordings from 12,606 pregnancies in China, with expert FIGO labels and neonatal asphyxia outcomes (0.72%). I ran three pre-registered experiments, with a pregnancy-level held-out set locked first and scored once. Details are in [external/jnu/README.md](external/jnu/README.md).

| Question | Result |
|---|---|
| Do my features capture what experts see? | **Yes.** LR on the 29 features predicted the experts' FIGO label with AUROC **0.835 (0.823–0.848)** on 3,782 held-out pregnancies. |
| Does my hand-written FIGO rule agree with experts? | **No.** κ = 0.09; it flagged 6.6% of traces against the experts' 52.8%. Its thresholds were written for labour traces. |
| Does the frozen CTU-UHB model predict asphyxia here? | **No.** AUROC 0.485 (0.42–0.55), and it predicts 13% risk where 0.7% is observed. |
| Does retraining on 8,824 pregnancies help? | **No.** AUROC 0.520 (0.41–0.63), the same as the experts' own FIGO reading (0.528). |

The conclusion is that an antepartum CTG recorded 1–2 weeks before birth carries no detectable signal about birth asphyxia, for models or for experts. So this dataset cannot test CTG-Escalate's intrapartum claim, and the model must not be used outside labour.

## Benchmark against recent published models

See `benchmark/README.md`, which was pre-registered before scoring. Four published model families were re-implemented and trained on the same 386 development labours, then scored once on the same 166 held-out labours:
- a multimodal CNN (Petrozziello 2019);
- a 1-D ResNet (from the 2025 cross-database study);
- PatchTST;
- PatchTST with the 2026 masked "foundation model" pretraining, done leak-free on our merged corpus.

| Held-out AUROC (95% CI) | |
|---|---|
| **CTG-Escalate** | **0.739 (0.628–0.834)** |
| 1-D ResNet | 0.733 (0.631–0.830) |
| Multimodal CNN | 0.728 (0.627–0.817) |
| PatchTST + masked pretraining | 0.688 (0.572–0.792) |
| PatchTST from scratch | 0.660 (0.539–0.767) |

No deep model beat CTG-Escalate. Every paired difference has a CI spanning zero. Pretraining added only +0.03, which is within noise. The preprint's AUC 0.83 came from a 55-record test split that its own pretraining had seen, and it was not reproduced under a leak-free protocol. Rebuild with `python benchmark/pretrain.py && python benchmark/run.py` (needs `torch`).

## Merged CTG corpus (CTU-UHB + JNU-CTG + FHRMA)

`python scripts/build_corpus.py` merges three open datasets into one harmonized waveform corpus in `data/ctg_corpus/` (about 5 s to build; 624 MB; git-ignored):
- **Size:** 21,456 recordings from 13,293 patients or pregnancies, **11,301 hours** of FHR and UC at 4 Hz.
- **FHRMA:** 135 Lille recordings (234 h), taken from the CTGDL repackaging ([Zenodo 10.5281/zenodo.19510407](https://doi.org/10.5281/zenodo.19510407), GPL-3.0). They have no outcomes. Download the archive into `data/raw/fhrma/` and the build adds them automatically.
- **Storage:** `fhr_x4.npy` and `uc_x4.npy` hold uint16 values equal to value × 4, which is lossless; the round-trip error was checked as 0.
- **Index:** `index.csv` has one row per recording, with source, phase (intrapartum or antepartum), offset and length, signal-loss fraction, and the labels each source actually has (pH and BDecf; asphyxia, expert FIGO and Apgar).

**The labels are deliberately not merged into a single target.** CTU-UHB measures cord pH after labour. JNU-CTG measures diagnosed asphyxia after a trace recorded 1–2 weeks earlier. A model trained on the pooled labels would mostly learn which hospital a trace came from. What the merged corpus is good for is **label-free (self-supervised) pretraining**: 7,986 hours are eligible, followed by fine-tuning on the CTU-UHB pH task. Both locked held-out sets are marked `pretrain_ok = False`, so no evaluation trace is ever seen during pretraining.

## Who benefits, and who could be harmed

- **Benefits:** labour-ward staff facing a high CTG-reading load and inter-observer variability; mothers and babies in units without continuous senior cover, who get a structured prompt for review.
- **Harmed by false negatives (the worst error):** an acidemic baby whose trace is called "continue". This means false reassurance, and automation bias can delay delivery. **At the chosen threshold the system misses about half of acidemic births (15 of 32).** A "continue" must never be read as reassurance, and the demo says so on every "continue" decision.
- **Harmed by false positives:** mothers exposed to unnecessary escalation and to operative or caesarean delivery and their risks; staff alarm fatigue. On held-out data, 17 of 30 escalations (57%) were for babies without acidemia.
- **Harmed by abstention:** 7.8 "check transducer" calls per 100 labours add work. In this data the gate did not demonstrably improve accuracy, and its total-loss rule missed the most dangerous pattern, a trailing gap.
- **Equity and generalization:** one hospital, one monitor fleet, one population, 2010–2012. Performance on other monitors, populations, gestational ages (the database is ≥ 37 weeks), or with fetal scalp electrodes vs. external ultrasound is **unknown**.

## Limitations

- Single centre, n = 552, only 32 held-out positives. The confidence intervals are wide, and the comparison with B1 and B2 is inconclusive.
- pH is a *surrogate* outcome, not neonatal injury (HIE, death). The database's neonatal outcome fields are marked "not ready yet".
- The task is retrospective: "the last 60 minutes before delivery" is not the same as real-time prediction during labour, when the end of the trace is not known.
- The computerized FIGO rule is my approximation of a visual guideline. Clinicians reading the same traces might do better or worse. The expert annotations listed on PhysioNet are not yet available, so there is no clinician-reader comparison.
- CTU-UHB signal quality is known to be low (median 17% FHR loss in the final hour of dev traces). UC is often missing or saturated, which hurts deceleration-timing features.
- The caesarean subgroup (14 held-out records) is too small to evaluate.

## Another month

1. **A better gate:** abstain on a trailing gap (no signal in the final 10–15 min) and on UC loss, not just total FHR loss. Record 2009 shows why.
2. External validation on a second open CTG dataset, or a partner hospital's data, with the threshold fixed.
3. A sliding-window, real-time version evaluated hour by hour during labour, not just at the end.
4. A clinician-reader comparison on the same held-out traces (FIGO classification by 2–3 obstetricians).
5. Revisit gradient boosting with proper nested CV, and with more data. It lost in development but won on held-out data, which suggests the 386-record dev set is too small to rank models reliably.

## Repository layout

```
scripts/download_data.sh    download + checksum-verify CTU-UHB
scripts/make_split.py       writes the locked held-out split (refuses to overwrite)
scripts/build_features.py   per-record features -> data/features.csv
ctg/signal.py               windowing, artifact handling, signal loss, baseline, contractions
ctg/features.py             events, variability, features, computerized FIGO rule (B0)
ctg/models.py               B1/B2/CTG-Escalate definitions, calibration, per-record drivers
ctg/metrics.py              AUROC/AUPRC, bootstrap CIs, paired differences, ECE, confusion
develop.py                  dev-only CV, model selection, gate + threshold, freeze config.yaml
evaluate.py                 scores a split; holdout hash checks and run log
error_analysis.py           plots of every held-out miss and abstention
app.py                      Gradio demo replaying held-out records
config.yaml                 frozen decision policy + dev CV results
splits/                     dev_ids.txt, holdout_ids.txt, holdout_ids.sha256
results/holdout/            results.json, predictions.csv, roc_calibration.png, error_cases.md, cases/
results/holdout_runs.log    one line per held-out run
```

## Attribution and licences

- **Data:** CTU-UHB Intrapartum Cardiotocography Database v1.0.0, Open Data Commons Attribution License v1.0.
  - Chudáček V, Spilka J, Burša M, Janků P, Hruban L, Huptych M, Lhotská L. *Open access intrapartum CTG database.* BMC Pregnancy and Childbirth 2014;14:16.
  - Goldberger A, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 2000;101(23):e215–e220.
- **Scaling-test data:** JNU-CTG v1.0.0, Jinan University / First Affiliated Hospital of Jinan University, Zenodo [10.5281/zenodo.21800730](https://doi.org/10.5281/zenodo.21800730), CC BY 4.0. It is used unchanged, apart from the parsing noted in external/jnu/README.md.
- **Corpus data:** FHRMA (Boudet S, et al., Univ. Catholique de Lille). It is used via CTGDL (Fridman N, Zenodo [10.5281/zenodo.19510407](https://doi.org/10.5281/zenodo.19510407)), GPL-3.0, and it is not redistributed here.
- **Clinical reference:** Ayres-de-Campos D, Spong CY, Chandraharan E. *FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography.* Int J Gynaecol Obstet 2015;131:13–24.
- **Libraries:** wfdb, NumPy, SciPy, pandas, scikit-learn, matplotlib, Gradio.

## AI tool disclosure

The code in this repository was written with the help of an AI coding assistant (Claude Code), working from a research brief I provided. Every number in this README was produced by the scripts in this repository and can be regenerated with the commands above. The design decisions (split discipline, the FIGO approximation, the gate and threshold rules, and the changes made during development) are documented above so they can be checked and challenged.
