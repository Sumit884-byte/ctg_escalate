# Scaling test on JNU-CTG (12,606 pregnancies)

Written before `run.py` was executed. The split was locked first (`splits/holdout_records.sha256` = `8fe85597…e6eb`).

**Dataset.** JNU-CTG v1.0.0 (Zenodo [10.5281/zenodo.21800730](https://doi.org/10.5281/zenodo.21800730), CC BY 4.0).
It has 20,769 30-minute **antepartum** CTGs, typically recorded 1–2 weeks before delivery, from 12,606 pregnancies at one hospital in Guangzhou, China.
- **Labels:** an expert FIGO label (normal or abnormal, from two senior obstetricians reaching consensus), Apgar scores, and neonatal asphyxia (0.72%). There is no cord pH.
- **Unit of analysis:** one recording per pregnancy (the first listed), as the dataset README advises, which avoids leakage between recordings of the same patient.
- **Split:** a 30% held-out set at pregnancy level, stratified by asphyxia (seed 20261204): 8,824 development (64 asphyxia) and 3,782 held out (27 asphyxia). 38 pregnancies with no outcome are used only in E1.

**What differs from CTU-UHB.** The recordings are antepartum, not intrapartum. The window is 30 minutes, not 60. The outcome is clinically diagnosed asphyxia, not cord pH. The population is Chinese, not Czech, recorded on different monitors. The feature pipeline is otherwise **unchanged**.

## Experiments and expectations

- **E1: the pipeline against experts.** How well does my computerized FIGO rule (abnormal = suspicious or pathological) agree with the experts' label? Measured as agreement and Cohen's κ over all 12,606, plus the AUROC of a logistic regression on my 29 features predicting the expert label on held-out data. *Expectation:* moderate agreement. My rule was written for labour traces, where decelerations are common, and antepartum traces differ.
- **E2: the frozen CTU-UHB model, no retraining** → neonatal asphyxia. *Expectation:* weak (AUROC close to 0.5–0.6). The training setting, outcome and timing all differ, and a recording made 1–2 weeks before birth has little to say about events during labour.
- **E3: retrain the same pipeline on JNU development data.**
  - Model selection: LR or GBM, whichever has the higher development-CV AUROC.
  - Operating threshold: the one that matches the experts' FIGO specificity on development data (out-of-fold).
  - Held-out set scored once, against the expert FIGO label, the computerized rule and the 7-feature LR.
  - *Expectation:* modest discrimination at best. There are only 27 held-out events, so the confidence intervals will be wide.

## Results (one held-out run, logged in `results/jnu/holdout_runs.log`; full numbers in `results/jnu/results.json`)

The first attempt crashed while parsing Apgar scores (one "/" and one "90" in the data), before any held-out metric was computed or shown. The parsing was fixed and the run repeated. Both events are in the log.

**E1: the pipeline against experts.**
- **The hand-written FIGO rule does not transfer.** It called 6.6% of traces abnormal against the experts' 52.8%, with agreement 52% and Cohen's κ 0.09 (n = 12,606). It caught only 11% of expert-abnormal traces, at 98% specificity. Its thresholds were written for labour traces.
- **The features do transfer.** A logistic regression on the same 29 features, trained on development data, predicted the experts' label on the held-out set with **AUROC 0.835 (0.823–0.848)**, n = 3,782. The signal processing captures what experts see, at a new hospital, on new monitors and in a new population.

**E2: the frozen CTU-UHB model → neonatal asphyxia.**
- **No signal:** AUROC 0.485 (0.421–0.548) on all 12,568 pregnancies with an outcome (91 asphyxia), and 0.456 on the held-out set.
- **Badly miscalibrated:** mean predicted risk 13% against an observed rate of 0.72%.
- **At its frozen threshold:** 16 escalations per 1,000 pregnancies, catching 3 of 90 cases among the traces it scored.

**E3: retrained on JNU development data → neonatal asphyxia** (held-out set: 3,770 pregnancies, 27 asphyxia).

| Method | Held-out AUROC (95% CI) | AUROC for Apgar(1 min) ≤ 7 (81 cases) |
|---|---|---|
| Retrained model (GBM, chosen in dev CV) | 0.520 (0.407–0.629) | 0.486 |
| Experts' FIGO label | 0.528 (0.430–0.614) | 0.547 |
| Computerized FIGO rule (B0) | 0.502 (0.464–0.554) | 0.522 |
| LR, 7 FIGO features (B1) | 0.513 (0.399–0.618) | 0.485 |
| LR, 29 features | 0.506 (0.386–0.617) | 0.506 |
| Frozen CTU-UHB model | 0.456 (0.355–0.554) | 0.472 |

Development CV agreed: every method fell between 0.47 and 0.57. At the experts' specificity, the model and the experts each flagged about 52–54% of pregnancies and each missed 11 of the 27 asphyxia cases.

**Interpretation.** A 30-minute antepartum CTG recorded 1–2 weeks before birth carried **no detectable information about birth asphyxia**: not for the model, and not for the experts' own reading. That is physiologically plausible, since asphyxia mostly develops during labour. This dataset therefore **cannot test CTG-Escalate's actual claim** (intrapartum trace → acidemia at birth). What it does show at scale: the feature pipeline transfers, the hand-written rule thresholds don't, and the CTU-UHB model must not be applied outside labour.
