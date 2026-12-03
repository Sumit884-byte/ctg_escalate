# Best Project for "AI for Medicine" (Devpost, deadline Fri 4 Dec 2026, 11:45pm ET): An Intrapartum CTG Acidemia Triage with a Signal-Quality Gate

**Bottom line:** Build "CTG-Escalate": a model that reads the last 60 minutes of intrapartum fetal-heart-rate and contraction signals from the open PhysioNet CTU-UHB database, outputs "escalate review / continue routine monitoring / signal inadequate – check transducer", and is scored on a locked held-out set against a FIGO-style rule and a logistic-regression baseline, with results stated in alerts per 100 labours. It is the best fit I found between (a) an empty niche in this competition, (b) open data downloadable in minutes with no credentialing, (c) published baseline numbers to compare against, and (d) a pipeline one person can finish and evaluate honestly in ~65 hours.

## TL;DR

- **Top pick: CTG-Escalate on CTU-UHB** (552 intrapartum CTG recordings, FHR + uterine contractions at 4 Hz, Open Data Commons Attribution License v1.0, no login). A 2026 arXiv preprint on a CTG foundation model (arXiv:2601.06149) states that "properly evaluated methods achieve AUC of 0.68–0.75" on this benchmark, so an honest 0.70–0.78 with a signal-quality abstention gate and clinical-unit reporting is competitive under this rubric; no CTG entry was found among the AI-for-Medicine repositories I could see.
- **The bar in this competition is high and specific:** visible rival entries already use locked held-out sets, multiple baselines, external validation and abstention (RetinaGate external AUROC 0.797 on 2,999 EyePACS photos; SepsisWatch evaluated on an unseen hospital in alerts per 100 patient-days; CardioBreath on the official Apnea-ECG x01–x35 test set). Niches already taken: sleep apnea ECG, diabetic retinopathy, sepsis, camera pulse (rPPG), tabular maternal risk, NHANES diabetes screening, lab-report explanation, and ECG electrode-swap detection (ECG-LeadCheck) — the last one kills the obvious "lead reversal" pivot.
- **Lab-specimen direction:** worth pursuing only in a reduced form — an independent, simulation-based head-to-head of FluidFlagger versus classic delta checks on the open eICU demo (ODbL; PhysioNet says it "includes over 2,500 unit stays selected from 20 of the larger hospitals"), because the FluidFlagger paper states: "This study did not directly compare FluidFlagger with local feasibility limits, delta checks, or routine manual review." It ranks #2, not #1, because its ground truth is simulated and it mostly evaluates someone else's model.

## Key Findings

1. **Gallery coverage is partial.** Pages 2–5 of the project gallery could not be fetched (the tool rejected the URLs and site-restricted searches returned only the main challenge page). I supplemented page 1 with ten entries that self-identify as AI-for-Medicine submissions on GitHub. Treat the "empty niche" claim for CTG as "not seen in ~33 of 112 entries," not as proven.
2. **Generic hackathon winners rarely publish held-out metrics.** Of the ~29 healthcare/bio winners I could identify across Devpost, university hackathons, Hackster.io, DoraHacks and one PhysioNet challenge, only the PhysioNet challenge winner published a held-out test metric. General hackathons reward a vivid demo and a sharply felt problem; this hackathon's rubric explicitly does not ("A demo is not evidence"), so the relevant benchmark is the rigorous in-competition entries, not historical winners.
3. **What wins under this rubric** (inferred from the rubric plus the strongest visible rivals): one narrow decision, a public benchmark with a named official or pre-registered split, at least two baselines including a clinical rule, metrics in clinical units (missed cases per 1,000, alerts per 100), an explicit abstain/"ask a human" path, a failure-case analysis, and honest reporting of targets that were missed.
4. **The CTG task fits all of those**: there is a clinical rule to beat (in Troha et al., J Pregnancy 2023, FIGO classification predicted neonatal acidemia, defined as umbilical artery pH < 7.00, with AUC 0.73, 95% CI 0.63–0.84), published model numbers on the same public data, a real signal-processing pipeline (artifact removal, baseline estimation, deceleration detection), and an obvious, defensible abstention trigger (signal loss).

## Details

### 1. The AI for Medicine gallery: what's there and what's empty

**Page 1 (from the verified context; titles only):** AirCast; PlacentaSync; Ursa (triage and home care assistant); PulseMind; ClinNote; DermaVTO; ScreenTalk; HeatWise; CARDION (contactless heart rate); MedLens AI; dr-rohit-your-health-companion; MEDI-MINDAI; Project Unwind; SMS Shield; MedSafety-AI; NEUROHAND AI; Reabilitação pós AVC (stroke-rehab computer vision); MedRing (zero-hallucination clinical UI); MedOS (twice); MedAI Hospital; NavAura; GenMed; MatruSetu.

**Additional entries found on GitHub that self-identify as AI-for-Medicine submissions** (I could not confirm each is in the gallery):

| Entry | Task | Evaluation disclosed |
|---|---|---|
| RetinaGate (github.com/ShermaineYap/retinagate) | Referable diabetic retinopathy with retake/ask-a-human policy | Trained on DDR; v2 on 2,999 untouched EyePACS photos AUROC 0.797 (0.776–0.819); four-way policy misses 21 referable eyes per 1,000 vs 56 for a plain threshold; found and removed a filename-series shortcut |
| SepsisWatch (github.com/Nishantbhavsar2009/sepsiswatch) | ICU sepsis early warning | LightGBM vs qSOFA and NEWS2 on an unseen hospital; AUROC 0.782 ± 0.004 over 5 seeds (internal 0.836); alerts per 100 patient-days |
| CardioBreath (github.com/Hackeddog/CardioBreath_AI_for_medicine_hackathon) | Single-lead ECG sleep apnea | Official Apnea-ECG x01–x35 held-out set locked until one run; baselines HRV+LightGBM AUROC 0.909 and raw-ECG CNN 0.777 |
| MaternaTriage (github.com/zaki12323/maternatriage) | Tabular maternal risk triage | Deduplicated stratified 25% held-out (101 patients); high-risk AUROC 0.972 vs 0.835 rule baseline; macro-F1 51.9% vs 59.4% for logistic regression (the proposed model lost on macro-F1, and the repo reports that) |
| rppg-pulse (github.com/astrocodelp/rppg-pulse) | Camera pulse (POS rPPG) | Subject-disjoint split on UBFC; held-out MAE 10.96 BPM; pre-registered ≤5 BPM target not met, reported honestly |
| ClearLab (github.com/ismailsghiouri/clearlab) | Plain-English blood test reports (OCR) | Synthetic dev/test splits plus 20 held-out public sample reports from 5 new publishers |
| NHANES screener (github.com/BhavishyaMangalasary/ai-for-medicine) | Undiagnosed diabetes screen vs ADA risk test | Plan: leave-one-cycle-out dev; 2017–Mar 2020 file scored once |
| ECG-LeadCheck (github.com/Einse57/ECG-LeadCheck) | Swapped electrodes in 12-lead ECG | PTB-XL 21,799 ECGs with physics-based simulated swaps; LA/LL hardest |
| heart-sounds (github.com/arun0786-co/heart-sounds) | Pediatric murmur screening, CirCor, PhysioNet 2022 scoring | Cross-validation on public data; repo itself notes it is not comparable to the hidden test |
| DawaDiary (github.com/devilking7x/dawa-diary) | Medicine reminders and symptom journal | None apparent (client-side app) |

**Theme map (page 1 + GitHub-found entries, ~33 of 112):**

| Theme | Examples | Status |
|---|---|---|
| General chat/assistant/"AI doctor" | Ursa, PulseMind, dr-rohit, MEDI-MINDAI, MedAI Hospital, GenMed, MedLens AI | Saturated; weak under "a prompt and a UI do not count" |
| Records/notes/clinical UI | ClinNote, MedOS ×2, MedRing | Saturated |
| Cardiac signals | CARDION, rppg-pulse, CardioBreath, ECG-LeadCheck, heart-sounds | Crowded, with strong rivals |
| Maternal health | PlacentaSync, MatruSetu, MaternaTriage | Present, but no intrapartum CTG signal work seen |
| Retina/imaging | RetinaGate, DermaVTO | DR taken by a very strong entry |
| ICU/sepsis | SepsisWatch | Taken by a strong entry |
| Rehab/motion | NEUROHAND AI, Reabilitação pós AVC | Present |
| Environment/public health | AirCast, HeatWise | Present |
| Medication/safety/scams | MedSafety-AI, SMS Shield, DawaDiary | Present |
| Labs | ClearLab | Report explanation taken; pre-analytic error detection not seen |
| Intrapartum CTG / fetal monitoring | — | **Not seen** |

**Strongest current entries against the rubric:** RetinaGate (external validation on a fourth country's data, shortcut discovery, abstention, clinical units), SepsisWatch (unseen-hospital evaluation, clinical comparators, alert burden), CardioBreath (official locked test set, two baselines, calibration). The likely winners will come from this tier; a new entry needs the same discipline to compete for the Grand Prize or Excellence in Research & Reproducibility.

### 2. Winners analyzed across platforms

I identified 29 healthcare/bio-relevant winners. The intended target was 40–60; the shortfall is a tool limit (search budget and blocked gallery pages), not a lack of winners in the world. Almost none disclosed a held-out metric.

| # | Winner (event, prize) | What it did | Measurable evaluation | Likely reason it won |
|---|---|---|---|---|
| 1 | Team Rabbit (Georgetown H2AI 2025, $5,000 Grand + Patient Safety prize) | VR-based AI platform for Parkinson's fall risk | Not published; judges cited "clinical validity... AI safety, and technical rigor" | Clinical framing, safety story |
| 2 | Filed.AI (H2AI 2025, runner-up + people's choice) | Medical document processing | Not published | Clear workflow pain |
| 3 | RxPal (H2AI 2026, Grand) | Medication cost/coverage/prior-auth at prescribing | Not published | Concrete workflow, business case |
| 4 | Earlybird (H2AI 2026, Best in Tech) | Voice companion for early cognitive change | Not published | Novel signal |
| 5 | Pi-Pal (Hoya Hacks 2025, top prize) | Voice/gesture/face control of hospital room for impaired patients | Not published | Accessibility demo |
| 6 | Hearti (TreeHacks 2025, Healthcare Grand Prize per a third-party list) | Congenital heart disease diagnosis/explanation with CV/VLMs | Not published | Ambitious multimodal demo |
| 7 | Project AVIA (TreeHacks 2025, Healthcare GP/2nd) | Wearable data for fighter-pilot performance | Not published | Sponsor-challenge fit |
| 8 | Therms (TreeHacks 2025, Healthcare GP/2nd) | Thermoregulation wearables with AI insights | Not published | Hardware + sponsor fit |
| 9 | BEF (TreeHacks 2025, Terra Health Command Center) | Squad health dashboard from provided PPG recordings | Not published | Used sponsor's ~2.8k PPG dataset |
| 10 | SoundSense (MHacks 2025, Lifeline) | Critical sounds to visual alerts for deaf users | Not published | Accessibility |
| 11 | Wattson (MHacks 2025, Lifeline) | Virtual-pet sustainability app | Not published | Track fit |
| 12 | Dementia Assistant (MHacks 2025) | Snap Spectacles name recall | Not published | Wearable AR demo |
| 13 | NurseNotes (MHacks 2024, Health) | Audio notes to SOAP reports | Not published | Documentation burden |
| 14 | plaite (MHacks 2024, Health) | Food recognition to nutrition | Not published | Demo clarity |
| 15 | Healthcare Helper (MHacks 2024, Health) | Patient data collection | Not published | Workflow |
| 16 | Easy ABLLS-R (MHacks 2024, Health) | Autism assessment streamlining | Not published | Narrow clinician user |
| 17 | SignVerse (MHacks 2024) | Speech-to-ASL translation | Not published | Accessibility |
| 18 | AI Detection of Cardiac Abnormalities (Hackster/Infineon "Getting Edgy with ML", Best Overall $2,500) | Edge ML cardiac abnormality detection | Not verified | Edge-ML hardware fit |
| 19 | Smart Pill Dispenser (Hackster/Microchip Smart Medical, Best Overall) | Automatic pill dispenser | N/A (device) | Working hardware |
| 20 | AVR-IoT BP monitoring (Microchip, Remote Monitoring) | Blood pressure to Google cloud | N/A | Sponsor fit |
| 21 | Smart Liquid Medicine Dispenser (Microchip, Drug Delivery) | Liquid dosing device | N/A | Working hardware |
| 22 | Microchip Digital Dosette (Microchip, Wildcard) | Digital pill organizer | N/A | Hardware |
| 23 | Urinalizer (Hackster Smarter Sustainable World, runner-up) | Personal urinalysis device with on-device ML | Not verified | Edge ML |
| 24 | AWS IoT Vaccine Carrier Cold Box (Hackster Healthy Spaces, Grand $5,000) | Cold-chain monitoring | N/A | Public-health logistics |
| 25 | ADAR-MED (Hackster/AMD Pervasive AI, GenAI 3rd) | AI assistant for rapid diagnosis | Not verified | GenAI track fit |
| 26 | MacroMind (HackRU S25 on DoraHacks, Best Solo) | Fitness/nutrition/cognitive trainer | Not published | Solo polish |
| 27 | Proactive emergency medicine info system (HackRU S25, Best Failure to Launch) | Hands-free pre-arrival documentation | Not published | Humor prize |
| 28 | Vita Care (Google for Startups AI Agents Challenge 2026, Global Grand) | Agent-to-agent family care coordination | Not published | Agentic architecture |
| 29 | McDonald et al. (George B. Moody PhysioNet Challenge 2022, murmur First Prize) | RNN + parallel HMM murmur detection | Hidden test: weighted accuracy 0.776, accuracy 0.763, macro-F1 0.623 | Best held-out score; the top-scoring team failed code checks and was ineligible |

Also observed but not counted as verified winners: Agents Assemble (Devpost, $25,000, 4,000+ participants; winners announced but the list was not retrievable — gallery entries such as LookCloser and PediRounds lean heavily into multi-agent FHIR workflows); Toddle AI and Copi (OOP 2025) appear only in a low-quality aggregator and are excluded. Kaggle, HackerEarth, Devfolio, Unstop, lablab.ai, HackMIT, PennApps, Hack the North, CalHacks, DivHacks and HackHarvard health winners were not reached.

### 3. Patterns that correlate with winning under this rubric

- **Narrowness beats breadth.** The strong rivals each make one decision (refer/not, alert/not, apnea minute/not). All-in-one assistants dominate page 1 and score poorly when "a prompt and a UI with no evaluation do not" count.
- **Public benchmark plus a frozen split is now table stakes.** CardioBreath used the official test split; RetinaGate committed a protocol before downloading a new dataset; rppg-pulse froze parameters before its test run.
- **Clinical-rule baselines matter more than model zoos.** SepsisWatch vs qSOFA/NEWS2, the NHANES screener vs the ADA risk test, MaternaTriage vs a MEOWS-style rule. Judges can read "beats the rule clinicians use" immediately.
- **Clinical units, not just AUROC.** Missed referable eyes per 1,000, alerts per 100 patient-days, events per hour.
- **Abstention is a differentiator.** RetinaGate's retake/ask-a-human path is its headline feature.
- **Honesty is rewarded, not punished, by this rubric.** rppg-pulse publishes a missed pre-registered target; MaternaTriage shows its model losing on macro-F1; RetinaGate documents how its own validation misled it. Clinical Relevance & Honesty is 25%, and ties break on held-out evaluation.
- **Demo:** live, early, with real held-out cases replayed (SepsisWatch's demo replays held-out patients hour by hour and reveals the outcome at the end).

### 4. Datasets: access terms and 65-hour feasibility

| Dataset | Access / license | Size | Task | 65-h verdict |
|---|---|---|---|---|
| CTU-UHB Intrapartum CTG (physionet.org/content/ctu-uhb-ctgdb/1.0.0/) | Open access; ODC-BY 1.0; "Anyone can access the files" | 552 recordings, FHR + UC at 4 Hz, ≤90 min each; size ~40 MB by estimate (not published) | Acidemia prediction (pH thresholds) | **Obtainable now** |
| eICU-CRD Demo 2.0.1 (physionet.org/content/eicu-crd-demo/2.0.1/) | Open; ODbL 1.0; no credentialing | Over 2,500 unit stays from 20 of the larger eICU hospitals (PhysioNet page; no exact count given), 2014–2015; labs, vitals, meds; ~130 MB per a third-party catalog | Lab/ICU tasks, simulation studies | Obtainable now |
| MIMIC-IV demo 2.2 | Open, ODbL (per a project README; not verified directly) | 100 patients | Pilot only | Obtainable, too small for training |
| PTB-XL 1.0.3 | CC BY 4.0 | 21,799 12-lead ECGs | ECG classification | Obtainable; electrode-swap niche taken |
| Apnea-ECG (PhysioNet) | Open | 70 nights; official x01–x35 test | Apnea | Obtainable; taken by CardioBreath |
| CirCor DigiScope 2022 | PhysioNet open (license not verified here) | 3,163 recordings, 942 patients | Murmur, cost-based outcome | Obtainable; crowded |
| PhysioNet 2019 sepsis | Open | Two hospitals | Sepsis | Taken by SepsisWatch |
| UBFC-rPPG | "Research-only, no published license" per rppg-pulse | 42 subjects | Camera pulse | Ambiguous license; taken |
| NHANES | Public domain (CDC) | Multi-cycle | Screening | Taken |
| Full eICU-CRD | Credentialed; DUA; CITI "Data or Specimens Only Research" | 200,000+ admissions | — | **Cannot be obtained in 65 h** |
| Full MIMIC-IV / MIMIC-CXR | Credentialed (same PhysioNet process) | — | — | **Cannot be obtained in 65 h** |
| UK Biobank | Application review | — | — | **Reject** |
| n2c2 / i2b2, MedNLI | Not checked in this session; treat as DUA-gated | — | — | Avoid |
| CheXpert, ISIC, HAM10000, MedMNIST, Sleep-EDF, OpenFDA, DrugBank, TCGA | Not checked in this session | — | — | Verify the license before use |

### 5. Ranked shortlist with duplicate checks

| Rank | Idea | Data | What already exists | What would still be novel | Risk |
|---|---|---|---|---|---|
| **1** | **CTG-Escalate**: intrapartum acidemia triage with a signal-quality abstention gate | CTU-UHB | Many CTU-UHB papers (DeepCTG 1.0/2.0, CTG-FRAME, a self-supervised foundation-model paper) and several GitHub classifiers (e.g., MajinGogeta27/neonatal-acidosis-ctg-ai with 27 FIGO features and random forest under 5-fold CV; A3301/ctg-transparent-models; Ronen-DS/ML_Deep_learning). An unrelated 2025 hackathon (HackitRx Singapore) had a CTG project. None seen in this competition. | A locked held-out split committed before training; a FIGO-style rule baseline on the same records; a signal-loss "check transducer" abstention path with performance reported on both answered and abstained subsets; results in alerts per 100 labours and missed acidemic births per 100 | Small positives (40–44 at pH < 7.05) mean wide CIs; may not beat literature |
| 2 | **FluidFlagger external audit vs delta checks** | eICU demo (ODbL) | FluidFlagger (open source, MIT, BMP/CBC endpoints); the paper reports BMP auROC 0.974/0.969 | The paper explicitly did not compare against delta checks, feasibility limits or manual review — an open-data head-to-head on 20 hospitals with simulated saline/D5 contamination fills exactly that gap | Simulated labels; API input mapping unverified; mostly evaluates someone else's model |
| 3 | Pediatric murmur screening with the challenge cost metric | CirCor | heart-sounds (likely a rival entry), CardioLens, AndreXie05/HeartMurmurDetection, many papers; challenge top weighted accuracy ~0.78 on hidden test | Little; the hidden test set is not public, so held-out comparisons are not like-for-like | Crowded |
| Rejected | ECG electrode-swap detection | PTB-XL | ECG-LeadCheck (detection rate 99.6% for most limb swaps, LA/LL 94.0%/24.2% by setting); Pandey et al. CinC 2026 AUROC 0.99; a lightweight open-source DL paper; classic Kors rules with specificity ≥99.5% | Nothing meaningful | Duplicate |

### 6. Top recommendation: CTG-Escalate

**One-sentence pitch:** An open, reproducible second reader for labour-ward CTG that flags traces needing senior review, says "fix the signal first" instead of guessing when the trace is unreadable, and reports exactly how many acidemic births it would miss and how many false alarms it would raise per 100 labours.

**Exact task and user.** Input: the final 60 minutes of FHR and UC (4 Hz) before delivery from a CTU-UHB record. Output: one of (a) "Escalate for senior review", (b) "Continue routine monitoring", (c) "Signal inadequate – check transducer" (abstain when FHR signal loss in the window exceeds a threshold chosen on the development set). User: a midwife or junior obstetric doctor in a busy or understaffed labour ward, as a second reader — never the decision-maker.

**Dataset (confirmed obtainable now).** CTU-UHB v1.0.0, physionet.org/content/ctu-uhb-ctgdb/1.0.0/, Open Data Commons Attribution License v1.0, download with `wget -r -N -c -np https://physionet.org/files/ctu-uhb-ctgdb/1.0.0/` (no login). 552 recordings selected from 9,164 collected 2010–2012 at one Czech university hospital; every record carries umbilical artery pH in its header; only 46 are caesarean deliveries. Required citation: Chudáček et al., BMC Pregnancy and Childbirth 2014;14:16, plus the standard PhysioNet citation. Label counts differ by cut-off convention: pH < 7.05 = 40 vs ≤ 7.05 = 44; pH < 7.15 = 105 vs ≤ 7.15 = 113 — parse the `#pH` header field yourself and state your convention.

**Baselines to beat, with published reference numbers.**
- B0 — computerized FIGO-style rule (baseline, variability, deceleration criteria). Clinical reference: in Troha et al. (J Pregnancy 2023), FIGO, RCOG and NICHD classification by certified obstetricians predicted neonatal acidemia (umbilical artery pH < 7.00) with AUC 0.73 (95% CI 0.63–0.84), 0.72 (0.60–0.83) and 0.69 (0.57–0.80) (different cohort and pH cut-off, so context only).
- B1 — logistic regression on FIGO-derived features: DeepCTG 1.0 (Ben M'Barek et al., Front Pediatr 2023) reports "The AUC of the model is 0.74 on the CTU-UHB and Beaujon datasets."
- B2 — gradient boosting on the same features.
- Literature context on CTU-UHB: arXiv:2601.06149 states "properly evaluated methods achieve AUC of 0.68–0.75"; CTG-net 0.68; the same preprint reports Petrozziello et al.'s multimodal CNNs (trained on >35,000 births) at 0.81 on their Oxford data and "approximately 0.75 on CTU-UHB"; DeepCTG 1.5 0.71 cross-centre; a self-supervised foundation model 0.83 on a 55-record test split. CTG-FRAME reports fold AUROCs of 0.962–0.992 but an aggregated AUROC of 0.888 [0.832–0.937], with the threshold tuned on the same data — present it as optimistic internal validation, not a target.

**Primary metrics and split discipline.**
- Primary label pH < 7.15 (105 positives, enough power for a held-out estimate); secondary pH < 7.05 (40) with explicitly wide CIs.
- Split: on hour 1, write `splits/holdout_ids.txt` (stratified 30%, seed fixed, stratified by label and delivery mode), commit it and record its SHA-256 in the README before any modelling. All feature design, threshold selection, calibration and the abstention cut-off use repeated stratified 5-fold CV on the 70% development set only. The holdout is scored once with `python evaluate.py --split holdout --seed 20261204`; any re-run is logged as such.
- Report: AUROC and AUPRC with 1,000-sample bootstrap 95% CIs; sensitivity at the specificity matched to B0's operating point; alerts per 100 labours and missed acidemic births per 100 labours at the chosen threshold; abstention rate and performance on answered vs abstained records; calibration (ECE); subgroups vaginal vs caesarean.

**Hour-by-hour build order (≈65 h: Wed 2 Dec 17:30 IST → Sat 5 Dec 10:15 IST, which is the 11:45pm ET Friday deadline).**

| Hours | Work |
|---|---|
| 0–2 | Repo scaffold, `wfdb` download script, parse headers to a CSV of pH/clinical fields, write and commit the holdout ID list + hash |
| 2–8 | Preprocessing: FHR artifact handling (out-of-range values and dropouts to missing, short-gap interpolation), signal-loss %, last-60-min window, UC alignment; plots for 10 records to sanity-check |
| 8–14 | Features: baseline FHR, short/long-term variability, accelerations, deceleration count/depth/area, decel–contraction timing; implement B0 rule and B1 logistic regression; first CV numbers |
| 14–20 | Sleep |
| 20–28 | B2 gradient boosting; optional small 1D-CNN time-boxed to 4 h (drop it if it does not beat B2 in CV); calibration; choose threshold and abstention cut-off on dev CV only; freeze `config.yaml` |
| 28–30 | Single holdout run; bootstrap CIs; `results/results.json` and figures |
| 30–36 | Sleep |
| 36–42 | Error analysis: every false negative on holdout plotted with reasons; abstained cases; caesarean vs vaginal; write the failure-modes section |
| 42–48 | Gradio app: pick a held-out record → FHR/UC trace with detected decelerations → decision, risk, top drivers, or "check transducer" with signal-loss % |
| 48–54 | Sleep / buffer |
| 54–60 | README (what it does, how to run, dependencies, config, how to reproduce the evaluation from a clean clone), Evaluation section, "Who benefits, and who could be harmed", limitations, "another month", attribution, AI tool disclosure |
| 60–63 | Record and upload the 75–90 s video; submit on Devpost |
| 63–65 | Buffer: re-clone, re-run `evaluate.py`, check numbers match |

**Honest claim wording to use:** "On a held-out set of 166 CTU-UHB recordings from one Czech hospital (2010–2012), locked before modelling, CTG-Escalate ranked acidemic births (umbilical artery pH < 7.15) above non-acidemic ones with AUROC X (95% CI a–b), compared with Y for a computerized FIGO-style rule and Z for logistic regression on the same records. At its pre-selected threshold it would raise N alerts per 100 labours and miss M of K acidemic births; it declined to score R% of traces because of signal loss. This is a retrospective research prototype, not a medical device."

**Overclaim wording to avoid:** "detects fetal distress", "prevents brain injury/HIE", "reduces caesarean sections", "outperforms obstetricians", "clinical-grade", "state of the art on CTU-UHB" (unless the held-out CI clearly exceeds 0.83, which is unlikely), and any claim about populations, monitors or gestational ages not in the data.

**Who benefits, and who could be harmed.**
- Benefits: labour-ward staff facing high CTG reading load and inter-observer variability; mothers and babies in units without continuous senior cover, via a structured prompt for review.
- Harmed by false negatives: an acidemic baby whose trace is called "continue" — false reassurance and automation bias can delay delivery. This is the worst error and must be quantified (missed per 100).
- Harmed by false positives: mothers exposed to unnecessary escalation, operative or caesarean delivery and their risks; staff alarm fatigue.
- Harmed by abstention: if "check transducer" is frequent, it adds workload; if too rare, unreadable traces get scored.
- Equity: trained on one hospital's monitors and population; performance in other settings is unknown.

**Known limitations.** Single centre, n = 552, few severe-acidemia cases; pH is a surrogate outcome, not neonatal injury; retrospective last-60-minutes framing does not equal real-time prediction during labour; the expert annotations listed on the PhysioNet page are not yet available, so there is no clinician-reader comparison on these exact traces; CTU-UHB signal quality is known to be low (DeepCTG 2.0 attributes its lowest AUC to it); 46 caesarean records make that subgroup estimate unreliable.

**60–90 second demo, beat by beat.**
1. 0–5 s: title card — "CTG-Escalate: research prototype, not a medical device."
2. 5–20 s: select a held-out record; the 60-minute FHR/UC trace renders with detected decelerations highlighted.
3. 20–35 s: decision "Escalate for senior review", calibrated risk, top three drivers (e.g., deceleration area, reduced variability); reveal the true pH after.
4. 35–45 s: a record with heavy signal dropout → "Signal inadequate – check transducer, 38% signal loss" instead of a score.
5. 45–65 s: one evaluation slide — held-out AUROC with CI vs B0/B1/B2 and the literature range 0.68–0.75; alerts and misses per 100 labours.
6. 65–80 s: one false negative shown honestly, with why it was missed.
7. 80–90 s: limitations in one line, repo URL, `python evaluate.py` reproduces every number.

**Why it scores on each criterion.**
- Technical Depth (25%): a real signal-processing pipeline (artifact handling, baseline and deceleration detection, feature engineering) plus a calibrated model and a learned abstention rule — not a prompt.
- Rigor & Reproducibility (25%): public data with a one-line download, holdout committed and hashed before training, seeds/config, three baselines including a clinical rule, bootstrap CIs, published comparators — the tie-breaker criterion.
- Clinical Relevance & Honesty (25%): CTG interpretation variability is a recognized, high-stakes problem; claims scoped to one centre and a surrogate outcome; harms quantified in missed births and alerts per 100.
- Demo Quality (25%): trace on screen within 10 seconds; input → process → result → truth revealed; an abstention moment that is easy to understand.

### 7. Is the lab-specimen / recollection direction still worth it?

Not as a new contamination detector — FluidFlagger already ships that, openly licensed; Spies's J Appl Lab Med paper (26 Nov 2026) reports BMP auROCs of 0.974 (real-time, 95% CI 0.956–0.989) and 0.969 (retrospective), though its CBC classifiers reached only 0.763 and 0.879. The one gap the authors themselves named is in the paper's words: "This study did not directly compare FluidFlagger with local feasibility limits, delta checks, or routine manual review." A reduced, honest version: on the eICU demo (open, ODbL, 20 hospitals), simulate saline/dextrose contamination into a held-out set of real BMP draws at a stated prevalence, then compare (a) the published FluidFlagger model or endpoint, (b) classic delta checks and (c) simple feasibility limits, reporting flags per 1,000 draws and contaminated specimens missed per 1,000, with hospital-held-out splits. Its limits: ground truth is synthetic, so it is evidence about the simulation, not real contamination; and the technical-depth story is thinner because the main model is not yours. Choose it only if you strongly prefer the lab domain; otherwise CTG-Escalate is the stronger entry.

## Recommendations

1. Build CTG-Escalate; commit the holdout ID list within the first two hours.
2. Treat beating B0/B1 with an honest CI as success; do not chase the 0.83–0.89 numbers.
3. Hard-stop modelling at hour 30; everything after that is evaluation, the demo and writing — which together are 75% of the score.
4. Disclose all AI coding assistance precisely, and make sure you can explain every preprocessing step on camera; the rules score unexplained AI-generated methods poorly.
5. Before submitting, skim the gallery manually in a browser for any late CTG entry; if one appears, differentiate on the abstention gate and the clinical-rule baseline.

## Caveats

- **Gallery:** pages 2–5 were not readable by my tools; my theme map covers roughly 33 of 112 entries. Some GitHub "entries" may not have been submitted.
- **Winners corpus:** 29 winners analyzed versus a 40–60 target; Kaggle, HackerEarth, Devfolio, Unstop, lablab.ai and several major university hackathons were not reached; the Agents Assemble winner list was not retrievable; one TreeHacks attribution (Hearti) comes from a third-party compilation and conflicts with the Devpost gallery's listing of Project AVIA and Therms under the healthcare grand prize.
- **Numbers:** CTU-UHB acidemia counts come from secondary papers (40 vs 44 depending on < vs ≤); the download size is my estimate; CirCor and several image datasets' licenses were not re-verified in this session.
- **Novelty:** CTU-UHB is a heavily studied benchmark and public CTU-UHB classifiers exist; the novelty is the evaluation design and abstention framing, not the task itself.
- **Time:** the plan assumes no environment problems; the 1D-CNN is optional and the first thing to cut.