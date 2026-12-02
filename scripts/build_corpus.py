"""Merge CTU-UHB and JNU-CTG into one harmonized CTG waveform corpus -> data/ctg_corpus/.

Harmonization
  - both sources: FHR (bpm) and UC at 4 Hz; 0 = no signal (both sources already use this convention)
  - stored losslessly as uint16 = round(value * 4) (CTU-UHB FHR has 0.25 bpm resolution), concatenated, with
    per-record offsets; NaNs -> 0
  - one row per recording in index.csv with source, phase (intrapartum/antepartum), labels each source has
    (others left empty), and the split each record belongs to in this project.

Labels are NOT harmonized into a single target: the sources measure different outcomes at different times.
`pretrain_ok` is False for both locked held-out sets, so self-supervised pretraining never sees evaluation traces.
"""
import hashlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ctg.data import load_clinical, load_signals, record_ids  # noqa: E402

JNU = ROOT / "data" / "jnu-ctg" / "JNU-CTG"
OUT = ROOT / "data" / "ctg_corpus"
SCALE = 4


def enc(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, float), nan=0.0)
    return np.clip(np.round(x * SCALE), 0, 65535).astype(np.uint16)


def jnu_one(rid):
    w = pd.read_csv(JNU / "waveforms" / "csv_raw_7200" / f"{rid}.csv")
    return rid, enc(w["FHR"].to_numpy()), enc(w["UC"].to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, fhr_parts, uc_parts, offset = [], [], [], 0

    # --- CTU-UHB (intrapartum)
    clin = load_clinical()
    ctu_hold = set((ROOT / "splits" / "holdout_ids.txt").read_text().split())
    for rid in record_ids():
        f, u = load_signals(rid)
        f, u = enc(f), enc(u)
        c = clin.loc[rid]
        rows.append({"source": "CTU-UHB", "source_record": rid, "patient_id": f"ctu-{rid}", "phase": "intrapartum",
                     "offset": offset, "n_samples": len(f), "ph": c.ph, "bdecf": c.bdecf, "apgar5": c.apgar5,
                     "caesarean": int(c.caesarean),
                     "split": "ctu_holdout" if rid in ctu_hold else "ctu_dev"})
        fhr_parts.append(f)
        uc_parts.append(u)
        offset += len(f)

    # --- JNU-CTG (antepartum), all 20,769 recordings
    meta = pd.read_csv(JNU / "metadata.csv", encoding="utf-8-sig", low_memory=False)
    jsplit = Path(ROOT / "external" / "jnu" / "splits")
    hold_pat = set(meta.set_index("record_id").loc[(jsplit / "holdout_records.txt").read_text().split(),
                                                   "patient_id"])
    first = set((jsplit / "dev_records.txt").read_text().split()) | set(
        (jsplit / "holdout_records.txt").read_text().split())
    apg = lambda v: pd.to_numeric(v, errors="coerce")  # noqa: E731
    with Pool(8) as pool:
        sigs = dict((r, (f, u)) for r, f, u in pool.imap(jnu_one, meta["record_id"], chunksize=128))
    for _, m in meta.iterrows():
        f, u = sigs[m.record_id]
        a1, a5 = apg(m.apgar_1min), apg(m.apgar_5min)
        rows.append({"source": "JNU-CTG", "source_record": m.record_id, "patient_id": f"jnu-{m.patient_id}",
                     "phase": "antepartum", "offset": offset, "n_samples": len(f),
                     "apgar1": a1 if 0 <= a1 <= 10 else np.nan, "apgar5": a5 if 0 <= a5 <= 10 else np.nan,
                     "asphyxia": m.neonatal_asphyxia, "expert_figo_abnormal": m.figo_label,
                     "caesarean": int(bool(m.delivery_cesarean)) if pd.notna(m.delivery_cesarean) else np.nan,
                     "split": ("jnu_holdout" if m.patient_id in hold_pat else "jnu_dev")
                     + ("" if m.record_id in first else "_extra")})
        fhr_parts.append(f)
        uc_parts.append(u)
        offset += len(f)

    # --- FHRMA (Lille; via CTGDL, Zenodo 10.5281/zenodo.19510407; GPL-3.0). Expert baseline/accel/decel
    # annotations exist upstream but no outcomes. CTGDL's proc files interpolate gaps and flag them -> restore 0.
    fdir = ROOT / "data" / "raw" / "fhrma"
    # CTGDL file ids don't map 1:1 onto its metadata table, so read the files directly; no outcomes, no locked split.
    files = sorted((fdir / "proc" / "CTGDL_FHRMA_proc_csv").glob("ctgl_fhrma_*.csv"),
                   key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    if files:
        for p in files:
            w = pd.read_csv(p)
            f = enc(w["fhr"].where(w["fhr_is_nan"] == 0, 0).to_numpy())
            u = enc(w["uc"].where(w["uc_is_nan"] == 0, 0).to_numpy())
            rows.append({"source": "FHRMA", "source_record": p.stem, "patient_id": f"fhrma-{p.stem}",
                         "phase": "unspecified", "offset": offset, "n_samples": len(f), "split": "fhrma"})
            fhr_parts.append(f)
            uc_parts.append(u)
            offset += len(f)

    idx = pd.DataFrame(rows)
    idx.insert(0, "corpus_id", np.arange(len(idx)))
    idx["duration_min"] = idx["n_samples"] / 4 / 60
    fhr, uc = np.concatenate(fhr_parts), np.concatenate(uc_parts)
    idx["fhr_zero_frac"] = [float((fhr[o:o + n] == 0).mean()) for o, n in zip(idx.offset, idx.n_samples)]
    idx["pretrain_ok"] = ~idx["split"].str.contains("holdout")
    np.save(OUT / "fhr_x4.npy", fhr)
    np.save(OUT / "uc_x4.npy", uc)
    idx.to_csv(OUT / "index.csv", index=False)
    for name in ("fhr_x4.npy", "uc_x4.npy", "index.csv"):
        h = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
        print(f"{name}: sha256 {h[:16]}…")
    hours = idx.n_samples.sum() / 4 / 3600
    print(f"corpus: {len(idx)} recordings, {idx.patient_id.nunique()} patients/pregnancies, {hours:,.0f} hours, "
          f"{len(fhr):,} samples per channel")
    print(idx.groupby(["source", "split"]).agg(recordings=("corpus_id", "size"),
                                               pretrain_ok=("pretrain_ok", "all")).to_string())


if __name__ == "__main__":
    main()
