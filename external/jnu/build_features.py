"""Extract the same CTG-Escalate features from JNU-CTG recordings (one per pregnancy) -> data/jnu_features.csv.

The pipeline (ctg/signal.py, ctg/features.py) is used unchanged except for the window length: JNU recordings
are 30 minutes long, so the window is the whole 30-minute recording instead of the last 60 minutes.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ctg.features import analyse  # noqa: E402
from ctg.signal import prepare_window  # noqa: E402

JNU = ROOT / "data" / "jnu-ctg" / "JNU-CTG"
SPLITS = Path(__file__).resolve().parent / "splits"
WINDOW_MIN = 30


def one(rid: str) -> dict:
    w = pd.read_csv(JNU / "waveforms" / "csv_raw_7200" / f"{rid}.csv")
    fhr, uc = w["FHR"].to_numpy(float), w["UC"].to_numpy(float)
    a = analyse(prepare_window(fhr, uc, minutes=WINDOW_MIN))
    return {"record_id": rid, **a.features}


def main():
    ids = (SPLITS / "dev_records.txt").read_text().split() + (SPLITS / "holdout_records.txt").read_text().split()
    with Pool(8) as pool:
        rows = pool.map(one, ids, chunksize=64)
    feats = pd.DataFrame(rows).set_index("record_id")
    meta = pd.read_csv(JNU / "metadata.csv", encoding="utf-8-sig", low_memory=False).set_index("record_id")
    out = meta.loc[ids, ["patient_id", "neonatal_asphyxia", "figo_label", "apgar_1min", "apgar_5min",
                         "delivery_cesarean"]].join(feats)
    out.to_csv(ROOT / "data" / "jnu_features.csv")
    print(f"wrote data/jnu_features.csv {out.shape}; FHR loss median {np.median(feats.fhr_loss):.1%}, "
          f"mean {feats.fhr_loss.mean():.1%}")


if __name__ == "__main__":
    main()
