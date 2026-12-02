"""JNU-CTG: choose one recording per pregnancy and lock a patient-level held-out split. Run ONCE, before modelling.

One recording per pregnancy (the first listed in metadata.csv, as the dataset README recommends for strict
independence). 30% holdout stratified by neonatal asphyxia, seed 20261204.
Writes external/jnu/splits/{dev,holdout}_records.txt and holdout_records.sha256.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "data" / "jnu-ctg" / "JNU-CTG" / "metadata.csv"
OUT = Path(__file__).resolve().parent / "splits"
SEED = 20261204


def main():
    if (OUT / "holdout_records.txt").exists() and "--force" not in sys.argv:
        sys.exit("JNU split already locked; refusing to overwrite.")
    m = pd.read_csv(META, encoding="utf-8-sig", low_memory=False,
                    usecols=["record_id", "patient_id", "neonatal_asphyxia"])
    first = m.drop_duplicates("patient_id", keep="first")
    dev, hold = train_test_split(first["record_id"].tolist(), test_size=0.30, random_state=SEED,
                                 stratify=first["neonatal_asphyxia"].fillna(-1))  # 38 missing: own stratum
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_records.txt").write_text("\n".join(sorted(dev)) + "\n")
    (OUT / "holdout_records.txt").write_text("\n".join(sorted(hold)) + "\n")
    digest = hashlib.sha256((OUT / "holdout_records.txt").read_bytes()).hexdigest()
    (OUT / "holdout_records.sha256").write_text(f"{digest}  holdout_records.txt\n")
    y = first.set_index("record_id")["neonatal_asphyxia"]
    print(f"pregnancies {len(first)} | dev {len(dev)} ({int(y[dev].sum())} asphyxia) | "
          f"holdout {len(hold)} ({int(y[hold].sum())} asphyxia)")
    print(f"sha256 {digest}")


if __name__ == "__main__":
    main()
