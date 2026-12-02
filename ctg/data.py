"""Loading CTU-UHB records and their clinical header fields."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "ctu-uhb"
FS = 4.0  # Hz, both FHR and UC

# Label conventions (stated once, used everywhere): strict "<".
PRIMARY_PH = 7.15
SECONDARY_PH = 7.05


def record_ids() -> list[str]:
    return (DATA_DIR / "RECORDS").read_text().split()


def _parse_header_comments(comments: list[str]) -> dict:
    out = {}
    for line in comments:
        line = line.strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^(.+?)\s{2,}(\S+)$", line) or re.match(r"^(\S+)\s+(\S+)$", line)
        if m:
            key, val = m.group(1).strip(), m.group(2)
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val
    return out


def load_clinical() -> pd.DataFrame:
    """One row per record with the header fields we use. Outcomes are labels only, never features."""
    rows = []
    for rid in record_ids():
        h = wfdb.rdheader(str(DATA_DIR / rid))
        f = _parse_header_comments(h.comments)
        rows.append({
            "record": rid,
            "ph": f.get("pH"),
            "bdecf": f.get("BDecf"),
            "apgar5": f.get("Apgar5"),
            "gest_weeks": f.get("Gest. weeks"),
            "deliv_type": f.get("Deliv. type"),  # 1 = vaginal, 2 = caesarean
            "pos_stage2": f.get("Pos. II.st."),  # sample index where stage II starts
            "sig2birth": f.get("Sig2Birth"),  # minutes between end of signal and birth
            "n_samples": h.sig_len,
        })
    df = pd.DataFrame(rows).set_index("record")
    df["y_primary"] = (df["ph"] < PRIMARY_PH).astype(int)
    df["y_secondary"] = (df["ph"] < SECONDARY_PH).astype(int)
    df["caesarean"] = (df["deliv_type"] == 2).astype(int)
    return df


def load_signals(rid: str) -> tuple[np.ndarray, np.ndarray]:
    """Return raw FHR (bpm) and UC as float arrays at 4 Hz. Zeros mean 'no signal' in this database."""
    rec = wfdb.rdrecord(str(DATA_DIR / rid))
    names = [n.upper() for n in rec.sig_name]
    sig = rec.p_signal
    return sig[:, names.index("FHR")].astype(float), sig[:, names.index("UC")].astype(float)
