# Run from the repository root:  python scripts/download_nhanes_2021.py
"""Download the 7 public NHANES August 2021 - August 2023 (cycle "L") files used by FairCKD into data/nhanes_2021/.

Source: US CDC / NCHS, https://wwwn.cdc.gov/nchs/nhanes/ (public-use data, ~10 MB in total).
Blood pressure: from this cycle on NHANES records oscillometric readings only (BPXO_L, not BPX_L)."""
import sys
from pathlib import Path

import requests

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{}.xpt"
FILES = ["DEMO_L", "BIOPRO_L", "ALB_CR_L", "CBC_L", "BPXO_L", "BMX_L", "DIQ_L"]
OUT = Path(__file__).resolve().parent.parent / "data" / "nhanes_2021"


def main(force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        p = OUT / f"{f}.xpt"
        if p.exists() and p.stat().st_size > 0 and not force:
            print(f"{f}.xpt already present ({p.stat().st_size:,} bytes)")
            continue
        r = requests.get(BASE.format(f), timeout=120, headers={"User-Agent": "FairCKD-research-script"})
        r.raise_for_status()
        if not r.content.startswith(b"HEADER RECORD"):          # SAS transport files start with this header
            raise SystemExit(f"{f}: the server did not return a SAS .xpt file")
        p.write_bytes(r.content)
        print(f"{f}.xpt downloaded ({len(r.content):,} bytes)")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
