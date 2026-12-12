"""Independently reproduce the open sample's capture-age report using each manifest."""

import json
from pathlib import Path
import sys

import pandas as pd

from rentfrontier import market
from rentfrontier.b0data import sha256

HERE = Path(__file__).resolve().parent
ROOT = Path("/data1/apartments/frontier/datasets")


def read(src):
    m = json.loads((src / "manifest.json").read_text())
    assert sha256(src / "rows.parquet") == m["rows_sha256"]
    frame = pd.read_parquet(
        src / "rows.parquet",
        columns=["listing_id", "status", "open"],
        filters=[("open", "=", True)],
    )
    assert frame.open.all() and len(frame) == m["market"]["open"]
    ages = market.capture_age(frame, m["market"])
    print(src.name[:11], m["market"]["scoring_day"], ages, flush=True)
    return dict(day=m["market"]["scoring_day"], rows=m["rows_sha256"], ages=ages)


if __name__ == "__main__":
    src = [
        d
        for d in sorted(ROOT.glob("b0-*-alldata-dense-nyc-market"))
        if d.name[3:10]
        in ("ddd2fe8", "c1761f1", "4f487ef", "6187fa6", "dc38d9c", "46c28a7")
    ]
    assert len(src) == 6
    rows = [read(d) for d in src + [Path(sys.argv[1]), Path(sys.argv[2])]]
    (HERE / "markets.json").write_text(
        json.dumps(sorted(rows, key=lambda x: x["day"]), indent=2) + "\n"
    )
