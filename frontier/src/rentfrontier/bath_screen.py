"""Find repeat listings whose full bathroom count flips between one and two.

    python -m rentfrontier.bath_screen --run RUN OUT
    python -m rentfrontier.bath_screen --catalog PIPELINE_DATASETS OUT

The run mode screens training rows only, removing held-out ads before comparing
histories. The catalog mode checks the whole newest clean pipeline build for
operational review. Never use its queue to select repairs for a held-out test.
The output is evidence for review. No ad is changed or excluded by a hit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import api_records, descriptions
from .b0data import sha256

# Count the unit's bathrooms, not an individual fixture or a choice of layouts.
# Ambiguous copy stays in the queue but cannot corroborate a coded count.
BATH = r"(?:bath(?:room)?s?|ba)\b"
NUMBER = r"(?:\d+|one|two|three|four|five)"
COUNT = re.compile(rf"\b({NUMBER})[ -]*(?:full[ -]+)?{BATH}")
AMBIGUOUS = re.compile(
    rf"(?:½|\b1\s*/\s*2\b|\bhalf)[ -]*(?:full[ -]+)?{BATH}|\bpowder[ -]+room"
    rf"|\d+\.\d+[ -]*(?:full[ -]+)?{BATH}"
    rf"|\b{NUMBER}\s*(?:or|and|to|[-/,&])\s*{NUMBER}[ -]*(?:full[ -]+)?{BATH}"
    r"|\b(?:various|different|multiple|available|other|several)\s+"
    r"(?:units|apartments|floor plans|layouts)\b|\bchoose from\b.{0,48}\b(?:units|apartments|beds?|layouts)\b"
    r"|\b(?:shared|communal|additional|third)[ -]+(?:full[ -]+)?bath"
    rf"|\b{NUMBER}\s*(?:or|and|to|[-/,&])\s*{NUMBER}[ -]*bed(?:room)?s?\b"
)
NEGATED = re.compile(
    r"\b(?:not|no|without|isn't|isn’t|doesn't|doesn’t|up to|at least|more than)"
    r"(?:\s+\w+){0,3}\s*$"
)


def bath_text(description: str | None) -> str:
    """Return '1' or '2' only on an unambiguous mention, else a reason to abstain."""
    text = " ".join((description or "").lower().split())
    text = re.sub("[‐‑‒–—―]", "-", text)
    if AMBIGUOUS.search(text):
        return "ambiguous"
    counts = set()
    for match in COUNT.finditer(text):
        if NEGATED.search(text[max(0, match.start() - 60) : match.start()]):
            return "ambiguous"
        token = match[1]
        counts.add({"one": "1", "two": "2"}.get(token, token))
    if not counts:
        return "unstated"
    if counts == {"1"} and (
        re.search(r"\bsecond[ -]+(?:full[ -]+)?bath", text)
        or (
            "upstairs" in text and "downstairs" in text and len(COUNT.findall(text)) > 1
        )
    ):
        return "ambiguous"
    if counts == {"1"} or counts == {"2"}:
        return counts.pop()
    return "ambiguous"


# Group first so a tied day cannot become either side of a flip or serve as
# corroboration. Keep intervening missing counts and other layouts in the window.
PAIRS = """
WITH days AS (
    SELECT building, unit_id, price_at::DATE AS day,
           CASE WHEN count(*) = 1 THEN first(listing_id) END AS id,
           CASE WHEN count(*) = 1 THEN first(bedrooms) END AS beds,
           CASE WHEN count(*) = 1 THEN first(full_baths) END AS baths,
           CASE WHEN count(*) = 1 THEN first(half_baths) END AS halves
    FROM ads
    WHERE building IS NOT NULL AND unit_id IS NOT NULL AND price_at IS NOT NULL
    GROUP BY building, unit_id, day
), history AS (
    SELECT building, unit_id, day AS later_day, id AS later_id, beds AS bedrooms,
           baths AS later_full, halves AS later_half, lag(day) OVER w AS prior_day,
           lag(id) OVER w AS prior_id, lag(beds) OVER w AS prior_beds,
           lag(baths) OVER w AS prior_full, lag(halves) OVER w AS prior_half,
           lag(id, 2) OVER w AS earlier_id, lag(day, 2) OVER w AS earlier_day,
           lag(beds, 2) OVER w AS earlier_beds, lag(baths, 2) OVER w AS earlier_full,
           lag(halves, 2) OVER w AS earlier_half
    FROM days
    WINDOW w AS (PARTITION BY building, unit_id ORDER BY day)
)
SELECT * EXCLUDE (prior_beds),
    coalesce(earlier_id IS NOT NULL AND earlier_beds = bedrooms
        AND earlier_full = prior_full, false) AS prior_two_agree
FROM history
WHERE prior_id IS NOT NULL AND later_id IS NOT NULL
    AND bedrooms = prior_beds AND isfinite(bedrooms)
    AND later_full IN (1, 2) AND prior_full IN (1, 2) AND later_full <> prior_full
ORDER BY later_day DESC, later_id
"""


def pairs(rows: pa.Table) -> list[dict]:
    """Adjacent ads of the same fitted apartment on distinct, unambiguous UTC days."""
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        db.execute("SET TimeZone='UTC'")
        db.register("ads", rows)
        db.execute(PAIRS)
        names = [col[0] for col in db.description]
        return [dict(zip(names, row, strict=True)) for row in db.fetchall()]


def evidence(pair: dict, texts: dict) -> dict:
    """Tag explicit agreement separately from the coded field the words support."""
    out = pair.copy()
    for side in ("later", "prior"):
        rec = texts.get(pair[f"{side}_id"], {})
        out[f"{side}_record"] = rec.get("record")
        out[f"{side}_text"] = bath_text(rec.get("description"))
    stated = out["later_text"]
    if stated in ("1", "2") and stated == out["prior_text"]:
        out["support"] = "prior" if int(stated) == pair["prior_full"] else "later"
    else:
        out["support"] = "unresolved"
    out["priority"] = (
        out["support"] == "prior"
        and pair["prior_two_agree"]
        and pair["later_half"] == pair["prior_half"] == pair["earlier_half"] == 0
    )
    return out


def inputs(run: Path | None, catalog: Path | None) -> tuple[pa.Table, dict]:
    """Verify snapshot hashes and select only the columns needed for the screen."""
    columns = [
        "listing_id",
        "building",
        "price_at",
        "bedrooms",
        "full_baths",
        "half_baths",
    ]
    if run is None:
        entry = api_records.catalog_entry(catalog)
        files = {
            name: api_records.checked(entry, key, catalog)
            for name, key in (
                ("rows", "rows"),
                ("records", "records"),
                ("ads", "ads_file"),
            )
        }
        rows = pq.read_table(files["rows"]["path"], columns=[*columns, "split_unit"])
        return rows.rename_columns([*columns, "unit_id"]), {
            "source": "whole_build",
            "files": files,
        }

    result = json.loads((run / "result.json").read_text())
    dataset = Path(result["dataset"])
    manifest = json.loads((dataset / "manifest.json").read_text())
    digest = result["dataset_observations_sha256"]
    path = dataset / "rows.parquet"
    if manifest["rows_sha256"] != digest or sha256(path) != digest:
        raise ValueError("dataset rows differ from the run")
    files = {key: manifest["build"][key] for key in ("records", "ads")}
    for item in files.values():
        if sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError(f"{item['path']} differs from the dataset manifest")
    files["rows"] = {"path": str(path), "sha256": digest}
    rows = pq.read_table(path, columns=[*columns, "unit_id"])
    with np.load(run / "posterior.npz") as z:
        held = z["heldout"]
    if held.dtype != bool or held.shape != (len(rows),):
        raise ValueError("expected a boolean held-out mask aligned with the dataset")
    return rows.filter(pa.array(~held)), {
        "source": "training",
        "run": str(run),
        "held_out": int(held.sum()),
        "heldout_sha256": hashlib.sha256(held.tobytes()).hexdigest(),
        "files": files,
    }


def screen(out: Path, *, run: Path | None = None, catalog: Path | None = None) -> dict:
    """Write an auditable queue without asks or free-form text, and its provenance."""
    if (run is None) == (catalog is None):
        raise ValueError("choose exactly one run or catalog")
    if out.exists():
        raise FileExistsError(out)
    rows, info = inputs(run, catalog)
    flips = pairs(rows)
    wanted = {p[key] for p in flips for key in ("prior_id", "later_id")}
    files = info["files"]
    records = dict(files["records"], ads=files["ads"])
    texts = (
        descriptions.record_descriptions(records, wanted).to_dict(orient="index")
        if wanted
        else {}
    )
    hits = [evidence(pair, texts) for pair in flips]
    hits.sort(key=lambda hit: not hit["priority"])
    out.mkdir(parents=True)
    queue = out / "flips.jsonl"
    with queue.open("w") as f:
        for hit in hits:
            f.write(
                json.dumps(hit, default=str, allow_nan=False, sort_keys=True) + "\n"
            )
    info.update(
        rows=len(rows),
        flips=len(hits),
        support=dict(Counter(hit["support"] for hit in hits)),
        priority=sum(hit["priority"] for hit in hits),
        screen_sha256=sha256(Path(__file__)),
        queue_sha256=sha256(queue),
    )
    (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="training rows of a saved B0 fit")
    source.add_argument(
        "--catalog", type=Path, help="latest clean build, surveillance only"
    )
    parser.add_argument(
        "out", type=Path, help="new directory for flips.jsonl and manifest.json"
    )
    args = parser.parse_args()
    print(json.dumps(screen(args.out, run=args.run, catalog=args.catalog), indent=2))


if __name__ == "__main__":
    main()
