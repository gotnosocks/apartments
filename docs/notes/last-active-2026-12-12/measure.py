"""Compare the actual model readers on active and subsequent records, without emitting prices."""

from collections import Counter
import csv
import json
from math import isnan
import sys

import pyarrow.parquet as pq

from rentfrontier import b0bedtext, b0textflags, listing_codes
from rentfrontier.market import OPEN
from captures import HERE, OUT, EXPECTED

sys.path.insert(0, str(HERE.parent / "description-availability-2026-12-12"))
from versions import key


def features(raw, doc, beds):
    lists, counts, source = listing_codes.parse_codes(raw)
    values = dict(zip(listing_codes.LISTS, map(frozenset, lists), strict=True))
    values.update(zip(listing_codes.COUNTS, counts, strict=True))
    values["source"] = source
    text = doc.get("description") or ""
    values.update(
        zip(("known", "income", "shared"), b0textflags.flags(text), strict=True)
    )
    if beds is not None:
        for k, v in b0bedtext.code(*b0bedtext.read(text), beds).items():
            values[k] = None if isnan(v) else v
    return values


def changes(row):
    a, b = [json.loads(row[k + "_raw"]) for k in ("active", "last")]
    assert a["status"] == "ACTIVE" and b["status"] == row["last_status"]
    assert str(a["id"]) == str(b["id"]) == str(row["listing_id"])
    result = Counter(ads=1)
    (identity0, layout0, terms0), (identity1, layout1, terms1) = key(a), key(b)
    result["identity"] = int(identity0 != identity1)
    result["layout"] = int(layout0 != layout1)
    result["ask"] = int(terms0[0] != terms1[0])
    result["other_terms"] = int(terms0[1:] != terms1[1:])
    result["description"] = int(
        (a.get("description") or "") != (b.get("description") or "")
    )
    old, new = [
        features(row[k + "_raw"], obj, row["bedrooms"])
        for k, obj in (("active", a), ("last", b))
    ]
    result["any_input"] = int(old != new)
    result["any_code_list"] = int(any(old[k] != new[k] for k in listing_codes.LISTS))
    for field, value in old.items():
        if value != new[field]:
            result[field] += 1
            if isinstance(value, (bool, frozenset)):
                if value and not new[field]:
                    result[field + "_lost"] += 1
                if new[field] and not value:
                    result[field + "_gained"] += 1
            if field in ("photos", "floorplans", "videos") and value > new[field]:
                result[field + "_fewer"] += 1
            if field == "bed_text" and new[field] is None:
                result[field + "_lost"] += 1
    if not any(result[k] for k in ("identity", "layout", "ask", "other_terms")):
        result["unchanged_endpoints"] = 1
        result["unchanged_inputs_differ"] = result["any_input"]
    return result


def report():
    stats = {}
    seen = {}
    for tag in EXPECTED:
        summary = {}
        ids = set()
        for batch in pq.ParquetFile(OUT / f"{tag}.parquet").iter_batches(
            batch_size=256
        ):
            for r in batch.to_pylist():
                lid = r["listing_id"]
                assert lid not in ids
                ids.add(lid)
                fields = changes(r)
                groups = ["all", "eligible" if r["in_rows"] else "ineligible"]
                if r["in_rows"]:
                    groups.append(
                        "eligible_open" if r["status"] in OPEN else "eligible_closed"
                    )
                version = (r["active_sha"], r["last_sha"])
                if tag == "archive":
                    origin = (
                        "new"
                        if lid not in seen
                        else "same"
                        if seen[lid] == version
                        else "revised"
                    )
                    groups.append(origin)
                    if r["in_rows"]:
                        groups.append("eligible_" + origin)
                else:
                    seen[lid] = version
                for group in groups:
                    summary.setdefault(group, Counter()).update(fields)
        assert len(ids) == EXPECTED[tag]
        for group, counts in sorted(summary.items()):
            stats[tag, group] = counts
    keys = sorted({k for counts in stats.values() for k in counts})
    with (HERE / "changes.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["snapshot", "group", *keys])
        for (tag, group), vals in stats.items():
            w.writerow([tag, group, *[vals[k] for k in keys]])
            print(
                tag,
                group,
                *(
                    vals[k]
                    for k in (
                        "ads",
                        "any_input",
                        "known_lost",
                        "bed_text_lost",
                        "any_code_list",
                        "photos_fewer",
                    )
                ),
            )


if __name__ == "__main__":
    report()
