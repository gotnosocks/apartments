"""Validate independent reviews, preserve redacted decisions, and estimate by stratum."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from sample import OUT

BLIND = OUT / "blind"
READERS = ("claude", "google", "openai")
ARCHIVE = ("low", "high", "ordinary", "sparse")


def indexed(path):
    with path.open() as stream:
        data = list(csv.DictReader(stream))
    rows = {r["listing_id"]: r for r in data}
    if len(rows) != len(data) or not all(rows):
        raise ValueError(f"missing or duplicate id in {path}")
    return rows


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def join_reviews(packet, readers, suffix, allowed, n):
    ids = [
        str(json.loads(line)["listing_id"])
        for line in (BLIND / packet).read_text().splitlines()
    ]
    assert len(ids) == len(set(ids)) == n
    data = {}
    for name in readers:
        rows = indexed(BLIND / (name + suffix + ".csv"))
        assert list(rows) == ids, name
        assert all(
            r["verdict"] in allowed and r["reason"].strip() for r in rows.values()
        )
        data[name] = rows
    return ids, data


def redact():
    keys = indexed(OUT / "key.csv")
    ids, data = join_reviews(
        "discovery.jsonl",
        READERS,
        "",
        {"defect", "unusual", "unclear", "ordinary"},
        180,
    )
    assert list(keys) == ids
    cases = []
    for k in ids:
        case = {
            field: keys[k][field] for field in ("listing_id", "stratum", "population")
        }
        for name in READERS:
            r = data[name][k]
            case[name] = r["verdict"]
            case[name + "_category"] = r["category"]
        cases.append(case)
    write(OUT / "discovery.csv", cases)
    ids, data = join_reviews(
        "confirmation.jsonl",
        ("openai", "google"),
        "-check",
        {"yes", "no", "unclear"},
        140,
    )
    changed = indexed(OUT / "changes.csv")
    check = [
        dict(
            listing_id=k,
            flag=int(k in changed),
            **{name: data[name][k]["verdict"] for name in data},
        )
        for k in ids
    ]
    assert sum(x["flag"] for x in check) == 100
    write(OUT / "confirmation.csv", check)


def summarize(folder):
    rows = list(indexed(folder / "discovery.csv").values())
    strata = defaultdict(list)
    for r in rows:
        strata[r["stratum"]].append(r)
    print("Reviewers agree on verdict", sum(r["claude"] == r["google"] for r in rows))
    print("stratum, population, sample, original pair, unanimous, majority, any")
    weighted = total = 0
    for name in (*ARCHIVE, "model_low", "model_high", "model_middle"):
        sample = strata[name]
        (population,) = {int(r["population"]) for r in sample}
        both = sum(r["claude"] == r["google"] == "defect" for r in sample)
        votes = Counter(
            sum(r[reader] == "defect" for reader in READERS) for r in sample
        )
        print(
            name,
            population,
            len(sample),
            both,
            votes[3],
            votes[3] + votes[2],
            len(sample) - votes[0],
        )
        if name in ARCHIVE:
            total += population
            weighted += population * both / len(sample)
            if name == "ordinary":
                control = population / len(sample)
    print(
        "Weighted original pair, minus one control",
        weighted / total,
        (weighted - control) / total,
    )
    checks = indexed(folder / "confirmation.csv")
    print(
        "Confirmation (flag, OpenAI, Google)",
        Counter((r["flag"], r["openai"], r["google"]) for r in checks.values()),
    )


if __name__ == "__main__":
    import sys

    if "--redact" in sys.argv:
        redact()
        summarize(OUT)
    else:
        summarize(Path(__file__).parent)
