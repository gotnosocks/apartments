"""Build masked second packets for other readers. No IDs from the archive in either pass."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random

from screen import OUT

BLIND = OUT / "blind"
CODES = {"business", "room", "parking", "home", "unclear"}
FIRST = {
    1: "google",
    2: "google",
    3: "claude",
    4: "claude",
    5: "openai",
    6: "openai",
    7: "openai",
}


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) > 0
    return {r["id"]: r for r in rows}


def votes(path, packet):
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["id", "verdict", "reason"]
        rows = list(reader)
    assert [r["id"] for r in rows] == list(packet), path
    assert all(
        r["verdict"] in CODES and r["reason"].strip() and None not in r for r in rows
    ), path
    lengths = sum(not 5 <= len(r["reason"].split()) <= 22 for r in rows)
    if lengths:
        print(path, lengths, "reasons outside requested length retained")
    return {r["id"]: r for r in rows}


def initial():
    offers, labels, assigned = {}, {}, {}
    for j, provider in FIRST.items():
        packet = records(BLIND / f"offers-{j}.jsonl")
        assert not packet.keys() & offers.keys()
        labels.update(votes(BLIND / f"first-{j}.csv", packet))
        offers.update(packet)
        assigned.update({k: provider for k in packet})
    assert len(offers) == 601
    print("First votes", Counter(v["verdict"] for v in labels.values()))
    return offers, labels, assigned


def sample():
    offers, labels, assigned = initial()
    rng = random.Random(202612127)
    lookup = {}
    home = {k for k, v in labels.items() if v["verdict"] == "home"}
    other = set(offers) - home
    picked = other | set(rng.sample(sorted(home), math.ceil(0.15 * len(home))))
    # Balance the second reads and relabel every ad so the first vote and
    # initial reader cannot be inferred from the packet or row number.
    todo = {v: [] for v in sorted(set(FIRST.values()))}
    sequence = sorted(picked)
    rng.shuffle(sequence)
    for k in sequence:
        opts = [v for v in todo if v != assigned[k]]
        rng.shuffle(opts)
        todo[min(opts, key=lambda v: len(todo[v]))].append(k)
    check = OUT / "second"
    check.mkdir(exist_ok=True)
    for who, ids in todo.items():
        rng.shuffle(ids)
        batch_count = math.ceil(len(ids) / 105)
        if not batch_count:
            continue
        size = math.ceil(len(ids) / batch_count)
        for j in range(batch_count):
            name = f"{who}-{j + 1}"
            with (check / f"{name}.jsonl").open("w") as f:
                for k in ids[j * size : (j + 1) * size]:
                    hidden = hashlib.sha256(
                        f"{rng.getrandbits(64)}".encode()
                    ).hexdigest()[:9]
                    assert hidden not in lookup
                    lookup[hidden] = dict(first=k, packet=name)
                    f.write(
                        json.dumps({**offers[k], "id": hidden}, ensure_ascii=False)
                        + "\n"
                    )
    assert len(lookup) == len(picked)
    print("Second packets", Counter(x["packet"] for x in lookup.values()))
    (OUT / "second-key.json").write_text(json.dumps(lookup, indent=2) + "\n")


def matched():
    offers, labels, assigned = initial()
    lookup = json.loads((OUT / "second-key.json").read_text())
    second = {}
    for name in sorted({x["packet"] for x in lookup.values()}):
        packet = records(OUT / f"second/{name}.jsonl")
        panel = votes(OUT / f"second/{name}.csv", packet)
        for h, r in panel.items():
            k = lookup[h]["first"]
            assert lookup[h]["packet"] == name
            assert packet[h] == {**offers[k], "id": h}
            assert k not in second and assigned[k] != name.split("-")[0]
            second[k] = r
    assert all(k in second for k, v in labels.items() if v["verdict"] != "home")
    assert len(second) == len(lookup)
    assert sum(labels[k]["verdict"] == "home" for k in second) >= 0.15 * sum(
        v["verdict"] == "home" for v in labels.values()
    )
    return offers, labels, second


def merge():
    offers, labels, second = matched()
    key = json.loads((OUT / "key.json").read_text())
    assert list(offers) == list(key)
    result = []
    for k, r in key.items():
        a, b = labels[k]["verdict"], second.get(k, {}).get("verdict", "")
        result.append(
            dict(
                id=k,
                **r,
                first=a,
                second=b,
                supported=a == b and a in {"business", "room", "parking"},
            )
        )
    print(Counter((r["first"], r["second"]) for r in result))
    out = Path(__file__).with_name("reviews.csv")
    with out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["sample", "merge"])
    if p.parse_args().step == "sample":
        sample()
    else:
        merge()
