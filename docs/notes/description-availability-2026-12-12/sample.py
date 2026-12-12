"""Draw different buildings with distinct, masked older descriptions."""

import json
import random
import sys
from inventory import HERE, OUT

sys.path.insert(0, str(HERE.parent / "product-integrity-2026-12-12"))
from packets import mask


def sample():
    ads = [json.loads(s) for s in (OUT / "earlier-archive.jsonl").open()]
    rng = random.Random(202612180)
    rng.shuffle(ads)
    used = set()
    seen = set()
    chosen = []
    key = {}
    for r in ads:
        text = mask(r["text"])
        if r["building"] in used or text.lower() in seen or len(text) < 100:
            continue
        used.add(r["building"])
        seen.add(text.lower())
        ident = f"v{len(chosen) + 1:03}"
        key[ident] = r["listing_id"]
        chosen.append(
            dict(
                id=ident,
                unit=r["unit"],
                bedrooms=r["bedrooms"],
                full=r["full"],
                half=r["half"],
                earlier=text,
                latest=mask(r["final"]),
            )
        )
        if len(chosen) == 120:
            break
    assert len(chosen) == 120
    target = OUT / "blind"
    target.mkdir(exist_ok=True)
    (OUT / "key.json").write_text(json.dumps(key))
    with (target / "versions.jsonl").open("w") as f:
        for r in chosen:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sample()
