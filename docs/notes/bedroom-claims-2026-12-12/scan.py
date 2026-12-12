"""Discovery pass for direct whole-unit claims currently left blank."""

import argparse
import csv
from collections import Counter
import html
import re

import duckdb
from inventory import DB, OUT

NUM = r"(?P<count>one|two|three|four|five|six|[1-6])"
BED = re.compile(rf"(?<![\d.$/#-])\b{NUM}[- ]?(?:bed ?rooms?|beds?|brs?|bds?|bdrms?)\b")
EXTRA = re.compile(
    r"^\s*,?\s*(?:\+|plus|and|with|w/)\s*(?:a |an |separate |private |large |additional |windowed |spacious |dedicated |huge |bonus |extra |small |full |oversized ){0,3}(?:(?:home |windowed )?office|den|loft(?:ed)?(?: space)?|study|rec(?:reation)? (?:room|space)|bonus (?:room|space)|nursery|guest (?:room|space))\b"
)
START = re.compile(
    r"\b(?:this|the|our|your|a|an|true|real|large|spacious|renovated|beautiful|bright|sunny|huge|gorgeous|charming|stunning|cozy|massive|modern|luxury|oversized|full[- ]floor|floor[- ]through|duplex|converted|furnished|lovely|great|new|elegant|corner|nice|quiet|unique|beautifully|classic|brand new) $"
)
AD = re.compile(
    r"^(?: (?:apartment|apt|home|rental|unit|floor[- ]through|duplex|condo|loft|residence|townhouse|penthouse|co-?op|situated|located|for rent|available|with|w/|offers|features|boasts)\b|[, /-]+(?:one|two|[12](?:\.5)?)[- ]?(?:bath|ba)\b)"
)
NEG = re.compile(
    r"\b(?:studio|flex(?:ed|ible)?|convert\w*|junior|jr|also available|(?:other|multiple|several|similar|additional|more) (?:apartments?|units?|layouts?)|choose from|selection of|variety of|inquire about|roommates?|room for rent|shared (?:apt|apartment|kitchen)|per room|each bedroom|second bedroom|third bedroom|fourth bedroom|fifth bedroom|[2345](?:nd|rd|th) (?:bed|br)|master bedroom|primary bedroom|pressuri[sz]ed wall|already divided|additional bedroom|another bedroom|bedrooms? (?:each|have|are|fit|has|can fit)|\d\s*(?:\.5|½|1/2)[- ]?(?:bed|br|bd))\b"
)
LIST = re.compile(
    r"\b(?:[1-6]|one|two|three|four|five|six)\s*(?:-|or|and|to|,|/|&|\+)\s*$"
)
WORDS = ["zero", "one", "two", "three", "four", "five", "six"]


def claim(t, beds):
    if not t or len(t) <= 20 or beds < 2 or beds > 6:
        return
    t = " ".join(
        html.unescape(re.sub(r"<[^>]{1,200}>", " ", t))
        .lower()
        .replace("–", "-")
        .replace("—", "-")
        .split()
    )
    if re.search(r"(?:\.5|½|1\s*/\s*2|half)\s*[- ]?(?:br|bed|bd)", t):
        return
    hits = list(BED.finditer(t))
    if not hits:
        return
    n = int(beds) - 1
    if any(m["count"] not in (WORDS[n], str(n)) for m in hits) or NEG.search(t):
        return
    picks = set()
    for m in hits:
        a, b = t[: m.start()], t[m.end() :]
        if LIST.search(a) or re.search(
            r"\b(?:like|size of|as|instead of|than|into|for|per|from|similar to|compared to|convert to|use as|works as|feels like) (?:a |an )?$",
            a,
        ):
            return
        if EXTRA.match(b):
            picks.add("extra")
        if AD.match(b) and not m[0].endswith("s"):
            if START.search(a):
                picks.add("subject")
            if not a.strip(" .-!*#~:"):
                picks.add("opening")
    for key in ("extra", "subject", "opening"):
        if key in picks:
            return key


def scan(tag, fold):
    counts = Counter()
    with duckdb.connect(config=DB) as c, (OUT / f"{tag}-{fold}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["listing_id", "route", "stated"])
        rows = c.execute(f"""select listing_id,bedrooms,description from '{OUT}/{tag}.parquet'
                  where fold={fold} and bedrooms>=2 order by listing_id""")
        while batch := rows.fetchmany(1000):
            for lid, beds, t in batch:
                route = claim(t, beds)
                if route:
                    counts[route, int(beds)] += 1
                    w.writerow([lid, route, int(beds) - 1])
    print(tag, fold, counts, sum(counts.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag", choices=["fit", "archive"])
    p.add_argument("fold", type=int, choices=[0, 1])
    args = p.parse_args()
    scan(args.tag, args.fold)
