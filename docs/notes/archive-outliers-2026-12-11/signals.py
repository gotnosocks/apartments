"""Compare candidate discovery signals, without changing a row or calling a flag an error."""

from sample import DB, OUT
import duckdb

PATTERNS = {
    "area": r"\b[1-9][0-9,]{2,4}\s*(?:sq[ .]*f(?:t|eet)|sf|square f(?:t|eet|oot))\b",
    "furnished": r"\b(?:fully furnished|furnished only|furnished (?:apartment|studio|rental))\b",
    "temporary": r"\b(?:short[ -]term only|only (?:available )?for (?:a )?short[ -]term|sublet only|lease takeover)\b",
    "room": r"\b(?:room for rent|room only|roommate wanted|private room in|renting a room|shared apartment)\b",
    "terms": r"\b(?:one|two|three|[1-3]) months? free\b",
}
if __name__ == "__main__":
    with duckdb.connect(config=DB) as c:
        rows = []
        for tag, source, where in [
            ("archive", "review-pool", ""),
            ("fit", "model-tails", ""),
        ]:
            c.sql(f"""create or replace temp view hits as select listing_id,txt,square_feet,months_free,b.listing_id is not null as in_tail
                from '{OUT}/{tag}-signals.parquet' a left join '{OUT}/{source}.parquet' b using(listing_id)
                where fold=0""")
            for name, pattern in PATTERNS.items():
                extra = {
                    "area": " and square_feet is null",
                    "terms": " and months_free is null",
                }.get(name, "")
                n, t = c.execute(
                    f"select count(*), countif(in_tail) from hits where regexp_matches(txt,?, 'i') {extra}",
                    [pattern],
                ).fetchone()
                print(tag, name, n, t, flush=True)
