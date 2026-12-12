MODEL (
    name analysis.concessions,
    kind FULL,
    grain listing_id,
    audits (
        unique_values(columns := (listing_id)),
        not_null(columns := (listing_id, months_free, lease_term, factor, start, gross_prices, net_prices, stale_price_only))
    ),
    description 'Each kept row whose ad''s latest record offers free months: the terms, the share of the gross ask a tenant pays over the lease, and the ad''s prices before and from the price the concession began with.'
);

-- StreetEasy shows a concession ad's gross ask as its price, and its `pricing` gives the months
-- free, the lease term and a net effective rent. The step reads the terms from the ad's latest
-- record, ads.latest_record, and takes them when the months free lie above 0 and below the
-- term. `factor` is the share of the gross a tenant pays: (term - months free) / term.
--
-- An ad can gain its concession after a few asks. The step lists the ad's prices: the row's
-- first ask (n = 0), then the changes ads.kept_changes keeps, by n. `start` is the n of the first
-- price whose net, price × factor, comes within $1 of the net effective rent. Failing that, it
-- is the n of the last price, since StreetEasy can leave the net effective rent of an earlier
-- price in place. `gross_prices` lists the prices before `start`, and `net_prices` the prices
-- from `start` on. analysis.ledger_rows takes the factor off the row's latest ask unless the ask
-- matches a price of `gross_prices` alone or lies within $1 of the net effective rent.
--
-- stale_price_only flags an exception to the fallback. Only the discarded terminal
-- page price explains the net, with no match on the first ask, any kept change or
-- any change within the window. Do not treat a reopened ad as a stale episode.
-- This is a timing diagnostic, never a model predictor. A separate sensitivity
-- build can withhold these terms. The usual build preserves the published rule.
--
-- On a copy of the NB9 lane's state of Oct 18, 161,542 kept rows had terms. The net effective
-- rent matched the first price on 108,185, a later price on 52,182 and no price on 1,175.
WITH terms AS (
    SELECT k.listing_id, k.asking_rent, r.months_free, r.lease_term, r.net_effective_rent,
        (r.lease_term - r.months_free) / r.lease_term AS factor
    FROM analysis.kept k JOIN ads.latest_record r USING (listing_id)
    WHERE r.months_free > 0 AND r.lease_term > r.months_free
),
prices AS (
    SELECT listing_id, 0 AS n, asking_rent AS price FROM terms
    UNION ALL
    SELECT k.listing_id, k.n, k.price FROM ads.kept_changes k SEMI JOIN terms USING (listing_id)
),
starts AS (
    SELECT p.listing_id,
        count(*) FILTER (WHERE abs(p.price * t.factor - t.net_effective_rent) <= 1) = 0 AS unmatched,
        coalesce(min(p.n) FILTER (WHERE abs(p.price * t.factor - t.net_effective_rent) <= 1), max(p.n)) AS start
    FROM prices p JOIN terms t USING (listing_id)
    GROUP BY p.listing_id
),
late AS (
    SELECT p.listing_id, r.collected_at, r.off_day
    FROM ads.price_changes p
    JOIN ads.latest_record r USING (listing_id)
    JOIN terms t USING (listing_id)
    JOIN starts s USING (listing_id)
    LEFT JOIN ads.kept_changes k USING (listing_id, n)
    WHERE s.unmatched AND NOT r.active AND r.off_day IS NOT NULL
        AND abs(r.page_price * t.factor - t.net_effective_rent) <= 1
    GROUP BY p.listing_id, r.collected_at, r.off_day
    HAVING first(coalesce(p.price = r.page_price AND k.n IS NULL
        AND p.day <> r.on_day AND p.day::DATE > r.off_day::DATE + @VAR('stale_days'), false)
        ORDER BY p.n DESC)
        AND count(*) FILTER (WHERE (p.day::DATE <= r.off_day::DATE + @VAR('stale_days') OR p.day = r.on_day)
            AND abs(p.price * t.factor - t.net_effective_rent) <= 1) = 0
),
stale AS (
    SELECT l.listing_id FROM late l
    WHERE NOT EXISTS (
        SELECT 1 FROM ads.events e
        WHERE e.listing_id = l.listing_id AND epoch(e.last_seen) = l.collected_at
            AND e.source = 'status' AND e.kind = 'ACTIVE' AND e.day > l.off_day::DATE
    )
)
SELECT t.listing_id, t.months_free, t.lease_term, t.net_effective_rent, t.factor, s.start,
    d.listing_id IS NOT NULL AS stale_price_only,
    coalesce(list(p.price ORDER BY p.n) FILTER (WHERE p.n < s.start), []) AS gross_prices,
    list(p.price ORDER BY p.n) FILTER (WHERE p.n >= s.start) AS net_prices
FROM terms t
JOIN starts s USING (listing_id)
JOIN prices p USING (listing_id)
LEFT JOIN stale d USING (listing_id)
GROUP BY ALL
