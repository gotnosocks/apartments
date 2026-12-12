# Comparing NYC broker rentals with StreetEasy

## Daily collection on thelio

`apartments-brokers-daily.timer` runs at 05:55 New York time. The service waits
for an in-progress StreetEasy top-up and holds the same Oxylabs lock. StreetEasy,
Deals and training can run independently of broker success. Daily snapshots live
under `/data1/apartments/archive/crawls/brokers/YYYY-MM-DD/` and the service writes
progress to the user journal. The StreetEasy API backup only covers its own tree.

- [Corcoran NYC](https://www.corcoran.com/search/for-rent?regionId=1) gets up to
  70 pages. The parser checks each range against the actual card count to detect
  incomplete JavaScript rendering. It excludes signed leases.
- [Compass NYC](https://www.compass.com/for-rent/new-york-ny/) gets up to 12 pages.
  Its city search stopped at nine pages on December 12. To find more units, the
  collector also reads up to three pages each in Chelsea, the West Village,
  Greenwich Village, the East Village and Park Slope. Multiple searches can
  return the same Compass ID. Only the first observation per ID is retained.
- Both use rendered public search pages through Oxylabs. The job caps submissions
  at **100 total**, including one possible retry per transient failure. Private
  inventory stays inaccessible. Cards need a house number, unit and monthly price.
- [EXR](https://www.exrplatform.com/listings/rentals) gets up to 80 pages.
  [MNS](https://www.mns.com/mns_listings/rent) serves one. Both are direct reads.

Install or update from the checkout with `ops/install-brokers`. This pins a read-only
copy of the collector under `/data1/apartments/runtime/brokers-current` and enables
the persistent user timer. Rerun the installer after changing the collector. The
service uses the main checkout's virtual environment and Oxylabs login from its
`.env`. To check or pause the job, use the corresponding command below.

```sh
systemctl --user list-timers apartments-brokers-daily.timer
journalctl --user -u apartments-brokers-daily.service -n 40
systemctl --user disable --now apartments-brokers-daily.timer
```

A restart skips an existing date to avoid duplicate charges. A daily search failure
leaves its saved pages available, and the job continues through other searches.
A failure, page cap with more results, or stale StreetEasy export makes the service
exit unsuccessfully. Only a successful comparison with all searches finished writes
`complete.json`. A missing marker means the snapshot needs inspection. For a partial
run, use the manual command with a fresh directory for any missing source. If only
the export was late, replay the saved pages after checking the export's timestamps.

## Manual checks

Run after the StreetEasy top-up and raw export, using a new output directory each time.

```sh
.venv/bin/python -m apartments collect-brokers \
  "data/exports/brokers-$(date +%Y%m%d-%H%M%S)" \
  --streeteasy-ads /data1/apartments/archive/crawls/api/export/ads
```

The default sources are EXR and MNS. Select sources by repeating `--source`.
Omit `--streeteasy-ads` to skip comparison. Manual runs stop on the first failure.
For a small paid check under the shared lock, run

```sh
flock /data1/apartments/archive/crawls/oxylabs.lock \
  .venv/bin/python -m apartments collect-brokers \
  "data/exports/brokers-paid-$(date +%Y%m%d-%H%M%S)" \
  --source corcoran --source compass --max-pages 1
```

## Reading a snapshot

- The HTML files (gzip-compressed on daily runs) retain the original search cards. Pass `--replay OLD_DIRECTORY` to
  read them offline into a new output directory with the same source and page options.
  Preserve file modification times when copying snapshots. They date each observation.
  Use a complete same-day NYC export for comparison. The query ignores later reads,
  so a replay can use an archive that has grown since capture.
- `summary.json` reports skipped cards, duplicate IDs, paid submissions, pages and
  truncation per search. Its keys work as `--source` names for offline replay.
  A truncated run is a sample. The `search` and `page` fields identify the capture.
- `rentals.csv` keeps one row per site and source ID, including the detail link,
  NYC address and unit, observation time, rooms and advertised monthly price. The price
  can be net effective or gross. A blank concession field means none was read from the
  card. Compass links may identify a property across successive leases. Either site
  can show another firm's listings. Check lease terms before comparing prices.
- `coverage.csv` adds a normalized `unit_key`, the comparison result, and the matching
  StreetEasy ad's ID link, status, dates and price where available. Group on `unit_key`
  for a first pass at duplicates across sites. Keep the source IDs to review conflicts.

The comparison uses borough, street number and name, and apartment label. It tolerates
street abbreviations, Queens house-number hyphens and padded floor numbers. Price and
bedroom counts can differ on two ads for the same unit. Alternate building entrances,
tower prefixes and mislabeled boroughs can still obscure a match.

For each StreetEasy ad, use the latest valid record as of the end of the broker run.
Prefer a same-day active match, then the most recent on-market date. All dates for this
check use New York time. The same-day check only verifies the latest export date.
Check the regional collection logs for gaps before drawing conclusions.

| Result | What to check |
|---|---|
| `active` | StreetEasy returned an active record that day. |
| `in_contract` | StreetEasy reported a pending lease that day. |
| `previous_record` | Inspect the last status and off-market date for stale ads or a new lease cycle. |
| `stale_active`, `unconfirmed` | An old active read or a record without a market date needs review. |
| `unit_not_found` | The archive knows the address. Verify the unit label and check the landlord's availability. |
| `address_not_found` | Check for an alternate address or a coverage gap. |

## Why these sources

On December 12, 2026, EXR showed 19 units at 525 W 28th St. Two matched active
StreetEasy ads. [AvalonBay](https://www.avaloncommunities.com/new-york/new-york-city-apartments/ava-high-line/)
independently advertised five others (441, 442, 461, 742 and 1457) at the same prices
as EXR. None appeared in the active [StreetEasy inventory](https://streeteasy.com/building/ava-high-line)
we collected. This is evidence of extra inventory at one building. It cannot establish
a citywide miss rate. MNS offers a cheap second check. Its four unmatched labels included
[260 Gold #408](https://streeteasy.com/building/260-gold/408), already in contract on
StreetEasy, illustrating the gap between archive coverage and public advertising.

In the December 12 follow-up, Corcoran advertised 222 East 50th Street #2B and
Compass advertised 515 West 23rd Street PH. Both appeared on public detail pages,
with no corresponding active StreetEasy unit in our building checks. A mismatch
can reflect timing, stale ads, or aliases. Check the listing details and current
building inventory before treating it as additional availability.
