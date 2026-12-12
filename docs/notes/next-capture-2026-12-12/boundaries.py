"""Check the catalog-time variant on exact time boundaries. No archive access."""

from datetime import datetime, timedelta, UTC
import json
from intraday import reason
from rentfrontier import market_outcomes as mo

t = datetime(2026, 12, 11, 10, tzinfo=UTC)
day = t.date()


def check(offset, expected, *, start=-1440, **kw):
    first = t + timedelta(minutes=start)
    last = t + timedelta(minutes=offset)
    params = dict(
        listing_id="7",
        raw_id="7",
        earlier_status="ACTIVE",
        raw_status="RENTED",
        later_status="RENTED",
        first_day=first.astimezone(mo.NY).date(),
        later_first=first.astimezone(mo.NY).date(),
        prior_response_id=10,
        later_response_id=11,
        prior_at=t.timestamp() - 3600,
        later_at=t.timestamp() + 86400,
        record_at=t.timestamp() + 86400,
        matches=1,
        intermediate_exit=False,
        open_on_page=1,
        same_identity=True,
        same_layout=True,
        included=True,
        final_day=day,
        off_day=last.astimezone(mo.NY).date(),
        ask=2500,
        changes=json.dumps(
            [
                dict(changedAt=first.isoformat(), status="ACTIVE"),
                dict(changedAt=last.isoformat(), status="RENTED"),
            ]
        ),
    )
    params.update(kw)
    actual = reason(params, day, t.timestamp())
    assert actual == expected, (actual, expected)


if __name__ == "__main__":
    check(-1, "exit_before_cutoff")
    check(0, "exit_before_cutoff")
    check(1, "same_day")
    check(1, "active_after_capture", start=-1)
    check(1100, "same_day")
    check(1140, "later_day")
    check(1, "intermediate_exit", intermediate_exit=True)
    check(1, "invalid_ask", ask=None)
    check(1, "layout_changed_or_unknown", same_layout=False)
    check(1, "identity_changed_or_unknown", same_identity=False)
    check(1, "multiple_open_ads", open_on_page=2)
    check(1, "ask_outside_episode", final_day=day + timedelta(days=1))
    check(1, "capture_order", prior_at=t.timestamp())
    check(1, "invalid_history", off_day=day + timedelta(days=1))
    check(1441, "invalid_history")
    print("15 intraday checks passed")
