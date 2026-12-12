"""Pick an earlier ad's own reported price strictly before another posting.

A calendar date in a listing's price history is a local date. Also check
the timestamp in UTC so a late evening revision cannot cross the cutoff.
No later prices, current page, other listings' asks or status are inputs.
"""

from datetime import UTC, date, datetime
from math import isfinite


def pick(
    first_day: date, first_ask: float, cutoff: date, events: list[dict]
) -> tuple[date, float, str]:
    """Return the reported day, ask and route. Ambiguity keeps the opening ask."""
    if not isfinite(first_ask) or first_ask <= 0 or first_day >= cutoff:
        raise ValueError("need a positive opening ask before the cutoff")
    latest = None
    last = []
    for event in events:
        try:
            local = datetime.fromisoformat(event["changedAt"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid change timestamp") from exc
        if local.tzinfo is None:
            raise ValueError("need a timestamp with UTC offset")
        instant = local.astimezone(UTC)
        if not first_day <= local.date() < cutoff or instant.date() >= cutoff:
            continue
        if latest is None or instant > latest:
            latest = instant
            last = []
        if instant == latest:
            last.append((local.date(), event))
    if not last:
        return first_day, first_ask, "empty"
    values = set()
    for day, event in last:
        price = event.get("price")
        if (
            not isinstance(price, (int, float))
            or not isfinite(price)
            or not 0.5 <= price / first_ask <= 2
        ):
            return first_day, first_ask, "range"
        values.add((day, float(price)))
    if len(values) != 1:
        return first_day, first_ask, "tie"
    day, price = values.pop()
    return day, price, "change"
