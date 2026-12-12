"""Policy comparisons do not require that an ad survives, moves or returns."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from rent_scm.incumbent import cohorts, contrast, entries, risk_set
from rent_scm.timing import annotate


def risk():
    db = duckdb.connect(config={"threads": 1})
    db.sql("""
        create view p as
        select i+10*j as listing_id,j as bid,'area' as area,1 as beds,
           date '2022-01-01'+i::int as day,true as described,j=2 as no_fee,j=1 as fee
        from range(4) q(i) cross join range(1,3) r(j)
        union all
        select i,1,'area',1,date '2025-05-21',true,false,false from range(1,5) t(i)
    """)
    # One early withdrawal, one withdrawal shortly after the cutoff with
    # a later relaunch, one price change at the boundary and one at exit.
    data = []
    for i in range(1, 5):
        s = [("2025-05-21T14:00:00", "ACTIVE")]
        px = [("2025-05-21T11:00:00", 2000)]
        if i == 1:
            s.append(("2025-06-10T23:59:59", "DELISTED"))
        elif i == 2:
            s += [
                ("2025-06-11T00:05:00", "IN_CONTRACT"),
                ("2025-06-11T01:00:00", "ACTIVE"),
            ]
            px += [("2025-06-11T00:03:00", 2200), ("2025-06-11T09:00:00", 3000)]
        elif i == 3:
            px += [
                ("2025-06-10T23:59:59", 2400),
                ("2025-06-10T23:59:59", 2500),
                ("2025-06-11T00:00:00", 2600),
                ("2025-06-18T00:00:00", 1500),
            ]
        else:
            s.append(("2025-06-11T13:00:00", "RENTED"))
            px.append(("2025-06-11T13:00:00", 10000))
        data.append(
            dict(
                listing_id=i,
                statuses=[dict(changedAt=d + ".000-04:00", status=z) for d, z in s],
                prices=[dict(changedAt=d + ".000-04:00", price=z) for d, z in px],
            )
        )
    db.register("logs", pd.DataFrame(data))
    cohorts(db, (0,))
    return db


def test_midnight_membership_ties_exit_and_relaunch():
    db = risk()
    h = annotate(risk_set(db)).set_index("listing_id")
    assert list(h.index) == [2, 3, 4]
    assert h.loc[2, "exit1"] and h.loc[2, "p28"] == 2200
    assert h.loc[3, "p0"] == 2500 and h.loc[3, "p1"] == 2600
    assert h.loc[3, "p7"] == 2600 and h.loc[3, "p14"] == 1500
    assert h.loc[4, "p7"] == 2000 and h.loc[4, "tie"] == 10000
    assert h.loc[4, "exit1"]
    np.testing.assert_allclose(h.seven_before + h.seven_after, h.delta14)


def test_nonlisting_buildings_retained():
    groups = entries(risk())
    assert len(groups) == 6
    assert groups.change.notna().all()
    assert groups.loc[groups.bid == 2, "change"].eq(0).all()
    assert groups.change.sum() == -4


def test_six_way_support_and_adjusted_gap():
    frame = pd.DataFrame(
        [
            dict(
                area=i,
                bid=i * 100 + j,
                yr=y,
                exposed=j,
                value=(10 * i + 2 * y + j * 4 + j * (y == 2025) * 0.3),
            )
            for i in range(3)
            for y in (2024, 2025, 2026)
            for j in (0, 1)
            if not (i == 2 and j and y == 2026)
        ]
    )
    result = contrast(frame, ["value"], ["area"])
    assert result["used"] == 12
    assert result["outcomes"]["value"]["excess"]["beta"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        contrast(frame[frame.yr != 2024], ["value"], ["area"])


def test_calendar_followup_retains_early_withdrawals_and_keeps_moderate_contributions():
    from rent_scm.calendar_check import measure

    db = risk()
    db.sql("update cut set shift_day=-7, t0=t0-7")
    d = measure(risk_set(db, (6, 7, 8))).set_index("listing_id")
    assert len(d) == 4 and d.week.eq(0).all()
    assert d.loc[1, "departed"] and d.loc[1, "capped"] == 0
    assert d.loc[2, "moderate"] and d.loc[2, "narrow"]
    assert d.loc[2, "contribution"] == pytest.approx(np.log(1.10))
    assert d.loc[3, "extreme"] and not d.loc[3, "moderate"]
    assert d.loc[3, "capped"] == pytest.approx(np.log(1.25))
    assert d.loc[3, "tue"] == pytest.approx(np.log(1.25))
    assert d.loc[3, "wed"] == pytest.approx(np.log(1.04))
    assert d.loc[4, "capped"] == 0
    np.testing.assert_allclose(d.capped, d.contribution + d.remainder)


def test_cluster_signs_are_shared_across_calendar_dates():
    from rent_scm.calendar_check import simultaneous

    x = pd.Series([-1, 0, 1], index=["a", "b", "c"])
    y = -2 * x.iloc[::-1]
    week0 = dict(capped=dict(beta=2.0, se=np.sqrt(2)))
    week1 = dict(capped=dict(beta=1.0, se=2 * np.sqrt(2)))
    a = simultaneous({0: week0}, {0: x}, 200)
    b = simultaneous({0: week0, 1: week1}, {0: x, 1: y}, 200)
    assert b["absolute_rank"] == 1 and b["max_other"] == 1
    assert b["critical95"] == pytest.approx(a["critical95"])
    assert week0["simultaneous"] == pytest.approx([0, 4])
    assert week1["simultaneous"] == pytest.approx([-3, 5])


def test_reactivation_and_later_id_are_separate_from_first_exit():
    from rent_scm.availability import endpoints, outcomes
    from rent_scm.calendar_check import measure

    with risk() as db:
        db.sql("update cut set shift_day=-7, t0=t0-7")
        sample = measure(risk_set(db, (6, 7, 8)))
        db.sql("create table original as select *,listing_id as uid,1 as baths from p")
        db.sql("drop view p")
        db.sql("""create view p as select * from original
            union all select 50,1,'area',1,date '2025-06-14',true,false,false,1,1
            union all select 51,1,'area',2,date '2025-06-12',true,false,false,4,1""")
        db.sql("""create table logs2 as select * from logs union all select i,
            [{'changedAt':'2025-06-14T09:00:00.000-04:00','status':'ACTIVE'}],
            [{'changedAt':'2025-06-14T08:00:00.000-04:00','price':2200}]
            from range(50,52) t(i)""")
        db.unregister("logs")
        db.sql("create view logs as select * from logs2")
        y, keys = outcomes(endpoints(db, sample))
    assert len(keys) == len(set(keys))
    y = y.set_index("listing_id")
    assert y.loc[1, "removed"] and y.loc[1, "unit_absent_0"]
    assert y.loc[1, "unit_raise_7"] and not y.loc[1, "live_raise_7"]
    assert y.loc[2, "contract_or_rented"] and y.loc[2, "resumed_active_0"]
    assert y.loc[2, "moderate"] and not y.loc[2, "live_raise_0"]
    assert y.loc[2, "p8"] == 2200 and y.loc[2, "liveprice8"] == 3000
    assert y.loc[4, "unit_absent_28"]  # different bedroom count
