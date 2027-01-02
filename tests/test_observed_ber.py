"""T09c/T12c. Synthetic series from the measurement procedure, section 5.3."""

from dataclasses import replace

import pytest

import oma_ber as ob
from oma_ber._ber_validation import count_interval

BITS = 10**14


@pytest.fixture
def series(acquisition):
    parent = ob.TransportSeries(
        protocol_id="t12",
        condition_id="c1",
        dataset_id="synthetic",
        run_id="rx-1",
        group_id="validation-a",
        replicate_id="1",
        branch_id="fixed",
        calibration_id="cal-1",
        raw_id="rx-1.csv",
        acquisition=replace(acquisition, role="validation"),
    )
    return ob.BERSeries(
        parent=parent,
        er_db=6,
        rx=ob.Receiver(50e9, 1e-12, symbol_rate_baud=100e9),
        decision_id="midpoint",
        direction="increasing",
    )


def sweep(series, *states, grid=None):
    if grid is None:
        grid = [i / 10 for i in range(len(states))]
    plan = ob.BERWindowPlan(
        series=series,
        grid=tuple((f"p{i}", x, BITS) for i, x in enumerate(grid)),
        target_ber=1e-12,
        alpha=0.05,
        criterion_revision="test-v1",
        max_step_db=0.1,
        continuity_basis="synthetic-continuity",
        monotonicity_basis="synthetic-crossings",
    )
    counts = {"above": 200, "below": 0, "uncertain": 100}
    points = []
    for (key, x, n), state in zip(plan.grid, states, strict=True):
        if state == "missing":
            continue
        kw = (
            dict(bits=n, errors=counts[state])
            if state in counts
            else dict(exclusion=state)
        )
        points.append(ob.BERCountPoint(series=series, point_id=key, oma_dbm=x, **kw))
    return plan, tuple(points)


@pytest.fixture
def windows(series):
    return lambda *states: ob.observed_ber_windows(*sweep(series, *states))["windows"]


def test_t09c_missing_retains_left_edge(windows):
    (w,) = windows("above", "below", "missing", "above")
    assert w["low_dbm"] == [0, 0.1]
    assert w["high_dbm"] is None
    assert w["width_db"] is None
    assert w["right_censored_by"] == "missing"


def test_t09c_two_valleys_keep_both_pairs(windows):
    result = windows("above", "below", "above", "below", "above")
    assert len(result) == 2
    assert [(w["low_dbm"], w["high_dbm"]) for w in result] == [
        ([0, 0.1], [0.1, 0.2]),
        ([0.2, 0.3], [0.3, 0.4]),
    ]


def test_t09c_uncertain_interior_keeps_candidates_only(windows):
    (w,) = windows("above", "below", "uncertain", "below", "above")
    assert w["low_dbm"] == [0, 0.1]
    assert w["high_dbm"] == [0.3, 0.4]
    assert w.get("interior_confirmed") is False
    assert w["width_db"] is None


def test_t12c_rating_is_not_a_ber_crossing(windows):
    (w,) = windows("above", "uncertain", "below", "rating")
    assert w["low_dbm"] == [0, 0.2]
    assert w["high_dbm"] is None
    assert w["width_db"] is None
    assert w["right_censored_by"] == "rating"
    assert w["practical_high_dbm"] == 0.2


def test_t09c_irregular_planned_omission_and_multiple_segments(series):
    # The received sequence alone looks uniformly spaced at 0.1 dB.
    plan, points = sweep(
        series,
        "above",
        "below",
        "missing",
        "below",
        "above",
        "below",
        "above",
        grid=(-1, -0.9, -0.86, -0.8, -0.7, -0.6, -0.5),
    )
    report = ob.observed_ber_windows(plan, points)
    a, b, c = report["windows"]
    assert [(w["segment_id"], w["window_id"]) for w in (a, b, c)] == [
        (1, 1),
        (2, 2),
        (2, 3),
    ]
    assert all(
        w["run_id"] == "rx-1" and w["criterion_revision"] == "test-v1"
        for w in (a, b, c)
    )
    assert a["low_point_ids"] == ["p0", "p1"]
    assert b["low_dbm"] is None and b["left_censored_by"] == "missing"
    assert b["high_point_ids"] == ["p3", "p4"]
    assert a["width_db"] is b["width_db"] is None
    assert c["point_ids"] == ["p4", "p5", "p6"]
    assert c["width_db"] == pytest.approx([0, 0.2])
    assert c["resolution_db"] == pytest.approx(0.1)
    rows = report["rows"]
    assert rows[2]["exclusion"] == "missing" and rows[2]["segment_id"] is None
    assert rows[2]["upper_ber"] is None
    assert rows[1]["upper_ber"] == count_interval(0, BITS, 7)[1]


@pytest.mark.parametrize(
    "reason",
    [
        "missing",
        "sync_loss",
        "out_of_scope",
        "overload",
        "rating",
        "protection",
        "measurement_limit",
    ],
)
def test_t12c_no_crossing_over_exclusions(series, reason):
    plan, points = sweep(series, "above", "below", "below", "above", "below")
    skip = replace(points[2], bits=None, errors=None, exclusion=reason)
    report = ob.observed_ber_windows(plan, (*points[:2], skip, *points[3:]))
    a, b = report["windows"]
    assert a["right_censored_by"] == reason
    assert a["high_dbm"] is None and a["width_hold_reasons"] == [reason]
    assert report["segments"][1]["left_reason"] == reason
    assert b["low_dbm"] == [0.3, 0.4] and b["segment_id"] == 2
    assert b["right_censored_by"] == "sweep_limit"
    assert b["high_dbm"] is b["practical_high_dbm"] is None


@pytest.mark.parametrize("direction", ["increasing", "decreasing"])
def test_t12c_separate_domains_without_missing_grid_points(series, direction):
    series = replace(series, direction=direction)
    grid = (-1, -0.9, -0.8, -0.7)
    if direction == "decreasing":
        grid = grid[::-1]
    plan, points = sweep(series, "above", "below", "below", "above", grid=grid)
    report = ob.observed_ber_windows(replace(plan, break_before=("p2",)), points)
    a, b = report["windows"]
    assert a["low_dbm"] == [-1, -0.9] and b["high_dbm"] == [-0.8, -0.7]
    assert a["right_censored_by"] == b["left_censored_by"] == "domain_break"
    assert a["high_dbm"] is b["low_dbm"] is None
    assert a["width_db"] is b["width_db"] is None
    assert a["low_point_ids"] == (
        ["p0", "p1"] if direction == "increasing" else ["p3", "p2"]
    )


def test_t09c_step_and_monotonicity_are_local_to_edges(series):
    plan, points = sweep(
        series,
        "above",
        "uncertain",
        "below",
        "below",
        "uncertain",
        "above",
        grid=(-3, -2.95, -2.93, -2.88, -2.72, -2.69),
    )
    (w,) = ob.observed_ber_windows(plan, points)["windows"]
    assert w["low_point_ids"] == ["p0", "p1", "p2"] and w["low_hold_reasons"] == []
    assert w["high_dbm"] == [-2.88, -2.69] and w["high_hold_reasons"] == [
        "step_exceeded"
    ]
    assert w["interior_confirmed"] and w["width_db"] is None
    (w,) = ob.observed_ber_windows(replace(plan, max_step_db=0.16), points)["windows"]
    assert w["width_db"] == pytest.approx([0.05, 0.31])
    assert w["width_hold_reasons"] == []


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(max_step_db=None), "step_unverified"),
        (dict(continuity_basis=None), "continuity_unverified"),
        (dict(monotonicity_basis=None), "monotonicity_unverified"),
    ],
)
def test_t12c_pilot_evidence_required_for_width(series, change, reason):
    plan, points = sweep(series, "above", "below", "below", "above")
    (w,) = ob.observed_ber_windows(replace(plan, **change), points)["windows"]
    assert w["low_dbm"] == [0, 0.1] and w["high_dbm"] == [0.2, 0.3]
    assert w["low_hold_reasons"] == w["high_hold_reasons"] == [reason]
    assert w["width_hold_reasons"] == [reason] and w["width_db"] is None


def test_t09c_unverified_interior_step_does_not_discard_edges(series):
    plan, points = sweep(
        series, "above", "below", "below", "above", grid=(0, 0.1, 0.4, 0.5)
    )
    (w,) = ob.observed_ber_windows(plan, points)["windows"]
    assert w["low_hold_reasons"] == w["high_hold_reasons"] == []
    assert w["width_hold_reasons"] == ["step_exceeded"] and w["width_db"] is None
    assert not w["interior_confirmed"]


def test_t09c_possible_hidden_valley_is_not_a_confirmed_crossing(series):
    plan, points = sweep(
        series, "above", "uncertain", "uncertain", "above", "below", "above"
    )
    report = ob.observed_ber_windows(plan, points)
    assert report["segments"][0]["possible_valley_point_ids"] == [["p1", "p2"]]
    (w,) = report["windows"]
    assert w["low_dbm"] == [0.3, 0.4] and w["point_ids"] == ["p3", "p4", "p5"]
    assert "minimum_oma_dbm" not in report


@pytest.mark.parametrize("state", ["missing", "above", "uncertain"])
def test_t09c_no_confirmed_below(series, state):
    plan, points = sweep(series, state, state, state)
    report = ob.observed_ber_windows(plan, points)
    assert report["windows"] == [] and len(report["rows"]) == 3
    assert len(report["segments"]) == int(state != "missing")


def test_t09c_left_censored_and_all_below(windows):
    (w,) = windows("below", "uncertain", "above")
    assert w["low_dbm"] is w["width_db"] is None
    assert w["left_censored_by"] == "sweep_limit" and w["high_dbm"] == [0, 0.2]
    (w,) = windows("protection", "below", "below", "measurement_limit")
    assert w["low_dbm"] is w["high_dbm"] is w["width_db"] is None
    assert (w["practical_low_dbm"], w["practical_high_dbm"]) == (0.1, 0.2)
    assert w["width_hold_reasons"] == ["protection", "measurement_limit"]


def test_t12c_fixed_family_count_boundaries(series):
    plan, points = sweep(series, *(["above"] * 241))
    points = tuple(
        replace(p, errors=k)
        for p, k in zip(points[:4], (64, 65, 139, 140), strict=True)
    )
    report = ob.observed_ber_windows(plan, points)
    assert [r["state"] for r in report["rows"][:4]] == [
        "below",
        "uncertain",
        "uncertain",
        "above",
    ]
    assert report["windows"][0]["high_dbm"] == [0, 0.3]


@pytest.mark.parametrize(
    "change",
    [
        dict(point_id="other"),
        dict(oma_dbm=-0.5),
        dict(bits=BITS - 1),
        dict(bits=True),
        dict(errors=-1),
        dict(errors=0.1),
        dict(errors=BITS + 1),
        dict(exclusion="rating"),
        dict(bits=None, errors=None, exclusion="below"),
    ],
)
def test_t12c_bad_point(series, change):
    plan, points = sweep(series, "below", "above")
    with pytest.raises(ValueError):
        ob.observed_ber_windows(plan, (replace(points[0], **change), points[1]))


def test_t12c_reject_repeated_and_reordered_rows(series):
    plan, points = sweep(series, "above", "below", "above")
    for bad in ((points[0], *points), points[::-1]):
        with pytest.raises(ValueError, match="point_id"):
            ob.observed_ber_windows(plan, bad)


@pytest.mark.parametrize(
    "field",
    [
        "run_id",
        "branch_id",
        "replicate_id",
        "condition_id",
        "temperature_k",
        "load_ohm",
        "device_id",
        "decision_id",
        "direction",
        "rate",
        "er_db",
    ],
)
def test_t12c_reject_mixed_runs(series, field):
    plan, points = sweep(series, "above", "below", "above")
    parent = series.parent
    acq = parent.acquisition
    if field in ("load_ohm", "temperature_k"):
        conn = replace(acq.connection, **{field: getattr(acq.connection, field) + 1})
        changed = replace(
            series, parent=replace(parent, acquisition=replace(acq, connection=conn))
        )
    elif field == "device_id":
        changed = replace(
            series, parent=replace(parent, acquisition=replace(acq, device_id="B"))
        )
    elif field in ("decision_id", "direction", "er_db"):
        changed = replace(
            series,
            **{
                field: {"decision_id": "other", "direction": "decreasing", "er_db": 3}[
                    field
                ]
            },
        )
    elif field == "rate":
        changed = replace(series, rx=replace(series.rx, symbol_rate_baud=50e9))
    else:
        changed = replace(series, parent=replace(parent, **{field: "other"}))
    with pytest.raises(ValueError, match="series"):
        ob.observed_ber_windows(
            plan, (points[0], replace(points[1], series=changed), points[2])
        )


@pytest.mark.parametrize(
    "change",
    [
        dict(grid=()),
        dict(grid=(("p", 0, 1), ("p", 1, 1))),
        dict(grid=(("p", 0, 1), ("q", 0, 1))),
        dict(grid=(("p", 0, 1), ("q", -1, 1))),
        dict(grid=(("p", float("nan"), 1),)),
        dict(grid=(("p", 0, 0),)),
        dict(criterion_revision=" "),
        dict(alpha=1),
        dict(target_ber=0),
        dict(break_before=("p0",)),
        dict(break_before=("p3",)),
        dict(continuity_basis=""),
        dict(max_step_db=-0.1),
    ],
)
def test_t12c_invalid_plan(series, change):
    plan, _ = sweep(series, "above", "below", "above")
    with pytest.raises(ValueError):
        replace(plan, **change)


def test_t12c_example_22(capsys, monkeypatch):
    from importlib import import_module
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    demo = import_module("examples.22_observed_ber_windows")
    report = demo.rehearse()
    assert len(report["plan"]["grid"]) == 14
    assert report["plan"]["series"]["parent"]["acquisition"]["source"] == "synthetic"
    assert [w["width_hold_reasons"] for w in report["windows"]] == [
        ["missing"],
        [],
        ["uncertain_interior"],
        ["rating"],
    ]
    demo.main()
    text = capsys.readouterr().out
    assert "W [0.10, 0.30] dB" in text
    assert "定格停止前の最終成立点 1.2 dBm" in text
    assert "実機の合否は保留" in text
