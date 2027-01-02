"""T03a/d, T08b/e/f, T11a: declared conditions and acquisition provenance."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

import oma_ber as ob


@pytest.fixture(scope="module")
def demo():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        yield import_module("examples.21_t12_validation")


@pytest.fixture(scope="module", params=["A", "B"])
def fitted(request, demo):
    name = request.param
    truth = demo.fit_demo.demo.devices()[name]
    tables = {"runs": [], "dc": [], "rf": []}
    protocol = demo.transport_protocol(name)
    runs = []
    for j, v in enumerate((1.2, 1.8)):
        pd = replace(truth, conditions=replace(truth.conditions, bias_v=v))
        seed = (2100 if name == "A" else 2200) + j
        runs.append(
            demo.record_run(tables, name, "calibration", pd, demo.POWERS_W, seed)
        )
    assert sum(len(r.points) for r in runs) == 14
    model = ob.TransportCalibration(
        protocol=protocol,
        runs=tuple(runs),
        initial_pds=tuple(demo.fit_demo.starting_devices()),
    )
    # Exercise the original manual declarations on a detached numerical PD.
    return name, ob.TransportPDProvider(model.fit.pd, replace(demo.EXPECTED))


def search(demo, p, **options):
    expected = options.pop("expected", demo.EXPECTED)
    return ob.receiver_oma_intervals_dbm(
        demo.TARGET, 6, p, demo.RX, -14, 10, expected=expected, **options
    )


def test_t11a_reference_is_a_numerical_prediction_only(demo, fitted):
    name, p = fitted
    result = search(demo, p)
    assert result.status == "completed"
    (span,) = result.intervals
    lo, hi, p1_mw = {
        "A": (-13.628598, 9.789357, 12.72223),
        "B": (-13.622354, 4.041685, 3.38685),
    }[name]
    assert (span.lower_dbm, span.upper_dbm) == pytest.approx((lo, hi), abs=1e-6)
    pair = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(span.upper_dbm), 6)
    assert pair.p1_w * 1e3 == pytest.approx(p1_mw, abs=1e-5)
    assert pair.p1_w > max(demo.POWERS_W)
    assert result.purpose == "exploration" and result.design_high_dbm is None


def test_t03a_relabelled_temperature_never_qualifies(demo, fitted):
    _, p = fitted
    hot = replace(p, connection=replace(p.connection, temperature_k=330))
    expected = replace(demo.EXPECTED, temperature_k=330)
    pair = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-13.6), 6)
    cold = ob.evaluate_receiver(
        p.evaluate(pair, frequency_hz=50e9), demo.RX, expected=demo.EXPECTED
    )
    relabelled = ob.evaluate_receiver(
        hot.evaluate(pair, frequency_hz=50e9), demo.RX, expected=expected
    )
    assert cold.ber == relabelled.ber
    s = search(demo, hot, expected=expected, purpose="design")
    assert s.status == "no_domain" and s.evaluations == 0
    assert s.design_high_dbm is None and not s.unresolved_ranges


def point(demo, p, x, **options):
    expected = options.pop("expected", demo.EXPECTED)
    return ob.receiver_point_dbm(x, 6, p, demo.RX, expected=expected, **options)


@pytest.mark.parametrize("load", [50, 75])
def test_t11a_registered_holdout_stops_at_optical_calibration(demo, fitted, load):
    name, initial = fitted
    pd = initial.pd
    changed = replace(pd, conditions=replace(pd.conditions, load_ohm=load))
    p = ob.TransportPDProvider(changed, replace(initial.connection, load_ohm=load))
    scope = demo.prediction_scope(name)
    options = dict(expected=replace(demo.EXPECTED, load_ohm=load), applicability=scope)
    raw = search(demo, p, **options)
    assert raw.applicability.calibration_at(-8) == "outside"
    assert raw.applicability.prediction_at(-8)
    assert not raw.applicability.prediction_at(0)
    assert raw.applicability.verification_at(-8) == "untested"
    assert raw.design_high_dbm is None
    validation = dict(**options, purpose="validation")
    s = search(demo, p, **validation)
    assert s.status == "completed" and not s.unresolved_ranges
    assert s.purpose == "validation" and s.design_high_dbm is None
    (w,) = s.intervals
    assert w.lower_dbm == pytest.approx(raw.required_oma_dbm, abs=1e-6)
    expected_lo = {
        ("A", 50): -13.628598,
        ("A", 75): -13.352559,
        ("B", 50): -13.622354,
        ("B", 75): -13.345722,
    }
    assert w.lower_dbm == pytest.approx(expected_lo[name, load], abs=1e-6)
    assert w.upper_dbm == pytest.approx(-1.256276, abs=1e-6)
    assert w.upper_closed and w.upper_reasons == {"calibration"}
    assert s.pd_range.static_p1_w != 1e-3
    assert s.knots_dbm
    for x in (w.lower_dbm, -8, w.upper_dbm):
        row = point(demo, p, x, **validation)
        assert row.point.result.ber <= demo.TARGET * (1 + 1e-6)
        assert row.pd_range == s.pd_range and row.applicability == s.applicability
    outside = point(demo, p, w.upper_dbm + 1e-5, **validation)
    assert outside.point is None and "calibration" in outside.reasons
    assert point(demo, p, w.upper_dbm + 1e-5, **options).point is not None
    assert search(demo, p, purpose="design", **options).status == "no_domain"
    assert point(demo, p, -8, purpose="design", **options).point is None


def domain(low=0, high=None, **closure):
    return ob.PowerDomain((ob.PowerInterval(low, high, **closure),))


def row(demo, **overrides):
    return replace(
        ob.OperatingRange(
            connection=replace(demo.EXPECTED),
            frequency_hz=50e9,
            level0=domain(),
            level1=domain(),
            average=domain(),
            basis="test series, continuous model",
        ),
        **overrides,
    )


def evidence(demo, *calibration, **overrides):
    check = ob.Verification(
        scope=row(demo),
        quantity="ber",
        er_db=6,
        rx=demo.RX,
        criterion="test-v1",
        outcome="passed",
        uncertainty=1e-14,
    )
    return replace(
        ob.PDApplicability(
            source="synthetic",
            model_id="test",
            branch_id="fixed-dark",
            revision="1",
            calibration=calibration or (row(demo),),
            verification=(check,),
            ratings=ob.DeviceRatings(
                connection=replace(demo.EXPECTED),
                basis="test limits",
                max_level1_power_w=0.02,
                max_average_power_w=0.02,
            ),
        ),
        **overrides,
    )


def pair(x):
    return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(x), 6)


def r10_search(demo, provider, **options):
    # Isolate the left BER crossing of the synthetic R07 table.
    return ob.receiver_oma_intervals_dbm(
        demo.TARGET, 6, provider, demo.RX, -11, -10.1, expected=demo.EXPECTED, **options
    )


@pytest.mark.parametrize(
    "declaration",
    [
        dict(source="synthetic", model_id="A"),
        dict(source="measured", model_id="A"),
        dict(source="measured", model_id="B", revision="rev-other", branch_id="wrong"),
    ],
    ids=["synthetic-A", "measured-A", "measured-B-other-revision"],
)
def test_t08e_r10_numerical_crossing_is_not_design_h(demo, r07_table, declaration):
    opts = dict(purpose="design", applicability=evidence(demo, **declaration))
    s = r10_search(demo, r07_table, **opts)
    assert s.status == "completed" and not s.failures and not s.unresolved_ranges
    (w,) = s.intervals
    assert w.lower_closed and w.lower_dbm == -11 and w.lower_reasons == {"search"}
    assert w.upper_closed and w.upper_reasons == {"ber"}
    assert w.upper_dbm == pytest.approx(-10.472663959, abs=1e-9)
    edge = point(demo, r07_table, w.upper_dbm, **opts)
    assert edge.point.case.acquisition.source == "synthetic"
    assert edge.point.result.ber == pytest.approx(demo.TARGET, rel=1e-6, abs=0)
    raw = r10_search(demo, r07_table)
    assert raw.intervals == s.intervals and raw.design_high_dbm is None
    assert raw.applicability.provenance_reasons == {"evidence_missing", "synthetic"}
    assert s.design_high_dbm is None
    one = point(demo, r07_table, -10.8, **opts)
    assert one.point is not None and not one.reasons and not one.boundary_reasons
    reasons = {"evidence_unbound", "synthetic"}
    if declaration["source"] == "measured":
        reasons.add("source_mismatch")
    assert one.applicability.provenance_reasons == s.applicability.provenance_reasons
    assert s.applicability.provenance_reasons == reasons


@pytest.mark.parametrize(
    "acquired, declared, model_id, issues",
    [
        ("measured", "measured", "A", set()),
        ("measured", "measured", "fit-17", set()),
        ("measured", "synthetic", "A", {"source_mismatch", "synthetic"}),
        ("例12 合成端子表", "measured", "A", {"source_unknown"}),
        ("lab series", "synthetic", "A", {"source_unknown", "synthetic"}),
    ],
)
def test_t03d_source_labels_do_not_establish_a_binding(
    demo, r07_table, acquired, declared, model_id, issues
):
    # Device and model names are distinct identifiers even for the same source.
    acq = replace(r07_table.acquisition, source=acquired)
    p = replace(r07_table, acquisition=acq)
    ev = evidence(demo, source=declared, model_id=model_id)
    opts = dict(purpose="design", applicability=ev)
    one = point(demo, p, -10.8, **opts)
    s = r10_search(demo, p, **opts)
    assert one.point is not None and s.status == "completed"
    assert one.applicability == s.applicability
    assert s.applicability.acquisitions == {acq}
    assert s.applicability.provenance_reasons == {"evidence_unbound", *issues}
    assert s.intervals[0].upper_reasons == {"ber"} and s.design_high_dbm is None


def test_t03d_unevaluated_and_missing_acquisition_are_distinct(demo, static):
    ev = evidence(demo, source="measured")
    for ratings, observed, reason in (
        (None, set(), "acquisition_unchecked"),
        (ev.ratings, {None}, "acquisition_missing"),
    ):
        opts = dict(purpose="design", applicability=replace(ev, ratings=ratings))
        one = point(demo, static, -10.8, **opts)
        s = r10_search(demo, static, **opts)
        assert one.applicability == s.applicability
        assert s.applicability.acquisitions == observed
        assert s.applicability.provenance_reasons == {"evidence_unbound", reason}
        assert s.design_high_dbm is None
        if ratings is None:
            assert one.reasons == {"ratings_unconfirmed"}
            assert s.status == "no_domain" and s.evaluations == 0
        else:
            assert one.point is not None and s.status == "completed"


def test_t08e_source_change_inside_search_survives_return_to_first_source(
    demo, r07_table
):
    acq = replace(r07_table.acquisition, source="measured")
    opts = dict(purpose="design", applicability=evidence(demo, source="measured"))

    class MixedProvider:
        connection = r07_table.connection
        range_for_er = r07_table.range_for_er

        def evaluate(self, levels, *, frequency_hz):
            case = r07_table.evaluate(levels, frequency_hz=frequency_hz)
            if -10.6 < ob.watt_to_dbm(levels.oma_w) < -10.5:
                return case
            return replace(case, acquisition=acq)

    p = MixedProvider()
    s = r10_search(demo, p, **opts)
    assert s.status == "completed" and s.design_high_dbm is None
    assert s.intervals == r10_search(demo, r07_table).intervals
    for x in (-11, s.intervals[0].upper_dbm, -10.1):
        one = point(demo, p, x, **opts)
        assert one.applicability.provenance_reasons == {"evidence_unbound"}
    middle = point(demo, p, -10.55, **opts)
    assert "source_mismatch" in middle.applicability.provenance_reasons
    assert s.applicability.acquisitions == {acq, r07_table.acquisition}
    assert s.applicability.provenance_reasons == (
        middle.applicability.provenance_reasons | {"acquisition_changed"}
    )


@pytest.fixture
def r12(demo, r07_table):
    # Use the same mock source on both sides to isolate boundary attribution.
    p = replace(
        r07_table, acquisition=replace(r07_table.acquisition, source="measured")
    )
    return p, evidence(demo, model_id="A", source="measured")


def r12_search(demo, p, ev, upper):
    # Isolate one crossing on either side of the RF null at -10 dBm.
    lo, hi = (-11, -10.1) if upper else (-9.9, -9)
    return ob.receiver_oma_intervals_dbm(
        demo.TARGET,
        6,
        p,
        demo.RX,
        lo,
        hi,
        expected=demo.EXPECTED,
        purpose="design",
        applicability=ev,
    )


@pytest.mark.parametrize("side", ["upper", "lower"])
@pytest.mark.parametrize(
    "outward_db, expected",
    [
        (-1e-10, {"calibration"}),
        (-5e-13, {"calibration"}),
        (0, {"ber", "calibration"}),
        (5e-13, {"ber", "calibration"}),
        (1e-10, {"ber"}),
    ],
)
def test_t08f_calibration_near_ber_crossing(demo, r12, side, outward_db, expected):
    p, ev = r12
    upper = side == "upper"
    (base,) = r12_search(demo, p, ev, upper).intervals
    root = base.upper_dbm if upper else base.lower_dbm
    cap = root + outward_db if upper else root - outward_db
    axis = domain(high=pair(cap).p1_w) if upper else domain(low=pair(cap).p1_w)
    ev = replace(ev, calibration=(row(demo, level1=axis),))
    result = r12_search(demo, p, ev, upper)
    assert result.status == "completed" and not result.failures
    (w,) = result.intervals
    assert w.lower_closed and w.upper_closed
    x = w.upper_dbm if upper else w.lower_dbm
    reasons = w.upper_reasons if upper else w.lower_reasons
    assert x == pytest.approx(root if outward_db >= 0 else cap, abs=1e-14)
    one = point(demo, p, x, purpose="design", applicability=ev)
    assert one.point is not None and not one.reasons
    assert one.boundary_reasons == expected - {"ber"}
    assert reasons == expected
    if "ber" in expected:
        assert one.point.result.ber == pytest.approx(demo.TARGET, rel=1e-6, abs=0)
    else:
        assert one.point.result.ber < demo.TARGET
    assert result.design_high_dbm is None


@pytest.mark.parametrize("knot_offset_db", [0, 2e-13, -2e-13])
def test_t08f_coincident_limits_across_a_shared_knot(demo, r12, knot_offset_db):
    p, ev = r12
    raw = r10_search(demo, p, purpose="design", applicability=ev)
    root = raw.intervals[0].upper_dbm
    cap = pair(root + 5e-13)
    axis = replace(domain(high=cap.p1_w), knots_w=(pair(root + knot_offset_db).p1_w,))
    scope = row(demo, level1=axis)
    ev = replace(
        ev,
        calibration=(scope,),
        verification=(replace(ev.verification[0], scope=scope),),
        ratings=replace(
            ev.ratings,
            max_level1_power_w=cap.p1_w,
            max_average_power_w=cap.pavg_w,
            max_peak_power_w=cap.p1_w,
        ),
    )
    opts = dict(purpose="design", applicability=ev)
    result = r10_search(demo, p, **opts)
    assert result.status == "completed" and not result.unresolved_ranges
    assert any(abs(k - (root + knot_offset_db)) < 1e-14 for k in result.knots_dbm)
    (w,) = result.intervals
    assert w.upper_closed and w.upper_dbm == pytest.approx(root, abs=1e-14)
    one = point(demo, p, w.upper_dbm, **opts)
    assert one.boundary_reasons == {
        "calibration",
        "verification",
        "level1_rating",
        "average_rating",
        "peak_rating",
    }
    assert w.upper_reasons == one.boundary_reasons | {"ber"}
    assert result.design_high_dbm is None


def test_t08f_nearby_caps_are_compared_to_the_root_individually(demo, r12):
    p, ev = r12
    root = r10_search(demo, p).intervals[0].upper_dbm
    # The two caps are close to each other, but only one is close to the root.
    ev = replace(
        ev,
        calibration=(row(demo, level1=domain(high=pair(root + 5e-13).p1_w)),),
        ratings=replace(ev.ratings, max_level1_power_w=pair(root + 1.4e-12).p1_w),
    )
    opts = dict(purpose="design", applicability=ev)
    (w,) = r10_search(demo, p, **opts).intervals
    one = point(demo, p, w.upper_dbm, **opts)
    assert one.boundary_reasons == {"calibration"}
    assert w.upper_reasons == {"ber", "calibration"}


@pytest.mark.parametrize("offset_db", [5e-13, 2e-12, 1e-10])
def test_t08f_current_rating_uses_the_terminal_value_at_the_root(demo, r12, offset_db):
    p, ev = r12
    root = r10_search(demo, p).intervals[0].upper_dbm
    amps = p.evaluate(pair(root + offset_db)).level1.total_current_a
    ev = replace(ev, ratings=replace(ev.ratings, max_current_a=amps))
    opts = dict(purpose="design", applicability=ev)
    (w,) = r10_search(demo, p, **opts).intervals
    assert w.upper_dbm == pytest.approx(root, abs=1e-14)
    one = point(demo, p, w.upper_dbm, **opts)
    assert one.boundary_reasons == ({"current_rating"} if offset_db < 1e-10 else set())
    assert w.upper_reasons == one.boundary_reasons | {"ber"}


@pytest.mark.parametrize("gap_db", [0, 2e-13])
def test_t08f_open_calibration_gap_near_root_stays_excluded(demo, r12, gap_db):
    p, ev = r12
    root = r10_search(demo, p).intervals[0].upper_dbm
    left = root - 5e-13
    right = left + gap_db
    axis = ob.PowerDomain(
        (
            ob.PowerInterval(upper_w=pair(left).p1_w, upper_closed=False),
            ob.PowerInterval(lower_w=pair(right).p1_w, lower_closed=False),
        )
    )
    ev = replace(ev, calibration=(row(demo, level1=axis),))
    opts = dict(purpose="design", applicability=ev)
    s = r10_search(demo, p, **opts)
    assert s.status == "completed" and not s.unresolved_ranges
    (w,) = s.intervals
    assert not w.upper_closed and w.upper_reasons == {"calibration"}
    (gap,) = s.excluded_ranges
    assert gap.lower_closed and gap.upper_closed
    assert gap.lower_dbm == w.upper_dbm == pytest.approx(left, abs=1e-14)
    assert gap.upper_dbm == pytest.approx(right, abs=1e-14)
    assert point(demo, p, w.upper_dbm, **opts).reasons == {"calibration"}


@pytest.mark.parametrize("side", ["lower", "upper"])
def test_t08f_open_calibration_tied_with_a_resolved_root(demo, r12, side):
    p, ev = r12
    upper = side == "upper"
    (base,) = r12_search(demo, p, ev, upper).intervals
    root = base.upper_dbm if upper else base.lower_dbm
    # A knot beyond the crossing supplies a bracket without sampling the open end.
    if upper:
        axis = domain(high=pair(root + 5e-13).p1_w, upper_closed=False)
        knot = root + 2e-13
    else:
        axis = domain(low=pair(root - 5e-13).p1_w, lower_closed=False)
        knot = root - 2e-13
    axis = replace(axis, knots_w=(pair(knot).p1_w,))
    ev = replace(ev, calibration=(row(demo, level1=axis),))
    s = r12_search(demo, p, ev, upper)
    assert s.status == "completed" and not s.unresolved_ranges
    (w,) = s.intervals
    x = w.upper_dbm if upper else w.lower_dbm
    assert x == pytest.approx(root, abs=1e-14)
    one = point(demo, p, x, purpose="design", applicability=ev)
    assert one.point is None and one.reasons == {"calibration"}
    assert (w.upper_reasons if upper else w.lower_reasons) == {"ber", "calibration"}
    assert not (w.upper_closed if upper else w.lower_closed)
    if not upper:
        assert s.infimum_oma_dbm == x and s.required_oma_dbm is None


@pytest.fixture
def static(demo):
    pd = ob.Photodiode(
        0.9, 1e-9, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
    )
    return ob.StaticPDProvider(pd, replace(demo.EXPECTED))


def test_t03a_relabelling_both_connections_does_not_move_evidence(demo, fitted):
    _, p = fitted
    expected = replace(demo.EXPECTED, temperature_k=330)
    hot = replace(p, connection=replace(p.connection, temperature_k=330))
    ev = evidence(demo)
    for purpose in ("validation", "design"):
        options = dict(purpose=purpose, expected=expected, applicability=ev)
        assert point(demo, hot, -8, **options).point is None
        s = search(demo, hot, **options)
        assert s.status == "no_domain" and not s.failures and s.evaluations == 0
        assert s.applicability.calibration_at(-8) == "outside"
    with pytest.raises(ValueError, match="temperature_k"):
        ob.PredictionPlan(
            reference=row(demo),
            target=row(demo, connection=expected),
            er_db=6,
            rx=demo.RX,
        )


def test_t03a_joint_conditions_are_not_a_cartesian_product(demo, static):
    conditions = (
        replace(demo.EXPECTED, bias_v=1.2),
        replace(demo.EXPECTED, load_ohm=75),
        replace(demo.EXPECTED, wavelength_m=1310e-9),
    )
    rows = [row(demo, connection=c) for c in conditions] + [
        row(demo, frequency_hz=25e9)
    ]
    opts = dict(purpose="design", applicability=evidence(demo, *rows))
    assert point(demo, static, -8, **opts).reasons == {"calibration"}
    assert search(demo, static, **opts).status == "no_domain"


def test_t08b_no_optical_axis_pooling_across_rows(demo, static):
    a = row(demo, level0=domain(high=pair(-9).p0_w), level1=domain(low=pair(-7).p1_w))
    b = row(demo, level0=domain(low=pair(-7).p0_w), level1=domain(high=pair(-9).p1_w))
    opts = dict(purpose="design", applicability=evidence(demo, a, b))
    assert search(demo, static, **opts).status == "no_domain"
    assert point(demo, static, -8, **opts).point is None


def test_t08b_union_preserves_open_point_and_hole_at_mean_power(demo, static):
    powers = ob.PowerDomain(
        (
            ob.PowerInterval(0, pair(-10).pavg_w, upper_closed=False),
            ob.PowerInterval(pair(-10).pavg_w, pair(-8).pavg_w, lower_closed=False),
            ob.PowerInterval(pair(-6).pavg_w, pair(-4).pavg_w),
        ),
        knots_w=(pair(-9).pavg_w,),
    )
    a = row(demo, average=powers, level0=domain(low=pair(-12).p0_w))
    b = row(demo, level1=domain(pair(-5).p1_w, pair(-3).p1_w))
    opts = dict(purpose="design", applicability=evidence(demo, a, b))
    result = search(demo, static, **opts)
    assert result.status == "completed" and not result.unresolved_ranges
    assert -9 == pytest.approx(result.knots_dbm[0])
    first, second, third = result.intervals
    assert not first.upper_closed and not second.lower_closed
    for w, target in zip((first, second, third), ((-12, -10), (-10, -8), (-6, -3))):
        assert (w.lower_dbm, w.upper_dbm) == pytest.approx(target, abs=1e-10)
        assert w.lower_reasons == w.upper_reasons == {"calibration"}
    for x in (-12, -11, -9, -8, -6, -5, -4, -3):
        assert point(demo, static, x, **opts).point is not None
    for x in (-13, -10, -7, -2):
        assert point(demo, static, x, **opts).reasons == {"calibration"}


def test_t08b_coincident_caps_preserve_reasons(demo, static):
    edge = ob.nrz_levels_from_p1_er(1e-3, 6)
    scope = row(demo, level1=domain(high=edge.p1_w))
    ev = evidence(demo, scope)
    ev = replace(
        ev,
        verification=(replace(ev.verification[0], scope=scope),),
        ratings=replace(
            ev.ratings,
            max_peak_power_w=1e-3,
            max_average_power_w=edge.pavg_w,
            max_level1_power_w=1e-3,
        ),
    )
    opts = dict(purpose="design", applicability=ev, limit_to_saturation=True)
    s = search(demo, static, **opts)
    (w,) = s.intervals
    assert w.upper_reasons == {
        "calibration",
        "verification",
        "level1_rating",
        "average_rating",
        "peak_rating",
        "static_p1",
    }
    assert w.upper_closed and w.upper_dbm == pytest.approx(-1.256276, abs=1e-6)
    assert s.design_high_dbm is None
    edge_check = point(demo, static, w.upper_dbm, **opts)
    assert (
        edge_check.point is not None and edge_check.boundary_reasons == w.upper_reasons
    )


@pytest.mark.parametrize("outcome", ["untested", "inconclusive", "failed"])
def test_t11a_an_unconfirmed_subrange_is_not_covered_by_a_broader_pass(
    demo, static, outcome
):
    ev = evidence(demo)
    defect = replace(
        ev.verification[0],
        outcome=outcome,
        scope=row(demo, level1=domain(pair(-10).p1_w, pair(-8).p1_w)),
    )
    ev = replace(ev, verification=(*ev.verification, defect))
    opts = dict(purpose="design", applicability=ev)
    s = search(demo, static, **opts)
    a, b = s.intervals
    assert s.status == "completed" and not s.failures
    assert a.upper_reasons == b.lower_reasons == {"verification"}
    assert not a.upper_closed and not b.lower_closed
    assert s.applicability.verification_at(-9) == outcome
    assert s.applicability.verification_at(-7) == "passed"
    for x in (-10, -9, -8):
        assert point(demo, static, x, **opts).reasons == {"verification"}


@pytest.mark.parametrize(
    "change",
    [
        {"quantity": "dc"},
        {"er_db": 8},
        {"rx": ob.Receiver(50e9, 12e-12, -150, 100e9)},
    ],
)
def test_t11a_verification_must_support_this_ber_request(demo, static, change):
    ev = evidence(demo)
    ev = replace(ev, verification=(replace(ev.verification[0], **change),))
    opts = dict(purpose="design", applicability=ev)
    s = search(demo, static, **opts)
    assert s.status == "no_domain" and not s.evaluations
    assert s.applicability.verification_at(-8) == "untested"
    assert point(demo, static, -8, **opts).reasons == {"verification"}


def test_t08b_manual_measurement_claim_preserves_only_numeric_ber_edge(demo, fitted):
    # Exercise the measured-data policy with mock declarations only.
    _, p = fitted
    ev = evidence(demo)
    simulated = search(demo, p, purpose="design", applicability=ev)
    assert simulated.status == "completed" and simulated.design_high_dbm is None
    ev = replace(ev, source="measured")
    s = search(demo, p, purpose="design", applicability=ev)
    (w,) = s.intervals
    assert s.status == "completed" and s.intervals == simulated.intervals
    assert w.upper_closed and w.upper_reasons == {"ber"} and w.width_db > 0
    assert s.design_high_dbm is None
    assert s.applicability.provenance_reasons == {
        "evidence_unbound",
        "acquisition_missing",
    }
    for bound in (pair(w.upper_dbm).p1_w, 1e-3):
        clipped = replace(ev, calibration=(row(demo, level1=domain(high=bound)),))
        numeric = search(demo, p, applicability=clipped)
        assert numeric.intervals == s.intervals and numeric.design_high_dbm is None
        result = search(demo, p, purpose="design", applicability=clipped)
        assert result.status == "completed" and result.design_high_dbm is None
        assert "calibration" in result.intervals[0].upper_reasons
        if bound == 1e-3:
            assert numeric.applicability.calibration_at(w.upper_dbm) == "outside"
            assert result.intervals[0].upper_dbm == pytest.approx(-1.256276, abs=1e-6)
            assert (
                point(
                    demo, p, w.upper_dbm, purpose="design", applicability=clipped
                ).point
                is None
            )
    unconfirmed = replace(ev, ratings=None)
    assert point(demo, p, -8, purpose="design", applicability=unconfirmed).reasons == {
        "ratings_unconfirmed"
    }
    assert (
        search(demo, p, purpose="design", applicability=unconfirmed).status
        == "no_domain"
    )
    short = search(demo, p, purpose="design", applicability=ev, max_evaluations=10)
    assert short.status == "partial" and short.design_high_dbm is None


def test_t08b_known_ratings_are_always_intersected(demo, static):
    p = replace(static, pd=replace(static.pd, max_level1_power_w=pair(-6).p1_w))
    ev = evidence(demo)
    for limit, expected in [(-7, "peak_rating"), (-5, "level1_rating")]:
        caps = replace(ev.ratings, max_peak_power_w=pair(limit).p1_w)
        for purpose in ("design", "exploration"):
            opts = dict(purpose=purpose, applicability=replace(ev, ratings=caps))
            (span,) = search(demo, p, **opts).intervals
            assert span.upper_dbm == pytest.approx(min(-6, limit))
            assert span.upper_reasons == {expected}
            assert point(demo, p, span.upper_dbm, **opts).point is not None
            assert point(demo, p, -4, **opts).point is None


def test_t03a_junction_voltage_and_current_at_same_point_as_search(demo, fitted):
    _, p = fitted
    ev = evidence(demo)
    case = p.evaluate(pair(-7), frequency_hz=50e9)
    high = case.level1.total_current_a
    v = demo.EXPECTED.bias_v - high * demo.EXPECTED.dc_path_resistance_ohm
    limit = replace(ev.ratings, max_current_a=high, min_junction_bias_v=v)
    opts = dict(
        purpose="design",
        applicability=replace(ev, ratings=limit, junction_calibration_v=(v, 1.5)),
    )
    s = search(demo, p, **opts)
    assert s.status == "completed"
    (w,) = s.intervals
    assert w.upper_dbm == pytest.approx(-7, abs=1e-8)
    assert w.upper_reasons == {
        "current_rating",
        "junction_rating",
        "junction_calibration",
    }
    edge = point(demo, p, w.upper_dbm, **opts)
    assert edge.point is not None and edge.boundary_reasons == w.upper_reasons
    outside = point(demo, p, -6.99, **opts)
    assert outside.point is None and outside.reasons == w.upper_reasons
    assert point(demo, p, -6.99, applicability=opts["applicability"]).point is None


def test_t03a_invalid_declarations_and_purpose(demo, static):
    with pytest.raises(ValueError, match="purpose"):
        search(demo, static, purpose="approve")
    with pytest.raises(ValueError, match="basis"):
        row(demo, basis=" ")
    ev = evidence(demo)
    with pytest.raises(ValueError, match="calibration row"):
        replace(
            ev,
            predictions=(
                ob.PredictionPlan(
                    reference=row(demo, basis="unknown"),
                    target=row(demo),
                    er_db=6,
                    rx=demo.RX,
                ),
            ),
        )
    with pytest.raises(ValueError, match="uncertainty"):
        replace(ev.verification[0], uncertainty=None)
    with pytest.raises(ValueError, match="max_current_a"):
        replace(ev.ratings, max_current_a=-1)
    with pytest.raises(ValueError, match="junction"):
        replace(ev, junction_calibration_v=(1.6, 1.4))


def test_t11a_prediction_registration_does_not_extend_to_other_receivers_or_loads(
    demo, fitted
):
    name, p = fitted
    ev = demo.prediction_scope(name)
    assert ev.predictions
    for er, rx in [(5, demo.RX), (6, replace(demo.RX, noise_bandwidth_hz=40e9))]:
        s = ob.receiver_oma_intervals_dbm(
            1e-12,
            er,
            p,
            rx,
            expected=demo.EXPECTED,
            purpose="validation",
            applicability=ev,
        )
        assert s.status == "no_domain" and s.evaluations == 0
    cfg = replace(p.pd.conditions, load_ohm=60)
    other = ob.TransportPDProvider(
        replace(p.pd, conditions=cfg), replace(p.connection, load_ohm=60)
    )
    opts = dict(
        expected=replace(demo.EXPECTED, load_ohm=60),
        purpose="validation",
        applicability=ev,
    )
    assert point(demo, other, -8, **opts).reasons == {"prediction"}
    assert search(demo, other, **opts).status == "no_domain"


def test_t08b_excluded_region_is_not_sampled_or_marked_unresolved(
    demo, static, monkeypatch
):
    inside = row(demo, level1=domain(pair(-10).p1_w, pair(-8).p1_w))
    opts = dict(purpose="design", applicability=evidence(demo, inside))
    calls = []
    evaluate = ob.StaticPDProvider.evaluate

    def checked(p, levels, **kw):
        x = ob.watt_to_dbm(levels.oma_w)
        calls.append(x)
        assert -10 - 1e-12 <= x <= -8 + 1e-12
        return evaluate(p, levels, **kw)

    monkeypatch.setattr(ob.StaticPDProvider, "evaluate", checked)
    assert point(demo, static, -7, **opts).point is None
    assert not calls
    s = search(demo, static, **opts)
    assert s.status == "completed" and not s.unresolved_ranges and not s.failures
    assert s.evaluations == len(calls)
    assert s.excluded_ranges and all(
        "calibration" in (gap.lower_reasons | gap.upper_reasons)
        for gap in s.excluded_ranges
    )


def test_t08b_overlapping_prediction_rows_preserve_both_boundary_reasons(demo, static):
    cap = domain(high=pair(-6).p1_w)
    reference = row(demo, connection=replace(demo.EXPECTED, bias_v=1.2), level1=cap)
    other = row(demo, connection=replace(demo.EXPECTED, bias_v=1.8))
    a = ob.PredictionPlan(reference=reference, target=row(demo), er_db=6, rx=demo.RX)
    b = ob.PredictionPlan(
        reference=other, target=row(demo, level1=cap), er_db=6, rx=demo.RX
    )
    for plans in ((a, b), (b, a)):
        ev = evidence(demo, reference, other, predictions=plans)
        opts = dict(purpose="validation", applicability=ev)
        (w,) = search(demo, static, **opts).intervals
        assert w.upper_reasons == {"calibration", "prediction"}
        assert point(demo, static, -6, **opts).boundary_reasons == w.upper_reasons


def test_t08b_electrical_limit_excludes_ber_trials_and_best_ber(
    demo, static, monkeypatch
):
    ev = evidence(demo)
    amps = static.evaluate(pair(-9)).level1.total_current_a
    ev = replace(ev, ratings=replace(ev.ratings, max_current_a=amps))
    observed = []

    def evaluate(case, rx, *, expected):
        assert case.level1.total_current_a <= amps * (1 + 1.1e-12)
        result = ob.evaluate_receiver(case, rx, expected=expected)
        observed.append(result.ber)
        return result

    monkeypatch.setattr("oma_ber.oma_search.evaluate_receiver", evaluate)
    s = search(demo, static, purpose="design", applicability=ev)
    assert s.status == "completed" and s.best_ber == min(observed)
    assert s.intervals[0].upper_dbm == pytest.approx(-9, abs=1e-8)
    assert s.intervals[0].upper_reasons == {"current_rating"}
