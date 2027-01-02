"""T03b/T11b/T11c: transport observations must stay with their registered runs."""

from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path

import pytest

import oma_ber as ob
import oma_ber.transport_evidence as evidence
import oma_ber.transport_prediction as predictions


@pytest.fixture(scope="module")
def demo():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        yield import_module("examples.21_t12_validation")


@pytest.fixture(scope="module")
def protocol(demo):
    return demo.transport_protocol("A")


@pytest.fixture(scope="module")
def runs(demo):
    tables = {"runs": [], "dc": [], "rf": []}
    result = {}
    for i, (name, truth) in enumerate(demo.fit_demo.demo.devices().items()):
        for j, (bias, load) in enumerate(((1.2, 50), (1.8, 50), (1.5, 50), (1.5, 75))):
            training = j < 2
            pd = replace(
                truth, conditions=replace(truth.conditions, bias_v=bias, load_ohm=load)
            )
            result[name, j] = demo.record_run(
                tables,
                name,
                "calibration" if training else "validation",
                pd,
                demo.POWERS_W if training else demo.VALIDATION_W,
                2100 + i * 100 + (j if training else 8 + j),
            )
    return result


@pytest.fixture(scope="module")
def model(demo, protocol, runs):
    return ob.TransportCalibration(
        protocol=protocol,
        runs=(runs["A", 0], runs["A", 1]),
        initial_pds=tuple(demo.fit_demo.starting_devices()),
    )


def _freeze(demo, model, path):
    plan = demo.ber_plan(model.protocol.device_id)
    pin = ob.write_transport_prediction(path, model, plan)
    return ob.read_transport_prediction(path, pin, model.protocol, plan)


@pytest.fixture(scope="module")
def frozen(demo, model, tmp_path_factory):
    return _freeze(demo, model, tmp_path_factory.mktemp("held") / "prediction.json")


@pytest.fixture
def no_fit(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Reject before converting to TransportSample or optimizing.")

    monkeypatch.setattr(evidence, "TransportSample", unexpected)
    monkeypatch.setattr(evidence, "fit_transport_pd", unexpected)


def test_t11b_calibration_only(demo, runs, model, frozen):
    assert sum(len(r.points) for r in model.runs) == 14
    assert len(model.initial_pds) == len(model.fit.trials) == 3
    assert model.fit.rank == len(model.fit.singular_values) == 4
    assert model.fit.weighted_rms == pytest.approx(0.962517, abs=1e-6)
    assert len(model.residuals) == 14 * 11
    assert (sum(r * r for r in model.residuals) / 154) ** 0.5 == pytest.approx(
        model.fit.weighted_rms
    )
    metrics = demo.validation_metrics(frozen, (runs["A", 2], runs["A", 3]))
    assert metrics["50"]["h_rmse_a_per_w"] == pytest.approx(0.003546, abs=1e-6)
    assert metrics["75"]["h_rmse_a_per_w"] == pytest.approx(0.003771, abs=1e-6)


def test_t11b_75_ohm_holdout_must_not_be_fitted(model, runs, no_fit):
    with pytest.raises(ValueError, match="calibration"):
        replace(model, runs=(*model.runs, runs["A", 3]))
    with pytest.raises(ValueError, match="TransportRun"):
        replace(model, runs=model.runs[0].points)


@pytest.mark.parametrize("other", [("A", 3), ("B", 2)])
def test_t03b_observations_cannot_change_parent(runs, other):
    left, right = runs["A", 2], runs[other]
    with pytest.raises(ValueError, match="parent"):
        replace(left, points=right.points)
    # Swapping only the RF data still changes the original record.
    swapped = replace(left.points[0], responses=right.points[0].responses)
    with pytest.raises(ValueError, match="digest"):
        replace(left, points=(swapped, *left.points[1:]))


def test_t11c_wrong_device_with_its_own_parent(demo, runs, frozen, monkeypatch):
    def unexpected(*args):
        pytest.fail("No validation metric before all runs pass.")

    monkeypatch.setattr(demo, "_metrics", unexpected)
    for other in (runs["B", 3], runs["A", 0], runs["A", 2]):
        with pytest.raises(ValueError, match="validation|condition_id"):
            demo.validation_metrics(frozen, (runs["A", 2], other))


def _rekey(run, **changes):
    """Simulate internally consistent input from the wrong acquisition."""
    parent = replace(run.series, **changes)
    points = tuple(replace(p, parent=parent) for p in run.points)
    return replace(
        run,
        series=parent,
        points=points,
        record_sha256=ob.TransportRun.digest(points, run.correction_id, run.raw_sha256),
    )


@pytest.mark.parametrize(
    "field",
    [
        "protocol_id",
        "dataset_id",
        "run_id",
        "condition_id",
        "replicate_id",
        "group_id",
        "branch_id",
        "calibration_id",
        "raw_id",
        "role",
        "source",
        "device_id",
        "temperature_k",
        "load_ohm",
        "circuit_id",
        "wavelength_m",
        "optical_plane",
    ],
)
def test_t03b_compare_actual_parent_with_independent_plan(model, field, no_fit):
    a, b = model.runs
    acq = a.series.acquisition
    if field in ("device_id", "role", "source"):
        value = dict(device_id="B", role="validation", source="measured")[field]
        wrong = _rekey(a, acquisition=replace(acq, **{field: value}))
    elif hasattr(acq.connection, field):
        value = dict(
            temperature_k=330,
            load_ohm=75,
            circuit_id="21fF",
            wavelength_m=1310e-9,
            optical_plane="TX",
        )[field]
        wrong = _rekey(
            a,
            acquisition=replace(
                acq, connection=replace(acq.connection, **{field: value})
            ),
        )
    else:
        wrong = _rekey(a, **{field: "other"})
    with pytest.raises(ValueError, match="registered|mismatch"):
        replace(model, runs=(wrong, b))


def test_t03b_duplicate_log_and_alias_across_roles(model, runs, no_fit):
    def alias(run, raw_sha256):
        return replace(
            run,
            raw_sha256=raw_sha256,
            record_sha256=ob.TransportRun.digest(
                run.points, run.correction_id, raw_sha256
            ),
        )

    a, b = model.runs
    with pytest.raises(ValueError, match="digest"):
        replace(b, raw_sha256=a.raw_sha256)
    with pytest.raises(ValueError, match="SHA-256"):
        replace(model, runs=(a, alias(b, a.raw_sha256)))
    v, w = runs["A", 2], runs["A", 3]
    for source in (a, v):
        with pytest.raises(ValueError, match="SHA-256"):
            model.check_validation((v, alias(w, source.raw_sha256)))


@pytest.mark.parametrize(
    "change", ["group_id", "raw_id", "holdout_axis", "reference_id"]
)
def test_t03b_split_itself_must_be_disjoint(protocol, change):
    a, b, v, w = protocol.plans
    if change in ("group_id", "raw_id"):
        v = replace(
            v, expected=replace(v.expected, **{change: getattr(a.expected, change)})
        )
    else:
        v = replace(
            v, **{change: "load_ohm" if change == "holdout_axis" else "unknown"}
        )
    with pytest.raises(ValueError, match="group_id|raw_id|load_ohm|reference"):
        replace(protocol, plans=(a, b, v, w))


def test_t03b_one_dc_and_one_rf_per_frequency(model, no_fit):
    a, b = model.runs
    first, second, *rest = a.points
    with pytest.raises(ValueError, match="point_id"):
        replace(a, points=(first, replace(second, point_id=first.point_id), *rest))
    with pytest.raises(ValueError, match="DC power"):
        replace(
            a,
            points=(
                first,
                replace(second, average_power_w=first.average_power_w),
                *rest,
            ),
        )
    with pytest.raises(ValueError, match="frequency"):
        replace(first, responses=first.responses * 2)
    for points in (
        a.points[1:],
        (replace(first, responses=first.responses[1:]), *a.points[1:]),
    ):
        incomplete = replace(
            a,
            points=points,
            record_sha256=ob.TransportRun.digest(points, a.correction_id, a.raw_sha256),
        )
        with pytest.raises(ValueError, match="registered"):
            replace(model, runs=(incomplete, b))


@pytest.mark.parametrize("index", [2, 3])
def test_t11c_bound_scope_and_prediction_keep_device_and_model_distinct(
    demo, model, index
):
    plan = model.protocol.plans[index]
    p = model.provider(plan.expected.condition_id)
    opts = dict(expected=plan.scope.connection, purpose="validation")
    one = ob.receiver_point_dbm(-8, 6, p, demo.RX, **opts)
    s = ob.receiver_oma_intervals_dbm(1e-12, 6, p, demo.RX, -14, 10, **opts)
    assert one.point is not None and s.status == "completed"
    assert one.applicability == s.applicability
    assert s.applicability.model_calibration is model
    assert s.applicability.evidence is model.applicability
    assert (
        model.applicability.model_id == "transport-A"
        and model.protocol.device_id == "A"
    )
    assert s.applicability.calibration_at(-8) == "outside"
    assert s.applicability.prediction_at(-8) and not s.applicability.prediction_at(0)
    assert s.applicability.verification_at(-8) == "untested"
    assert s.applicability.provenance_reasons == {
        "synthetic",
        "verification_unbound",
        "ratings_unconfirmed",
    }
    assert s.required_oma_dbm == pytest.approx(
        (-13.628598 if index == 2 else -13.352559), abs=1e-6
    )
    assert s.intervals[0].upper_dbm == pytest.approx(-1.256276, abs=1e-6)
    assert s.intervals[0].upper_reasons == {"calibration"}
    assert s.design_high_dbm is None
    design = ob.receiver_oma_intervals_dbm(
        1e-12, 6, p, demo.RX, -14, 10, expected=p.connection, purpose="design"
    )
    assert design.design_high_dbm is None and design.status == "no_domain"


def test_t11c_bound_model_cannot_be_relabelled(demo, model):
    p = model.provider(model.protocol.plans[2].expected.condition_id)
    with pytest.raises(ValueError, match="condition_id"):
        model.provider("unplanned")
    with pytest.raises(ValueError, match="temperature_k"):
        hot = replace(p.connection, temperature_k=330)
        ob.receiver_point_dbm(-8, 6, p, demo.RX, expected=hot)
    check = ob.Verification(
        scope=model.applicability.calibration[0],
        quantity="ber",
        er_db=6,
        rx=demo.RX,
        criterion="mock",
        outcome="passed",
        uncertainty=1e-14,
    )
    for change in (
        dict(source="measured"),
        dict(model_id="B"),
        dict(revision="v2"),
        dict(branch_id="other"),
        dict(verification=(check,)),
    ):
        opts = dict(
            expected=p.connection,
            purpose="design",
            applicability=replace(model.applicability, **change),
        )
        with pytest.raises(ValueError, match="override"):
            ob.receiver_point_dbm(-8, 6, p, demo.RX, **opts)
        with pytest.raises(ValueError, match="override"):
            ob.receiver_oma_intervals_dbm(1e-12, 6, p, demo.RX, -14, 10, **opts)
    with pytest.raises(ValueError, match="init=False"):
        replace(model, fit=replace(model.fit, pd=model.initial_pds[0]))


def test_t11b_fixed_circuit_is_bound_and_alternate_fit_is_a_new_revision(demo, model):
    cfg = replace(model.protocol.conditions, total_capacitance_f=21e-15)
    starts = tuple(replace(p, conditions=cfg) for p in model.initial_pds)
    with pytest.raises(ValueError, match="fixed circuit"):
        replace(model, initial_pds=starts)
    # Sensitivity only. Refit the same data with a different fixed assumption.
    alternate = replace(
        model,
        protocol=replace(model.protocol, conditions=cfg, revision="sensitivity-21fF"),
        initial_pds=starts,
    )
    assert alternate.fit.rank == model.fit.rank == 4
    assert alternate.fit.weighted_rms == pytest.approx(1.105241, abs=1e-6)
    assert (
        alternate.fit.pd.screening_v_per_c / model.fit.pd.screening_v_per_c - 1
        == pytest.approx(0.064022, abs=1e-6)
    )
    delta = demo.window(alternate.fit.pd)[0] - demo.window(model.fit.pd)[0]
    assert delta == pytest.approx(-0.00061163, abs=1e-8)


def test_t03b_duplicate_dc_across_different_run_ids(protocol):
    a, b, v, w = protocol.plans
    duplicate = replace(
        b,
        scope=a.scope,
        expected=replace(b.expected, acquisition=a.expected.acquisition),
    )
    with pytest.raises(ValueError, match="bias/power"):
        replace(protocol, plans=(a, duplicate, v, w))


def test_t03b_correction_and_raw_current_are_checked_before_fit(model, no_fit):
    a, b = model.runs
    correction = "wrong-dark-correction"
    altered = replace(
        a,
        correction_id=correction,
        record_sha256=ob.TransportRun.digest(a.points, correction, a.raw_sha256),
    )
    with pytest.raises(ValueError, match="correction"):
        replace(model, runs=(altered, b))
    points = (replace(a.points[0], dark_offset_a=1e-9), *a.points[1:])
    wrong = replace(
        a,
        points=points,
        record_sha256=ob.TransportRun.digest(points, a.correction_id, a.raw_sha256),
    )
    with pytest.raises(ValueError, match="dark offset"):
        replace(model, runs=(wrong, b))


def test_t11c_interpolation_cannot_extend_calibration(protocol):
    a = protocol.plans[0]
    unmeasured = ob.PowerDomain((ob.PowerInterval(1e-5, 2e-3),))
    with pytest.raises(ValueError, match="bounds"):
        replace(a, scope=replace(a.scope, level1=unmeasured))
    with pytest.raises(ValueError, match="frequency"):
        replace(a, frequencies_hz=(5e9,))


def test_t11c_mock_measured_calibration_does_not_establish_verification(demo, model):
    # Construct a complete mock record. The measured label alone must
    # neither supply missing ratings nor certify an independent BER test.
    plans = []
    for plan in model.protocol.plans:
        parent = plan.expected
        actual = replace(parent.acquisition, source="measured")
        plans.append(replace(plan, expected=replace(parent, acquisition=actual)))
    protocol = replace(model.protocol, plans=tuple(plans), source="measured")
    runs = tuple(
        _rekey(r, acquisition=replace(r.series.acquisition, source="measured"))
        for r in model.runs
    )
    mock = replace(model, protocol=protocol, runs=runs)
    condition = plans[2].expected.condition_id

    def predict(fitted, purpose):
        return ob.receiver_oma_intervals_dbm(
            1e-12,
            6,
            fitted.provider(condition),
            demo.RX,
            -14,
            10,
            expected=demo.EXPECTED,
            purpose=purpose,
        )

    blocked = predict(mock, "validation")
    assert blocked.status == "no_domain" and blocked.evaluations == 0
    assert "ratings_unconfirmed" in blocked.applicability.provenance_reasons
    ratings = ob.DeviceRatings(
        connection=demo.EXPECTED,
        basis="mock-r1",
        max_level1_power_w=0.8e-3,
        max_average_power_w=1e-3,
    )
    rated = replace(mock, protocol=replace(protocol, ratings=ratings))
    s = predict(rated, "validation")
    assert s.status == "completed" and s.intervals[0].upper_reasons == {"level1_rating"}
    assert s.applicability.provenance_reasons == {"verification_unbound"}
    assert s.design_high_dbm is None
    design = predict(rated, "design")
    assert design.design_high_dbm is None and design.status == "no_domain"
    calibration = ob.receiver_point_dbm(
        -8,
        6,
        rated.provider(plans[0].expected.condition_id),
        demo.RX,
        expected=plans[0].scope.connection,
    )
    assert calibration.applicability.calibration_at(-8) == "covered"
    assert not calibration.applicability.prediction_at(-8)


@pytest.mark.parametrize("lower,upper", [(-12, None), (None, -13.55), (None, -8)])
def test_t12d_registered_grid_and_independent_edges(
    demo, model, lower, upper, tmp_path
):
    def p1(dbm):
        return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(dbm), 6).p1_w

    a, b, v, w = model.protocol.plans
    limit = ob.PowerInterval(p1(lower) if lower else 0, p1(upper) if upper else None)
    target = replace(v.scope, level1=ob.PowerDomain((limit,)))
    plans = (a, b, replace(v, scope=target), w)
    narrowed = replace(model, protocol=replace(model.protocol, plans=plans))
    prediction = ob.receiver_oma_intervals_dbm(
        demo.TARGET,
        6,
        narrowed.provider(v.expected.condition_id),
        demo.RX,
        -14,
        10,
        expected=demo.EXPECTED,
        purpose="validation",
    )
    (span,) = prediction.intervals
    if lower:
        assert span.lower_dbm == pytest.approx(-12)
        assert span.lower_reasons == {"prediction"}
    else:
        assert span.upper_dbm == pytest.approx(upper)
        assert span.upper_reasons == {"prediction"}
    tables = {"ber": []}
    result = demo.ber_trial(
        tables,
        "A",
        demo.fit_demo.demo.devices()["A"],
        _freeze(demo, narrowed, tmp_path / "prediction.json"),
        2120,
    )
    assert len(tables["ber"]) == 241
    assert result["simulated_brackets"]["low_dbm"] == [-13.7, -13.5]
    if upper == -8:
        assert result["low_error_interval_db"] == pytest.approx(
            [-0.128598, 0.071402], abs=1e-6
        )
    else:
        assert result["low_error_interval_db"] is None
        assert result["in_range_brackets"]["low_dbm"] is None
    assert all(
        r["in_power_range"] == ((lower or -14) <= r["oma_dbm"] <= (upper or -1.256276))
        for r in tables["ber"]
    )


def test_t12c_subgrid_prediction_gap_cannot_support_a_crossing(demo, model, tmp_path):
    # Both adjacent OMA samples are individually in scope. A gap on the
    # failure side of the root is invisible to a grid-only membership check.
    def p1(dbm):
        return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(dbm), 6).p1_w

    a, b, v, w = model.protocol.plans
    axis = ob.PowerDomain(
        (
            ob.PowerInterval(0, p1(-13.68)),
            ob.PowerInterval(p1(-13.65), None),
        )
    )
    plans = (a, b, replace(v, scope=replace(v.scope, level1=axis)), w)
    split = replace(model, protocol=replace(model.protocol, plans=plans))
    frozen = _freeze(demo, split, tmp_path / "split.json")
    assert len(frozen.ber["intervals"]) == 1
    gap = frozen.ber["excluded_ranges"][0]
    assert (gap["lower_dbm"], gap["upper_dbm"]) == pytest.approx((-13.68, -13.65))
    result = demo.ber_trial(
        {"ber": []}, "A", demo.fit_demo.demo.devices()["A"], frozen, 2120
    )
    assert result["simulated_brackets"]["low_dbm"] == [-13.7, -13.5]
    assert result["low_error_interval_db"] is None
    assert result["in_range_brackets"]["low_dbm"] is None
    assert result["comparison_gaps"] == {"low": "bracket_crosses_gap"}


def test_t11c_validation_does_not_predict_again(demo, frozen, runs, monkeypatch):
    def unexpected(*args):
        pytest.fail("DC/RF must be frozen before opening validation runs")

    monkeypatch.setattr(ob, "operating_point", unexpected)
    metrics = demo.validation_metrics(frozen, (runs["A", 2], runs["A", 3]))
    assert metrics["50"]["h_rmse_a_per_w"] == pytest.approx(0.003546, abs=1e-6)


def test_t12a_prediction_read_without_fit_or_solver(
    demo, model, tmp_path, monkeypatch, no_fit
):
    path = tmp_path / "prediction.json"
    plan = demo.ber_plan("A")
    pin = ob.write_transport_prediction(path, model, plan)

    def unexpected(*args, **kwargs):
        pytest.fail("Reading must not recompute predictions")

    with pytest.raises(FileExistsError):
        ob.write_transport_prediction(path, model, plan)
    for method in (
        "operating_point",
        "small_signal_response_a_per_w",
        "receiver_point_dbm",
        "receiver_oma_intervals_dbm",
    ):
        monkeypatch.setattr(predictions, method, unexpected)
    prediction = ob.read_transport_prediction(path, pin, model.protocol, plan)
    assert prediction.sha256 == pin
    detached = prediction.ber
    detached["grid_ber"].clear()
    assert len(prediction.ber["grid_ber"]) == 241
    with pytest.raises(ValueError, match="protocol"):
        ob.read_transport_prediction(
            path, pin, replace(model.protocol, revision="new"), plan
        )
    with pytest.raises(ValueError, match="plan"):
        ob.read_transport_prediction(
            path, pin, model.protocol, replace(plan, criterion_revision="new")
        )
    path.write_bytes(path.read_bytes().replace(b"transport-A", b"transport-B"))
    with pytest.raises(ValueError, match="SHA-256"):
        ob.read_transport_prediction(path, pin, model.protocol, plan)


def _observation(frozen, counts, raw=None, *, parent=None, er_db=6.0, rx=None):
    parent = parent or frozen.plan.series
    rx = rx or frozen.protocol.rx
    if raw is None:
        raw = sha256(repr(counts).encode()).hexdigest()
    return ob.BERObservation(
        series=parent,
        er_db=er_db,
        rx=rx,
        counts=counts,
        prediction_sha256=frozen.sha256,
        raw_sha256=raw,
        record_sha256=ob.BERObservation.digest(
            parent, frozen.sha256, counts, raw, er_db=er_db, rx=rx
        ),
    )


@pytest.fixture(scope="module")
def measured(demo, runs, tmp_path_factory):
    # Exercise the measured-data contract with a mock only. Add actual training
    # points at 4 mW so both BER crossings of B fall inside the optical support.
    truth = demo.fit_demo.demo.devices()["B"]
    protocol = demo.transport_protocol("B")
    powers = (*demo.POWERS_W, 4e-3)
    support = ob.PowerDomain((ob.PowerInterval(1e-5, 4e-3),), knots_w=powers)
    tables = {"runs": [], "dc": [], "rf": []}
    training, plans = [], []
    for i, plan in enumerate(protocol.plans[:3]):
        parent = plan.expected
        actual = replace(parent.acquisition, source="measured")
        plan = replace(plan, expected=replace(parent, acquisition=actual))
        if i < 2:
            scope = replace(plan.scope, level0=support, level1=support, average=support)
            plan = replace(plan, scope=scope, powers_w=powers)
            pd = replace(
                truth,
                conditions=replace(truth.conditions, bias_v=actual.connection.bias_v),
            )
            run = demo.record_run(tables, "B", "calibration", pd, powers, 2200 + i)
            training.append(_rekey(run, acquisition=actual))
        plans.append(plan)
    ratings = ob.DeviceRatings(
        connection=demo.EXPECTED,
        basis="mock-rating-v1",
        max_level1_power_w=4e-3,
        max_average_power_w=4e-3,
    )
    protocol = replace(protocol, source="measured", plans=tuple(plans), ratings=ratings)
    model = ob.TransportCalibration(
        protocol=protocol,
        runs=tuple(training),
        initial_pds=tuple(demo.fit_demo.starting_devices()),
    )
    plan = demo.ber_plan("B")
    plan = replace(
        plan,
        series=replace(plan.series, acquisition=actual),
        criterion_revision="mock-v1",
        tolerance_db=(0.25, 0.25, 0.5),
        uncertainty_db=(0.01, 0.01, 0.02),
        grid_dbm=tuple(x for x in demo.GRID_DBM if x <= 4.6),
    )
    path = tmp_path_factory.mktemp("mock") / "prediction.json"
    pin = ob.write_transport_prediction(path, model, plan)
    frozen = ob.read_transport_prediction(path, pin, protocol, plan)
    held = (_rekey(runs["B", 2], acquisition=actual),)
    sweep = ob.receiver_sweep_oma(
        plan.grid_dbm,
        6,
        ob.TransportPDProvider(truth, demo.EXPECTED),
        demo.RX,
        expected=demo.EXPECTED,
    )
    counts = tuple(
        (pt.oma_dbm, demo.BITS, round(pt.result.ber * demo.BITS)) for pt in sweep
    )
    return dict(
        model_calibration=model,
        condition_id=plan.series.condition_id,
        prediction=frozen,
        validation_runs=held,
        observation=_observation(frozen, counts),
        approval_revision="mock-transfer-v2",
    )


def test_t11c_verified_mock_only(demo, measured):
    frozen = measured["prediction"]
    comparison = frozen.compare_ber(measured["observation"])
    assert set(comparison["decisions"].values()) == {"inside"}
    p = ob.VerifiedTransportProvider(**measured)
    opts = dict(expected=demo.EXPECTED, purpose="design")

    def search(provider, target=demo.TARGET, er=6, rx=demo.RX):
        return ob.receiver_oma_intervals_dbm(target, er, provider, rx, -14, 10, **opts)

    assert search(p.model_calibration.provider(p.condition_id)).design_high_dbm is None
    result = search(p)
    assert result.status == "completed"
    assert result.applicability.evidence.model_id == "transport-B"
    assert frozen.protocol.device_id == "B"
    assert result.applicability.provenance_reasons == set()
    assert result.design_high_dbm == pytest.approx(
        frozen.ber["intervals"][0]["upper_dbm"], abs=1e-7
    )
    point = ob.receiver_point_dbm(-8, 6, p, demo.RX, **opts)
    assert point.point is not None and not point.applicability.provenance_reasons
    assert point.applicability.verification_at(-8) == "passed"
    for other in (
        search(p, target=1e-10),
        search(p, er=5),
        search(p, rx=replace(demo.RX, rin_db_per_hz=-145)),
    ):
        assert other.design_high_dbm is None
        assert "verification_unbound" in other.applicability.provenance_reasons
    assert (
        ob.receiver_oma_intervals_dbm(
            demo.TARGET, 6, p, demo.RX, -14, 3, **opts
        ).design_high_dbm
        is None
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("branch_id", "other-branch"),
        ("calibration_id", "old"),
        ("condition_id", "other"),
        ("group_id", "B-1.2V"),
        ("replicate_id", "2"),
        ("raw_id", "other"),
        ("run_id", "B-1.5V-50ohm"),
        ("dataset_id", "other"),
    ],
)
def test_t11c_ber_parent_must_match_before_comparison(measured, key, value):
    f = measured["prediction"]
    parent = replace(f.plan.series, **{key: value})
    wrong = _observation(f, measured["observation"].counts, parent=parent)
    with pytest.raises(ValueError, match="parent"):
        ob.VerifiedTransportProvider(**(measured | dict(observation=wrong)))


@pytest.mark.parametrize(
    "change",
    [
        "role",
        "device",
        "source",
        "er",
        "rx",
        "missing",
        "bits",
        "alias_train",
        "alias_held",
        "no_crossing",
        "bad_crossing",
    ],
)
def test_t11c_ber_cannot_be_relabelled_or_substituted(measured, change):
    f = measured["prediction"]
    parent = f.plan.series
    counts = measured["observation"].counts

    def verify():
        kwargs = {}
        rows = counts
        if change in ("role", "device", "source"):
            data = {
                "role": dict(role="calibration"),
                "device": dict(device_id="A"),
                "source": dict(source="synthetic"),
            }
            kwargs["parent"] = replace(
                parent, acquisition=replace(parent.acquisition, **data[change])
            )
        elif change == "er":
            kwargs["er_db"] = 7
        elif change == "rx":
            kwargs["rx"] = replace(f.protocol.rx, rin_db_per_hz=-140)
        elif change == "missing":
            rows = counts[1:]
        elif change == "bits":
            rows = tuple((x, n + 1, k) for x, n, k in counts)
        elif change == "alias_train":
            kwargs["raw"] = measured["model_calibration"].runs[0].raw_sha256
        elif change == "alias_held":
            kwargs["raw"] = measured["validation_runs"][0].raw_sha256
        elif change == "no_crossing":
            rows = tuple((x, n, 0) for x, n, k in counts)
        elif change == "bad_crossing":
            rows = tuple((x, n, n if x >= 2 else k) for x, n, k in counts)
        record = _observation(f, rows, **kwargs)
        return ob.VerifiedTransportProvider(**(measured | dict(observation=record)))

    with pytest.raises(ValueError):
        verify()


def test_t11c_reject_model_condition_and_approval_swaps(measured, runs):
    p = ob.VerifiedTransportProvider(**measured)
    model = p.model_calibration
    protocol = model.protocol
    changed = replace(model, initial_pds=model.initial_pds[:1])
    assert changed.fit.pd != model.fit.pd or changed.fit.trials != model.fit.trials
    for kw in (
        dict(model_calibration=changed),
        dict(
            model_calibration=replace(
                model, protocol=replace(protocol, revision="other")
            )
        ),
        dict(
            model_calibration=replace(
                model, protocol=replace(protocol, model_id="other")
            )
        ),
        dict(
            model_calibration=replace(model, protocol=replace(protocol, ratings=None))
        ),
        dict(condition_id=protocol.plans[0].expected.condition_id),
        dict(validation_runs=()),
        dict(validation_runs=(runs["A", 2],)),
        dict(approval_revision=protocol.revision),
    ):
        with pytest.raises(ValueError):
            replace(p, **kw)
    with pytest.raises(ValueError, match="digest"):
        replace(p.observation, counts=p.observation.counts[:-1])
    with pytest.raises(ValueError, match="init=False"):
        replace(p, _approved=model.applicability)


def test_t11c_reject_borrowed_verification_and_manual_copy(demo, measured):
    p = ob.VerifiedTransportProvider(**measured)

    class Other:
        connection = p.connection
        model_calibration = p.model_calibration
        design_verification = p.design_verification
        evaluate = p.evaluate
        range_for_er = p.range_for_er

    opts = dict(expected=p.connection, purpose="design")
    wrong = ob.receiver_oma_intervals_dbm(
        demo.TARGET, 6, Other(), demo.RX, -14, 10, **opts
    )
    assert wrong.design_high_dbm is None
    assert "verification_unbound" in wrong.applicability.provenance_reasons
    bare = ob.TransportPDProvider(p.pd, p.connection)
    manual = ob.receiver_oma_intervals_dbm(
        demo.TARGET,
        6,
        bare,
        demo.RX,
        -14,
        10,
        applicability=p.design_verification.evidence,
        **opts,
    )
    assert manual.design_high_dbm is None
    assert "evidence_unbound" in manual.applicability.provenance_reasons


@pytest.mark.parametrize("lower,upper", [(-12, None), (None, 4.05), (None, 3.0)])
def test_t12d_independent_high_and_width(measured, lower, upper, tmp_path):
    model = measured["model_calibration"]
    plan = measured["prediction"].plan
    a, b, v = model.protocol.plans

    def avg(x):
        return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(x), 6).pavg_w

    bound = ob.PowerInterval(avg(lower) if lower else 0, avg(upper) if upper else None)
    v = replace(v, scope=replace(v.scope, average=ob.PowerDomain((bound,))))
    protocol = replace(model.protocol, plans=(a, b, v))
    path = tmp_path / "window.json"
    pin = ob.write_transport_prediction(path, replace(model, protocol=protocol), plan)
    f = ob.read_transport_prediction(path, pin, protocol, plan)
    comparison = f.compare_ber(_observation(f, measured["observation"].counts))
    assert (comparison["low_error_interval_db"] is None) == (lower is not None)
    assert (comparison["high_error_interval_db"] is None) == (upper is not None)
    assert comparison["width_error_interval_db"] is None
    assert comparison["decisions"]["width"] == "pending"


def test_t12b_measured_without_criteria_stays_pending(measured, tmp_path):
    model = measured["model_calibration"]
    plan = replace(measured["prediction"].plan, tolerance_db=None, uncertainty_db=None)
    path = tmp_path / "pending.json"
    pin = ob.write_transport_prediction(path, model, plan)
    f = ob.read_transport_prediction(path, pin, model.protocol, plan)
    observation = _observation(f, measured["observation"].counts)
    assert set(f.compare_ber(observation)["decisions"].values()) == {"pending"}
    with pytest.raises(ValueError, match="did not pass"):
        ob.VerifiedTransportProvider(
            **(measured | dict(prediction=f, observation=observation))
        )
    with pytest.raises(ValueError, match="prediction"):
        f.compare_ber(measured["observation"])


@pytest.mark.parametrize(
    "change",
    [
        dict(alpha=1),
        dict(bits=True),
        dict(grid_dbm=(-14, -13)),
        dict(target_ber=1e-312),
        dict(tolerance_db=(1, 1, 1)),
        dict(tolerance_db=(1, 1, 1), uncertainty_db=(1, -1, 1)),
        dict(tolerance_db=(1, float("inf"), 1), uncertainty_db=(0, 0, 0)),
    ],
)
def test_t12a_invalid_registration(demo, change):
    with pytest.raises(ValueError):
        replace(demo.ber_plan("A"), **change)


def test_t12b_recalibration_needs_new_revision_and_unused_holdout(measured, tmp_path):
    f = measured["prediction"]
    history = f.opened_history(measured["validation_runs"], measured["observation"])
    model = measured["model_calibration"]
    path = tmp_path / "refit.json"
    with pytest.raises(ValueError, match="revision"):
        ob.write_transport_prediction(path, model, f.plan, previous=history)
    revised = replace(f.protocol, revision="refit-v2")
    plan = replace(f.plan, prediction_id="refit-v2")
    with pytest.raises(ValueError, match="unused"):
        ob.write_transport_prediction(
            path, replace(model, protocol=revised), plan, previous=history
        )
    assert not path.exists()

    def fresh(s):
        return replace(
            s, group_id="new", run_id=s.run_id + "-2", raw_id=s.raw_id + "-2"
        )

    a, b, v = revised.plans
    revised = replace(revised, plans=(a, b, replace(v, expected=fresh(v.expected))))
    plan = replace(plan, series=fresh(plan.series))
    pin = ob.write_transport_prediction(
        path, replace(model, protocol=revised), plan, previous=history
    )
    new = ob.read_transport_prediction(path, pin, revised, plan)
    with pytest.raises(ValueError, match="raw SHA-256"):
        new.compare_ber(_observation(new, measured["observation"].counts))
    (held,) = measured["validation_runs"]
    s = fresh(held.series)
    alias = _rekey(held, group_id=s.group_id, run_id=s.run_id, raw_id=s.raw_id)
    with pytest.raises(ValueError, match="raw SHA-256"):
        new.check_validation((alias,))


def test_t12d_uncertain_interior_keeps_edges_but_holds_width(measured):
    prediction = measured["prediction"]
    rows = tuple(
        (x, n, 100 if x == -8 else k) for x, n, k in measured["observation"].counts
    )
    observation = _observation(prediction, rows)
    result = prediction.compare_ber(observation)
    assert result["low_error_interval_db"] is not None
    assert result["high_error_interval_db"] is not None
    assert result["width_error_interval_db"] is None
    assert result["decisions"] == {
        "low": "inside",
        "high": "inside",
        "width": "pending",
    }
    with pytest.raises(ValueError):
        ob.VerifiedTransportProvider(**(measured | dict(observation=observation)))


def test_t12d_frozen_domain_respects_current_rating(demo, measured, tmp_path):
    model = measured["model_calibration"]
    plan = measured["prediction"].plan
    ratings = replace(model.protocol.ratings, max_current_a=100e-6)
    protocol = replace(model.protocol, ratings=ratings)
    rated = replace(model, protocol=protocol)
    path = tmp_path / "limited.json"
    pin = ob.write_transport_prediction(path, rated, plan)
    frozen = ob.read_transport_prediction(path, pin, protocol, plan)
    observation = _observation(frozen, measured["observation"].counts)
    result = frozen.compare_ber(observation)
    assert result["low_error_interval_db"] is not None
    assert result["high_error_interval_db"] is None
    assert frozen.ber["intervals"][0]["upper_reasons"] == ["current_rating"]
    assert not result["rows"][-1]["in_power_range"]
    dc = frozen.check_validation(measured["validation_runs"])[plan.series.condition_id]
    assert 0 < len(dc) < len(demo.VALIDATION_W)
    assert max(row["photocurrent_a"] for row in dc) <= ratings.max_current_a


@pytest.mark.parametrize("shift", [False, True])
def test_t12c_hold_only_high_if_prediction_gap_separates_evidence(
    measured, tmp_path, shift
):
    model = measured["model_calibration"]
    plan = measured["prediction"].plan
    a, b, v = model.protocol.plans

    def avg(x):
        return ob.nrz_levels_from_oma_er(ob.dbm_to_watt(x), 6).pavg_w

    axis = ob.PowerDomain(
        (
            ob.PowerInterval(0, avg(4.065)),
            ob.PowerInterval(avg(4.085), None),
        )
    )
    v = replace(v, scope=replace(v.scope, average=axis))
    protocol = replace(model.protocol, plans=(a, b, v))
    path = tmp_path / "split-high.json"
    pin = ob.write_transport_prediction(path, replace(model, protocol=protocol), plan)
    f = ob.read_transport_prediction(path, pin, protocol, plan)
    assert len(f.ber["intervals"]) == 1
    counts = measured["observation"].counts
    if shift:
        # The observed bracket itself is continuous but the predicted root
        # belongs to a different connected component.
        counts = tuple((x, n, 0 if 4 <= x <= 4.2 else k) for x, n, k in counts)
    result = f.compare_ber(_observation(f, counts))
    assert result["in_range_brackets"]["high_dbm"] == ([4.2, 4.3] if shift else None)
    assert result["low_error_interval_db"] is not None
    assert result["high_error_interval_db"] is result["width_error_interval_db"] is None
    assert result["comparison_gaps"] == {
        "high": "prediction_across_gap" if shift else "bracket_crosses_gap"
    }
    assert result["decisions"] == dict(low="inside", high="pending", width="pending")


def test_t12c_incomplete_log_never_approves_frozen_prediction(measured):
    f = measured["prediction"]
    counts = tuple(c for c in measured["observation"].counts if c[0] != -8)
    observation = _observation(f, counts)
    with pytest.raises(ValueError, match="sweep"):
        f.compare_ber(observation)
    with pytest.raises(ValueError, match="sweep"):
        ob.VerifiedTransportProvider(**(measured | dict(observation=observation)))


@pytest.mark.parametrize("kind", ["excluded_ranges", "unresolved_ranges"])
@pytest.mark.parametrize("closed", [True, False])
def test_t12c_touching_frozen_gap_respects_endpoint_inclusion(kind, closed):
    ber = dict(excluded_ranges=[], unresolved_ranges=[])
    ber[kind] = [
        dict(lower_dbm=1.0, upper_dbm=1.05, lower_closed=closed, upper_closed=closed)
    ]
    assert predictions._crosses_gap(ber, 0.9, 1.0) == closed
    assert predictions._crosses_gap(ber, 1.05, 1.1) == closed
    assert predictions._crosses_gap(ber, 0.9, 1.1)
    assert not predictions._crosses_gap(ber, 1.06, 1.2)
