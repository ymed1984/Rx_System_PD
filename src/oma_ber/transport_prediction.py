"""Freeze transport predictions before opening independent DC, RF and BER runs."""

from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from oma_ber._ber_validation import brackets, compare_interval, counted_ber
from oma_ber._oma_solver import _validate_target_ber
from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.applicability import PDApplicability, Verification, _BoundVerification
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.oma_search import receiver_oma_intervals_dbm
from oma_ber.pd_range import PowerDomain, PowerInterval
from oma_ber.pd_types import NRZDomainError, _require_label
from oma_ber.receiver import Receiver
from oma_ber.receiver_sweep import receiver_point_dbm
from oma_ber.transport import operating_point
from oma_ber.transport_evidence import (
    CalibratedTransportProvider,
    TransportCalibration,
    TransportProtocol,
    TransportRun,
    TransportSeries,
    _unique,
)
from oma_ber.transport_rf import small_signal_response_a_per_w
from oma_ber.units import dbm_to_watt

_SCHEMA = "transport-prediction-v1"
_RULE = "binomial-bonferroni-single-valley-0.1dB-v1"
_Triple = tuple[float, float, float]


def _encode(value):
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, frozenset):
        return sorted(value)
    raise TypeError("Unsupported prediction value.")


def _json(data) -> bytes:
    return json.dumps(
        data, sort_keys=True, allow_nan=False, default=_encode, separators=(",", ":")
    ).encode()


@dataclass(frozen=True, kw_only=True)
class BERPlan:
    """Registered single-valley sweep at 0.1 dB steps and fixed bits per point.

    Tolerance and additional expanded uncertainty [dB] are ordered L, H, W.
    Omit both for descriptive comparisons without a design decision.
    """

    prediction_id: str
    series: TransportSeries
    criterion_revision: str
    target_ber: float
    grid_dbm: tuple[float, ...]
    bits: int
    alpha: float
    tolerance_db: _Triple | None = None
    uncertainty_db: _Triple | None = None

    def __post_init__(self) -> None:
        _require_label(self.prediction_id, "prediction_id")
        _require_label(self.criterion_revision, "criterion_revision")
        if (
            not isinstance(self.series, TransportSeries)
            or self.series.acquisition.role != "validation"
        ):
            raise ValueError("Register an independent validation series for BER.")
        _validate_target_ber(self.target_ber)
        require_scalar(self.alpha, "alpha")
        if not 0 < self.alpha < 1 or type(self.bits) is not int or self.bits <= 0:
            raise ValueError("Require positive bits and 0 < alpha < 1.")
        x = self.grid_dbm
        if not isinstance(x, tuple) or len(x) < 2:
            raise ValueError("Register the BER sweep [dBm].")
        for v in x:
            require_scalar(v, "OMA [dBm]")
        if any(abs(b - a - 0.1) > 1e-10 for a, b in zip(x, x[1:])):
            raise ValueError("Require an increasing 0.1 dB grid.")
        if self.tolerance_db is None and self.uncertainty_db is None:
            return
        for values, validate in (
            (self.tolerance_db, require_positive),
            (self.uncertainty_db, require_non_negative),
        ):
            if not isinstance(values, tuple) or len(values) != 3:
                raise ValueError("Supply L, H, W tolerances and uncertainties [dB].")
            for value in values:
                validate(value, "BER window criterion [dB]")

    def _check(self, protocol: TransportProtocol) -> None:
        # The BER log has its own identity at the registered holdout condition.
        s = self.series
        targets = [
            p.expected
            for p in protocol.plans
            if p.expected.acquisition == s.acquisition
        ]
        if (
            len(targets) != 1
            or replace(targets[0], run_id=s.run_id, raw_id=s.raw_id) != s
        ):
            raise ValueError("BER parent differs from registered validation condition.")
        for p in protocol.plans:
            t = p.expected
            if t.raw_id == s.raw_id or (t.dataset_id, t.run_id) == (
                s.dataset_id,
                s.run_id,
            ):
                raise ValueError("BER and DC/RF logs must have independent IDs.")


@dataclass(frozen=True, kw_only=True)
class BERObservation:
    """Parent-linked OMA [dBm], bit and error counts for one fixed prediction."""

    series: TransportSeries
    er_db: float
    rx: Receiver
    prediction_sha256: str
    counts: tuple[tuple[float, int, int], ...]
    raw_sha256: str
    record_sha256: str

    @staticmethod
    def digest(
        series: TransportSeries,
        prediction_sha256: str,
        counts: tuple[tuple[float, int, int], ...],
        raw_sha256: str,
        *,
        er_db: float,
        rx: Receiver,
    ) -> str:
        """Bind OMA [dBm] and counts to the log, parent and frozen prediction."""
        return sha256(
            _json(
                [
                    asdict(series),
                    er_db,
                    asdict(rx),
                    prediction_sha256,
                    counts,
                    raw_sha256,
                ]
            )
        ).hexdigest()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.series, TransportSeries)
            or self.series.acquisition.role != "validation"
        ):
            raise ValueError("Require a BER validation parent.")
        nrz_levels_from_oma_er(1.0, self.er_db)
        if not isinstance(self.rx, Receiver):
            raise ValueError("Require the observed receiver settings.")
        for value in (self.prediction_sha256, self.raw_sha256):
            _require_label(value, "SHA-256")
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("Require lowercase SHA-256 digests.")
        if not isinstance(self.counts, tuple) or not self.counts:
            raise ValueError("Require a complete tuple of BER counts.")
        for row in self.counts:
            if not isinstance(row, tuple) or len(row) != 3:
                raise ValueError("Require OMA [dBm], bits and errors.")
            x, n, k = row
            require_scalar(x, "OMA [dBm]")
            if type(n) is not int or type(k) is not int or not (0 <= k <= n and n > 0):
                raise ValueError("Invalid bit or error count.")
        if self.record_sha256 != self.digest(
            self.series,
            self.prediction_sha256,
            self.counts,
            self.raw_sha256,
            er_db=self.er_db,
            rx=self.rx,
        ):
            raise ValueError("BER record digest mismatch.")


def _terminal_predictions(model: TransportCalibration) -> dict:
    protocol = model.protocol
    conditions = {}
    for plan in protocol.plans:
        if plan.reference_id is None:
            continue
        ref = next(
            p for p in protocol.plans if p.expected.condition_id == plan.reference_id
        )
        key = plan.expected.condition_id
        provider = model.provider(key)
        rows = []
        for w in plan.powers_w:
            if not (
                ref.scope.average._contains_w(w) and plan.scope.average._contains_w(w)
            ):
                continue
            ratings = protocol.ratings
            if ratings is None:
                if protocol.source == "measured":
                    continue
            elif ratings.connection != provider.connection or any(
                limit is not None and w > limit
                for limit in (
                    ratings.max_average_power_w,
                    ratings.max_level1_power_w,
                    ratings.max_peak_power_w,
                )
            ):
                continue
            op = operating_point(w, provider.pd)
            if ratings is not None and (
                (
                    ratings.max_current_a is not None
                    and op.total_current_a > ratings.max_current_a
                )
                or (
                    ratings.min_junction_bias_v is not None
                    and op.junction_bias_v < ratings.min_junction_bias_v
                )
                or (
                    ratings.max_junction_bias_v is not None
                    and op.junction_bias_v > ratings.max_junction_bias_v
                )
            ):
                continue
            rows.append(
                dict(
                    average_power_w=w,
                    photocurrent_a=op.photocurrent_a,
                    rf=[
                        (f, small_signal_response_a_per_w(f, op, provider.pd))
                        for f in plan.frequencies_hz
                        if f in ref.frequencies_hz
                    ],
                )
            )
        conditions[key] = rows
    return conditions


def _ber_prediction(model: TransportCalibration, plan: BERPlan) -> dict:
    p = model.provider(plan.series.condition_id)
    protocol = model.protocol
    args = (protocol.er_db, p, protocol.rx)
    grid = plan.grid_dbm
    s = receiver_oma_intervals_dbm(
        plan.target_ber,
        *args,
        grid[0],
        grid[-1],
        expected=p.connection,
        purpose="validation",
    )
    # Failure-side points are needed to bracket crossings. Test the joint
    # domain, including electrical limits, independently of BER success.
    values = []
    for x in grid:
        try:
            check = receiver_point_dbm(
                x, *args, expected=p.connection, purpose="validation"
            )
        except NRZDomainError:
            values.append(None)
        else:
            values.append(None if check.point is None else check.point.result.ber)
    return dict(
        status=s.status,
        max_step_db=s.max_step_db,
        max_evaluations=s.max_evaluations,
        intervals=[asdict(w) for w in s.intervals],
        excluded_ranges=[asdict(w) for w in s.excluded_ranges],
        unresolved_ranges=[asdict(w) for w in s.unresolved_ranges],
        failures=[asdict(f) for f in s.failures],
        provenance_reasons=s.applicability.provenance_reasons,
        design_high_dbm=s.design_high_dbm,
        grid_ber=values,
    )


@dataclass(frozen=True, kw_only=True)
class OpenedValidation:
    """Cumulative identities of opened validation data, without observed values."""

    revisions: frozenset[str] = frozenset()
    prediction_ids: frozenset[str] = frozenset()
    prediction_hashes: frozenset[str] = frozenset()
    groups: frozenset[str] = frozenset()
    runs: frozenset[tuple[str, str]] = frozenset()
    raw_ids: frozenset[str] = frozenset()
    raw_hashes: frozenset[str] = frozenset()

    def _check(self, model: TransportCalibration, plan: BERPlan) -> None:
        if (
            model.protocol.revision in self.revisions
            or plan.prediction_id in self.prediction_ids
        ):
            raise ValueError("Recalibration requires a new revision and prediction ID.")
        for s in (plan.series, *(p.expected for p in model.protocol.plans)):
            if (
                s.group_id in self.groups
                or s.raw_id in self.raw_ids
                or (s.dataset_id, s.run_id) in self.runs
            ):
                raise ValueError("Require unused validation groups and logs.")
        _unique([*self.raw_hashes, *(r.raw_sha256 for r in model.runs)], "raw SHA-256")


def write_transport_prediction(
    path: Path,
    model: TransportCalibration,
    plan: BERPlan,
    *,
    previous: OpenedValidation = OpenedValidation(),
) -> str:
    """Write a new JSON file from calibration and registered inputs only.

    Retain the returned SHA-256 separately before opening validation data.
    Pass the opened history when recalibrating. Optical inputs are in W
    or dBm, terminal predictions in A and A/W.
    """
    if not isinstance(model, TransportCalibration) or not isinstance(plan, BERPlan):
        raise ValueError("Require a transport calibration and BER plan.")
    plan._check(model.protocol)
    if not isinstance(previous, OpenedValidation):
        raise ValueError("Require the opened validation history.")
    previous._check(model, plan)
    data = dict(
        previous=asdict(previous),
        schema=_SCHEMA,
        rule=_RULE,
        calibration=asdict(model),
        plan=asdict(plan),
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
        dc_rf=_terminal_predictions(model),
        ber=_ber_prediction(model, plan),
        frozen_utc=datetime.now(UTC).isoformat(),
    )
    content = _json(data)
    with path.open("xb") as stream:
        stream.write(content)
    return sha256(content).hexdigest()


@dataclass(frozen=True, kw_only=True)
class FrozenTransportPrediction:
    """Pinned bytes and the independent plan used to interpret the prediction."""

    content: bytes = field(repr=False)
    sha256: str
    protocol: TransportProtocol
    plan: BERPlan

    def __post_init__(self) -> None:
        if (
            not isinstance(self.content, bytes)
            or sha256(self.content).hexdigest() != self.sha256
        ):
            raise ValueError("Frozen prediction SHA-256 mismatch.")
        if not isinstance(self.protocol, TransportProtocol) or not isinstance(
            self.plan, BERPlan
        ):
            raise ValueError("Require the registered protocol and plan.")
        self.plan._check(self.protocol)
        try:
            data = json.loads(self.content)
            if data["schema"] != _SCHEMA or data["rule"] != _RULE:
                raise ValueError("Unknown prediction schema or comparison rule.")
            if datetime.fromisoformat(data["frozen_utc"]).tzinfo != UTC:
                raise ValueError("Prediction requires a UTC timestamp.")
            if _json(data["calibration"]["protocol"]) != _json(asdict(self.protocol)):
                raise ValueError("Frozen model or protocol mismatch.")
            if _json(data["plan"]) != _json(asdict(self.plan)):
                raise ValueError("Frozen prediction plan mismatch.")
            if len(data["ber"]["grid_ber"]) != len(self.plan.grid_dbm):
                raise ValueError("Incomplete BER grid.")
        except (TypeError, KeyError) as exc:
            raise ValueError("Incomplete prediction record.") from exc

    @property
    def ber(self) -> dict:
        """Return a detached copy of the constrained prediction [dBm] and grid BER."""
        return json.loads(self.content)["ber"]

    def _reserved_logs(self) -> list[str]:
        data = json.loads(self.content)
        return data["previous"]["raw_hashes"] + [
            r["raw_sha256"] for r in data["calibration"]["runs"]
        ]

    def opened_history(
        self, runs: tuple[TransportRun, ...], observation: BERObservation
    ) -> OpenedValidation:
        """Reserve opened IDs and log hashes for the next revision even on a failed test."""
        self.check_validation(runs)
        self.compare_ber(observation)
        logs = [*runs, observation]
        _unique([r.raw_sha256 for r in logs], "raw SHA-256")
        prior = json.loads(self.content)["previous"]
        return OpenedValidation(
            revisions=frozenset((*prior["revisions"], self.protocol.revision)),
            prediction_ids=frozenset(
                (*prior["prediction_ids"], self.plan.prediction_id)
            ),
            prediction_hashes=frozenset((*prior["prediction_hashes"], self.sha256)),
            groups=frozenset(prior["groups"]).union(r.series.group_id for r in logs),
            runs=frozenset(map(tuple, prior["runs"])).union(
                (r.series.dataset_id, r.series.run_id) for r in logs
            ),
            raw_ids=frozenset(prior["raw_ids"]).union(r.series.raw_id for r in logs),
            raw_hashes=frozenset(prior["raw_hashes"]).union(r.raw_sha256 for r in logs),
        )

    def check_validation(self, runs: tuple[TransportRun, ...]) -> dict:
        """Check all registered runs before returning saved DC [A] and RF [A/W]."""
        self.protocol._check_runs(runs, "validation")
        _unique(self._reserved_logs() + [r.raw_sha256 for r in runs], "raw SHA-256")
        return json.loads(self.content)["dc_rf"]

    def compare_ber(self, observation: BERObservation) -> dict:
        """Compare counted BER with pinned L, H [dBm] and width [dB] independently."""
        plan = self.plan
        if (
            not isinstance(observation, BERObservation)
            or observation.series != plan.series
            or observation.er_db != self.protocol.er_db
            or observation.rx != self.protocol.rx
            or observation.prediction_sha256 != self.sha256
        ):
            raise ValueError("Wrong BER parent, ER/RX settings or frozen prediction.")
        _unique(self._reserved_logs() + [observation.raw_sha256], "raw SHA-256")
        if tuple((x, n) for x, n, k in observation.counts) != tuple(
            (x, plan.bits) for x in plan.grid_dbm
        ):
            raise ValueError("BER sweep differs from registered OMA [dBm] or bits.")
        ber = self.ber
        rows = []
        for (x, n, k), predicted in zip(
            observation.counts, ber["grid_ber"], strict=True
        ):
            rows.append(
                dict(
                    oma_dbm=x,
                    bits=n,
                    errors=k,
                    **counted_ber(
                        k,
                        n,
                        len(plan.grid_dbm),
                        alpha=plan.alpha,
                        target_ber=plan.target_ber,
                    ),
                    in_power_range=predicted is not None,
                )
            )
        selected = [r for r in rows if r["in_power_range"]]
        bounds, errors, gaps = _window_comparison(ber, selected)
        outcomes = ["pending"] * 3
        if plan.tolerance_db is not None:
            for i, error in enumerate(errors):
                if error is not None:
                    outcomes[i] = compare_interval(
                        error, plan.uncertainty_db[i], plan.tolerance_db[i]
                    )
        result = dict(
            rows=rows,
            in_range_brackets=bounds,
            low_error_interval_db=errors[0],
            high_error_interval_db=errors[1],
            width_error_interval_db=errors[2],
            decisions=dict(zip(("low", "high", "width"), outcomes, strict=True)),
        )
        if gaps:
            result["comparison_gaps"] = gaps
        return result


def _crosses_gap(ber: dict, lo: float, hi: float) -> bool:
    """Does a closed comparison interval [dBm] intersect a frozen gap?"""
    for gaps in (ber["excluded_ranges"], ber["unresolved_ranges"]):
        for gap in gaps:
            a, b = gap["lower_dbm"], gap["upper_dbm"]
            if (a < hi or (a == hi and gap["lower_closed"])) and (
                b > lo or (b == lo and gap["upper_closed"])
            ):
                return True
    return False


def _window_comparison(ber: dict, selected: list[dict]) -> tuple[dict, tuple, dict]:
    """Keep each single-valley comparison inside one registered component."""
    bounds = brackets(selected)
    gaps = {}
    # Two adjacent grid points can straddle a hole narrower than 0.1 dB.
    for key in ("low", "high"):
        bracket = bounds[key + "_dbm"]
        if bracket is not None and _crosses_gap(ber, *bracket):
            bounds[key + "_dbm"] = None
            gaps[key] = "bracket_crosses_gap"
    if len(ber["intervals"]) != 1:
        return bounds, (None, None, None), gaps
    (span,) = ber["intervals"]

    def edge(side, key):
        observed = bounds[key + "_dbm"]
        if (
            observed is None
            or not span[side + "_closed"]
            or span[side + "_reasons"] != ["ber"]
        ):
            return None
        x = span[side + "_dbm"]
        if _crosses_gap(ber, min(x, observed[0]), max(x, observed[1])):
            gaps[key] = "prediction_across_gap"
            return None
        for gap in ber["unresolved_ranges"]:
            if side == "lower" and gap["lower_dbm"] <= x:
                return None
            if side == "upper" and gap["upper_dbm"] >= x:
                return None
        return [x - observed[1], x - observed[0]]

    low = edge("lower", "low")
    high = edge("upper", "high")
    width = None
    if low and high and ber["status"] == "completed":
        # Confirm both edges of one continuous valley. A censored interior
        # can leave two useful edge comparisons without establishing W.
        first, last = bounds["low_dbm"][1], bounds["high_dbm"][0]
        if _crosses_gap(ber, first, last):
            gaps["width"] = "interior_gap"
        elif first < last and all(
            r["state"] == "below" for r in selected if first <= r["oma_dbm"] <= last
        ):
            width = [high[0] - low[1], high[1] - low[0]]
    return bounds, (low, high, width), gaps


def read_transport_prediction(
    path: Path, expected_sha256: str, protocol: TransportProtocol, plan: BERPlan
) -> FrozenTransportPrediction:
    """Read and check an independently pinned prediction without refitting or solving."""
    return FrozenTransportPrediction(
        content=path.read_bytes(), sha256=expected_sha256, protocol=protocol, plan=plan
    )


@dataclass(frozen=True, kw_only=True)
class VerifiedTransportProvider(CalibratedTransportProvider):
    """Apply a measured model after checking the frozen independent BER test.

    approval_revision identifies the approved transfer of calibration support
    to this held-out condition. The original fit and split stay unchanged.
    """

    prediction: FrozenTransportPrediction
    validation_runs: tuple[TransportRun, ...]
    observation: BERObservation
    approval_revision: str
    _approved: PDApplicability = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        model = self.model_calibration
        protocol = model.protocol
        _require_label(self.approval_revision, "approval_revision")
        if self.approval_revision == protocol.revision:
            raise ValueError("Transfer requires a new approval revision.")
        if (
            protocol.source != "measured"
            or protocol.ratings is None
            or protocol.ratings.connection != self.connection
        ):
            raise ValueError(
                "Independent measured evidence and matching ratings required."
            )
        frozen = self.prediction
        if (
            not isinstance(frozen, FrozenTransportPrediction)
            or frozen.plan.series.condition_id != self.condition_id
            or _json(json.loads(frozen.content)["calibration"]) != _json(asdict(model))
        ):
            raise ValueError("Frozen condition or calibration mismatch.")
        frozen.check_validation(self.validation_runs)
        comparison = frozen.compare_ber(self.observation)
        _unique(
            [r.raw_sha256 for r in self.validation_runs]
            + [self.observation.raw_sha256],
            "raw SHA-256",
        )
        if set(comparison["decisions"].values()) != {"inside"}:
            raise ValueError("Independent BER window comparison did not pass.")
        rows = [r for r in comparison["rows"] if r["in_power_range"]]
        left, right = rows[0]["oma_dbm"], rows[-1]["oma_dbm"]
        if any(
            span["lower_dbm"] < right and span["upper_dbm"] > left
            for span in frozen.ber["excluded_ranges"]
        ):
            raise ValueError("A single verified BER window cannot cross an exclusion.")
        (plan,) = (
            p
            for p in model.applicability.predictions
            if p.target.connection == self.connection
        )
        basis = (
            f"{self.approval_revision} / {frozen.plan.prediction_id} / {frozen.sha256}"
        )
        approved = replace(plan.reference, connection=self.connection, basis=basis)
        unit = nrz_levels_from_oma_er(1.0, protocol.er_db)

        def measured_axis(ratio: float) -> PowerDomain:
            return PowerDomain(
                (PowerInterval(dbm_to_watt(left) * ratio, dbm_to_watt(right) * ratio),)
            )

        scope = replace(
            plan.target,
            level0=measured_axis(unit.p0_w),
            level1=measured_axis(unit.p1_w),
            average=measured_axis(unit.pavg_w),
            basis=basis,
        )
        check = Verification(
            scope=scope,
            quantity="ber_window",
            er_db=protocol.er_db,
            rx=protocol.rx,
            criterion=frozen.plan.criterion_revision,
            outcome="passed",
            uncertainty=frozen.plan.uncertainty_db[1],
        )
        object.__setattr__(
            self,
            "_approved",
            replace(
                model.applicability,
                calibration=(*model.applicability.calibration, approved),
                verification=(check,),
            ),
        )

    @property
    def design_verification(self) -> _BoundVerification:
        """Return evidence specific to this provider and its registered BER target."""
        return _BoundVerification(
            provider=self,
            evidence=self._approved,
            target_ber=self.prediction.plan.target_ber,
            prediction_sha256=self.prediction.sha256,
            observation_sha256=self.observation.record_sha256,
        )
