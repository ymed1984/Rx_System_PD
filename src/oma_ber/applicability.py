"""Declared or calibration-derived scope for one PD model and its intended use.

A connection identifies a simultaneous set of conditions. It neither proves
calibration nor establishes the independence of a validation experiment.
"""

from dataclasses import dataclass, field, replace
from math import inf
from typing import Literal, Protocol

from oma_ber._oma_domain import SearchInterval, _gaps, _intersect, _power_axis
from oma_ber._oma_solver import _tolerance
from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.pd_range import PowerDomain
from oma_ber.pd_types import (
    Acquisition,
    Connection,
    PDCase,
    _require_connection,
    _require_label,
)
from oma_ber.receiver import Receiver
from oma_ber.units import watt_to_dbm

Purpose = Literal["exploration", "validation", "design"]
_Pieces = tuple[SearchInterval, ...]
_Restriction = tuple[str, _Pieces]


def _violations(limits: tuple[tuple[str, float], ...]) -> frozenset[str]:
    return frozenset(
        reason for reason, value in limits if value > _tolerance(0, reason)
    )


@dataclass(frozen=True, kw_only=True)
class OperatingRange:
    """One joint condition and its permitted P0, P1 and mean powers [W].

    Use separate rows for distinct combinations of bias [V], temperature [K],
    load [ohm], wavelength [m] and signal frequency [Hz]. The basis identifies
    the series or approval and justifies interpolation between optical knots.
    """

    connection: Connection
    frequency_hz: float | None
    level0: PowerDomain
    level1: PowerDomain
    average: PowerDomain
    basis: str

    def __post_init__(self) -> None:
        _require_connection(self.connection)
        if self.frequency_hz is not None:
            require_non_negative(self.frequency_hz, "frequency_hz [Hz]")
        _require_label(self.basis, "basis")
        for domain in (self.level0, self.level1, self.average):
            if not isinstance(domain, PowerDomain):
                raise ValueError("Declare each optical axis as a PowerDomain [W].")


@dataclass(frozen=True, kw_only=True)
class PredictionPlan:
    """Registered comparison at fixed ER [dB], RX, bias [V] and load [ohm].

    The target basis describes why transfer from the reference is allowed.
    Registration can narrow, never extend, the reference optical support.
    """

    reference: OperatingRange
    target: OperatingRange
    er_db: float
    rx: Receiver

    def __post_init__(self) -> None:
        if not all(
            isinstance(r, OperatingRange) for r in (self.reference, self.target)
        ):
            raise ValueError("Prediction requires reference and target ranges.")
        c = self.target.connection
        replace(
            self.reference.connection, bias_v=c.bias_v, load_ohm=c.load_ohm
        ).require_match(c)
        if self.target.frequency_hz != self.reference.frequency_hz:
            raise ValueError("A prediction cannot change frequency_hz [Hz].")
        nrz_levels_from_oma_er(1.0, self.er_db)
        if not isinstance(self.rx, Receiver):
            raise ValueError("Prediction requires a Receiver.")
        rate = self.rx.symbol_rate_baud
        if self.target.frequency_hz != (None if rate is None else rate / 2):
            raise ValueError("Prediction frequency_hz [Hz] does not match the RX.")


@dataclass(frozen=True, kw_only=True)
class Verification:
    """Independent comparison for a quantity at fixed ER [dB] and RX.

    For BER, uncertainty is an absolute probability. A bound ber_window
    record uses the upper-edge expanded uncertainty [dB] and retains the
    complete L, H and W criteria in the associated frozen plan.
    """

    scope: OperatingRange
    quantity: str
    er_db: float
    rx: Receiver
    criterion: str
    outcome: Literal["passed", "failed", "inconclusive", "untested"]
    uncertainty: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.scope, OperatingRange) or not isinstance(
            self.rx, Receiver
        ):
            raise ValueError("Verification needs an OperatingRange and Receiver.")
        _require_label(self.quantity, "quantity")
        _require_label(self.criterion, "criterion")
        nrz_levels_from_oma_er(1.0, self.er_db)
        if self.outcome not in ("passed", "failed", "inconclusive", "untested"):
            raise ValueError("Invalid verification outcome.")
        if self.uncertainty is not None:
            require_non_negative(self.uncertainty, "uncertainty")
        elif self.outcome == "passed":
            raise ValueError("A passing verification requires uncertainty.")


@dataclass(frozen=True, kw_only=True)
class DeviceRatings:
    """Confirmed ratings at this supply [V], temperature [K] and connection.

    For scalar NRZ, peak power [W] equals P1. Current [A] includes dark
    current. Junction voltage [V] uses the declared DC path resistance.
    """

    connection: Connection
    basis: str
    max_level1_power_w: float
    max_average_power_w: float
    max_peak_power_w: float | None = None
    max_current_a: float | None = None
    min_junction_bias_v: float | None = None
    max_junction_bias_v: float | None = None

    def __post_init__(self) -> None:
        _require_connection(self.connection)
        _require_label(self.basis, "basis")
        require_positive(self.max_level1_power_w, "max_level1_power_w [W]")
        require_positive(self.max_average_power_w, "max_average_power_w [W]")
        if self.max_peak_power_w is not None:
            require_positive(self.max_peak_power_w, "max_peak_power_w [W]")
        if self.max_current_a is not None:
            require_positive(self.max_current_a, "max_current_a [A]")
        if self.min_junction_bias_v is not None:
            require_non_negative(self.min_junction_bias_v, "min_junction_bias_v [V]")
        if self.max_junction_bias_v is not None:
            require_positive(self.max_junction_bias_v, "max_junction_bias_v [V]")
            if self.max_junction_bias_v < (self.min_junction_bias_v or 0):
                raise ValueError("Reversed junction bias ratings [V].")


@dataclass(frozen=True, kw_only=True)
class PDApplicability:
    """User-supplied evidence for a single device/model revision and branch.

    Optical domains [W] describe simultaneous conditions. Optional junction
    calibration [V] applies to the entire branch. No fit or provenance is
    inferred from these declarations.
    """

    model_id: str
    revision: str
    branch_id: str
    source: Literal["synthetic", "measured"]
    calibration: tuple[OperatingRange, ...]
    predictions: tuple[PredictionPlan, ...] = ()
    verification: tuple[Verification, ...] = ()
    ratings: DeviceRatings | None = None
    junction_calibration_v: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        for key in ("model_id", "revision", "branch_id"):
            _require_label(getattr(self, key), key)
        if self.source not in ("synthetic", "measured"):
            raise ValueError("source must be synthetic or measured.")
        for key, cls in (
            ("calibration", OperatingRange),
            ("predictions", PredictionPlan),
            ("verification", Verification),
        ):
            rows = getattr(self, key)
            if not isinstance(rows, tuple) or not all(
                isinstance(row, cls) for row in rows
            ):
                raise ValueError(f"{key} must be a tuple of {cls.__name__}.")
        for plan in self.predictions:
            if plan.reference not in self.calibration:
                raise ValueError(
                    "Prediction reference must be a declared calibration row."
                )
        if self.ratings is not None and not isinstance(self.ratings, DeviceRatings):
            raise ValueError("ratings must be DeviceRatings.")
        bounds = self.junction_calibration_v
        if bounds is not None:
            if not isinstance(bounds, tuple) or len(bounds) != 2:
                raise ValueError("Supply two junction calibration bounds [V].")
            for v in bounds:
                require_non_negative(v, "junction_calibration_v [V]")
            if bounds[0] > bounds[1]:
                raise ValueError("Reversed junction calibration bounds [V].")


def _union(pieces: list[SearchInterval]) -> _Pieces:
    """Union within one kind of evidence, retaining holes and open ends."""
    merged: list[SearchInterval] = []
    for s in sorted(pieces, key=lambda p: (p.lower_dbm, not p.lower_closed)):
        if not s._nonempty:
            continue
        if merged:
            prev = merged[-1]
            if prev.upper_dbm > s.lower_dbm or (
                prev.upper_dbm == s.lower_dbm and (prev.upper_closed or s.lower_closed)
            ):
                if s.lower_dbm == prev.lower_dbm:
                    prev = replace(
                        prev, lower_reasons=prev.lower_reasons | s.lower_reasons
                    )
                if s.upper_dbm == prev.upper_dbm:
                    prev = replace(
                        prev,
                        upper_closed=prev.upper_closed or s.upper_closed,
                        upper_reasons=prev.upper_reasons | s.upper_reasons,
                    )
                elif s.upper_dbm > prev.upper_dbm:
                    prev = replace(
                        prev,
                        upper_dbm=s.upper_dbm,
                        upper_closed=s.upper_closed,
                        upper_reasons=s.upper_reasons,
                    )
                merged[-1] = prev
                continue
        merged.append(s)
    return tuple(merged)


def _covers(pieces: _Pieces, x: float) -> bool:
    point = SearchInterval(x, x)
    return any(_intersect(s, point) is not None for s in pieces)


class _ModelCalibration(Protocol):
    """Model-side calibration, independent of data at a predicted condition."""

    @property
    def applicability(self) -> PDApplicability: ...


@dataclass(frozen=True, kw_only=True)
class _BoundVerification:
    """Independent comparison tied to the exact provider that derived it."""

    provider: object = field(repr=False)
    evidence: PDApplicability
    target_ber: float
    prediction_sha256: str
    observation_sha256: str


@dataclass(frozen=True, kw_only=True)
class ApplicabilityReport:
    """Declared scope at PD-input OMA [dBm] and observed acquisition records.

    An empty acquisitions set means no PD case was obtained. A None entry
    means at least one case supplied no acquisition. Provenance issues hold
    design decisions independently of numerical coverage and solver status.
    """

    purpose: Purpose
    evidence: PDApplicability | None
    calibration: _Pieces
    predictions: _Pieces
    verification: tuple[tuple[str, _Pieces], ...]
    restrictions: tuple[_Restriction, ...]
    knots_dbm: tuple[float, ...]
    ratings: DeviceRatings | None
    acquisitions: frozenset[Acquisition | None] = frozenset()
    model_calibration: _ModelCalibration | None = None
    bound_verification: _BoundVerification | None = None

    @property
    def provenance_reasons(self) -> frozenset[str]:
        """Return reasons the observed sources cannot support design use.

        Even matching labels leave the model, calibration and independent
        verification unbound. Only explicit source labels can contradict a
        declaration. Free text and model/device names imply no such mapping.
        """
        declared = self.evidence.source if self.evidence is not None else None
        if self.model_calibration is not None:
            # Fitting a model does not supply an independent BER comparison.
            reasons = set() if self.bound_verification else {"verification_unbound"}
            if self.ratings is None:
                reasons.add("ratings_unconfirmed")
        else:
            reasons = {"evidence_missing" if declared is None else "evidence_unbound"}
        if not self.acquisitions:
            reasons.add("acquisition_unchecked")
        if len(self.acquisitions) > 1:
            reasons.add("acquisition_changed")
        if declared == "synthetic":
            reasons.add("synthetic")
        for acq in self.acquisitions:
            if acq is None:
                if self.model_calibration is None:
                    reasons.add("acquisition_missing")
            elif acq.source not in ("synthetic", "measured"):
                reasons.add("source_unknown")
            else:
                if acq.source == "synthetic":
                    reasons.add("synthetic")
                if declared is not None and acq.source != declared:
                    reasons.add("source_mismatch")
        return frozenset(reasons)

    def calibration_at(self, oma_dbm: float) -> str:
        """Report direct optical calibration coverage at OMA [dBm]."""
        require_scalar(oma_dbm, "oma_dbm [dBm]")
        if self.evidence is None or not self.evidence.calibration:
            return "unspecified"
        return "covered" if _covers(self.calibration, oma_dbm) else "outside"

    def prediction_at(self, oma_dbm: float) -> bool:
        """Whether OMA [dBm] is within a registered optical comparison range."""
        require_scalar(oma_dbm, "oma_dbm [dBm]")
        return _covers(self.predictions, oma_dbm)

    def verification_at(self, oma_dbm: float) -> str:
        """Report the declared BER outcome at OMA [dBm], failures first."""
        require_scalar(oma_dbm, "oma_dbm [dBm]")
        for outcome, pieces in self.verification:
            if _covers(pieces, oma_dbm):
                return outcome
        return "untested"

    def _electrical(self, case: PDCase) -> tuple[tuple[str, float], ...]:
        bounds = (
            self.evidence.junction_calibration_v
            if self.evidence is not None and self.purpose != "exploration"
            else None
        )
        if self.ratings is None and bounds is None:
            return ()
        # Total DC current is monotone for the supported PDs. Both the mean
        # and the two levels therefore lie within these terminal extremes.
        c = case.connection
        low = case.level0.total_current_a
        high = case.level1.total_current_a
        v_min = c.bias_v - c.dc_path_resistance_ohm * high
        v_max = c.bias_v - c.dc_path_resistance_ohm * low
        limits = []
        r = self.ratings
        if r is not None:
            if r.max_current_a is not None:
                limits.append(("current_rating", high / r.max_current_a - 1))
            if r.min_junction_bias_v is not None:
                limits.append(
                    ("junction_rating", (r.min_junction_bias_v - v_min) / c.bias_v)
                )
            if r.max_junction_bias_v is not None:
                limits.append(
                    ("junction_rating", (v_max - r.max_junction_bias_v) / c.bias_v)
                )
        if bounds is not None:
            limits.append(("junction_calibration", (bounds[0] - v_min) / c.bias_v))
            limits.append(("junction_calibration", (v_max - bounds[1]) / c.bias_v))
        return tuple(limits)


def _report(
    purpose: Purpose,
    evidence: PDApplicability | None,
    expected: Connection,
    frequency_hz: float | None,
    er_db: float,
    rx: Receiver,
    provider: object,
    target_ber: float | None = None,
) -> ApplicabilityReport:
    if purpose not in ("exploration", "validation", "design"):
        raise ValueError("purpose must be exploration, validation or design.")
    model_calibration = getattr(provider, "model_calibration", None)
    verification = None
    if model_calibration is not None:
        bound = model_calibration.applicability
        record = getattr(provider, "design_verification", None)
        if (
            purpose == "design"
            and isinstance(record, _BoundVerification)
            and record.provider is provider
            and (target_ber is None or target_ber == record.target_ber)
            and any(
                check.quantity == "ber_window"
                and check.er_db == er_db
                and check.rx == rx
                and check.scope.connection == expected
                for check in record.evidence.verification
            )
        ):
            verification = record
            bound = record.evidence
        if evidence is not None and evidence is not bound:
            raise ValueError("Cannot override the fitted model's applicability.")
        evidence = bound
    if evidence is not None and not isinstance(evidence, PDApplicability):
        raise ValueError("applicability must be PDApplicability.")
    unit = nrz_levels_from_oma_er(1.0, er_db)
    knots: set[float] = set()
    restrictions: list[_Restriction] = []

    def matches(row: OperatingRange) -> bool:
        return row.connection == expected and row.frequency_hz == frequency_hz

    def project(
        row: OperatingRange, reason: str, active: Purpose
    ) -> list[SearchInterval]:
        # Intersect axes *inside* each row before taking any union of rows.
        pieces = [SearchInterval(-inf, inf)]
        for domain, ratio in (
            (row.level0, unit.p0_w),
            (row.level1, unit.p1_w),
            (row.average, unit.pavg_w),
        ):
            axis, cuts = _power_axis(domain, ratio, reason)
            if purpose == active:
                knots.update(cuts)
            pieces = [
                s for a in pieces for b in axis if (s := _intersect(a, b)) is not None
            ]
        return pieces

    calibration: list[SearchInterval] = []
    predictions: list[SearchInterval] = []
    outcomes: dict[str, list[SearchInterval]] = {}
    if evidence is not None:
        for row in evidence.calibration:
            if matches(row):
                calibration.extend(project(row, "calibration", "design"))
        for plan in evidence.predictions:
            if matches(plan.target) and plan.er_db == er_db and plan.rx == rx:
                source = project(plan.reference, "calibration", "validation")
                target = project(plan.target, "prediction", "validation")
                predictions.extend(
                    s
                    for a in source
                    for b in target
                    if (s := _intersect(a, b)) is not None
                )
        for check in evidence.verification:
            if (
                (
                    check.quantity == "ber"
                    or (verification is not None and check.quantity == "ber_window")
                )
                and check.er_db == er_db
                and check.rx == rx
                and matches(check.scope)
            ):
                outcomes.setdefault(check.outcome, []).extend(
                    project(check.scope, "verification", "design")
                )

    calibrated = _union(calibration)
    registered = _union(predictions)
    verified = tuple(
        (key, _union(outcomes[key]))
        for key in ("failed", "inconclusive", "untested", "passed")
        if key in outcomes
    )
    if purpose == "validation":
        restrictions.append(("prediction", registered))
    elif purpose == "design":
        restrictions.append(("calibration", calibrated))
        # Contradictory or inconclusive evidence cannot be hidden by a pass.
        passed = _union(outcomes.get("passed", []))
        veto = _union([s for key, spans in verified if key != "passed" for s in spans])
        accepted = []
        for span in passed:
            blocked = [s for v in veto if (s := _intersect(span, v)) is not None]
            accepted.extend(_gaps(span, blocked, frozenset({"verification"})))
        restrictions.append(("verification", tuple(accepted)))

    ratings = evidence.ratings if evidence is not None else None
    if ratings is not None and ratings.connection != expected:
        restrictions.append(("rating_conditions", ()))
        ratings = None
    elif ratings is not None:
        for reason, power, ratio in (
            ("level1_rating", ratings.max_level1_power_w, unit.p1_w),
            ("average_rating", ratings.max_average_power_w, unit.pavg_w),
            ("peak_rating", ratings.max_peak_power_w, unit.p1_w),
        ):
            if power is not None:
                cap = SearchInterval(
                    -inf, watt_to_dbm(power / ratio), upper_reasons=frozenset({reason})
                )
                restrictions.append((reason, (cap,)))
    elif purpose == "design" or (
        purpose == "validation"
        and evidence is not None
        and evidence.source == "measured"
    ):
        restrictions.append(("ratings_unconfirmed", ()))

    return ApplicabilityReport(
        purpose=purpose,
        evidence=evidence,
        model_calibration=model_calibration,
        bound_verification=verification,
        calibration=calibrated,
        predictions=registered,
        verification=verified,
        restrictions=tuple(restrictions),
        knots_dbm=tuple(sorted(knots)),
        ratings=ratings,
    )
