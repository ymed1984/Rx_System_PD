"""Sweep PD-input OMA through the same terminal and RX paths as a single point."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from oma_ber._oma_domain import _project
from oma_ber._oma_solver import _active_electrical
from oma_ber._validation import require_positive, require_scalar
from oma_ber.applicability import (
    ApplicabilityReport,
    PDApplicability,
    Purpose,
    _report,
    _violations,
)
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.pd_range import PDProvider, PDRange, RangedPDProvider, _range_for_er
from oma_ber.pd_types import Connection, PDCase, _require_connection
from oma_ber.receiver import Receiver
from oma_ber.rx_analysis import ReceiverResult, evaluate_receiver
from oma_ber.units import dbm_to_watt


@dataclass(frozen=True)
class ReceiverPoint:
    """Requested PD-input OMA [dBm], terminal data [W, A] and RX decision."""

    oma_dbm: float
    case: PDCase
    result: ReceiverResult


@dataclass(frozen=True)
class PointAssessment:
    """One OMA [dBm] with the scope and any reasons for excluding it."""

    oma_dbm: float
    pd_range: PDRange
    applicability: ApplicabilityReport
    point: ReceiverPoint | None
    reasons: frozenset[str]
    boundary_reasons: frozenset[str] = frozenset()


def _frequency(
    provider: PDProvider, expected: Connection, rx: Receiver, er_db: float
) -> float | None:
    _require_connection(expected)
    if not callable(getattr(provider, "evaluate", None)):
        raise ValueError(
            "provider must supply evaluate for a pair of optical levels [W]."
        )
    if not hasattr(provider, "connection"):
        raise ValueError("provider must specify its acquisition connection.")
    expected.require_match(provider.connection)
    nrz_levels_from_oma_er(1.0, er_db)
    if not isinstance(rx, Receiver):
        raise ValueError("rx must be a Receiver.")
    return None if rx.symbol_rate_baud is None else rx.symbol_rate_baud / 2


def _case(
    x: float, er_db: float, provider: PDProvider, frequency_hz: float | None
) -> PDCase:
    require_scalar(x, "oma_dbm [dBm]")
    try:
        power_w = dbm_to_watt(float(x))
    except OverflowError as exc:
        raise ValueError("oma_dbm exceeds the representable power range.") from exc
    levels = nrz_levels_from_oma_er(power_w, er_db)
    case = provider.evaluate(levels, frequency_hz=frequency_hz)
    if not isinstance(case, PDCase) or case.levels != levels:
        raise ValueError(
            "Provider must return a PDCase for the requested optical levels [W]."
        )
    return case


def receiver_point_dbm(
    oma_dbm: float,
    er_db: float,
    provider: RangedPDProvider,
    rx: Receiver,
    *,
    expected: Connection,
    purpose: Purpose = "exploration",
    applicability: PDApplicability | None = None,
    limit_to_saturation: bool = False,
) -> PointAssessment:
    """Check one PD-input OMA [dBm] at fixed ER [dB] against the inverse domains.

    Returns a point only inside the requested scope. As in a direct single
    evaluation, an invalid NRZ decision or a failed solve raises.
    Inspect applicability.provenance_reasons separately for design use.
    """
    frequency_hz = _frequency(provider, expected, rx, er_db)
    require_scalar(oma_dbm, "oma_dbm [dBm]")
    try:
        require_positive(dbm_to_watt(float(oma_dbm)), "OMA [W]")
    except OverflowError as exc:
        raise ValueError("oma_dbm exceeds the representable power range.") from exc
    if not isinstance(limit_to_saturation, bool):
        raise ValueError("limit_to_saturation must be a boolean.")
    data = _range_for_er(provider, er_db, frequency_hz)
    report = _report(
        purpose,
        applicability,
        expected,
        frequency_hz,
        er_db,
        rx,
        provider,
    )
    domains, excluded, _ = _project(
        data,
        er_db,
        oma_dbm,
        oma_dbm,
        limit_to_saturation,
        restrictions=report.restrictions,
    )
    if not domains:
        reasons = frozenset().union(
            *(s.lower_reasons | s.upper_reasons for s in excluded)
        )
        return PointAssessment(oma_dbm, data, report, None, reasons - {"search"})
    case = _case(oma_dbm, er_db, provider, frequency_hz)
    report = replace(report, acquisitions=frozenset({case.acquisition}))
    electrical = report._electrical(case)
    violations = _violations(electrical)
    if violations:
        expected.require_match(case.connection)
        return PointAssessment(oma_dbm, data, report, None, violations)
    point = ReceiverPoint(oma_dbm, case, evaluate_receiver(case, rx, expected=expected))
    active = _active_electrical(electrical)
    for span in domains:
        active |= span.lower_reasons | span.upper_reasons
    return PointAssessment(
        oma_dbm, data, report, point, frozenset(), active - {"search"}
    )


def receiver_sweep_oma(
    oma_dbm_values: Iterable[float],
    er_db: float,
    provider: PDProvider,
    rx: Receiver,
    *,
    expected: Connection,
) -> list[ReceiverPoint]:
    """Evaluate PD-input OMA [dBm] at ER [dB], retaining order and duplicates.

    Ratings are reported as margins [dB]. An invalid point raises as in a
    single evaluation. No continuous-domain information is needed.
    """
    frequency_hz = _frequency(provider, expected, rx, er_db)
    rows = []
    for x in oma_dbm_values:
        case = _case(x, er_db, provider, frequency_hz)
        result = evaluate_receiver(case, rx, expected=expected)
        rows.append(ReceiverPoint(float(x), case, result))
    return rows
