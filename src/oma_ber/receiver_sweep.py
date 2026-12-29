"""Sweep PD-input OMA through the same terminal and RX paths as a single point."""

from collections.abc import Iterable
from dataclasses import dataclass

from oma_ber._validation import require_scalar
from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.pd_range import PDProvider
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
