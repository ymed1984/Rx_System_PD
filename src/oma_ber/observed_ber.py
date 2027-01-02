"""Counted BER windows on one planned, possibly incomplete received OMA sweep.

These are descriptive observations. They cannot approve a transport model
or substitute for the complete validation log of a frozen BER prediction.
"""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import ulp
from typing import Literal

from oma_ber._ber_validation import counted_ber
from oma_ber._oma_solver import _validate_target_ber
from oma_ber._validation import require_positive, require_scalar
from oma_ber.pd_types import _require_label
from oma_ber.receiver import Receiver
from oma_ber.transport_evidence import TransportSeries


@dataclass(frozen=True, kw_only=True)
class BERSeries:
    """One run, branch, replicate and connection with fixed ER [dB] and RX."""

    parent: TransportSeries
    er_db: float
    rx: Receiver
    decision_id: str
    direction: Literal["increasing", "decreasing"]

    def __post_init__(self) -> None:
        if not isinstance(self.parent, TransportSeries):
            raise ValueError("Require a registered parent series.")
        require_positive(self.er_db, "er_db [dB]")
        if not isinstance(self.rx, Receiver) or self.rx.symbol_rate_baud is None:
            raise ValueError("Require the receiver and symbol rate [baud].")
        _require_label(self.decision_id, "decision_id")
        if not isinstance(self.direction, str) or self.direction not in (
            "increasing",
            "decreasing",
        ):
            raise ValueError("Unknown OMA sweep direction.")


@dataclass(frozen=True, kw_only=True)
class BERWindowPlan:
    """Predeclared (point ID, received OMA [dBm], bits) in acquisition order.

    break_before names the first point after each known domain break in
    acquisition order. The optional pilot references document continuity
    and local monotonicity around crossings at steps up to max_step_db [dB].
    """

    series: BERSeries
    grid: tuple[tuple[str, float, int], ...]
    target_ber: float
    alpha: float
    criterion_revision: str
    break_before: tuple[str, ...] = ()
    max_step_db: float | None = None
    continuity_basis: str | None = None
    monotonicity_basis: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.series, BERSeries):
            raise ValueError("Require a BERSeries.")
        _require_label(self.criterion_revision, "criterion_revision")
        _validate_target_ber(self.target_ber)
        require_scalar(self.alpha, "alpha")
        if not 0 < self.alpha < 1:
            raise ValueError("Require 0 < alpha < 1.")
        if self.max_step_db is not None:
            require_positive(self.max_step_db, "max_step_db [dB]")
        for key in ("continuity_basis", "monotonicity_basis"):
            if getattr(self, key) is not None:
                _require_label(getattr(self, key), key)
        if not isinstance(self.grid, tuple) or not self.grid:
            raise ValueError("Register at least one planned OMA point.")
        ids = set()
        previous = None
        increasing = self.series.direction == "increasing"
        for point in self.grid:
            if not isinstance(point, tuple) or len(point) != 3:
                raise ValueError("Require (point_id, oma_dbm, bits).")
            key, x, bits = point
            _require_label(key, "point_id")
            if key in ids:
                raise ValueError("Duplicate planned point_id.")
            ids.add(key)
            require_scalar(x, "oma_dbm [dBm]")
            if previous is not None and (x == previous or (x > previous) != increasing):
                raise ValueError("OMA grid [dBm] must follow the registered direction.")
            previous = x
            if type(bits) is not int or bits <= 0:
                raise ValueError("Require a positive planned bit count.")
        breaks = self.break_before
        if (
            not isinstance(breaks, tuple)
            or any(not isinstance(k, str) or k not in ids for k in breaks)
            or self.grid[0][0] in breaks
            or len(set(breaks)) != len(breaks)
        ):
            raise ValueError("Invalid break_before point IDs.")


@dataclass(frozen=True, kw_only=True)
class BERCountPoint:
    """One received OMA [dBm] with valid counts or a reason for exclusion."""

    series: BERSeries
    point_id: str
    oma_dbm: float
    bits: int | None = None
    errors: int | None = None
    exclusion: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.series, BERSeries):
            raise ValueError("Require a BERSeries.")
        _require_label(self.point_id, "point_id")
        require_scalar(self.oma_dbm, "oma_dbm [dBm]")
        if self.exclusion is None:
            if (
                type(self.bits) is not int
                or type(self.errors) is not int
                or self.bits <= 0
                or not 0 <= self.errors <= self.bits
            ):
                raise ValueError("Invalid bit or error count.")
        elif (
            not isinstance(self.exclusion, str)
            or self.exclusion
            not in (
                "missing",
                "sync_loss",
                "out_of_scope",
                "rating",
                "protection",
                "overload",
                "measurement_limit",
            )
            or self.bits is not None
            or self.errors is not None
        ):
            raise ValueError("Use an explicit exclusion reason without counts.")


def _planned_rows(plan: BERWindowPlan, points: tuple[BERCountPoint, ...]) -> list[dict]:
    """Match IDs in acquisition order before normalizing to increasing OMA."""
    registered = {key: i for i, (key, _, _) in enumerate(plan.grid)}
    by_id = {}
    previous = -1
    for p in points:
        if not isinstance(p, BERCountPoint) or p.series != plan.series:
            raise ValueError("BER series mismatch.")
        i = registered.get(p.point_id)
        if i is None or i <= previous:
            raise ValueError("Unexpected, duplicate or out-of-order point_id.")
        _, x, bits = plan.grid[i]
        if p.oma_dbm != x or (p.exclusion is None and p.bits != bits):
            raise ValueError("Observed OMA [dBm] or bits differ from the plan.")
        previous = i
        by_id[p.point_id] = p

    rows = []
    for key, x, bits in plan.grid:
        point = by_id.get(key)
        reason = point.exclusion if point else "missing"
        row = dict(
            point_id=key,
            oma_dbm=x,
            planned_bits=bits,
            segment_id=None,
            bits=None,
            errors=None,
            state="excluded",
            exclusion=reason,
            lower_ber=None,
            upper_ber=None,
        )
        if point is not None and point.errors is not None:
            row.update(
                bits=bits,
                errors=point.errors,
                **counted_ber(
                    point.errors,
                    bits,
                    len(plan.grid),
                    alpha=plan.alpha,
                    target_ber=plan.target_ber,
                ),
            )
        rows.append(row)
    if plan.series.direction == "decreasing":
        rows.reverse()
    return rows


def _segments(
    plan: BERWindowPlan, rows: list[dict]
) -> Iterator[tuple[list[dict], str, str]]:
    """Yield valid runs and both stopping reasons without bridging omissions."""
    left = "sweep_limit"
    start = 0
    breaks = set(plan.break_before)
    increasing = plan.series.direction == "increasing"
    for i, row in enumerate(rows):
        reason = row["exclusion"]
        if (
            not reason
            and i > start
            and rows[i if increasing else i - 1]["point_id"] in breaks
        ):
            reason = "domain_break"
        if reason:
            if i > start:
                yield rows[start:i], left, reason
            left = reason
            start = i if reason == "domain_break" else i + 1
    if start < len(rows):
        yield rows[start:], left, "sweep_limit"


def _holds(plan: BERWindowPlan, rows: list[dict], *, crossing: bool) -> list[str]:
    """Retain candidates when the pilot basis or local resolution is insufficient."""
    reasons = []
    if plan.continuity_basis is None:
        reasons.append("continuity_unverified")
    if crossing and plan.monotonicity_basis is None:
        reasons.append("monotonicity_unverified")
    limit = plan.max_step_db
    if limit is None:
        reasons.append("step_unverified")
    else:
        x = [r["oma_dbm"] for r in rows]
        # Account only for floating-point rounding of the two OMA endpoints.
        if any(b - a > limit + ulp(a) + ulp(b) for a, b in pairwise(x)):
            reasons.append("step_exceeded")
    return reasons


def _window(
    plan: BERWindowPlan, rows: list[dict], left: str, right: str, window_id: int
) -> dict | None:
    """Use only the nearest definite observations on either side of this valley."""
    good = [i for i, r in enumerate(rows) if r["state"] == "below"]
    if not good:
        return None
    first, last = good[0], good[-1]
    lo = rows[: first + 1] if rows[0]["state"] == "above" else []
    hi = rows[last:] if rows[-1]["state"] == "above" else []
    interior = rows[first : last + 1]
    low = [lo[0]["oma_dbm"], lo[-1]["oma_dbm"]] if lo else None
    high = [hi[0]["oma_dbm"], hi[-1]["oma_dbm"]] if hi else None
    low_holds = _holds(plan, lo, crossing=True) if lo else [left]
    high_holds = _holds(plan, hi, crossing=True) if hi else [right]
    inside_holds = _holds(plan, interior, crossing=False)
    if any(r["state"] == "uncertain" for r in interior):
        inside_holds.append("uncertain_interior")
    width_holds = list(dict.fromkeys(low_holds + inside_holds + high_holds))
    width = None
    if low and high and not width_holds:
        width = [high[0] - low[1], high[1] - low[0]]
    x = [r["oma_dbm"] for r in rows]
    limits = ("rating", "protection", "overload", "measurement_limit")
    return dict(
        run_id=plan.series.parent.run_id,
        segment_id=rows[0]["segment_id"],
        window_id=window_id,
        criterion_revision=plan.criterion_revision,
        resolution_db=max((b - a for a, b in pairwise(x)), default=None),
        point_ids=[r["point_id"] for r in rows],
        low_point_ids=[r["point_id"] for r in lo],
        high_point_ids=[r["point_id"] for r in hi],
        low_dbm=low,
        high_dbm=high,
        width_db=width,
        low_hold_reasons=low_holds,
        high_hold_reasons=high_holds,
        width_hold_reasons=width_holds,
        interior_confirmed=not inside_holds,
        left_censored_by=None if lo else left,
        right_censored_by=None if hi else right,
        practical_low_dbm=rows[first]["oma_dbm"] if not lo and left in limits else None,
        practical_high_dbm=rows[last]["oma_dbm"]
        if not hi and right in limits
        else None,
    )


def observed_ber_windows(
    plan: BERWindowPlan, points: tuple[BERCountPoint, ...]
) -> dict:
    """Report per-segment L/H candidates [dBm] and supported widths [dB].

    Omitted planned points are missing. The rows, segments and windows are
    returned in increasing received OMA, even for descending acquisition.
    No global minimum, hardware decision or measurement interpolation is made.
    """
    if not isinstance(plan, BERWindowPlan) or not isinstance(points, tuple):
        raise ValueError("Require a BERWindowPlan and tuple of BERCountPoint records.")
    rows = _planned_rows(plan, points)
    segments, windows = [], []
    for number, (part, left, right) in enumerate(_segments(plan, rows), 1):
        for r in part:
            r["segment_id"] = number
        # Consecutive definite above points delimit a possible valley. Keep
        # all intervening uncertain rows for the edge widths and the interior.
        bad = [i for i, r in enumerate(part) if r["state"] == "above"]
        possible = []
        count = 0
        for a, b in pairwise([-1, *bad, len(part)]):
            if b == a + 1:
                continue
            evidence = part[max(a, 0) : b + 1]
            window = _window(plan, evidence, left, right, len(windows) + 1)
            if window is None:
                possible.append([r["point_id"] for r in part[a + 1 : b]])
            else:
                count += 1
                windows.append(window)
        segments.append(
            dict(
                segment_id=number,
                point_ids=[r["point_id"] for r in part],
                left_reason=left,
                right_reason=right,
                window_count=count,
                possible_valley_point_ids=possible,
            )
        )
    return dict(
        run_id=plan.series.parent.run_id,
        criterion_revision=plan.criterion_revision,
        plan=asdict(plan),
        rows=rows,
        segments=segments,
        windows=windows,
    )
