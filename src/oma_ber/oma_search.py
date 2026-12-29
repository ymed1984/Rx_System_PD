"""Constrained OMA search with diagnostics for incomplete and open domains."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal

from oma_ber._oma_domain import SearchInterval, _gaps, _join, _project, _segments
from oma_ber._oma_solver import _Unresolved, _grid, _inside, _windows
from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.pd_range import PDPointError, PDRange, RangedPDProvider
from oma_ber.pd_types import Connection, NRZDomainError
from oma_ber.receiver import Receiver
from oma_ber.receiver_sweep import _case, _frequency
from oma_ber.rx_analysis import evaluate_receiver
from oma_ber.units import dbm_to_watt


@dataclass(frozen=True)
class SearchFailure:
    """Unresolved candidate [dBm] and, if available, the failed PD input [W]."""

    failed_oma_dbm: float
    last_valid_dbm: float | None
    stage: str
    optical_power_w: float | None
    detail: str


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    """PD-input OMA windows [dBm] at a stated numerical resolution [dB].

    completed describes the procedure, not mathematical completeness.
    best_ber refers to evaluated points satisfying the non-BER constraints.
    A partial result can still have a confirmed minimum below all failures.
    """

    intervals: tuple[SearchInterval, ...]
    excluded_ranges: tuple[SearchInterval, ...]
    unresolved_ranges: tuple[SearchInterval, ...]
    failures: tuple[SearchFailure, ...]
    status: Literal["completed", "partial", "no_domain"]
    best_ber: float | None
    target_ber: float
    er_db: float
    rx: Receiver
    expected: Connection
    pd_range: PDRange
    oma_dbm_min: float
    oma_dbm_max: float
    limit_to_saturation: bool
    max_modulation_compression_db: float | None
    knots_dbm: tuple[float, ...]
    max_step_db: float
    max_evaluations: int
    evaluations: int
    width_guaranteed: Literal[False] = False

    @property
    def infimum_oma_dbm(self) -> float | None:
        """First lower bound [dBm], unless earlier feasibility is unresolved."""
        if not self.intervals:
            return None
        x = self.intervals[0].lower_dbm
        if any(span.lower_dbm < x for span in self.unresolved_ranges):
            return None
        return x

    @property
    def required_oma_dbm(self) -> float | None:
        """Return a confirmed, attained minimum [dBm] within this search only."""
        if not self.intervals or not self.intervals[0].lower_closed:
            return None
        return self.infimum_oma_dbm


@dataclass(frozen=True)
class _Sample:
    ber: float | None
    compression_db: float
    gain: float | None = None
    slope_a_per_w: float | None = None


def _subgrid(span: SearchInterval, grid: list[float]) -> list[float]:
    left, right = _inside(span)
    if left == right:
        return [left]
    interior = [x for x in grid if left < x < right]
    return [left, *(interior or [(left + right) / 2]), right]


def _solve(
    span: SearchInterval,
    grid: list[float],
    sample: Callable[[float], _Sample],
    target: float,
    compression: float | None,
) -> tuple[list[SearchInterval], list[SearchInterval], float | None]:
    """Restrict first to valid gain and swing, then find BER windows."""
    allowed = [span]
    excluded = []

    def constrain(
        value: Callable[[float], float],
        limit: float,
        reason: str,
        *,
        strict: bool = False,
    ) -> None:
        keep = []
        for s in allowed:
            contacts: set[float] = set()
            parts, _ = _windows(
                s,
                _subgrid(s, grid),
                value,
                limit,
                reason,
                strict=strict,
                contacts=contacts,
            )
            why = frozenset({reason})
            for part in parts:
                keep.extend(_segments(part, tuple(sorted(contacts)), why))
            excluded.extend(_gaps(s, parts, why))
        allowed[:] = keep

    def gain(x: float) -> float:
        g = sample(x).gain
        if g is None:
            raise _Unresolved(x, "Missing normalized signal gain.", "nrz_limit")
        return g

    def ber(x: float) -> float:
        b = sample(x).ber
        if b is None:
            raise _Unresolved(x, "NRZ not applicable inside the bracket.", "nrz_limit")
        return b

    if sample(grid[0]).slope_a_per_w is not None:
        constrain(
            lambda x: -(sample(x).slope_a_per_w or 0.0), 0, "nrz_limit", strict=True
        )
        constrain(gain, 1.0, "nrz_limit")
    if compression is not None:
        constrain(lambda x: sample(x).compression_db, compression, "swing_compression")

    windows = []
    best = None
    for s in allowed:
        parts, minimum = _windows(s, _subgrid(s, grid), ber, target, "ber")
        windows.extend(parts)
        best = minimum if best is None else min(best, minimum)
    return windows, excluded, best


class _Scan:
    """Cache unique trials and keep refinement failures local to their brackets."""

    def __init__(self, evaluate: Callable[[float], _Sample], budget: int) -> None:
        self.evaluate = evaluate
        self.budget = budget
        self.cache: dict[float, _Sample | _Unresolved] = {}
        self.last: float | None = None
        self.windows: list[SearchInterval] = []
        self.excluded: list[SearchInterval] = []
        self.unresolved: list[SearchInterval] = []
        self.failures: dict[float, SearchFailure] = {}
        self.physical: dict[float, SearchInterval] = {}
        self.best: float | None = None

    def sample(self, x: float) -> _Sample:
        if x not in self.cache:
            if len(self.cache) >= self.budget:
                raise _Unresolved(x, "Reached max_evaluations.", "budget")
            try:
                self.cache[x] = self.evaluate(x)
            except PDPointError as exc:
                # This point is known to be impossible. Its neighbours
                # remain unknown until probed, even in a declared domain.
                why = frozenset({"physical_limit"})
                self.physical[x] = SearchInterval(x, x, True, True, why, why)
                self.cache[x] = _Unresolved(x, str(exc), exc.stage, exc.optical_power_w)
            except RuntimeError as exc:
                self.cache[x] = _Unresolved(
                    x,
                    str(exc),
                    getattr(exc, "stage", "evaluation"),
                    getattr(exc, "optical_power_w", None),
                )
        trial = self.cache[x]
        if isinstance(trial, _Unresolved):
            raise trial
        self.last = x if trial.ber is not None else None
        return trial

    def _record(self, exc: _Unresolved) -> None:
        # One failed trial at a shared knot can affect both neighbouring pieces.
        self.failures.setdefault(
            exc.x,
            SearchFailure(exc.x, self.last, exc.stage, exc.optical_power_w, str(exc)),
        )
        self.last = None

    def segment(
        self,
        span: SearchInterval,
        step: float,
        target: float,
        compression: float | None,
    ) -> None:
        try:
            grid = _grid(span, step, self.budget)
        except _Unresolved as exc:
            self._record(exc)
            self.unresolved.append(span)
            return
        pending = [(span, grid)]
        while pending:
            part, points = pending.pop()
            if "unresolved" in part.lower_reasons:
                self.last = None
            try:
                # Probe in increasing OMA before attempting any root in this run.
                for x in points:
                    self.sample(x)
                windows, excluded, best = _solve(
                    part, points, self.sample, target, compression
                )
            except _Unresolved as exc:
                self._record(exc)
                if exc.stage == "budget" or not points[0] <= exc.x <= points[-1]:
                    self.unresolved.append(part)
                    continue
                # Keep the nearest successful grid points as candidates, never
                # as inferred roots. Re-solve the two sides independently.
                left = points[: bisect_left(points, exc.x)]
                right = points[bisect_right(points, exc.x) :]
                why = frozenset({"unresolved"})
                if right:
                    pending.append(
                        (
                            SearchInterval(
                                right[0],
                                part.upper_dbm,
                                True,
                                part.upper_closed,
                                why,
                                part.upper_reasons,
                            ),
                            right,
                        )
                    )
                if left:
                    pending.append(
                        (
                            SearchInterval(
                                part.lower_dbm,
                                left[-1],
                                part.lower_closed,
                                True,
                                part.lower_reasons,
                                why,
                            ),
                            left,
                        )
                    )
                gap = SearchInterval(
                    left[-1] if left else part.lower_dbm,
                    right[0] if right else part.upper_dbm,
                    not left and part.lower_closed,
                    not right and part.upper_closed,
                    why,
                    why,
                )
                if exc.x in self.physical:
                    self.unresolved.extend(_gaps(gap, [self.physical[exc.x]], why))
                else:
                    self.unresolved.append(gap)
                continue
            self.windows.extend(windows)
            self.excluded.extend(excluded)
            if best is not None and (self.best is None or best < self.best):
                self.best = best


def receiver_oma_intervals_dbm(
    target_ber: float,
    er_db: float,
    provider: RangedPDProvider,
    rx: Receiver,
    oma_dbm_min: float = -40.0,
    oma_dbm_max: float = 10.0,
    *,
    expected: Connection,
    limit_to_saturation: bool = False,
    max_modulation_compression_db: float | None = None,
    max_step_db: float = 0.25,
    max_evaluations: int = 10_000,
) -> SearchResult:
    """Search PD-input OMA [dBm] at fixed ER [dB] and expected RX conditions.

    Both ratings apply. Independently select the static P1 reference and a
    maximum DC swing compression [dB]. max_step_db sets the candidate spacing,
    not a guaranteed detectable width. The budget counts distinct OMA trials
    including extrema and crossings. See SearchResult.required_oma_dbm.
    """
    frequency_hz = _frequency(provider, expected, rx, er_db)
    require_scalar(target_ber, "target_ber")
    if not 0 < target_ber < 0.5:
        raise ValueError("target_ber must be between 0 and 0.5.")
    for x in (oma_dbm_min, oma_dbm_max):
        require_scalar(x, "oma_dbm [dBm]")
        try:
            require_positive(dbm_to_watt(float(x)), "OMA [W]")
        except OverflowError as exc:
            raise ValueError("oma_dbm exceeds the representable power range.") from exc
    if oma_dbm_min >= oma_dbm_max:
        raise ValueError("oma_dbm_min must be smaller than oma_dbm_max.")
    require_positive(max_step_db, "max_step_db [dB]")
    if type(max_evaluations) is not int or max_evaluations <= 0:
        raise ValueError("max_evaluations must be a positive integer.")
    if not isinstance(limit_to_saturation, bool):
        raise ValueError("limit_to_saturation must be a boolean.")
    if max_modulation_compression_db is not None:
        require_non_negative(
            max_modulation_compression_db, "max_modulation_compression_db [dB]"
        )
    if not callable(getattr(provider, "range_for_er", None)):
        raise ValueError("Inverse search requires a provider with range_for_er.")
    data = provider.range_for_er(er_db, frequency_hz=frequency_hz)
    if not isinstance(data, PDRange):
        raise ValueError("range_for_er must return PDRange [W].")
    domains, excluded, knots = _project(
        data, er_db, oma_dbm_min, oma_dbm_max, limit_to_saturation
    )

    def evaluate(x: float) -> _Sample:
        case = _case(x, er_db, provider, frequency_hz)
        slope = case.response.dc_slope_a_per_w
        try:
            result = evaluate_receiver(case, rx, expected=expected)
        except NRZDomainError:
            gain = case.response.signal_gain if slope else None
            return _Sample(None, case.modulation_compression_db, gain, slope)
        return _Sample(
            result.ber, case.modulation_compression_db, result.bandwidth_gain, slope
        )

    scan = _Scan(evaluate, max_evaluations)
    for domain in domains:
        scan.last = None
        for part in _segments(domain, knots):
            scan.segment(part, max_step_db, target_ber, max_modulation_compression_db)
    # If the budget expires after a completed segment, the shared knot
    # belongs to the completed window. It is not a BER or physical boundary.
    windows = _join(scan.windows)
    holes = _join(scan.unresolved)
    if holes:
        starts = {w.lower_dbm for w in windows if w.lower_closed}
        ends = {w.upper_dbm for w in windows if w.upper_closed}
        holes = tuple(
            replace(
                h,
                lower_closed=h.lower_closed and h.lower_dbm not in ends,
                upper_closed=h.upper_closed and h.upper_dbm not in starts,
            )
            for h in holes
        )
        low = {h.lower_dbm for h in holes}
        high = {h.upper_dbm for h in holes}
        why = frozenset({"unresolved"})
        windows = tuple(
            replace(
                w,
                lower_reasons=w.lower_reasons
                | (why if w.lower_dbm in high else frozenset()),
                upper_reasons=w.upper_reasons
                | (why if w.upper_dbm in low else frozenset()),
            )
            for w in windows
        )
    return SearchResult(
        intervals=windows,
        excluded_ranges=tuple(
            sorted(
                [*excluded, *scan.excluded, *scan.physical.values()],
                key=lambda s: s.lower_dbm,
            )
        ),
        unresolved_ranges=holes,
        failures=tuple(scan.failures.values()),
        status="partial"
        if scan.unresolved
        else ("no_domain" if scan.best is None else "completed"),
        best_ber=scan.best,
        target_ber=target_ber,
        er_db=er_db,
        rx=rx,
        expected=expected,
        pd_range=data,
        oma_dbm_min=oma_dbm_min,
        oma_dbm_max=oma_dbm_max,
        limit_to_saturation=limit_to_saturation,
        max_modulation_compression_db=max_modulation_compression_db,
        knots_dbm=knots,
        max_step_db=max_step_db,
        max_evaluations=max_evaluations,
        evaluations=len(scan.cache),
    )
