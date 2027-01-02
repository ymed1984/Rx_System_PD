"""Constrained OMA search with diagnostics for incomplete and open domains."""

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import isclose
from typing import Literal

from oma_ber._oma_domain import (
    SearchInterval,
    _gaps,
    _join,
    _project,
    _same_bound,
    _segments,
)
from oma_ber._oma_solver import (
    _BER_ROOT_RTOL,
    _MAX_ITER,
    _Unresolved,
    _active_electrical,
    _grid,
    _inside,
    _tolerance,
    _validate_target_ber,
    _windows,
)
from oma_ber._validation import require_non_negative, require_positive, require_scalar
from oma_ber.applicability import (
    ApplicabilityReport,
    PDApplicability,
    Purpose,
    _report,
    _violations,
)
from oma_ber.pd_range import PDPointError, PDRange, RangedPDProvider, _range_for_er
from oma_ber.pd_types import Acquisition, Connection, NRZDomainError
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
    applicability: ApplicabilityReport | None = None

    @property
    def purpose(self) -> Purpose:
        """Intended use, independent of numerical completion."""
        return self.applicability.purpose if self.applicability else "exploration"

    @property
    def design_high_dbm(self) -> float | None:
        """Design H [dBm] for a verified measured model at this target BER.

        Manual declarations cannot establish provenance. See intervals for
        numerical upper bounds and applicability.provenance_reasons for holds.
        A verified design requires one resolved window of positive
        width with a closed upper edge determined by BER alone.
        """
        if (
            self.purpose != "design"
            or self.applicability is None
            or self.applicability.evidence is None
            or self.applicability.evidence.source != "measured"
            or self.applicability.bound_verification is None
            or self.applicability.bound_verification.target_ber != self.target_ber
            or self.applicability.provenance_reasons
            or self.status != "completed"
            or len(self.intervals) != 1
        ):
            return None
        (w,) = self.intervals
        if w.upper_closed and w.upper_reasons == {"ber"} and w.width_db > 0:
            return w.upper_dbm
        return None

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
    electrical: tuple[tuple[str, float], ...] = ()

    def allowed(self, compression: float | None) -> bool:
        return self.ber is not None and (
            compression is None
            or self.compression_db - compression
            <= _tolerance(compression, "swing_compression")
        )


def _contains(span: SearchInterval, x: float) -> bool:
    return (span.lower_dbm < x or (span.lower_closed and span.lower_dbm == x)) and (
        x < span.upper_dbm or (span.upper_closed and span.upper_dbm == x)
    )


def _subgrid(span: SearchInterval, grid: list[float]) -> list[float]:
    left, right = _inside(span)
    if left == right:
        return [left]
    interior = grid[bisect_right(grid, left) : bisect_left(grid, right)]
    return [left, *(interior or [(left + right) / 2]), right]


@dataclass
class _Partition:
    """Provisional results of one pass, subject to the trial check."""

    windows: list[SearchInterval] = field(default_factory=list)
    excluded: list[SearchInterval] = field(default_factory=list)
    tied: set[float] = field(default_factory=set)


def _solve(
    span: SearchInterval,
    grid: list[float],
    sample: Callable[[float], _Sample],
    target: float,
    compression: float | None,
    extra: set[float],
    result: _Partition,
) -> None:
    """Restrict first to valid gain and swing, then find BER windows."""
    allowed = [span]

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
                tangent_trials=result.tied,
                extra=[x for x in extra if _contains(s, x)],
            )
            why = frozenset({reason})
            for part in parts:
                keep.extend(_segments(part, tuple(sorted(contacts)), why))
            result.excluded.extend(_gaps(s, parts, why))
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

    first = sample(grid[0])
    for i, (reason, _) in enumerate(first.electrical):
        constrain(lambda x, index=i: sample(x).electrical[index][1], 0, reason)
    if first.slope_a_per_w is not None:
        constrain(
            lambda x: -(sample(x).slope_a_per_w or 0.0), 0, "nrz_limit", strict=True
        )
        # A sampled RF null can be an isolated point or part of a plateau.
        # Use the strict boundary search and probe each open side separately.
        if any(sample(x).gain == 0 for x in extra):
            constrain(lambda x: -gain(x), 0, "nrz_limit", strict=True)
        constrain(gain, 1.0, "nrz_limit")
    if compression is not None:
        constrain(lambda x: sample(x).compression_db, compression, "swing_compression")

    for s in allowed:
        _windows(
            s,
            _subgrid(s, grid),
            ber,
            target,
            "ber",
            tangent_trials=result.tied,
            extra=[x for x in extra if _contains(s, x)],
            progress=result.windows,
        )


def _conflicts(
    trials: dict[float, _Sample],
    result: _Partition,
    previous: list[SearchInterval],
    target: float,
    compression: float | None,
) -> list[float]:
    """Check both directions after joining, including all crossing probes."""
    # Only the shared knot can change from a BER edge to an interior
    # point when this part is joined to the preceding part.
    windows = _join([*previous[-1:], *result.windows])
    bad = []
    for x, trial in trials.items():
        w = next((s for s in windows if _contains(s, x)), None)
        if not trial.allowed(compression):
            if w or not any(_contains(s, x) for s in result.excluded):
                bad.append(x)
            continue
        assert trial.ber is not None
        if w:
            # The forward root check applies only at an actual BER edge.
            edge = (x == w.lower_dbm and "ber" in w.lower_reasons) or (
                x == w.upper_dbm and "ber" in w.upper_reasons
            )
            if trial.ber > target and not (
                edge and isclose(trial.ber, target, rel_tol=_BER_ROOT_RTOL)
            ):
                bad.append(x)
        elif x not in result.tied and (
            trial.ber <= target or any(_contains(s, x) for s in result.excluded)
        ):
            bad.append(x)
    return bad


def _prefix(pieces: list[SearchInterval], end: float) -> list[SearchInterval]:
    """Clip a previously solved set to the last verified trial [dBm]."""
    return [
        s
        if s.upper_dbm <= end
        else replace(
            s, upper_dbm=end, upper_closed=True, upper_reasons=frozenset({"unresolved"})
        )
        for s in pieces
        if s.lower_dbm < end or _contains(s, end)
    ]


class _Scan:
    """Cache unique trials and keep refinement failures local to their brackets."""

    def __init__(self, evaluate: Callable[[float], _Sample], budget: int) -> None:
        self.evaluate = evaluate
        self.budget = budget
        self.cache: dict[float, _Sample | _Unresolved] = {}
        self.trials: dict[float, _Sample] = {}
        self.last: float | None = None
        self.windows: list[SearchInterval] = []
        self.excluded: list[SearchInterval] = []
        self.unresolved: list[SearchInterval] = []
        self.failures: dict[float, SearchFailure] = {}
        self.physical: dict[float, SearchInterval] = {}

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
        self.trials[x] = trial
        self.last = x if trial.ber is not None else None
        return trial

    def _resolve(
        self,
        part: SearchInterval,
        points: list[float],
        target: float,
        compression: float | None,
    ) -> tuple[list[SearchInterval], list[SearchInterval]]:
        # Keep candidate extrema on the original grid. Re-bracket only where
        # actual samples contradict a constraint or the joined BER windows.
        # Include zeros seen on the grid or during an earlier attempt before
        # evaluating BER. Later discoveries enter via the same retry loop.
        extra = {
            x for x, t in self.trials.items() if t.gain == 0 and _contains(part, x)
        }
        prior = _Partition()

        def conflicts(result: _Partition) -> list[float]:
            trials = {x: t for x, t in self.trials.items() if _contains(part, x)}
            return _conflicts(trials, result, self.windows, target, compression)

        for _ in range(_MAX_ITER):
            before = len(extra)
            result = _Partition()
            try:
                _solve(part, points, self.sample, target, compression, extra, result)
            except _Unresolved as exc:
                if exc.stage == "budget" and (result.windows or prior.windows):
                    # The interrupted pass may have completed a lower crossing.
                    # Recheck even an earlier pass against the newest evidence.
                    candidate = result if result.windows else prior
                    stop = min([exc.x, *conflicts(candidate)])
                    end = max(
                        (x for x in self.trials if _contains(part, x) and x < stop),
                        default=None,
                    )
                    if end is None:
                        raise
                    if result.windows:
                        end = min(end, result.windows[-1].upper_dbm)
                    self._record(exc)
                    self.unresolved.append(
                        replace(
                            part,
                            lower_dbm=end,
                            lower_closed=False,
                            lower_reasons=frozenset({"unresolved"}),
                        )
                    )
                    return _prefix(candidate.windows, end), _prefix(
                        candidate.excluded, end
                    )
                if exc.stage != "nrz_limit" or exc.x not in self.trials:
                    raise
                # A later stage discovered a forbidden gain or zero slope.
                bad = [exc.x]
            else:
                bad = conflicts(result)
                if not bad:
                    return result.windows, result.excluded
                prior = result
                # Retain already resolved boundaries when a new root splits
                # an adjacent bracket.
                for w in result.windows:
                    if w.lower_closed:
                        extra.add(w.lower_dbm)
                    if w.upper_closed:
                        extra.add(w.upper_dbm)
            ordered = sorted(x for x in self.trials if _contains(part, x))
            for x in bad:
                i = bisect_left(ordered, x)
                extra.update(ordered[max(0, i - 1) : i + 2])
            if len(extra) == before:
                break
        raise _Unresolved(bad[0], "Cannot reconcile OMA trials.", "resolution")

    def _record(self, exc: _Unresolved) -> None:
        # One failed trial at a shared knot can affect both neighbouring pieces.
        self.failures.setdefault(
            exc.x,
            SearchFailure(exc.x, self.last, exc.stage, exc.optical_power_w, str(exc)),
        )
        self.last = None

    def _separate_rf_zeros(self) -> None:
        """Keep known RF nulls out of unresolved spans, even on a budget stop."""
        zeros = {
            x for x, t in self.cache.items() if isinstance(t, _Sample) and t.gain == 0
        }
        if not zeros:
            return
        why = frozenset({"nrz_limit"})
        nulls = []
        other = []
        for s in self.excluded:
            if (s.lower_closed and s.lower_dbm in zeros) or (
                s.upper_closed and s.upper_dbm in zeros
            ):
                nulls.append(
                    replace(
                        s,
                        lower_reasons=s.lower_reasons | why,
                        upper_reasons=s.upper_reasons | why,
                    )
                )
            else:
                other.append(s)

        # An incomplete piece establishes only the individual sampled zeros.
        unresolved = []
        ordered = sorted(zeros)
        for s in self.unresolved:
            start = bisect_left(ordered, s.lower_dbm)
            stop = bisect_right(ordered, s.upper_dbm)
            points = [
                SearchInterval(x, x, True, True, why, why)
                for x in ordered[start:stop]
                if _contains(s, x)
            ]
            nulls.extend(points)
            unresolved.extend(_gaps(s, points, why) if points else [s])
        self.unresolved = unresolved
        # Both sides of a shared knot can report the very same closed null.
        self.excluded = [*other, *_join(nulls)]

    def segment(
        self,
        span: SearchInterval,
        step: float,
        target: float,
        compression: float | None,
    ) -> None:
        self.trials.clear()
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
                windows, excluded = self._resolve(part, points, target, compression)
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
    purpose: Purpose = "exploration",
    applicability: PDApplicability | None = None,
) -> SearchResult:
    """Search PD-input OMA [dBm] at fixed ER [dB] and expected RX conditions.

    Require 1e-290 <= target_ber < 0.5 before requesting the PD range.
    Both ratings apply. An explicitly requested but unknown static 1 dB
    point [W] raises ValueError before any OMA trial. The maximum DC swing
    compression [dB] is independent. max_step_db sets the candidate spacing,
    not a guaranteed detectable width. The budget counts distinct OMA trials
    including extrema and crossings. See SearchResult.required_oma_dbm.
    Sampled complex RF zeros are excluded as nrz_limit. The positive-gain
    regions on either side are searched independently.
    Exploration preserves numerical predictions beyond optical calibration.
    Validation requires a registered target. Design intersects the declared
    calibration, BER verification and ratings at this connection. Returned
    intervals are numerical even when purpose is design.
    """
    _validate_target_ber(target_ber)
    frequency_hz = _frequency(provider, expected, rx, er_db)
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
    data = _range_for_er(provider, er_db, frequency_hz)
    report = _report(
        purpose,
        applicability,
        expected,
        frequency_hz,
        er_db,
        rx,
        provider,
        target_ber,
    )
    domains, excluded, knots = _project(
        data,
        er_db,
        oma_dbm_min,
        oma_dbm_max,
        limit_to_saturation,
        restrictions=report.restrictions,
        extra_knots=report.knots_dbm,
    )

    acquisitions: set[Acquisition | None] = set()

    def evaluate(x: float) -> _Sample:
        case = _case(x, er_db, provider, frequency_hz)
        # Include intermediate probes even when a later constraint vetoes BER.
        acquisitions.add(case.acquisition)
        slope = case.response.dc_slope_a_per_w
        electrical = report._electrical(case)
        if electrical and _violations(electrical):
            # Keep the terminal state for finding the limit, without treating
            # an out-of-scope receiver decision as a candidate for best BER.
            expected.require_match(case.connection)
            return _Sample(
                None, case.modulation_compression_db, None, slope, electrical
            )
        try:
            result = evaluate_receiver(case, rx, expected=expected)
        except NRZDomainError:
            gain = case.response.signal_gain if slope else None
            return _Sample(
                None, case.modulation_compression_db, gain, slope, electrical
            )
        return _Sample(
            result.ber,
            case.modulation_compression_db,
            result.bandwidth_gain,
            slope,
            electrical,
        )

    scan = _Scan(evaluate, max_evaluations)

    def ber_edge(
        w: SearchInterval, domain: SearchInterval, *, upper: bool
    ) -> tuple[bool, frozenset[str]]:
        x, closed, reasons = w._edge(upper=upper)
        if not closed or "ber" not in reasons:
            return closed, reasons
        trial = scan.cache.get(x)
        if isinstance(trial, _Sample):
            reasons |= _active_electrical(trial.electrical)

        # Compare only with the corresponding edge of this continuous domain.
        bound, included, limits = domain._edge(upper=upper)
        if not _same_bound(x, bound):
            return closed, reasons
        if not _same_bound(x, oma_dbm_max if upper else oma_dbm_min):
            limits -= {"search"}
        if x != bound and len(limits) > 1:
            # Ties are not transitive. Recheck grouped limits at the root
            # with the single-point projection, without another PD trial.
            at_root, _, _ = _project(
                data, er_db, x, x, limit_to_saturation, restrictions=report.restrictions
            )
            if at_root:
                limits &= frozenset().union(
                    *(s.upper_reasons if upper else s.lower_reasons for s in at_root)
                )
        return included, reasons | limits

    resolved: list[SearchInterval] = []
    for domain in domains:
        scan.last = None
        first = len(scan.windows)
        for part in _segments(domain, knots):
            scan.segment(part, max_step_db, target_ber, max_modulation_compression_db)
        # An internal knot may separate a crossing from a nearby outer bound.
        # Apply the bound's closure after joining, without moving the root.
        for w in _join(scan.windows[first:]):
            lower_closed, lower_reasons = ber_edge(w, domain, upper=False)
            upper_closed, upper_reasons = ber_edge(w, domain, upper=True)
            window = replace(
                w,
                lower_closed=lower_closed,
                lower_reasons=lower_reasons,
                upper_closed=upper_closed,
                upper_reasons=upper_reasons,
            )
            if window._nonempty:
                resolved.append(window)
    scan._separate_rf_zeros()
    # If the budget expires after a completed segment, the shared knot
    # belongs to the completed window. It is not a BER or physical boundary.
    windows = tuple(resolved)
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
    best = min(
        (
            t.ber
            for t in scan.cache.values()
            if isinstance(t, _Sample)
            and t.ber is not None
            and t.allowed(max_modulation_compression_db)
        ),
        default=None,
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
        else ("no_domain" if best is None else "completed"),
        best_ber=best,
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
        applicability=replace(report, acquisitions=frozenset(acquisitions)),
    )
