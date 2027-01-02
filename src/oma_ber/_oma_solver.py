"""Candidate extrema and scalar crossings within one smooth OMA segment."""

from collections.abc import Callable
from math import ceil, isclose, nextafter, ulp

import numpy as np
from scipy.optimize import bisect, brentq, minimize_scalar

from oma_ber._oma_domain import SearchInterval
from oma_ber._validation import require_scalar

_ROOT_DB = 1e-14
_EXTREMUM_DB = 1e-10
_MAX_ITER = 100
_OPEN_OFFSET_DB = 1e-10
_BER_ROOT_RTOL = 1e-6
# At this floor even the 1e-12 equality tolerance is 1e-302, well above
# the binary64 normal minimum. See the two-tail checks in T07b and T09d.
_MIN_TARGET_BER = 1e-290


def _validate_target_ber(target_ber: float) -> None:
    """Check the target before any PD evaluation, including legacy searches."""
    require_scalar(target_ber, "target_ber")
    if not 0 < target_ber < 0.5:
        raise ValueError("target_ber must be between 0 and 0.5.")
    if target_ber < _MIN_TARGET_BER:
        raise ValueError(
            f"target_ber must be at least {_MIN_TARGET_BER:g} for OMA searches "
            "because Gaussian tail probabilities can underflow."
        )


def _tolerance(limit: float, reason: str) -> float:
    """Equality tolerance for a sampled constraint, distinct from root accuracy."""
    if reason == "ber":
        return 1e-12 * min(limit, 0.5 - limit)
    if reason == "nrz_limit":
        return 8 * ulp(1.0)
    return 1e-12


def _active_electrical(limits: tuple[tuple[str, float], ...]) -> frozenset[str]:
    """Compare dimensionless electrical residuals at the actual OMA trial."""
    return frozenset(
        reason for reason, value in limits if abs(value) <= _tolerance(0, reason)
    )


class _Unresolved(Exception):
    """Numerical failure at a candidate OMA, distinct from invalid inputs."""

    def __init__(
        self, x: float, detail: str, stage: str, optical_power_w: float | None = None
    ):
        self.x = x
        self.stage = stage
        self.optical_power_w = optical_power_w
        super().__init__(detail)


def _inside(span: SearchInterval) -> tuple[float, float]:
    # One-sided samples must survive the round trip through W. Retain the
    # mathematical open bound separately, even when the first probe passes.
    delta = min(_OPEN_OFFSET_DB, span.width_db / 4)
    left = span.lower_dbm if span.lower_closed else span.lower_dbm + delta
    right = span.upper_dbm if span.upper_closed else span.upper_dbm - delta
    if (not span.lower_closed and left == span.lower_dbm) or (
        not span.upper_closed and right == span.upper_dbm
    ):
        raise _Unresolved(left, "No representable interior OMA.", "resolution")
    return left, right


def _grid(span: SearchInterval, step: float, budget: int | None = None) -> list[float]:
    left, right = _inside(span)
    if left == right:
        return [left]
    ratio = (right - left) / step
    if budget is not None and ratio > budget:
        raise _Unresolved(left, "Grid exceeds max_evaluations.", "budget")
    count = max(3, ceil(ratio) + 1)
    return np.linspace(left, right, count).tolist()


def _extrema(
    grid: list[float],
    value: Callable[[float], float],
    reason: str,
    minima: dict[float, dict[float, float]] | None = None,
) -> list[tuple[float, float]]:
    """Refine candidate minima and maxima in local dB coordinates."""
    samples = {x: value(x) for x in grid}
    for i, x in enumerate(grid):
        left, right = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
        a, b, c = samples[left], samples[x], samples[right]
        if b <= min(a, c) and b < max(a, c) and (reason != "ber" or b > 0):
            sign = 1
        elif b >= max(a, c) and b > min(a, c) and (reason != "ber" or b < 0.5):
            sign = -1
        else:
            continue
        probes: dict[float, float] = {}

        def objective(shift: float) -> float:
            point = float(x + shift)
            y = value(point)
            if minima is not None and sign == 1:
                probes[point] = y
            return sign * y

        result = minimize_scalar(
            objective,
            bounds=(left - x, right - x),
            method="bounded",
            options={"xatol": _EXTREMUM_DB, "maxiter": _MAX_ITER},
        )
        if not result.success:
            raise _Unresolved(
                float(x + result.x), f"Could not resolve {reason} extremum.", "extremum"
            )
        anchor = x
        if result.fun < sign * b:
            anchor = float(x + result.x)
            samples[anchor] = float(sign * result.fun)
        if minima is not None and probes:
            minima.setdefault(anchor, {}).update(probes)
    return sorted(samples.items())


def _windows(
    span: SearchInterval,
    grid: list[float],
    value: Callable[[float], float],
    limit: float,
    reason: str,
    *,
    refine: bool = True,
    strict: bool = False,
    contacts: set[float] | None = None,
    extra: list[float] | None = None,
    tangent_trials: set[float] | None = None,
    progress: list[SearchInterval] | None = None,
) -> tuple[list[SearchInterval], float]:
    """Find value <= limit on a continuous segment, with ties and tangencies."""
    minima = {} if tangent_trials is not None and not strict else None
    samples = (
        _extrema(grid, value, reason, minima)
        if refine
        else [(x, value(x)) for x in grid]
    )
    if extra:
        # New evidence brackets crossings. It is not another grid on which
        # to launch an extremum search for every near-identical trial.
        known = dict(samples)
        for x in extra:
            if x not in known:
                known[x] = value(x)
        samples = sorted(known.items())
    tolerance = (
        0.0 if strict or (reason == "ber" and not refine) else _tolerance(limit, reason)
    )
    points = [(x, limit if abs(y - limit) <= tolerance else y) for x, y in samples]
    # A peak above target inside a window (including a shared knot) must
    # bracket crossings even if it would round to equality at an edge.
    if progress is not None:
        if not span.lower_reasons and samples[0][1] > limit:
            points[0] = samples[0]
        if not span.upper_reasons and samples[-1][1] > limit:
            points[-1] = samples[-1]
        for i in range(1, len(points) - 1):
            if (
                samples[i][1] > limit
                and max(points[i - 1][1], points[i + 1][1]) <= limit
            ):
                points[i] = samples[i]

    # A contact from the admissible side is still a knot for the next
    # constraint (e.g. a BER dip at a local maximum of loaded gain).
    if contacts is not None:
        for (_, a), (x, b), (_, c) in zip(points, points[1:], points[2:]):
            if a < b == limit and c < b:
                contacts.add(x)

    def crossing(index: int, inside: float) -> float:
        left, right = points[index][0], points[index + 1][0]
        if strict:
            # A zero-slope plateau has many zeros. Locate its edge from the
            # positive-slope side, without normalizing by a zero derivative.
            outside = right if inside == left else left

            def side(x: float) -> int:
                nonlocal outside
                if value(x) < limit:
                    return -1
                outside = x
                return 1

            root, result = bisect(
                side,
                left,
                right,
                xtol=_ROOT_DB,
                maxiter=_MAX_ITER,
                full_output=True,
                disp=False,
            )
            if not result.converged:
                raise _Unresolved(root, "Could not resolve slope boundary.", "crossing")
            # The last bisection probe can be a valid point. An open edge
            # must be on the zero-slope side of the final bracket.
            return float(outside)
        root, result = brentq(
            lambda x: value(x) - limit,
            left,
            right,
            xtol=_ROOT_DB,
            maxiter=_MAX_ITER,
            full_output=True,
            disp=False,
        )
        if not result.converged:
            raise _Unresolved(root, f"Could not resolve {reason} crossing.", "crossing")
        # A gain just outside the admissible side cannot be passed to BER.
        if reason == "nrz_limit" and value(root) > limit + tolerance:
            root = nextafter(root, inside)
        if reason == "ber":
            if not isclose(value(root), limit, rel_tol=_BER_ROOT_RTOL):
                raise _Unresolved(
                    root,
                    "Cannot resolve target_ber at floating-point precision.",
                    "crossing",
                )
        elif abs(value(root) - limit) > tolerance:
            raise _Unresolved(
                root,
                f"Cannot resolve {reason} at floating-point precision.",
                "crossing",
            )
        return float(root)

    windows = []
    why = frozenset({reason})
    start = None
    for i, (x, y) in enumerate(points):
        if y > limit or (strict and y == limit):
            continue
        tie = why if y == limit else frozenset()
        if start is None:
            if i == 0:
                start, closed, reasons = (
                    span.lower_dbm,
                    span.lower_closed,
                    span.lower_reasons | tie,
                )
            else:
                start = x if tie else crossing(i - 1, x)
                closed, reasons = not strict, why
        if i == len(points) - 1:
            end, end_closed, end_reasons = (
                span.upper_dbm,
                span.upper_closed,
                span.upper_reasons | tie,
            )
        elif points[i + 1][1] > limit or (strict and points[i + 1][1] == limit):
            # If the upper crossing runs out of budget, the lower edge and
            # the last admissible sample are still available for verification.
            try:
                end = x if tie else crossing(i, x)
            except _Unresolved as exc:
                if progress is not None and exc.stage == "budget":
                    progress.append(
                        SearchInterval(
                            start, x, closed, True, reasons, frozenset({"unresolved"})
                        )
                    )
                raise
            end_closed, end_reasons = not strict, why
        else:
            continue
        piece = SearchInterval(start, end, closed, end_closed, reasons, end_reasons)
        if piece._nonempty:
            windows.append(piece)
            if progress is not None:
                progress.append(piece)
            if piece.width_db == 0 and minima and tangent_trials is not None:
                # Only probes of this particular minimum can be roundoff
                # copies of its contact. Unrelated equalities are evidence.
                tangent_trials.update(
                    p
                    for p, y in minima.get(start, {}).items()
                    if abs(y - limit) <= tolerance
                )
        start = None
    return windows, min(y for _, y in samples)
