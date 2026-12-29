"""Candidate extrema and scalar crossings within one smooth OMA segment."""

from collections.abc import Callable
from math import ceil, isclose, nextafter, ulp

import numpy as np
from scipy.optimize import bisect, brentq, minimize_scalar

from oma_ber._oma_domain import SearchInterval

_ROOT_DB = 1e-14
_EXTREMUM_DB = 1e-10
_MAX_ITER = 100
_OPEN_OFFSET_DB = 1e-10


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
    grid: list[float], value: Callable[[float], float], reason: str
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
        result = minimize_scalar(
            lambda shift: sign * value(float(x + shift)),
            bounds=(left - x, right - x),
            method="bounded",
            options={"xatol": _EXTREMUM_DB, "maxiter": _MAX_ITER},
        )
        if not result.success:
            raise _Unresolved(
                float(x + result.x), f"Could not resolve {reason} extremum.", "extremum"
            )
        if result.fun < sign * b:
            samples[float(x + result.x)] = float(sign * result.fun)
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
) -> tuple[list[SearchInterval], float]:
    """Find value <= limit on a continuous segment, with ties and tangencies."""
    samples = _extrema(grid, value, reason) if refine else [(x, value(x)) for x in grid]
    if strict:
        tolerance = 0.0
    elif reason == "ber":
        tolerance = 1e-12 * min(limit, 0.5 - limit) if refine else 0
    elif reason == "nrz_limit":
        tolerance = 8 * ulp(1.0)
    else:
        tolerance = 1e-12
    points = [(x, limit if abs(y - limit) <= tolerance else y) for x, y in samples]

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
            root, result = bisect(
                lambda x: -1 if value(x) < limit else 1,
                left,
                right,
                xtol=_ROOT_DB,
                maxiter=_MAX_ITER,
                full_output=True,
                disp=False,
            )
            if not result.converged:
                raise _Unresolved(root, "Could not resolve slope boundary.", "crossing")
            return float(root)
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
            if not isclose(value(root), limit, rel_tol=1e-6):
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
            end = x if tie else crossing(i, x)
            end_closed, end_reasons = not strict, why
        else:
            continue
        piece = SearchInterval(start, end, closed, end_closed, reasons, end_reasons)
        if piece._nonempty:
            windows.append(piece)
        start = None
    return windows, min(y for _, y in samples)
