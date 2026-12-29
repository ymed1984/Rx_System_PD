"""Project PD power domains into continuous PD-input OMA ranges."""

from dataclasses import dataclass, replace
from math import inf

from oma_ber.modulation import nrz_levels_from_oma_er
from oma_ber.pd_range import PDRange
from oma_ber.units import watt_to_dbm

# Only for round trips through optical level ratios and dBm at a common bound.
_BOUND_DB = 1e-12


@dataclass(frozen=True)
class SearchInterval:
    """PD-input OMA endpoints [dBm], their inclusion and all active limits."""

    lower_dbm: float
    upper_dbm: float
    lower_closed: bool = True
    upper_closed: bool = True
    lower_reasons: frozenset[str] = frozenset()
    upper_reasons: frozenset[str] = frozenset()

    @property
    def width_db(self) -> float:
        """Return the difference between bounds [dB], including for open ends."""
        return self.upper_dbm - self.lower_dbm

    @property
    def _nonempty(self) -> bool:
        return self.width_db > 0 or (
            self.width_db == 0 and self.lower_closed and self.upper_closed
        )


def _intersect(a: SearchInterval, b: SearchInterval) -> SearchInterval | None:
    lo, hi = max(a.lower_dbm, b.lower_dbm), min(a.upper_dbm, b.upper_dbm)
    if lo - hi > _BOUND_DB:
        return None
    # The same limit can round either side of the opposite search bound.
    # Snap only opposing limits, never two neighbouring pieces of a union.
    if (
        abs(a.lower_dbm - b.upper_dbm) <= _BOUND_DB
        or abs(b.lower_dbm - a.upper_dbm) <= _BOUND_DB
    ):
        hi = lo
    left = [s for s in (a, b) if lo - s.lower_dbm <= _BOUND_DB]
    right = [s for s in (a, b) if s.upper_dbm - hi <= _BOUND_DB]
    piece = SearchInterval(
        lo,
        hi,
        all(s.lower_closed for s in left),
        all(s.upper_closed for s in right),
        frozenset().union(*(s.lower_reasons for s in left)),
        frozenset().union(*(s.upper_reasons for s in right)),
    )
    return piece if piece._nonempty else None


def _gaps(
    outer: SearchInterval, kept: list[SearchInterval], reasons: frozenset[str]
) -> list[SearchInterval]:
    """Complement of sorted disjoint subsets, reversing closure at each cut."""
    if not kept:
        return [
            replace(
                outer,
                lower_reasons=outer.lower_reasons | reasons,
                upper_reasons=outer.upper_reasons | reasons,
            )
        ]
    holes = []
    x, closed, why = outer.lower_dbm, outer.lower_closed, outer.lower_reasons
    for part in kept:
        holes.append(
            SearchInterval(
                x,
                part.lower_dbm,
                closed,
                not part.lower_closed,
                why,
                part.lower_reasons,
            )
        )
        x, closed, why = part.upper_dbm, not part.upper_closed, part.upper_reasons
    holes.append(
        SearchInterval(
            x, outer.upper_dbm, closed, outer.upper_closed, why, outer.upper_reasons
        )
    )
    return [s for s in holes if s._nonempty]


def _join(pieces: list[SearchInterval]) -> tuple[SearchInterval, ...]:
    """Combine results across knots, never across an excluded point."""
    merged: list[SearchInterval] = []
    for part in sorted(pieces, key=lambda s: (s.lower_dbm, s.upper_dbm)):
        if merged:
            prev = merged[-1]
            if prev.upper_dbm == part.lower_dbm and (
                prev.upper_closed or part.lower_closed
            ):
                merged[-1] = SearchInterval(
                    prev.lower_dbm,
                    part.upper_dbm,
                    prev.lower_closed,
                    part.upper_closed,
                    prev.lower_reasons
                    | (part.lower_reasons if prev.width_db == 0 else frozenset()),
                    part.upper_reasons
                    | (prev.upper_reasons if part.width_db == 0 else frozenset()),
                )
                continue
        merged.append(part)
    return tuple(merged)


def _project(
    data: PDRange, er_db: float, lower: float, upper: float, limit_to_saturation: bool
) -> tuple[list[SearchInterval], list[SearchInterval], tuple[float, ...]]:
    unit = nrz_levels_from_oma_er(1.0, er_db)
    search = frozenset({"search"})
    valid = [SearchInterval(lower, upper, True, True, search, search)]
    excluded: list[SearchInterval] = []
    knots: set[float] = set()

    def restrict(domains: list[SearchInterval]) -> None:
        next_valid = []
        for span in valid:
            kept = [s for d in domains if (s := _intersect(span, d)) is not None]
            next_valid.extend(kept)
            reasons = frozenset().union(
                *(
                    d.lower_reasons
                    if d.lower_dbm >= span.upper_dbm
                    else d.upper_reasons
                    for d in domains
                )
            )
            excluded.extend(_gaps(span, kept, reasons or frozenset({"calibration"})))
        valid[:] = next_valid

    for domain, ratio in (
        (data.level0, unit.p0_w),
        (data.level1, unit.p1_w),
        (data.average, unit.pavg_w),
    ):

        def project(w: float, scale: float = ratio) -> float:
            return watt_to_dbm(w / scale) if w else -inf

        restrict(
            [
                SearchInterval(
                    project(i.lower_w),
                    inf if i.upper_w is None else project(i.upper_w),
                    i.lower_closed,
                    i.upper_closed,
                    frozenset({i.lower_reason}),
                    frozenset({i.upper_reason}),
                )
                for i in domain.intervals
            ]
        )
        knots.update(project(w) for w in domain.knots_w if w)

    # Compare optical ratings in W and preserve simultaneous limits.
    limits = {
        name: power / ratio
        for name, power, ratio in (
            ("level1_rating", data.max_level1_power_w, unit.p1_w),
            ("average_rating", data.max_average_power_w, unit.pavg_w),
            ("static_p1", data.static_p1_w if limit_to_saturation else None, unit.p1_w),
        )
        if power is not None
    }
    if limits:
        cap = watt_to_dbm(min(limits.values()))
        reasons = frozenset(
            k for k, w in limits.items() if watt_to_dbm(w) - cap <= _BOUND_DB
        )
        restrict([SearchInterval(-inf, cap, upper_reasons=reasons)])
    return valid, excluded, tuple(sorted(k for k in knots if lower <= k <= upper))


def _segments(
    span: SearchInterval,
    knots: tuple[float, ...],
    internal: frozenset[str] = frozenset(),
) -> list[SearchInterval]:
    """Split at known knots. Each shared point belongs to both pieces."""
    cuts = [
        span.lower_dbm,
        *(k for k in knots if span.lower_dbm < k < span.upper_dbm),
        span.upper_dbm,
    ]
    return [
        SearchInterval(
            a,
            b,
            span.lower_closed if i == 0 else True,
            span.upper_closed if i == len(cuts) - 2 else True,
            span.lower_reasons if i == 0 else internal,
            span.upper_reasons if i == len(cuts) - 2 else internal,
        )
        for i, (a, b) in enumerate(zip(cuts, cuts[1:]))
    ]
