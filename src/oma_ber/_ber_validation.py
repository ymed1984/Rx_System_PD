"""T12 binomial counts and the single-valley synthetic exercise."""

from math import isfinite

from scipy.special import betaincinv, betainccinv


def count_interval(
    errors: int, bits: int, comparisons: int, *, alpha: float = 0.05
) -> tuple[float, float]:
    """両側の正確二項区間。系列内の比較点数で両裾の確率を補正する。"""
    if not all(type(n) is int for n in (errors, bits, comparisons)) or not (
        0 <= errors <= bits and bits > 0 and comparisons > 0
    ):
        raise ValueError("誤り数・有効ビット数・比較点数を確認してください。")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    tail = alpha / (2 * comparisons)
    lo = float(betaincinv(errors, bits - errors + 1, tail)) if errors else 0.0
    hi = float(betainccinv(errors + 1, bits - errors, tail)) if errors < bits else 1.0
    if not 0 <= lo <= hi <= 1:
        raise ValueError("BER 信頼区間の計算が未収束です。")
    return lo, hi


def counted_ber(
    errors: int, bits: int, comparisons: int, *, alpha: float, target_ber: float
) -> dict:
    """Classify one point using the planned family size, including missing points."""
    lo, hi = count_interval(errors, bits, comparisons, alpha=alpha)
    return dict(
        lower_ber=lo,
        upper_ber=hi,
        state="below"
        if hi <= target_ber
        else "above"
        if lo > target_ber
        else "uncertain",
    )


def brackets(rows: list[dict]) -> dict:
    """等間隔の合成掃引から単一の谷の両境界候補 [dBm] を独立に返す。"""
    empty = {"low_dbm": None, "high_dbm": None}
    if not rows or any(r["state"] not in ("below", "above", "uncertain") for r in rows):
        return empty
    x = [r["oma_dbm"] for r in rows]
    if not all(isfinite(v) for v in x) or any(
        abs(b - a - 0.1) > 1e-10 for a, b in zip(x, x[1:])
    ):
        return empty
    good = [i for i, r in enumerate(rows) if r["state"] == "below"]
    bad = [i for i, r in enumerate(rows) if r["state"] == "above"]
    if not good or any(good[0] < i < good[-1] for i in bad):
        return empty
    left = [i for i in bad if i < good[0]]
    right = [i for i in bad if i > good[-1]]
    return {
        "low_dbm": [x[left[-1]], x[good[0]]] if left else None,
        "high_dbm": [x[good[-1]], x[right[0]]] if right else None,
    }


def compare_interval(
    error: tuple[float, float], uncertainty: float, tolerance: float | None
) -> str:
    """同じ単位の符号付き誤差区間、追加の拡張不確かさ、両側許容幅による演習用判定。"""
    lo, hi = error
    if (
        not all(isfinite(v) for v in (lo, hi, uncertainty))
        or lo > hi
        or uncertainty < 0
    ):
        raise ValueError("誤差区間または不確かさが不正です。")
    if tolerance is None:
        return "pending"
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("許容幅は正の有限値が必要です。")
    if lo - uncertainty >= -tolerance and hi + uncertainty <= tolerance:
        return "inside"
    if lo - uncertainty > tolerance or hi + uncertainty < -tolerance:
        return "outside"
    return "pending"
