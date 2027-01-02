"""T09c・T12c の合成計数。実在の光源、定格、予備測定の値は含まない。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import oma_ber as ob

BITS = 10**14


def synthetic_series() -> ob.BERSeries:
    """合成した受信 OMA 掃引の接続、観測系列と判定条件を返す。"""
    connection = ob.Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="demo",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )
    parent = ob.TransportSeries(
        protocol_id="p3-demo",
        condition_id="50ohm",
        dataset_id="synthetic",
        run_id="count-1",
        group_id="held-out",
        replicate_id="1",
        branch_id="fixed",
        calibration_id="demo-v1",
        raw_id="log-1",
        acquisition=ob.Acquisition(
            device_id="demo",
            source="synthetic",
            role="validation",
            connection=connection,
        ),
    )
    return ob.BERSeries(
        parent=parent,
        er_db=6,
        rx=ob.Receiver(50e9, 1e-12, symbol_rate_baud=100e9),
        decision_id="midpoint",
        direction="increasing",
    )


def rehearse() -> dict:
    """受信 OMA 0〜1.3 dBm で、二項区間を使って L・H [dBm] と W [dB] を求める。"""
    series = synthetic_series()
    plan = ob.BERWindowPlan(
        series=series,
        grid=tuple((f"p{i}", i / 10, BITS) for i in range(14)),
        target_ber=1e-12,
        alpha=0.05,
        criterion_revision="demo-v1",
        # この例だけの仮定。実測では事前に決めた最大刻みと予備系列の参照を指定する。
        max_step_db=0.1,
        continuity_basis="demo-pilot-1",
        monotonicity_basis="demo-pilot-2",
    )
    # p2 は欠測。p8 は谷の内部、p11 は下端の未確定点。p13 では定格で停止。
    errors = {
        0: 200,
        1: 0,
        3: 200,
        4: 0,
        5: 0,
        6: 200,
        7: 0,
        8: 100,
        9: 0,
        10: 200,
        11: 100,
        12: 0,
    }
    points = tuple(
        ob.BERCountPoint(
            series=series, point_id=f"p{i}", oma_dbm=i / 10, bits=BITS, errors=k
        )
        for i, k in errors.items()
    )
    stop = ob.BERCountPoint(
        series=series, point_id="p13", oma_dbm=1.3, exclusion="rating"
    )
    return ob.observed_ber_windows(plan, (*points, stop))


def main() -> None:
    """成立候補と保留理由を区間ごとに表示する。"""
    print("合成計数による区間候補。実機の合否は保留。")
    for w in rehearse()["windows"]:
        width = w["width_db"]
        text = (
            f"[{width[0]:.2f}, {width[1]:.2f}] dB"
            if width is not None
            else f"保留（{', '.join(w['width_hold_reasons'])}）"
        )
        low = f"{w['low_dbm']} dBm" if w["low_dbm"] else "保留"
        high = f"{w['high_dbm']} dBm" if w["high_dbm"] else "保留"
        print(f"区間 {w['window_id']}　L {low}、H {high}、W {text}")
        if w["practical_high_dbm"] is not None:
            print(f"  定格停止前の最終成立点 {w['practical_high_dbm']} dBm")


if __name__ == "__main__":
    main()
