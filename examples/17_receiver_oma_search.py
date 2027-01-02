"""従来型の仮想 PD で単純掃引と 3 種類の OMA 上限を比較する。"""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    Connection,
    Photodiode,
    Receiver,
    StaticPDProvider,
    receiver_oma_intervals_dbm,
    receiver_sweep_oma,
)


def main() -> None:
    """例 11 と同じ入力で、受信 OMA [dBm] と暗電流 [A] の影響を示す。"""
    acquired = Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="synthetic-80GHz",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )
    # RX が要求する接続条件は仮想 PD の特性取得条件と別に指定する。
    expected = Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="synthetic-80GHz",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )
    pd = Photodiode(
        0.9, 1e-9, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
    )
    provider = StaticPDProvider(pd, acquired)
    rx = Receiver(50e9, 10e-12, -150, symbol_rate_baud=100e9)
    print("仮想 PD　ER 6 dB、100 GBd、雑音帯域 50 GHz、暗電流 1 nA")
    rows = receiver_sweep_oma([-15, -13, -8], 6, provider, rx, expected=expected)
    for row in rows:
        print(
            f"受信 OMA {row.oma_dbm:+.0f} dBm　Q {row.result.q_rx:.4f}　BER {row.result.ber:.6g}"
        )

    # 逆算の対応範囲は 1e-290 <= target_ber < 0.5。順算の BER は 0 に丸まる場合がある。
    target_ber = 1e-12
    print(
        f"目標 BER {target_ber:g}、探索範囲 −40〜+10 dBm。+10 dBm は探索を止めた位置です。"
    )
    for label, static, swing_db in (
        ("電流差圧縮 1 dB 以下", False, 1.0),
        ("光 1 が 1 mW 以下", True, None),
        ("任意制約なし", False, None),
    ):
        s = receiver_oma_intervals_dbm(
            target_ber,
            6,
            provider,
            rx,
            expected=expected,
            limit_to_saturation=static,
            max_modulation_compression_db=swing_db,
        )
        print(
            f"{label}　{s.status}、最大刻み {s.max_step_db:g} dB、"
            f"{s.evaluations}/{s.max_evaluations} 点、検出幅の保証なし"
        )
        for w in s.intervals:
            left, right = (
                ("[" if w.lower_closed else "("),
                ("]" if w.upper_closed else ")"),
            )
            print(
                f"  {left}{w.lower_dbm:.9f}, {w.upper_dbm:.9f}{right} dBm　"
                f"下端 {', '.join(sorted(w.lower_reasons))}、上端 {', '.join(sorted(w.upper_reasons))}"
            )

    print("静的 PD で暗ショット雑音だけを変更した場合の必要 OMA")
    for dark_a in (0, 1e-9, 1e-6, 10e-6, 100e-6):
        fixed = StaticPDProvider(replace(pd, dark_current_a=dark_a), acquired)
        s = receiver_oma_intervals_dbm(target_ber, 6, fixed, rx, expected=expected)
        x = s.required_oma_dbm
        minimum = "最小値を確定できません" if x is None else f"{x:.10f} dBm"
        print(f"  {dark_a:g} A　{minimum}　{s.status}")


if __name__ == "__main__":
    main()
