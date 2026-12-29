"""固定した輸送係数で、仮想 A・B の受信 OMA 範囲と暗電流の影響を比べる。"""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples._transport_demo import devices
from oma_ber import (
    Connection,
    Photodiode,
    Receiver,
    SearchResult,
    TransportPD,
    TransportPDProvider,
    receiver_oma_intervals_dbm,
    required_oma_dbm,
)

# 例 16 と同じ RX 試験仕様。基準面、回路 ID、温度は例示用の仮定。
EXPECTED = Connection(
    optical_plane="PD input",
    electrical_plane="load current",
    circuit_id="20fF",
    bias_v=1.5,
    dc_path_resistance_ohm=10,
    series_resistance_ohm=10,
    load_ohm=50,
    temperature_k=300,
    wavelength_m=1550e-9,
)
RX = Receiver(50e9, 10e-12, -150, symbol_rate_baud=100e9)
DARK_A = (0.0, 1e-9, 1e-6, 10e-6, 100e-6)


def transport_search(
    pd: TransportPD,
    dark_current_a: float,
    *,
    compensate_drop: bool = False,
    max_compression_db: float | None = None,
    limit_to_saturation: bool = False,
) -> SearchResult:
    """例 12 の係数を固定し、指定暗電流 [A] で成立する受信 OMA [dBm] を返す。"""
    # 対照計算だけ電源を R_D * I_dark [V] 上げ、暗時接合電圧を一定に保つ。
    config = pd.conditions
    offset_v = config.dc_path_resistance_ohm * dark_current_a if compensate_drop else 0
    cfg = replace(
        config, dark_current_a=dark_current_a, bias_v=config.bias_v + offset_v
    )
    acquired = Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="20fF",
        bias_v=cfg.bias_v,
        dc_path_resistance_ohm=cfg.dc_path_resistance_ohm,
        series_resistance_ohm=cfg.series_resistance_ohm,
        load_ohm=cfg.load_ohm,
        temperature_k=300,
        wavelength_m=cfg.wavelength_m,
    )
    expected_v = EXPECTED.bias_v
    if compensate_drop:
        expected_v += EXPECTED.dc_path_resistance_ohm * dark_current_a
    provider = TransportPDProvider(replace(pd, conditions=cfg), acquired)
    return receiver_oma_intervals_dbm(
        1e-12,
        6,
        provider,
        RX,
        expected=replace(EXPECTED, bias_v=expected_v),
        max_modulation_compression_db=max_compression_db,
        limit_to_saturation=limit_to_saturation,
    )


def _minimum(result: SearchResult) -> float:
    if result.status != "completed" or result.required_oma_dbm is None:
        raise RuntimeError(
            f"比較条件を満たす最小 OMA が未確定　{result.status} {result.failures}"
        )
    return result.required_oma_dbm


def main() -> None:
    """成立区間 [dBm] と 0 A からの感度ペナルティ [dB] を表示する。"""
    models = devices()  # A・B を 0 A で各 1 回だけ校正する。
    print("仮想 PD　ER 6 dB、100 GBd、雑音帯域 50 GHz、目標 BER 1e-12")
    print("外部逆バイアス 1.5 V、DC 経路 10 Ω、RF 経路 60 Ω、探索 −40〜+10 dBm")
    print("暗電流 0 A の成立区間 [dBm]　最大刻み 0.25 dB、検出幅の保証なし")
    for name, pd in models.items():
        for cap, static_limit in ((None, False), (1.0, False), (None, True)):
            s = transport_search(
                pd, 0, max_compression_db=cap, limit_to_saturation=static_limit
            )
            _minimum(s)
            for w in s.intervals:
                left = "[" if w.lower_closed else "("
                right = "]" if w.upper_closed else ")"
                print(
                    f"  {name}　{left}{w.lower_dbm:.9f}, {w.upper_dbm:.9f}{right}"
                    f"　上端 {', '.join(sorted(w.upper_reasons))}　{s.status}"
                )

    print("従来型は暗ショット雑音のみ、A・B は暗電流による電圧降下も含む")
    print("各列とも 必要 OMA [dBm]（0 A からの増分 [dB]）")
    print("暗電流 [A]　従来型　　　　　　　　　　　仮想 A　　　　　　　　　　　仮想 B")
    rows = {}
    for dark in DARK_A:
        static = Photodiode(
            0.9, dark, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
        )
        row = {"従来型": required_oma_dbm(1e-12, 6, static, RX)}
        for name, pd in models.items():
            row[name] = _minimum(transport_search(pd, dark))
        rows[dark] = row
    base = rows[0.0]
    for dark, row in rows.items():
        print(
            f"{dark:8g}　"
            + "　".join(f"{x:.10f} ({x - base[k]:+.9f})" for k, x in row.items())
        )

    print("100 µA の対照計算　外部電圧を 1 mV 上げて暗時接合電圧を復元")
    for name, pd in models.items():
        control = _minimum(transport_search(pd, 100e-6, compensate_drop=True))
        print(
            f"  {name}　雑音のみ {control - base[name]:.9f} dB、"
            f"電圧降下による追加分 {rows[100e-6][name] - control:.9f} dB"
        )


if __name__ == "__main__":
    main()
