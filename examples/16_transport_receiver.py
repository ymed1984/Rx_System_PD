"""仮想 A・B を同じ RX に接続し、端子値と NRZ の単点結果を比較する。"""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples._transport_demo import devices
from oma_ber import (
    Connection,
    NRZDomainError,
    OpticalInput,
    Receiver,
    TransportPDProvider,
    dbm_to_watt,
    evaluate_receiver,
    static_p1_diagnostics,
)

# RX 側の仕様。例 12 にない基準面、回路 ID、温度は合成例の仮定。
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


def main() -> None:
    """平均 0.5 mW と入射 OMA −8 dBm を別々に評価する。"""
    rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
    mean_trial = OpticalInput(
        source_plane="pd", purpose="平均 0.5 mW", average_power_w=0.5e-3, er_db=6
    )
    oma_trial = OpticalInput(
        source_plane="pd", purpose="OMA −8 dBm", oma_w=dbm_to_watt(-8), er_db=6
    )
    print("例 12 の仮想 PD、暗電流 0 A、ER 6 dB、100 GBd、50 Ω、300 K を仮定")
    print("平均点の負荷込み複素応答、独立白色雑音、雑音伝達 1、雑音帯域 50 GHz")
    for name, pd in devices().items():
        config = pd.conditions
        acquired = Connection(
            optical_plane="PD input",
            electrical_plane="load current",
            circuit_id="20fF",
            bias_v=config.bias_v,
            dc_path_resistance_ohm=config.dc_path_resistance_ohm,
            series_resistance_ohm=config.series_resistance_ohm,
            load_ohm=config.load_ohm,
            temperature_k=300,
            wavelength_m=config.wavelength_m,
        )
        provider = TransportPDProvider(pd, acquired)
        for trial in (mean_trial, oma_trial):
            case = provider.evaluate(trial, frequency_hz=50e9)
            r = evaluate_receiver(case, rx, expected=EXPECTED)
            ber = "アンダーフロー" if r.ber_underflow else f"{r.ber:.6e}"
            print(f"仮想 {name}　{trial.purpose}　{r.signal_method}")
            print(
                f"  DC 差 {case.delta_i_a * 1e6:.6f} µA、50 GHz 利得 {r.bandwidth_gain:.6f}、"
                f"判定差 {r.effective_delta_i_a * 1e6:.6f} µA"
            )
            print(f"  しきい値 {r.threshold_a * 1e6:.6f} µA、Q {r.q_rx:.6f}、BER {ber}")
            if trial is oma_trial:
                diag = static_p1_diagnostics(
                    case.levels, provider, expected=EXPECTED, frequency_hz=50e9
                )
                pc_w = diag.pd_range.static_p1_w
                margin_db = diag.static_p1_margin_db
                if pc_w is None or margin_db is None:
                    print(f"  静的 1 dB 点　{diag.pd_range.static_p1_status}")
                else:
                    print(
                        f"  静的 1 dB 点 {pc_w * 1e3:.6f} mW、"
                        f"光 1 の余裕 {margin_db:+.6f} dB"
                    )

        # 輸送係数はそのままに DC 経路だけを変更し、低周波での適用限界を確認する。
        altered = replace(pd, conditions=replace(config, dc_path_resistance_ohm=500))
        other = TransportPDProvider(
            altered, replace(acquired, dc_path_resistance_ohm=500)
        )
        case = other.evaluate(mean_trial, frequency_hz=1e9)
        try:
            evaluate_receiver(
                case,
                replace(rx, symbol_rate_baud=2e9),
                expected=replace(EXPECTED, dc_path_resistance_ohm=500),
            )
        except NRZDomainError:
            print(
                f"  DC 経路 500 Ω、1 GHz 利得 {case.response.signal_gain:.6f}、NRZ 近似の適用外"
            )


if __name__ == "__main__":
    main()
