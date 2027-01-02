# 80 GHz PD の設計試算と RF 圧縮

[README](../README.md) ｜ [実行例](../examples/11_plot_pd_rf.py) ｜ [静的圧縮の原理](OMA_BER_PHYSICS.md#静的な光電流圧縮)

100 GBd の NRZ/OOK でまず評価する動作点を **PD 入力 OMA −8 dBm** とした。ER 6 dB で平均光パワーは **0.1324 mW**。今回の仮定では、感度側に 5.60 dB、電流差の圧縮側に 6.06 dB の余裕がある。上限は試算用の設計基準であり、素子の絶対最大定格は別途確認する。

80 GHz の帯域を規定した負荷は未確認。下表の 50 Ω は RF 電力換算の仮定で、静的圧縮点 1 mW から実機の印加上限は決められない。予備測定に先立ち、[T12 の開始条件](T12_MEASUREMENT_VALIDATION.md#readiness) に沿って定格と接続を照合する。

![上段は正弦波変調時の RF 出力と圧縮量、下段は NRZ の入力 OMA 範囲と試作時の候補](../tmp/pd_rf.png)

## 設計値と仮定

| 区分 | 設定 |
|---|---|
| PD の設計値 | 低入力時の受光感度 0.9 A/W、3 dB 帯域 80 GHz、静的光電流の 1 dB 圧縮点 $P_c=1$ mW |
| PD の仮定 | 既存の `static_1db` 曲線を使用。高入力時の帯域データがないため、全入力で 80 GHz の単一極とする |
| RF 評価条件 | 50 GHz の正弦波強度変調、変調度 59.85%、基本波電流がすべて理想的な 50 Ω 負荷に流れると仮定 |
| NRZ 評価条件 | 光 0 と光 1 は等確率、ER 6 dB、目標 BER $10^{-12}$、最適しきい値、静的な電流差の圧縮を 1 dB まで許容 |
| 雑音の仮定 | 暗電流 1 nA、TIA 入力換算雑音密度 10 pA/√Hz、RIN −150 dB/Hz。例では雑音帯域 $B_n$ [Hz] をシンボルレート [Bd] の半分と置く |

## どの信号が 1 dB 圧縮するか

| 基準 | 平均光入力 | ピーク光入力 | その点での値 |
|---|---:|---:|---|
| 一定光の静的電流 | 1.0000 mW | 1.0000 mW | 線形時 0.9000 mA、圧縮後 0.8021 mA |
| 正弦波の RF 基本波 | 0.5396 mW | 0.8625 mW | 50 GHz での線形外挿 −28.19 dBm、圧縮後 −29.19 dBm |
| NRZ の電流差 | 0.5345 mW | 0.8544 mW | OMA −1.940 dBm、電流差 0.5132 mA |

一定光の電流は $I(P)$、小さな変調の応答は局所的な傾き $dI/dP$ で決まる。静的曲線が緩やかに曲がると、$I(P)/P$ がまだ大きくても傾きは先に小さくなる。既存モデルでは

```math
k=10^{1/10}-1,\qquad u=1+k(P/P_c)^2,\qquad
I(P)=R_0P\,u^{-1/2},\qquad I'(P)=R_0 u^{-3/2}.
```

したがって $P_c$ で静的電流が 1 dB 圧縮すると、微小変調の基本波は 3 dB 圧縮する。微小変調の 1 dB 点は $P_c \sqrt{(10^{1/30}-1)/k}=0.5551$ mW となる。有限変調時は一周期で通る光入力の範囲も効く。下記の 0.5396 mW はこの曲線に基づく推定値であり、実機の RF 圧縮点を確定するには測定が必要となる。

## RF 基本波を求める方法

正弦波光入力を $P(\theta)=\bar P(1+m\cos\theta)$ とする。$E=10^{6/10}$、$m=(E-1)/(E+1)=0.59848$ とすると、同じ平均光パワーで正弦波の最大・最小が NRZ の光 1・光 0 と一致する。

[RF 計算](../src/oma_ber/rf.py)ではまず静的曲線に対して基本波のピーク電流 $A_1$ [A] を求める。数値計算には部分積分後の右辺を使い、微小変調で直流成分が大きい場合にも桁落ちを抑える。

```math
A_1=\frac{2}{\pi}\int_0^\pi I(P(\theta))\cos\theta\,d\theta
=\frac{2m\bar P}{\pi}\int_0^\pi I'(P(\theta))\sin^2\theta\,d\theta .
```

次に単一極の振幅応答 $H(f,B)=B/\sqrt{B^2+f^2}$ を掛ける。$B$ は平均光入力に対する帯域、$B_0$ は低入力時の帯域。$f$ は実際の変調周波数 [Hz] とする。

```math
I_{\rm pk}=A_1 H(f,B),\qquad I_{\rm lin}=R_0m\bar P\,H(f,B_0),
\qquad P_{\rm RF}=\frac{R_L I_{\rm pk}^2}{2},\qquad
C_{\rm RF}=20\log_{10}\frac{I_{\rm lin}}{I_{\rm pk}} .
```

周波数と変調度を固定し、平均光入力に対する低入力時の外挿から RF 出力が何 dB 下がったかを正値で表す。50 Ω 負荷の電力換算と圧縮の考え方は [Ye Wang の博士論文、3.2.4〜3.2.5 節](https://libra2.lib.virginia.edu/downloads/9880vr180?filename=1_Wang_Ye_2017_PHD.pdf#page=44) を参照。測定で横軸に実測の直流光電流を使う場合、圧縮後の光電流と入力光パワーの対応が必要になる。

固定帯域では $H$ が圧縮比で相殺される。50 GHz の帯域損失 1.432 dB は RF 出力には含まれるが、圧縮量には加算しない。

| 周波数 | RF が 1 dB 圧縮する平均光入力 | そのときの RF 出力 |
|---:|---:|---:|
| 25 GHz | 0.5396 mW | −28.16 dBm |
| 50 GHz | 0.5396 mW | −29.19 dBm |
| 80 GHz | 0.5396 mW | −30.76 dBm |

実機の周波数依存性を確認するには、バイアス、波長、温度、変調度、負荷を揃え、平均光入力を変えながら直流光電流と RF 基本波出力を記録する。とくに 0.54 mW 前後を細かく測る。各入力の小信号帯域が得られれば [`bandwidth_curve`](../src/oma_ber/bandwidth.py) で帯域低下も反映できる。静的曲線と単一極の組合せで説明できない動的な圧縮や負荷回路の影響は、このモデルの範囲外である。

## NRZ での動作点

下限には目標 BER を満たす最小 OMA、上限には $20\log_{10}[R_0\,\mathrm{OMA}/(I_1-I_0)]=1$ dB となる OMA を用いた。光 1 が $P_c$ に届く OMA −1.256 dBm では、電流差の圧縮はすでに 1.336 dB となる。RF と NRZ では波形が異なるため、BER 計算では光 0・1 の電流差と帯域応答だけを使い、RF 圧縮を重ねて掛けない。

| シンボルレート | 仮定した雑音帯域 | 感度側の下限 | 電流差による上限 |
|---:|---:|---:|---:|
| 50 GBd | 25 GHz | −15.721 dBm | −1.940 dBm |
| 100 GBd | 50 GHz | −13.604 dBm | −1.940 dBm |
| 160 GBd | 80 GHz | −11.642 dBm | −1.940 dBm |

100 GBd での区間の中点は −7.77 dBm。試作時に設定しやすい −8 dBm を選ぶと、光 0 は 53.17 µW、光 1 は 211.65 µW、電流差の圧縮は 0.066 dB、帯域応答を含む判定電流差は 120.0 µA となる。雑音帯域を 70 GHz に変更すると下限は −12.821 dBm に移る。実際の TIA の雑音帯域、過負荷、波形の符号間干渉、配線損失を確認してから設計余裕を確定する。

## 再現手順

```bash
uv run --frozen python examples/11_plot_pd_rf.py --save
uv run --frozen pytest tests/test_rf.py tests/test_rf_example.py
```

`rf_1db_input_power_w` は平均光入力 [W] を返す。線形かつ固定帯域の場合や、帯域データの末端までに 1 dB に達しない場合は `None` を返す。`rf_response` は基本波のピーク電流 [A]、負荷電力と線形外挿電力 [W]、圧縮量 [dB] を返す。

```python
from oma_ber import Photodiode, db_to_linear, rf_1db_input_power_w, rf_response, watt_to_dbm

pd = Photodiode(
    responsivity_a_per_w=0.9, dark_current_a=1e-9, bandwidth_3db_hz=80e9,
    saturation_model="static_1db", saturation_power_w=1e-3,
)
er = db_to_linear(6.0)
m = (er - 1) / (er + 1)
for frequency_hz in (25e9, 50e9, 80e9):
    p_w = rf_1db_input_power_w(frequency_hz, m, pd)
    if p_w is not None:
        tone = rf_response(p_w, frequency_hz, m, pd, load_ohm=50)
        print(f"{frequency_hz / 1e9:g} GHz  {p_w * 1e3:.4f} mW  {watt_to_dbm(tone.output_power_w):.2f} dBm")
```
