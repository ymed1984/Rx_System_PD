# OMA–BER 計算の実装と再現手順

[物理原理編](OMA_BER_PHYSICS.md) ｜ [README](../README.md) ｜ 対象実装 [65ed383](https://github.com/ymed1984/Rx_System_PD/commit/65ed3831b760a0f50fa0db60ccb6324ad881960f)

この資料では、光入力から BER を求める順算と、目標 BER から OMA の範囲を求める逆算を再現する。物理的な前提や式の導出は原理編に、関数、引数、返り値、数値計算上の注意は本編にまとめた。

| 目的 | 入口 |
|---|---|
| 動作例を走らせたい | [最初の実行](#最初の実行) |
| 原理とソース、テストを照合したい | [モジュール対応表](#モジュール対応表) |
| 静的圧縮や帯域特性を有効にしたい | [入力の組合せ](#入力の組合せ) |
| 図に使った計算値を再現したい | [再現コード](#再現コード)・[照合値](#照合値) |
| 返り値の意味や上限を知りたい | [結果の読み方](#結果の読み方)・[区間の端点](#区間の端点) |
| 計算の安定性や異常値を調べたい | [数値計算の要点](#数値計算の要点)・[検証と切り分け](#検証と切り分け) |

## 最初の実行

Python 3.12 以上と `uv` を使用する。リポジトリのルートで次を実行すると、線形 PD の単点計算、目標 BER からの逆算、帯域低下の比較を順に確認できる。

```bash
uv sync --frozen
uv run --frozen python examples/01_nrz_oma_to_ber.py
uv run --frozen python examples/04_required_oma.py
uv run --frozen python examples/10_plot_pd_bandwidth.py
```

例 04 は目標 BER `1e-6` で **−17.169 dBm**。例 10 は `1e-12` で条件ごとの OMA 範囲を表示する。既定ではグラフを画面表示せず、ファイルも保存しない。下の再現コードは後者の条件で計算する。

## モジュール対応表

公開 API は [`oma_ber.__init__`](../src/oma_ber/__init__.py) から読み込める。作図関数は [`oma_ber.plotting`](../src/oma_ber/plotting.py) から直接読み込む。

| 対象 | 主な実装 | 対応するテストと原理 |
|---|---|---|
| dBm ⇄ W、dB ⇄ 線形、RIN | [units.py](../src/oma_ber/units.py) の `dbm_to_watt`、`watt_to_dbm`、`db_to_linear`、`linear_to_db`、`rin_db_per_hz_to_linear` | [単位換算](../tests/test_units.py)・[単位の使い分け](OMA_BER_PHYSICS.md#光レベルと単位) |
| 送信端から PD 入力端への換算 | [link_budget.py](../src/oma_ber/link_budget.py) の `pd_input_oma_dbm` | [損失と余裕](../tests/test_link_budget.py) |
| OMA と ER からの光レベル復元 | [modulation.py](../src/oma_ber/modulation.py) の `nrz_levels_from_oma_er` → `NRZLevels` | [光レベル](../tests/test_modulation.py)・[換算式](OMA_BER_PHYSICS.md#光レベルと単位) |
| PD と受信器の設定 | [photodiode.py](../src/oma_ber/photodiode.py) の `Photodiode`、`BandwidthPoint`、[receiver.py](../src/oma_ber/receiver.py) の `Receiver` | [物理量の検証](../tests/test_validation.py)・[受光感度](OMA_BER_PHYSICS.md#光子から電流へ) |
| Phase 1　光入力の基準と定格 | [saturation.py](../src/oma_ber/saturation.py) の `saturation_levels`、`input_power_margins_db`、`oma_power_limit_dbm` | [圧縮点と定格](../tests/test_saturation.py)・[共通基準](OMA_BER_PHYSICS.md#圧縮点と入力余裕) |
| Phase 2　各レベルの静的圧縮 | [saturation.py](../src/oma_ber/saturation.py) の `photocurrent_a`、`differential_responsivity_a_per_w` | [電流と傾き](../tests/test_saturation.py)・[静的な光電流圧縮](OMA_BER_PHYSICS.md#静的な光電流圧縮) |
| レベル別の雑音 | [noise.py](../src/oma_ber/noise.py) の `shot_noise_rms_a`、`tia_noise_rms_a`、`rin_noise_rms_a`、`total_noise_rms_a` | [雑音](../tests/test_noise.py)・[雑音の内訳](OMA_BER_PHYSICS.md#雑音の内訳) |
| Phase 3　信号の帯域低下 | [bandwidth.py](../src/oma_ber/bandwidth.py) の `effective_bandwidth_hz`、`nrz_bandwidth_gain` | [補間と BER](../tests/test_bandwidth.py)・[信号帯域と判定電流](OMA_BER_PHYSICS.md#信号帯域と判定電流) |
| しきい値、受信 Q、BER | [ber.py](../src/oma_ber/ber.py) の `optimum_threshold`、`ber_for_threshold`、`q_from_levels`、`ber_from_gaussian_levels` | [誤り方向としきい値](../tests/test_ber.py)・[判定と誤り確率](OMA_BER_PHYSICS.md#判定と誤り確率) |
| 単点、掃引、必要 OMA、区間 | [sweep.py](../src/oma_ber/sweep.py) の `calculate_ber_from_oma`、`sweep_oma`、`required_oma_dbm`、`oma_intervals_dbm` | [順算と逆算](../tests/test_sweep.py)・[受信可能範囲](OMA_BER_PHYSICS.md#受信可能範囲の読み方) |

## 入力の組合せ

### 独立に選べる三つの設定

1. **入力定格**は `max_level1_power_w`、`max_average_power_w` で指定する。両方とも任意で、単位は PD 入力端の W。データシートなどで別の定格が与えられた場合に使う。単点計算は超過分を負の余裕で返し、逆算は定格を必ず守る。
2. **静的圧縮**は `saturation_model="static_1db"` と正の `saturation_power_w` [W] で有効になる。`"linear"` が既定。線形モードで `saturation_power_w` だけを指定しても動作は変わらない。
3. **信号帯域の効果**は `Receiver.symbol_rate_baud` [Bd] で有効にする。静的圧縮の有無とは独立なので、直流応答は線形のまま帯域だけが低下する PD も評価できる。

| `bandwidth_3db_hz` | `bandwidth_curve` | `symbol_rate_baud` | BER 計算での動作 |
|---|---|---|---|
| 未指定または正値 | 空 | 未指定 | 利得 1。以前の線形・静的圧縮モデルを再現 |
| 正値 | 空 | 正値 | 低入力時の帯域で固定し、単一極の利得を適用 |
| 正値 | 指定あり | 正値 | 平均光パワーで帯域を補間し、単一極の利得を適用 |
| 未指定 | 指定あり | 任意 | `Photodiode` 作成時に `ValueError` |
| 未指定 | 空 | 正値 | 信号帯域の指定がないため計算時に `ValueError` |
| 正値 | 指定あり | 未指定 | BER 計算時に `ValueError`。帯域の補間だけなら実行可 |

`bandwidth_curve` は `BandwidthPoint(average_power_w, bandwidth_3db_hz)` のタプルで、0 W の点は `Photodiode.bandwidth_3db_hz` から補う。追加する点はパワーが正で厳密な昇順、帯域が正で非増加でなければならない。値は W と Hz で渡す。横軸が対数表示でも補間自体は線形である。

### その他の入力

- `oma_dbm` は PD 入力端の OMA [dBm]。送信 OMA を使う場合は先に `pd_input_oma_dbm(-6.0, [3.0, 2.0], margin_db=1.0)` のように換算する。この例は −12 dBm になる。損失と余裕は非負の dB で与える。
- `er_db` は正の dB 値。`er_db=6.0` の線形比は約 3.981。`nrz_levels_from_oma_er` が受け取る OMA の単位は W。
- `responsivity_a_per_w` は正の低入力時受光感度 [A/W]。`dark_current_a` は非負の暗電流の大きさ [A]。`capacitance_f`、`return_loss_db`、`bias_v` は現状では記録用で、変更しても曲線や雑音は自動再計算されない。
- `noise_bandwidth_hz` は正の等価雑音帯域 [Hz]。`input_current_noise_density_a_per_sqrt_hz` は非負の TIA 入力換算電流雑音密度 [A/√Hz]。`rin_db_per_hz=None` は RIN 無効。`0.0` は線形値 1 /Hz を意味する。
- 物理入力には有限値を使う。`Photodiode`、`Receiver`、`BandwidthPoint` は変更不可のデータクラスなので、条件比較には `dataclasses.replace` が使える。

## 再現コード

以下は独立して実行できる Python コードである。例えば `tmp/check_receiver.py` に保存した場合は `uv run --frozen python tmp/check_receiver.py` で実行できる。[原理編の動作点](OMA_BER_PHYSICS.md#一つの動作点を追う)を再計算し、圧縮点の制約を切り替えて区間を比較する。

```python
from dataclasses import replace
from math import isclose

from oma_ber import (
    BandwidthPoint, Photodiode, Receiver, calculate_ber_from_oma,
    differential_responsivity_a_per_w, oma_intervals_dbm, required_oma_dbm,
    rin_noise_rms_a, saturation_levels, shot_noise_rms_a, tia_noise_rms_a,
    watt_to_dbm,
)

er_db, target = 6.0, 1e-12
linear = Photodiode(
    responsivity_a_per_w=0.8, dark_current_a=1e-9, bandwidth_3db_hz=40e9
)
static = replace(linear, saturation_model="static_1db", saturation_power_w=100e-6)
pd = replace(
    static,
    bandwidth_curve=(
        BandwidthPoint(10e-6, 40e9), BandwidthPoint(50e-6, 32e9),
        BandwidthPoint(100e-6, 20e9), BandwidthPoint(200e-6, 10e9),
        BandwidthPoint(500e-6, 6e9), BandwidthPoint(1e-3, 4e9),
    ),
)
rx = Receiver(
    noise_bandwidth_hz=25e9,
    input_current_noise_density_a_per_sqrt_hz=10e-12,
    rin_db_per_hz=-150,
    symbol_rate_baud=50e9,
)
dc = replace(rx, symbol_rate_baud=None)
levels = saturation_levels(er_db, pd)
assert levels is not None
print("P1, Pavg [µW], OMA [dBm]", levels.p1_w * 1e6,
      levels.pavg_w * 1e6, watt_to_dbm(levels.oma_w))

row = calculate_ber_from_oma(-15.0, er_db, pd, rx)
print("3 dB bandwidth [GHz]", row["effective_bandwidth_hz"] / 1e9)
print("Decision swing [µA]", row["effective_delta_i_a"] * 1e6)
print("Threshold [µA], Q, BER", row["threshold_a"] * 1e6, row["q_rx"], row["ber"])
assert isclose(row["ber"], 2.800431804e-10, rel_tol=1e-8)

bn = rx.noise_bandwidth_hz
for i in (0, 1):
    power = row[f"p{i}_w"]
    current = row[f"i{i}_a"]
    slope = differential_responsivity_a_per_w(power, pd)
    shot = shot_noise_rms_a(current, pd.dark_current_a, bn)
    tia = tia_noise_rms_a(rx.input_current_noise_density_a_per_sqrt_hz, bn)
    rin = rin_noise_rms_a(slope, power, rx.rin_db_per_hz, bn)
    print("Bit", i, "shot, TIA, RIN [µA RMS]", shot * 1e6, tia * 1e6, rin * 1e6)
    assert isclose(shot**2 + tia**2 + rin**2, row[f"sigma{i}_a"]**2)

cases = [
    ("Linear", linear, dc, False),
    ("Static", static, dc, False),
    ("Fixed 40 GHz", static, rx, False),
    ("Variable 50 GBd", pd, rx, False),
    ("Variable 50 GBd, P1 <= Pc", pd, rx, True),
    ("Variable 100 GBd", pd, replace(rx, symbol_rate_baud=100e9), False),
    ("Variable 125 GBd", pd, replace(rx, symbol_rate_baud=125e9), False),
]
for name, detector, receiver, limited in cases:
    intervals = oma_intervals_dbm(
        target, er_db, detector, receiver, limit_to_saturation=limited
    )
    if not intervals:
        print(name, "no feasible OMA")
        continue
    minimum = required_oma_dbm(
        target, er_db, detector, receiver, limit_to_saturation=limited
    )
    assert minimum == intervals[0].lower_dbm
    for interval in intervals:
        print(name, f"{interval.lower_dbm:.6f} to {interval.upper_dbm:.6f} dBm",
              interval.lower_source, interval.upper_source)
        for x, source in ((interval.lower_dbm, interval.lower_source),
                          (interval.upper_dbm, interval.upper_source)):
            if source == "ber":
                actual = calculate_ber_from_oma(x, er_db, detector, receiver)["ber"]
                assert isclose(actual, target, rel_tol=1e-6)
```

## 照合値

`−15 dBm` の単点計算で、帯域 **36.7162 GHz**、判定電流差 **20.2980 µA**、しきい値 **20.5494 µA**、Q **6.2012**、BER **2.80043 × 10⁻¹⁰** となる。雑音は [原理編の内訳表](OMA_BER_PHYSICS.md#一つの動作点を追う)と照合する。

目標 BER `1e-12`、既定の探索範囲 −40〜+10 dBm での結果は以下のとおり。表は表示用に丸めている。BER の再計算には返された数値を丸めずに使う。

| 条件 | 下端 [dBm] | 上端 [dBm] | `upper_source` |
|---|---:|---:|---|
| 線形、帯域効果なし | −15.419617 | +10.000000 | `search` |
| 静的圧縮のみ | −15.306404 | −0.870367 | `ber` |
| 静的圧縮、40 GHz 固定、50 GBd | −14.514722 | −1.380753 | `ber` |
| 静的圧縮、入力依存帯域、50 GBd | −14.352616 | −5.623028 | `ber` |
| 同上、光 1 を圧縮点以下に制限 | −14.352616 | −11.256276 | `saturation` |
| 静的圧縮、入力依存帯域、100 GBd | −12.087758 | −8.656315 | `ber` |
| 静的圧縮、入力依存帯域、125 GBd | — | — | 空リスト |

固定 40 GHz と入力依存を比較するときは、両方とも 50 GBd を指定する。静的圧縮のみと直接差を取ると、低入力でも存在する固定帯域の影響まで含む。

## 結果の読み方

`calculate_ber_from_oma` は 1 点分の辞書、`sweep_oma` は指定した OMA の順に同形式の辞書のリストを返す。次の表は辞書の全キーを計算順に並べたもの。

| キー | 単位 | 値の意味 |
|---|---|---|
| `oma_dbm`、`oma_w`、`er_db` | dBm、W、dB | 指定した OMA の対数値と線形値、消光比 |
| `p0_w`、`p1_w`、`pavg_w` | W | PD に入射した光 0、光 1、等確率の平均 |
| `i0_a`、`i1_a`、`delta_i_a` | A | 暗電流を引いた各直流光電流とその差。静的圧縮を反映 |
| `modulation_compression_db` | dB | 線形外挿の電流差に対する静的な振幅損失 |
| `sigma0_a`、`sigma1_a` | A RMS | 静的な各動作点でのショット、TIA、RIN の合成値 |
| `effective_bandwidth_hz` | Hz | 入力依存時は補間値、それ以外は設定された公称値または `None` |
| `bandwidth_gain`、`bandwidth_penalty_db` | 無次元、dB | 代表周波数の電流振幅利得とその損失。レート未指定なら 1 と 0 |
| `mu0_a`、`mu1_a`、`effective_delta_i_a` | A | 判定用の 2 分布の平均とその差。信号帯域の影響を反映 |
| `threshold_a` | A | 判定用の最適しきい値。`optimize_threshold=False` なら中点 |
| `q_rx`、`ber_from_q` | 無次元 | 受信 Q と Q からの BER 推定値。しきい値の変更に依存しない |
| `ber` | 無次元 | 実際に選んだ単一しきい値での誤り確率 |
| `saturation_margin_db` | dB | 光 1 が静的圧縮点に達するまでの余裕 |
| `level1_margin_db`、`average_margin_db` | dB | 共通の圧縮点と各個別定格を比べた厳しい側の余裕 |
| `input_margin_db` | dB | 上記 2 種類の入力余裕のうち小さい方 |

入力余裕が `None` なら該当する基準がなく、負なら基準超過。`bandwidth_penalty_db` や `modulation_compression_db` は振幅損失であり、目標 BER に対する必要 OMA の増分は 2 条件の `required_oma_dbm` の差で求める。

## 区間の端点

`oma_intervals_dbm` は `BER <= target_ber` を満たす閉区間を OMA の小さい順に返す。各 `OMAInterval` の属性は `lower_dbm`、`upper_dbm`、`lower_source`、`upper_source` と、差を dB で返す `width_db`。返された区間の間に未達域があれば、端から端までを一つの連続した受信可能範囲として扱わない。

| 端点の値 | 現れる側 | 解釈 |
|---|---|---|
| `ber` | 両側 | 目標 BER との交点または接点。幅 0 の解もあり得る |
| `search` | 両側 | 探索端で既に達成。さらに外側の達否は未確認 |
| `power_limit` | 上端 | 光 1 または平均光パワーに別途与えた定格 |
| `saturation` | 上端 | `limit_to_saturation=True` で課した光 1 の圧縮点 |
| `bandwidth_data` | 上端 | 帯域曲線の最終入力。これを超える範囲にデータがない |

**圧縮点を制約に含める既定値は関数ごとに異なる。**

| 関数 | 既定の動作 |
|---|---|
| `saturation_levels(er_db, pd)` | `static_1db` で光 1 が圧縮点に達する `NRZLevels` を返す。線形時は `None` |
| `oma_power_limit_dbm(er_db, pd)` | `limit_to_saturation=True`。個別定格と圧縮点から光入力の上限を求める。該当なしなら `None`。BER や帯域表の範囲は評価しない |
| `oma_intervals_dbm(...)` | `limit_to_saturation=False`。圧縮点を超えた領域の BER も調べる。個別定格と帯域表の有効範囲は守る。解がなければ `[]` |
| `required_oma_dbm(...)` | 同じ探索の最初の下端を返す。下端で既に達成なら探索開始値を返す。解がなければ `ValueError` |

例えば 50 GBd での −5.623 dBm はモデル上の高入力側 BER 境界である。光 1 を圧縮点以下に保つ設計では −11.256 dBm が先に効く。従って、余裕が負の動作点が既定の BER 達成区間に含まれることは仕様どおりである。

## 数値計算の要点

### ほぼ等しい電流の差を残す

深い飽和では `i0_a` と `i1_a` が同じ浮動小数点数に丸まることがある。`_modulation_gain` は $g_i=1/\sqrt{u(P_i)}$、$r=P_0/P_1=1/E$ とし、$P_1g_1-P_0g_0$ に和を掛けて有理化した式を使う。

```math
\frac{\Delta I}{R_0 A}
=\frac{g_0^2 g_1(1+r)}{1+r\,g_0/g_1}
```

静的圧縮または帯域効果がある場合、`sweep.py` は低レベルの平均をいったん引き、0 と `effective_delta_i_a` の間で判定する。しきい値を返すときにオフセットを戻す。電流差そのものが 0 に丸まる極限では Q を 0、BER を 0.5 とする。深い圧縮を調べるときは表示上の二つの平均を引き直すより、返された差を使う方が精度を保てる。

### しきい値を無次元化する

`optimum_threshold` は電流の絶対値に対する最小化を避け、$t=(\gamma-\mu_0)/(\mu_1-\mu_0)$ を 0〜1 で探索する。$D=\mu_1-\mu_0$、$z_0=tD/\sigma_0$、$z_1=(1-t)D/\sigma_1$ とおく。

```math
F(t)=\ln\frac{f_1}{f_0}
=\frac12(z_0-z_1)(z_0+z_1)-\left(\ln\sigma_1-\ln\sigma_0\right)
```

等雑音では中点。異なる場合は `F(0) >= 0` なら下端、`F(1) <= 0` なら上端、それ以外は [SciPy の `brentq`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html) で零点を求める。これにより電流差が µA 級でも探索の尺度が変わらない。修正前後の比較は[数値安定化計画](execplans/OMA_BER_STABILIZATION_EXECPLAN.md)にある。

### 高入力側の再悪化を探索する

1. `0 < target_ber < 0.5`、有限の探索端、下限 < 上限を確認し、光入力条件と帯域データの範囲を反映する。帯域表の平均光パワーは ER を使って OMA [dBm] に変換する。
2. 静的電流が線形かつ帯域一定なら両端から交点を求める。静的圧縮または入力依存帯域があれば、帯域曲線の各折れ点で分け、各区間を最大 0.25 dB 刻みで評価する。
3. `_sample_ber` で極小・極大候補を見つけ、近傍を `minimize_scalar` で精密化する。探索の両端が未達でも、途中にある狭い達成区間や目標への接点を探す。
4. 符号が変わる箇所で `BER(OMA) - target_ber` の零点を `brentq` で求める。得られた交点は丸める前に順算し、目標との相対誤差が `1e-6` 以内か検証する。

この方法は有限個の標本から極値候補を探すため、任意の曲線上の全解を数学的に保証するものではない。急峻な測定特性にはその近傍のデータ点を追加し、OMA 掃引と照合する。

## 検証と切り分け

### サンプル一覧

| 実行ファイル | 確認できること | 関連資料 |
|---|---|---|
| [01](../examples/01_nrz_oma_to_ber.py) | OMA −10 dBm での光レベル、電流、Q、BER | [単点と掃引のテスト](../tests/test_sweep.py) |
| [02](../examples/02_sweep_oma.py) | 線形時の OMA 対 Q・BER | [BER のテスト](../tests/test_ber.py) |
| [03](../examples/03_sweep_responsivity.py) | OMA −12 dBm を固定して受光感度を変更 | [光子から電流へ](OMA_BER_PHYSICS.md#光子から電流へ) |
| [04](../examples/04_required_oma.py) | 必要 OMA を逆算し、同じ入力で順算 | [数値安定化計画](execplans/OMA_BER_STABILIZATION_EXECPLAN.md) |
| [05](../examples/05_plot_oma_sweep.py) | OMA に対する BER と Q の図 | [図](../tmp/oma_sweep.png)・[描画テスト](../tests/test_plotting.py) |
| [06](../examples/06_plot_responsivity_sweep.py) | 目標 BER を固定した必要 OMA 対受光感度 | [図](../tmp/responsivity_sweep.png)・[実行テスト](../tests/test_responsivity_example.py) |
| [09](../examples/09_plot_pd_saturation.py) | 静的圧縮、受信可能範囲、圧縮電流固定と圧縮光パワー固定の比較 | [図](../tmp/pd_saturation.png)・[実行テスト](../tests/test_saturation_example.py) |
| [10](../examples/10_plot_pd_bandwidth.py) | 同じ PD で信号帯域とシンボルレートを変更 | [図](../tmp/pd_bandwidth.png)・[実行テスト](../tests/test_bandwidth_example.py) |

例 05、06、09、10 は `--show` で表示、`--save` で `tmp/` の既定 PNG に保存、`--save 保存先.png` で出力先を選べる。例 06 は `--target-ber 1e-6` のように目標を変更できる。保存は同名のファイルを上書きする。

### 結果がおかしいとき

| 症状 | 最初に調べる点 |
|---|---|
| 帯域を変更しても BER が変わらない | `symbol_rate_baud` が指定されているか、`bandwidth_gain` が 1 のままか |
| `saturation_power_w` を指定しても圧縮しない | `saturation_model` が `"static_1db"` か。`p1_w` と `saturation_margin_db` も確認 |
| OMA 掃引で帯域表の範囲エラー | 最終点のパワーと `pavg_w` を比較する。直接評価は範囲外で失敗し、逆算は最終点で止まる |
| 必要 OMA が求まらない | `oma_intervals_dbm` で空区間を確認する。探索範囲、定格、圧縮点制約、帯域表の終端、最小 BER の順に確認 |
| BER が `0.0`、または対数図が描けない | 極小確率が浮動小数点で 0 になり得る。例 05 は非正値を拒否する。例 09・10 は図だけで 0 をマスクする。誤りが絶対に起きないという意味にはならない |
| `ber` と `ber_from_q` が違う | `sigma0_a`、`sigma1_a` としきい値設定を確認する。[両者の定義](OMA_BER_PHYSICS.md#判定と誤り確率)を参照 |

### 回帰テスト

```bash
uv run --frozen pytest -q
uv run --frozen ruff check .
```

`test_saturation.py` は圧縮点、微分値、狭い区間や接点を検証する。`test_bandwidth.py` は入力依存の帯域、定格とデータ終端の区別、複数の達成区間を扱う。これらのテストが確認するのは採用したモデルとコードの整合性である。実デバイスへの適合性は同じ測定条件の光電流、周波数応答、BER との比較で確認する。

設計の経緯は [MVP](execplans/OMA_BER_MVP_EXECPLAN.md)、[数値安定化](execplans/OMA_BER_STABILIZATION_EXECPLAN.md)、[可視化](execplans/OMA_BER_VISUALIZATION_EXECPLAN.md)、[飽和モデル Phase 1〜3](execplans/OMA_BER_SATURATION_EXECPLAN.md)の各計画書に残している。
