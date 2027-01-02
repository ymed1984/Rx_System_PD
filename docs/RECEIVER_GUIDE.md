# 受信器の計算とデータの使い方

[README](../README.md) ｜ [従来の計算とモジュール対応表](OMA_BER_IMPLEMENTATION.md) ｜ [実測検証の準備](T12_MEASUREMENT_VALIDATION.md#readiness)

受信面の光入力を定め、PD の動作点と信号応答を求め、受信器の雑音と BER を評価します。このガイドの数値例は合成条件です。コマンドはリポジトリのルートから実行します。Python の抜粋で共有する接続・仮想素子・校正系列は、各節のリンク先の実行例に定義があります。

| 目的 | 参照箇所 | 例 |
|---|---|---|
| 入射光を端子電流に変換する | [PD 単独評価](#pd)・[RX 単点](#rx)・[背景光と RIN](#rin) | 14・15 |
| 輸送モデルを使い、感度と高入力側の端を求める | [輸送単点](#transport)・[掃引と逆算](#search)・[暗電流掃引](#transport-search) | 16〜18 |
| 測定表・雑音・暗電流を扱う | [端子表](#measured-pd)・[PSD の置換](#psd)・[暗電流](#dark-physics) | 19・20 |
| 適用範囲と計数結果を照合する | [出典・予測・設計用 H](#evidence)・[観測区間](#windows) | 21・22 |

<a id="pd"></a>

## PD 単独での評価（3 層化の B）

[例 14](../examples/14_pd_characteristics.py) では、仮想 PD の暗時と光 0・光 1 を
`Receiver` なしで評価します。下の接続条件は例示用です。温度や負荷を変えたときの
特性は、この静的モデルからは予測できません。

```python
from oma_ber import Connection, OpticalInput, Photodiode, StaticPDProvider

connection = Connection(
    optical_plane="PD input", electrical_plane="load current",
    circuit_id="synthetic-80GHz", bias_v=1.5,
    dc_path_resistance_ohm=10, series_resistance_ohm=10, load_ohm=50,
    temperature_k=300, wavelength_m=1550e-9,
)
pd = Photodiode(
    responsivity_a_per_w=0.9, dark_current_a=1e-9, bandwidth_3db_hz=80e9,
    saturation_model="static_1db", saturation_power_w=1e-3,
)
provider = StaticPDProvider(pd, connection)
dark = provider.evaluate_dc(0.0)
trial = OpticalInput(source_plane="pd", purpose="静的 1 dB 点", p1_w=1e-3, er_db=6)
case = provider.evaluate(trial, frequency_hz=50e9)
print(dark.dark_shot_psd_a2_per_hz, case.levels.oma_w, case.delta_i_a)
```

光入力は次の 4 組から 1 組を指定します。PD 入力端での値が既知なら、
各関数が返す `NRZLevels` を直接 `provider.evaluate` に渡せます。

| 指定する量 | 変換関数 |
|---|---|
| OMA [W] と ER [dB] | `nrz_levels_from_oma_er` |
| 光 0 と光 1 [W] | `nrz_levels_from_p0_p1` |
| 等確率の平均光入力 [W] と ER [dB] | `nrz_levels_from_average_er` |
| 光 1 [W] と ER [dB] | `nrz_levels_from_p1_er` |

- `OpticalInput` は指定値、基準面、目的を保存します。`source_plane="tx"` のときだけ
  `losses_db=(3.0,)` などで両端に共通の物理損失を指定できます。
  `signal_levels` は損失適用後の受信信号光です。`levels` は PD 入力端で両レベルに
  一定の背景光 `background_power_w` [W] を加えた総光です。OMA は保たれ、背景光があると ER は低下します。
  `pd_input_oma_dbm` で感度余裕を引いた予算値は高入力の検査には使いません。
- `PDLevel` の `photocurrent_a` は暗補正後、`total_current_a` は暗電流を含みます。
  光・暗のショット雑音は独立な白色源と仮定し、片側 PSD [A²/Hz] を個別に返します。
- `PDCase` の `delta_i_a` は帯域適用前の DC 光電流差です。上例の入射 OMA は
  0.748811 mW、圧縮後の電流差を 0.9 A/W で割った表示用の換算 OMA は 0.642089 mW です。
  `PDResponse` の `signal_gain` は平均光入力での信号振幅利得です。
  `frequency_hz=None` は帯域評価を省略し、0 Hz は帯域データを必要とします。
- 新しい `Connection` は 9 項目を明示します。旧 API で未指定だった条件を自動補完しません。
  光量の相対許容差は通常 10⁻¹² です。差の丸めと接続条件の詳細は
  [3 層化計画の 3.1 節・5.1 節](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md) にあります。

<a id="rx"></a>

## RX の単点評価（3 層化の C）

[例 15](../examples/15_receiver_analysis.py) では、同じ PD の端子値を使って TIA 雑音を比較し、
続いて固定暗電流だけを変えます。次のコードは上の例 14 の `provider` を使います。
取得条件と照合する `expected` は RX の試験仕様から別途指定します。

```python
from oma_ber import Receiver, dbm_to_watt, evaluate_receiver, receiver_noise_budget

expected = Connection(
    optical_plane="PD input", electrical_plane="load current",
    circuit_id="synthetic-80GHz", bias_v=1.5,
    dc_path_resistance_ohm=10, series_resistance_ohm=10, load_ohm=50,
    temperature_k=300, wavelength_m=1550e-9,
)
rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
trial = OpticalInput(source_plane="pd", purpose="RX 単点", oma_w=dbm_to_watt(-8), er_db=6)
budget = receiver_noise_budget(provider.evaluate(trial), rx, expected=expected)
case = provider.evaluate(trial, frequency_hz=50e9)
result = evaluate_receiver(case, rx, expected=expected)
print(budget.level0.total_rms_a, result.threshold_a, result.q_rx, result.ber)
```

- `receiver_noise_budget` は信号応答を使わず、光・暗ショット、TIA、RIN の独立な
  白色雑音を各レベルで分散加算します。`NoiseBudget.level0` と `level1` は A RMS です。
  PD 電流源から TIA 入力への雑音伝達は 1 と仮定し、RIN は各端点の微分受光感度で換算します。
  両入口とも接続の欠落・不一致を拒否します。[F の測定 PSD](#measured-pd) を渡す場合は、
  含有成分を白色モデルから外してから残りの分散を加算します。
- `evaluate_receiver` は、100 GBd なら 50 GHz の信号振幅利得を DC 電流差に 1 回掛けます。
  信号帯域評価を省略する場合はレートと評価周波数をともに省略します。帯域表付きの BER は
  レートが必須です。明示した 0 Hz は省略扱いになりません。
- `ReceiverResult` は `noise_budget`、判定電流としきい値 [A]、Q、BER、Q 換算 BER を返します。
  `optimize_threshold=False` で中点判定を選べます。深い飽和時は `effective_delta_i_a` を
  参照してください。数値計算で BER が 0 になった場合は `ber_underflow` または
  `ber_from_q_underflow` で識別できます。

上例の総雑音は光 0 で 2.424991 µA RMS、光 1 で 3.128426 µA RMS、
最適しきい値は 111.025744 µA です。Q は約 21.62 で、TIA 雑音密度を 10 から
20 pA/√Hz に変えると約 12.57 まで低下します。固定負荷での Gaussian 近似による試算です。

<a id="rin"></a>

### 一定背景光がある場合の RIN 基準

`receiver_noise_budget` と `evaluate_receiver` の `rin_reference` で、白色 RIN の相対変動を
どの光量に掛けるかを指定します。既定の `"total"` は総入射光に対する実効値、`"signal"` は
送信光だけが変動する場合の指定です。どちらも DC、光ショット、圧縮、微分受光感度は総光で評価します。
RIN 密度 [dB/Hz] は `Receiver.rin_db_per_hz` に一度だけ指定します。

```python
# 上記の接続と RX を使い、線形 PD で比較
linear = StaticPDProvider(Photodiode(0.9, 1e-9, 80e9), connection)
light = OpticalInput(
    source_plane="tx", purpose="背景光の比較", oma_w=dbm_to_watt(-13),
    er_db=6.0, background_power_w=100e-6,
)
case = linear.evaluate(light, frequency_hz=50e9)
for reference in ("total", "signal"):
    result = evaluate_receiver(case, rx, expected=expected, rin_reference=reference)
    print(result.noise_budget.rin_reference, result.ber)
```

送信 ER 6 dB、損失 0 dB、背景光 100 µW の[例 15](../examples/15_receiver_analysis.py)では、
OMA −13 dBm で受信 ER は 1.550485 dB です。BER は総光基準で 4.671900 × 10⁻¹²、
送信光基準で 4.036109 × 10⁻¹³ になります。背景光がゼロなら両基準の計算値は一致します。

`"signal"` では `OpticalInput` をそのまま提供元に渡します。`light.levels` だけでは信号光と
背景光の内訳が分からないため、`ValueError` になります。背景光の追加雑音や相関は扱いません。
既存の OMA 逆算は受信 ER 固定です。[R05 の試験](../tests/test_rx_analysis.py)では送信 ER と背景光を
固定し、各 OMA で受信 ER を求め直して感度側の交点を比較します。

<a id="transport"></a>

## TransportPD の単点評価（3 層化の E）

[例 16](../examples/16_transport_receiver.py) は例 12 の仮想 A・B を各 1 回校正し、
同じ RX で比較します。リポジトリのルートで次のように実行できます。

```python
from examples._transport_demo import devices
from oma_ber import Connection, Receiver, TransportPDProvider, evaluate_receiver
from oma_ber import dbm_to_watt, nrz_levels_from_oma_er

pd = devices()["A"]
c = pd.conditions
acquired = Connection(
    optical_plane="PD input", electrical_plane="load current", circuit_id="20fF",
    bias_v=c.bias_v, dc_path_resistance_ohm=c.dc_path_resistance_ohm,
    series_resistance_ohm=c.series_resistance_ohm, load_ohm=c.load_ohm,
    temperature_k=300, wavelength_m=c.wavelength_m,
)
transport_expected = Connection(
    optical_plane="PD input", electrical_plane="load current", circuit_id="20fF",
    bias_v=1.5, dc_path_resistance_ohm=10, series_resistance_ohm=10,
    load_ohm=50, temperature_k=300, wavelength_m=1550e-9,
)
levels = nrz_levels_from_oma_er(dbm_to_watt(-8), 6)
case = TransportPDProvider(pd, acquired).evaluate(levels, frequency_hz=50e9)
rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
result = evaluate_receiver(case, rx, expected=transport_expected)
print(result.signal_method, result.q_rx, result.ber)
```

両モデルの暗電流は 0 A です。基準面、20 fF の回路 ID、温度 300 K は照合用の仮定です。
光 0・光 1 の定常光電流と局所微分を雑音計算に使います。信号利得は、平均光入力での
負荷込み複素応答の大きさを同じ動作点の DC 微分で割った値です。輸送と RC の効果を
含むので、半電力帯域を使った追加の減衰は不要です。

| 受信 OMA −8 dBm、ER 6 dB | 50 GHz 利得 | 判定電流差 [µA] | Q | 最適 BER |
|---|---:|---:|---:|---:|
| 仮想 A | 0.845384 | 117.874274 | 21.295270 | 6.230569 × 10⁻¹⁰¹ |
| 仮想 B | 0.832293 | 116.947972 | 21.090105 | 4.863497 × 10⁻⁹⁹ |

これらは Gaussian 近似の数値例です。平均 0.5 mW の別条件では両者の最適 BER が
アンダーフローします。測定での無誤りを意味しません。実機精度は未評価です。

- `TransportPointError` は物理解が存在しない入力、`TransportConvergenceError` は
  数値的に未解決の入力を示します。`stage` と `optical_power_w` で失敗箇所を確認できます。
- DC 経路と RF 経路の違いで利得が 1 を超えると、受動減衰を仮定する NRZ 判定では
  `NRZDomainError` を返します。複素応答と白色雑音は引き続き確認できます。
- 逆算は下の [例 18](../examples/18_transport_oma_search.py) で同じ輸送係数を使って実行できます。

<a id="search"></a>

## 受信 OMA の掃引と逆算（3 層化の D）

[例 17](../examples/17_receiver_oma_search.py) では、例 11 の仮想 PD を使い、
目標 BER $10^{-12}$ を満たす受信 OMA と高入力側の制約を調べます。
上の B・C で作成した従来型の `provider`、`rx`、`expected` を使う例です。

```python
from oma_ber import receiver_sweep_oma, receiver_oma_intervals_dbm

rows = receiver_sweep_oma([-15, -13, -8], 6, provider, rx, expected=expected)
for row in rows:
    print(row.oma_dbm, row.case.delta_i_a, row.result.ber)

search = receiver_oma_intervals_dbm(
    1e-12, 6, provider, rx, expected=expected, max_modulation_compression_db=1.0
)
print(search.status, search.intervals, search.required_oma_dbm)
print(search.excluded_ranges, search.unresolved_ranges, search.failures)
```

単純掃引は各点の指定順と重複を保ち、定格超過も余裕 [dB] で確認できます。
逆算は光 1・平均光の定格と帯域表の有効域を常に適用します。

`receiver_oma_intervals_dbm`、`oma_intervals_dbm`、`required_oma_dbm` の
目標 BER は **`1e-290 <= target_ber < 0.5`** です。範囲外は順算前に `ValueError` を返します。
極小の誤り確率が 0 に丸められても、目標 $10^{-312}$ を満たしたとは判断できないためです。
通常の目標 $10^{-12}$ では、探索中に `ber_underflow=True` の点があっても探索を続けます。
[下限の数値的な根拠](OMA_BER_IMPLEMENTATION.md#inverse-ber-floor)も参照してください。

次の 3 行は ER 6 dB、100 GBd、暗電流 1 nA、雑音帯域 50 GHz での試算です。

| 選んだ制約 | 成立区間 [dBm] | 高入力側を決めた条件 |
|---|---|---|
| `max_modulation_compression_db=1` | [−13.603573, −1.939813] | 光電流差が線形値から 1 dB 低下 |
| `limit_to_saturation=True` | [−13.603573, −1.256276] | 光 1 が静的な圧縮点 1 mW に到達 |
| 両方省略 | [−13.603573, +10] | 指定した探索範囲の終端 |

この例で両方を選ぶと電流差の制約が先に効きます。+10 dBm まで探索した結果から
実機の許容入力は決められません。RF 基本波の 1 dB 点はこの逆算に使いません。

`receiver_oma_intervals_dbm` で `limit_to_saturation=True` を指定し、
静的 1 dB 点が不明なら、最初の OMA 評価前に `ValueError` を返します。
端子表では同じ条件で確認した `static_p1_w` [W] を明示してください。表からの推定は行いません。
指定を省略すると光 1・平均光の定格は有効なまま、静的点による制限だけを外せます。
線形モードでは休止中の `saturation_power_w` は使いません。

- `search.limit_to_saturation` が要求の有無、`search.pd_range.static_p1_source` が静的点の根拠です。
  `static_p1_status` は既知 `known`、不明 `unknown`、確認域内で未到達 `not_reached`、
  適用不要 `not_applicable` のいずれかです。未到達の判断は `pd_range.level1` の範囲に限ります。
- 各区間の `lower_closed`・`upper_closed` は端を含むかを示します。端の理由は
  `lower_reasons`・`upper_reasons` に重なった制約も含めて残ります。
- `completed` は指定した手順の完了です。既定の候補間隔は最大 0.25 dB で、
  任意の狭い成立域の検出は保証できません。節点、最大刻み、試行数は
  `knots_dbm`、`max_step_db`、`evaluations` で確認できます。
- `no_domain` は評価可能な範囲が空です。未収束や試行予算（既定 10,000 点）の
  超過は `partial` です。未解決域より低い側で最小値が確定する場合があります。
  低側が未解決なら `infimum_oma_dbm` と `required_oma_dbm` はともに `None` です。
  最初の下端が開いている場合は下限だけを返し、必要 OMA は `None` です。
- 従来の `oma_intervals_dbm`・`required_oma_dbm` は戻り値と例外を維持します。
  詳しい判定例は [実装計画 10.2 節](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#search-check) にあります。

<a id="transport-search"></a>

## TransportPD の逆算と暗電流掃引（3 層化の E）

[例 18](../examples/18_transport_oma_search.py) は例 12 の仮想 A・B を暗電流 0 A で各 1 回校正し、
同じ探索で従来型と比較します。上の例 16 相当の `pd`、`acquired`、`transport_expected`、`rx` を使えます。

```python
from oma_ber import TransportPDProvider, receiver_oma_intervals_dbm

transport = TransportPDProvider(pd, acquired)
search = receiver_oma_intervals_dbm(1e-12, 6, transport, rx, expected=transport_expected)
print(search.status, search.required_oma_dbm, search.intervals)
```

輸送モデルの単点 `evaluate` では静的点の求根を行わず、`case.static_p1_margin_db` は
従来どおり `None` です。[例 16](../examples/16_transport_receiver.py) のように同じ接続で
追加診断を呼ぶと、静的点が既知の場合に光 1 の余裕 $10\log_{10}(P_c/P_1)$ [dB] を得られます。

```python
from oma_ber import dbm_to_watt, nrz_levels_from_oma_er, static_p1_diagnostics

pair = nrz_levels_from_oma_er(dbm_to_watt(-8), 6)
diag = static_p1_diagnostics(pair, transport, expected=transport_expected, frequency_hz=50e9)
print(diag.pd_range.static_p1_status, diag.pd_range.static_p1_w, diag.static_p1_margin_db)
```

逆算の閉端を診断するときは、返された OMA [dBm] を丸めずに同じ条件で `receiver_point_dbm` に渡し、
戻り値の `point.case.levels` を使います。`limit_to_saturation=True` で校正上限と静的点が一致する
閉端では、両方の端点理由（`calibration`・`static_p1`）が残り、余裕は 0 dB です。
校正範囲の外側では閉端への換算誤差だけを許容します（W の相対差 $10^{-12}$ 以下、絶対許容差 0）。
欠測側に丸められた場合は、元の閉端から同じ ER で往復した光レベルと一意に一致するときだけ、
その端の光量 [W] を診断に使います。開端や欠測内の光量を補間しません。

目標 BER $10^{-12}$、ER 6 dB、100 GBd、暗電流 0 A、外部逆バイアス 1.5 V、
DC 経路 10 Ω、RF 経路 60 Ω、雑音帯域 50 GHz での計算例です。

| 仮想 PD | BER で決まる成立区間 [dBm] | 電流差圧縮 ≤ 1 dB の上端 [dBm] | 光 1 ≤ 静的 1 dB 点の上端 [dBm] |
|---|---:|---:|---:|
| A | [−13.627557, +9.783346] | −2.058455 | −1.256276 |
| B | [−13.621414, +4.058822] | −1.842095 | −1.256276 |

高入力では DC 光電流差の圧縮と負荷込み信号利得の低下により BER が再び増加します。
表の右 2 列は `max_modulation_compression_db=1` と `limit_to_saturation=True`
を個別に選んだ結果です。静的 1 dB 点はその動作条件で再計算します。
光 1・平均光の定格が既知なら `TransportPDProvider` に `max_level1_power_w`、
`max_average_power_w` を指定します。定格も実測の校正範囲も与えていないため、
この例の高入力側はモデルによる試算です。

暗電流を 0 A から 100 µA に増やすと、必要 OMA の増分は従来型 0.576747 dB、
A 0.583282 dB、B 0.584304 dB でした。従来型では暗ショット雑音だけが変わります。
A・B では暗時の接合逆バイアスも 1 mV 低下します。各モデルで外部電圧を 1 mV 上げて
暗時の接合電圧を復元した対照計算との差は、A 0.000215 dB、B 0.000185 dB です。
[計画書 9.2 節](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#dark-sweep) に 5 条件の結果を示します。

非正の接合逆バイアスや有限電荷を保てない境界は `physical_limit` の開端です。
利得 1 の等号を許す `nrz_limit` と区別します。予測外の `PDPointError` は発生点だけを
除外し、その両隣の未確認範囲を `unresolved_ranges` に残します。
[モデルガイド](PD_LEVEL2_MODEL.md) に境界の算出方法があります。

<a id="evidence"></a>

### 校正系列に結び付けた適用範囲と設計用の上端 H

単点の `receiver_point_dbm` と逆算の `receiver_oma_intervals_dbm` に同じ `purpose` を指定します。
校正系列付きの輸送モデルでは両関数がモデルから適用範囲を取得します。
物理解は提供元の `PDRange` と各動作点で確認し、
校正域、独立検証域、定格、数値探索域を個別に照合します。従来の単点評価と単純掃引も使えます。

| 目的 | 数値結果の扱い |
|---|---|
| `exploration`（既定） | 既知の物理限界・定格を守って試算。モデルの校正域を超える BER 端も参考値として保持 |
| `validation` | `PredictionPlan` に登録した ER・RX・接続で予測。基準の校正光範囲と比較範囲の共通部分を使用 |
| `design` | 校正域、同じ ER・RX の BER 検証域、定格の共通部分で探索。共通部分がなければ `no_domain`。設計用 H には独立検証の裏付けが必要 |

従来の提供元には [`PDApplicability`](../src/oma_ber/applicability.py) でモデル・版・枝・出典と根拠を手入力できます。
`OperatingRange` は接続と周波数 [Hz] の組ごとに P0・P1・平均光の `PowerDomain` [W] を持ちます。
行内で 3 軸を照合してから行の和集合を取ります。未登録の電圧・負荷の組を補いません。
`Verification` は対象量、判定基準、結果と不確かさを、`DeviceRatings` は接続ごとの光定格と
必要な電流・接合電圧の限度を記録します。実測由来の検証用予測にも定格の確認が必要です。

[例 21](../examples/21_t12_validation.py) は観測に先立ち `transport_protocol(name)` で
1.2・1.8 V、50 Ω の光校正域 10 µW〜1 mW と、未使用の 1.5 V、50・75 Ω を登録します。
[`TransportCalibration`](../src/oma_ber/transport_evidence.py) は同一素子の校正系列だけを受け取り、
親系列・分割・生ログの重複、DC と各周波数の RF、固定回路を検査してから係数を推定します。
モデル ID `transport-A` と素子 ID `A` の対応は計画で指定します。

例 21 の仮想 A だけを使って、条件の登録から校正までを再現します。

```python
from dataclasses import replace
from importlib import import_module
import oma_ber as ob

demo = import_module("examples.21_t12_validation")
name = "A"
protocol = demo.transport_protocol(name)
plan = demo.ber_plan(name)
truth = demo.fit_demo.demo.devices()[name]
tables = {"runs": [], "dc": [], "rf": []}
training = []
for j, bias_v in enumerate((1.2, 1.8)):
    device = replace(truth, conditions=replace(truth.conditions, bias_v=bias_v))
    training.append(demo.record_run(
        tables, name, "calibration", device, demo.POWERS_W, 2100 + j
    ))

calibration = ob.TransportCalibration(
    protocol=protocol, runs=tuple(training), initial_pds=tuple(demo.fit_demo.starting_devices())
)
calibrated = calibration.provider(plan.series.condition_id)
options = dict(expected=demo.EXPECTED, purpose="validation")
one = ob.receiver_point_dbm(-8, demo.ER_DB, calibrated, demo.RX, **options)
search = ob.receiver_oma_intervals_dbm(
    demo.TARGET, demo.ER_DB, calibrated, demo.RX, -14, 10, **options
)
print(one.reasons, one.boundary_reasons, one.applicability.provenance_reasons)
print(search.status, search.applicability.provenance_reasons, search.design_high_dbm)
for span in search.intervals:
    print(span.lower_dbm, span.upper_dbm, span.upper_reasons)
```

単点で範囲外なら `one.point` は `None` で、理由は `one.reasons` に残ります。
範囲内で到達した制約は `boundary_reasons`、光範囲の照合は
`applicability.calibration_at(x)`、`prediction_at(x)`、`verification_at(x)` で確認できます（x は dBm）。
例 21 の検証用予測は A・B とも上端 −1.256276 dBm、理由は `calibration` です。
`search.applicability.model_calibration` から登録条件、校正系列、初期値、係数、ランク、残差をたどれます。
校正済みの提供元に別の `applicability` を重ねると `ValueError` になります。
検証用 DC・RF と BER は、[予測の保存・読出し](../src/oma_ber/transport_prediction.py) を分けて照合します。
例 21 の `ber_plan(name)` は 50 Ω の未使用条件に独立した計数ログと 0.1 dB 刻みの掃引を登録します。

続けて一時ディレクトリで予測を保存し、再読込み後に未使用の DC・RF 系列と照合します。例 21 本体では両素子の予測と照合値を固定してから検証を始めます。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as work:
    path = Path(work) / f"prediction-{name}.json"
    pin = ob.write_transport_prediction(path, calibration, plan)
    saved = ob.read_transport_prediction(path, pin, protocol, plan)

held = []
for j, load in enumerate((50, 75)):
    device = replace(truth, conditions=replace(truth.conditions, load_ohm=load))
    held.append(demo.record_run(
        tables, name, "validation", device, demo.VALIDATION_W, 2110 + j
    ))
metrics = demo.validation_metrics(saved, tuple(held))
```

`saved.compare_ber(observation)` は登録した `BERObservation` の計数から L・H の誤差を個別に求めます。
根の両側が必要なので、比較域内の BER 不成立点も使います。A の光 1 下限を −12 dBm 相当にすると、
[−13.7, −13.5] dBm は模擬計数の参考値として残り、感度誤差は `None` になります。
隣り合う格子点がともに範囲内でも、間に除外域や未解決域があればその境界を比較しません。
観測の挟み幅と予測根が別の連続域にある場合も、その側の誤差を保留します。

**設計用 H は手入力・合成・独立検証なしの経路で保留です。**
`completed` は数値探索の完了を示します。手入力の `Verification` による `passed` は宣言した結果です。
`VerifiedTransportProvider` は、実測扱いの同一素子について、元の校正記録と固定予測、定格、
未使用系列、独立した BER 計数、L・H・幅の許容差と追加不確かさ、適用範囲の承認版を照合します。
全項目を満たした場合だけ、同じ目標 BER・ER・RX・接続の `purpose="design"` で H を判定します。
[検証手順と限界](T12_MEASUREMENT_VALIDATION.md#transport-records)に模擬試験の条件を記載しています。
実機の精度と設計適合は未確認です。

出典による保留理由は単点・逆算とも `applicability.provenance_reasons` で確認します。
`applicability.acquisitions` には評価で得た取得情報を重複なく残します。

| 保留理由 | 意味 |
|---|---|
| `source_mismatch` | 取得側の `Acquisition.source` と宣言側の `PDApplicability.source` が `synthetic` と `measured` に分かれた |
| `source_unknown` | 取得側が上の 2 値以外の自由記述。例 19 の「例12 合成端子表」も分類を推測しない |
| `acquisition_changed` | 探索中に取得情報が変化。途中の試行でだけ異なる場合も記録 |
| `acquisition_missing` / `acquisition_unchecked` | 校正系列との結合も単点の取得情報もない／PD の評価結果がない |
| `synthetic` | 取得側または宣言側が合成と明示 |
| `evidence_unbound` / `evidence_missing` | 宣言と実体の対応が未確認／宣言なし |
| `verification_unbound` | 輸送係数と校正系列は結合済み。独立した BER 検証の適合記録との対応は未確認 |
| `ratings_unconfirmed` | 校正系列付きモデルで、評価する接続の定格が未確認 |

[R10 の合成表 A](completed/reviews/OMA_BER_THREE_LAYER_REVIEW_V05.md#r10) では、ER 6 dB、目標 BER 10⁻¹²、
探索範囲 −11〜−10.1 dBm で数値上端は −10.472663959 dBm（`ber`）です。
実測と宣言すると `source_mismatch` が加わります。モデル ID と素子 ID の一致だけでは出典を判定しません。
[P2a](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06) の裏付けを確認した後も、
設計用 H には探索完了、正の幅の単一区間、BER だけで決まる閉上端が必要です。

[R12 の例](completed/reviews/OMA_BER_THREE_LAYER_REVIEW_V05.md#r12) で校正上限を BER 根より
5 × 10⁻¹³ dB 高くすると、単点の境界理由は `calibration`、逆算の上端理由は `ber` と
`calibration` です。差が 10⁻¹⁰ dB なら逆算は `ber` のみです。同じ連続域の光入力制約を
求めた根から 10⁻¹² dB 以内で照合し、開端は開いたまま扱います。校正上限で先に打ち切り、
BER が目標を下回っているだけの端点には `ber` を付けません。

<a id="windows"></a>

### BER 計数から複数の成立区間を読む（P3）

[例 22](../examples/22_observed_ber_windows.py) は、欠測と定格停止を含む合成計数で
[実測用の区間規則](T12_MEASUREMENT_VALIDATION.md#observed-windows) を試します。

```bash
uv run --frozen python examples/22_observed_ber_windows.py
```

1. `BERSeries` に親系列 `TransportSeries`、ER [dB]、レート付きの受信機、判定法、掃引方向を指定します。
   `BERWindowPlan.grid` は取得順の（点 ID、受信 OMA [dBm]、予定ビット数）です。不等間隔も使えます。
2. 各 `BERCountPoint` に同じ系列と点 ID、受信 OMA、計数または除外理由を記録します。
   `observed_ber_windows(plan, points)` は予定表にあって観測されなかった点を欠測とし、
   `rows` に計数区間と除外理由、`segments` に連続域、`windows` に谷ごとの結果を返します。
3. 下端 L と上端 H [dBm] を別々に読みます。幅 W [dB] を求めるには、同じ谷の両端、
   内部の成立、予備系列に基づく連続性・交点近傍の単調性と許容刻みが必要です。

例 22 の第 2 区間は L [0.3, 0.4] dBm、H [0.5, 0.6] dBm、W [0.10, 0.30] dB です。
第 3 区間は内部未確定のため W を保留し、第 4 区間は定格停止前の最終成立点 1.2 dBm を残します。
この集計で実機合否や設計用 H は確定しません。例 21 の単一谷の予測照合には引き続き完全な計数ログを使います。

<a id="measured-pd"></a>

## 実測特性の受け入れ（3 層化の F）

[例 19](../examples/19_measured_pd.py) は仮想 A・B の順算から端子表を作り、
校正に使わない光入力で表の補間と元の順算を照合します。**実測データは未提供です。**

```bash
uv run python examples/19_measured_pd.py
```

ER 6 dB、受信 OMA −8 dBm、100 GBd、負荷 50 Ω、雑音帯域 50 GHz、
固定暗電流 0 A の結果です。小信号 1 dB 点は 50 GHz での平均光入力です。

| 仮想 PD | 小信号 1 dB [mW] | 表の DC 電流差 [µA] | 表の信号利得 | 順算 BER | 表と合成 PSD の BER |
|---|---:|---:|---:|---:|---:|
| A | 0.330084 | 139.432886 | 0.845384 | 6.23057 × 10⁻¹⁰¹ | 6.23070 × 10⁻¹⁰¹ |
| B | 0.262325 | 140.512976 | 0.832293 | 4.86350 × 10⁻⁹⁹ | 4.86380 × 10⁻⁹⁹ |

表の Q の相対差は A で −4.51 × 10⁻⁸、B で −1.41 × 10⁻⁷ です。
Q が約 21 のガウス分布の裾ではわずかな Q の変化でも BER の相対差が大きくなります。
同じ端子表で光・暗の白色ショット項を、それらの和から作った PSD に置換すると BER は一致します。
この比較は合成表の補間と雑音計算の確認に限ります。

### 入力表の作り方

- `Acquisition` に素子 ID、出典、校正・検証の区分と実際の `Connection` を記録します。
  1 表は 1 条件です。予測に使えるのは `role="calibration"` のみです。
  機器ごとの形式変換、単位の換算、条件ごとの仕分けは表を作る前に行います。
- `MeasuredPDProvider` には `dc_kind="terminal_fixed_dark"` を指定し、
  `TerminalSample` を光入力 [W] の昇順で渡します。0 W の行が暗電流です。
  各行に電圧降下込みの端子総電流の大きさ [A] とその微分 [A/W] を 1 回記録します。
  DC は電流と微分を通る区分 3 次式で補間し、負の微分を生じる区間を拒否します。
- RF は `rf_kind="loaded_absolute"` と周波数列 [Hz] を指定し、
  各行に同じ順序で負荷込みの絶対複素応答 [A/W] を渡します。実部・虚部を光入力に対して
  線形補間します。周波数の補間、生の S21 や正規化 S21 の使用、極の追加はできません。
  RF 列がない表は `rf_kind="none"` とします。明示した 0 Hz は RF 負荷での値です。
- 複素応答 `0j` は有効な零点です。DC と `receiver_noise_budget` は評価できます。
  正の判定電流差を必要とする `evaluate_receiver` と単純掃引では、その点で
  `NRZDomainError` が発生します。逆算は評価した零点を `nrz_limit` として除外し、
  正の利得が戻る左右の成立区間を別々に求めます。
- DC 欠測後の最初の行に `gap_before=True`、RF の欠測セルに `None` を指定します。
  欠測の両側をつなぐ補間と外挿は行いません。光 1・平均光定格と静的 1 dB 点は別項目です。
  この表は [既存の掃引と逆算](../examples/17_receiver_oma_search.py) にも渡せます。節点が多いと
  評価回数が増えるため、探索範囲と `status`、`unresolved_ranges` を確認してください。

<a id="psd"></a>

### 雑音と電圧依存の暗電流

単点の `receiver_noise_budget` と `evaluate_receiver` には、各光レベルの
`CurrentPSD` をまとめた `MeasuredPSD` を渡せます。電流 PSD [A²/Hz] は平均電流を除き、
0 Hz から雑音帯域まで連続した片側、または正負対称の両側の表にします。
成分・基準面・雑音床・適用済みの極を明示します。PD 面で残る単一極だけを積分時に適用できます。
照射時は各 `CurrentPSD` に `level="P0"` または `level="P1"` を明記し、
`MeasuredPSD(level0=..., level1=...)` にこの順で渡します。受信面の総光量
`optical_power_w` [W] は各端点との相対差が 10⁻¹² 以下、かつ差が OMA/4 以下であることを
確認します。暗時は既定の `level="dark"`、0 W、`dark_invariant=True` が必要です。
掃引と逆算の雑音は従来の独立白色近似です。

| `components` | 置換する項 | 別に計算する白色項 |
|---|---|---|
| `dark` | 照射時にも変わらないと確認した暗雑音 | 光ショット、RIN、TIA |
| `photo_dark` | 光＋暗 | RIN、TIA |
| `photo_dark_rin` | 光＋暗＋電流換算した RIN | TIA |
| `system` | 同一 RX の全系 | なし |

RIN を含む下 2 行では、評価側の `OpticalInput` に光源 ID `source_id` と条件版
`source_revision` を指定します。取得側は各端点の測定記録から `RINConditions` を作り、
`CurrentPSD.rin_conditions` に渡します。光源 ID・条件版に加えて次の条件を積分前に照合します。

- `rin_reference` は総光基準 `"total"`（評価側の既定）または送信光基準 `"signal"` です。
  `signal_power_w` は損失後・背景加算前の信号光、`background_power_w` は一定背景光です。
  どちらも受信面の値 [W] で、総光量が同じでも内訳が異なれば拒否します。
- `noise_bandwidth_hz` [Hz] と `rin_db_per_hz` [dB/Hz] は `Receiver` と一致させます。
  白色換算値を持たないスペクトルでは双方に `rin_db_per_hz=None` を指定し、光源条件は記録します。
  RIN の分散は PSD に含まれるため、白色項は加算しません。`system` では受信機全体も照合します。

`dark` と `photo_dark` では `rin_conditions` を省略し、評価側の白色 RIN を使います。
[例 19](../examples/19_measured_pd.py) の仮想 A（受信 OMA −13.6 dBm、背景光 0 W）では、
−150 dB/Hz の RIN 込み合成 PSD で BER は 7.409302 × 10⁻¹³ です。−130 dB/Hz に変えると
この PSD の流用は拒否されます。光・暗ショットだけの PSD で白色 RIN を再計算すると
BER は 5.204976 × 10⁻⁷ です。

`measured_rms_a` に含まれる各内訳は `None` です。実測でゼロという意味はありません。
[計画書 4.3 節](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#noise) に積分と置換の数値例があります。

`DarkIVTable` は温度ごとに電圧基準面、逆電流の符号、逆電圧 [V] と電流 [A] を記録します。
`current_a` で暗時の大きさを取得できます。接合電圧の表に限り `solve_linear_dc` で
線形光電流源と DC 経路を連立し、純光電流、共通暗時補正後の電流、DC 微分、RF の 0 Hz 極限を
比較できます。下の G では接合表から 1 区間を選んで輸送モデルに接続できます。

<a id="dark-physics"></a>

## 暗電流の面積・周長依存性と輸送モデルへの接続（3 層化の G）

[例 20](../examples/20_dark_current_physics.py) は合成データで暗電流の寄与を推定し、
仮想 A・B に同じ暗電流枝を接続します。実測データによる精度検証は未実施です。

```bash
uv run python examples/20_dark_current_physics.py
```

### 面積と周長を分けられる条件

[層 3 の計算](../src/oma_ber/dark_current.py) は接合逆電圧 [V]・温度 [K]・工程をそろえ、
暗電流 [A] を **面積密度 [A/m²] × 接合面積 [m²] ＋ 周長密度 [A/m] × 周長 [m]** と仮定します。
`JunctionGeometry` で幾何と ID、`DarkSample` で接合電圧・温度・電流の大きさ・
標準不確かさ・測定下限・校正と検証の区分を指定します。

`fit_dark_geometry` は標準不確かさで重みを付け、列の大きさをそろえて特異値とランクを計算します。
校正用の観測だけを使い、測定下限以下の打ち切り値をゼロとして回帰することはありません。
標準不確かさは受信雑音に加算しません。

| 系列 | ランク | 言えること |
|---|---:|---|
| 幅と長さを変えた長方形 5 種 | 2 / 2 | 2 項の非負最小二乗推定が可能 |
| 同じ接合の並列数を変更 | 1 / 2 | 同じ面積・周長比の合計のみ推定可能。各係数は `None` |
| 幅固定で長さだけ変更し、定数漏れも未知とする | 2 / 3 | 3 項の分離は不能。`rank_with_offset` で診断 |

`DarkCurrentModel.from_fits` で同じ温度の 2 電圧間を線形補間します。
合成例では 0.5 V と 2 V を校正に使い、別素子（24 µm²、20 µm）の接合 1.5 V で照合しました。

| 温度 | 面積分 [µA] | 周長分 [µA] | 合計 [µA] |
|---|---:|---:|---:|
| 300 K | 9.60 | 25.00 | 34.60 |
| 330 K | 17.28 | 45.00 | 62.28 |

各温度は別々に校正しています。330 K の倍率 1.8 は合成用の仮定です。
この分離だけでバルクや表面での発生機構、トンネル電流の割合は決まりません。

### 暗電流の供給元と受信計算

既存の固定暗電流を使う場合は `TransportConditions.dark_current_a` [A] を指定します。
接合 I–V の 1 区間または層 3 のモデルを使う場合は、以下のように供給元を切り替えます。
ここでは例 16 相当の仮想素子 `pd` と接続条件 `acquired` を使います。

```python
from dataclasses import replace
from oma_ber import DarkCurrentModel, TransportPDProvider

branch = DarkCurrentModel(
    device_id="A",
    source="合成例 300 K",
    temperature_k=300,
    voltages_v=(0.5, 2.0),
    currents_a=(19.8e-6, 42.0e-6),
)
# 接合表を使う場合は branch = table.junction_model(segment=0)
conditions = replace(pd.conditions, dark_current_a=None, dark_source=branch)
provider = TransportPDProvider(replace(pd, conditions=conditions), acquired)
level = provider.evaluate_dc(0.5e-3)
print(level.photocurrent_a, level.dark_current_a, level.decision_current_a)
```

- 固定値と暗電流枝の併用、端子電圧表の再補正、校正電圧外への外挿、温度の混用を拒否します。
  従来の輸送係数の校正は固定暗電流で行い、接続後は係数を固定します。
- `photocurrent_a` は純光電流、`dark_current_a` は照射時の接合電圧における暗電流、
  `decision_current_a` は端子総電流から共通の無照射時電流を引いた値です。
  光・暗ショット雑音は各局所電流で求め、RIN は総電流の微分で換算します。
- 暗電流枝は蓄積電荷に寄与しない独立な並列枝と仮定します。信号には DC と RF それぞれの
  電圧帰還を含めます。ショット雑音には従来の独立白色・伝達 1 の近似を維持します。
  光レベルによって暗電流が変化する場合、暗時 PSD の一律流用はできません。

例 20 の外部バイアスは 1.5 V です。暗時にも DC 経路 10 Ω に電圧降下があるため、
接合 1.5 V での 34.600 µA に対して無照射時の電流は 34.594880 µA です。
これと同じ電流を固定した対照と、照射に応じて変化させた結果を比較します。

| 仮想 PD | 純光電流差 [µA] | 端子電流差 [µA] | 固定時の必要 OMA [dBm] | 連立時の必要 OMA [dBm] |
|---|---:|---:|---:|---:|
| A | 139.430675 | 139.410043 | −13.407515 | −13.403937 |
| B | 140.511676 | 140.490883 | −13.401010 | −13.397425 |

電流差は受信 OMA −8 dBm、必要 OMA は目標 BER 10⁻¹² の感度側です。
ER 6 dB、100 GBd、RF 経路 60 Ω、雑音帯域 50 GHz としました。
構造変更に伴う容量・輸送係数の変化は含めていません。
[計画書 8.1 節](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#dark-validation) に検算と実測に向けた課題を示します。
