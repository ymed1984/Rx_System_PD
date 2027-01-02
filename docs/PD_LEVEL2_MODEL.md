# Level 2　PD の静的飽和と RF 圧縮を結ぶ等価モデル

**Phase 1・2、Phase 3 の合成データ検証、Phase 5 の NRZ 単点評価・必要 OMA 探索まで実装済み** ｜ [実装計画](execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md) ｜ [現行の 80 GHz PD 試算](PD_DESIGN_80GHZ.md)

## 実装済みの範囲と再現手順

[例 12](../examples/12_pd_transport.py) をリポジトリのルートから実行すると、末尾の仮想例 A・B の定常状態、帯域、複素応答の振幅・位相、小信号 RF 1 dB 点を表示する。[Phase 3 の比較図と多点校正](PD_LEVEL2_PHASE3.md)で合成データによる検証を再現できる。[例 16](../examples/16_transport_receiver.py) は同じ係数を固定し、光 0・光 1 での定常電流と平均光入力での負荷込み応答から NRZ の単点 BER を求める。[3 層化計画](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#design-status)に検証結果を示す。[例 18](../examples/18_transport_oma_search.py) では A・B の成立区間と固定暗電流の影響を比較できる。実機での精度評価と有限変調は今後の課題。

```bash
uv run --frozen python examples/12_pd_transport.py
uv run --frozen python examples/12_plot_pd_transport.py --save
uv run --frozen python examples/13_fit_pd_transport.py --save
uv run --frozen pytest tests/test_transport*.py
```

| 入口 | 入力と出力 |
|---|---|
| [TransportConditions、TransportPD](../src/oma_ber/transport.py) | 光・回路・速度則の条件と、抽出長、損失率、生成係数、遮蔽係数を分けて保持。各入力は SI 単位 |
| [TransportTargets、calibrate_transport_pd](../src/oma_ber/transport_calibration.py) | 3 つの設計値と既知条件に加えて、`loss_rate_per_s` か `extraction_length_m` の片方を指定して `TransportPD` を返す |
| `operating_point(optical_power_w, pd)` | 定常状態を返す。DC 傾きは `differential_responsivity_a_per_w`、DC 圧縮は `dc_compression_db`。物理的な定常解がない場合は `TransportDomainError` |
| [small_signal_response_a_per_w](../src/oma_ber/transport_rf.py) | 周波数 [Hz]、動作点、同じ PD を渡す。複素値 [A/W] の位相は `cmath.phase` で rad に換算 |
| `transport_bandwidth_hz(point, pd)`、`small_signal_compression_db(frequency_hz, point, pd)` | 前者はその動作点での半電力帯域 [Hz]、後者は同一周波数の低入力応答からの低下量 [dB] |
| `find_transport_1db(pd, max_power_w=...)` | 0 W から最初の静的 1 dB 点を探索。`frequency_hz` を追加すると小信号 RF の 1 dB 平均光入力を探索。静的圧縮点を RF の上限には使わない |
| [fit_transport_pd](../src/oma_ber/transport_fit.py) | 複数のバイアス・光入力での DC 電流 [A] と絶対複素応答 [A/W] から共通の輸送係数を推定し、各初期値の解・残差・識別性の指標を返す |

`find_transport_1db` の結果は、到達時に `status="reached"` と `input_power_w` [W] を返す。それ以外では `input_power_w=None` と最終有効点 `last_valid_power_w` [W] を確認する。探索端未達は `not_reached`、任意の校正上限 `calibration_limit_w` または定格 `power_limit_w` で止まった場合は `calibration_limit` または `power_limit`、定常解の範囲外は `out_of_range`、数値的な未収束は `not_converged` とする。

## 1. 設計上の問い

低入力受光感度 **0.9 A/W**、低入力の光電変換 3 dB 帯域 **80 GHz**、静的光電流が 1 dB 圧縮する光入力 **1 mW** を基準条件の設計値とする。80 GHz は負荷を含む帯域と仮置きし、測定基準面の確認後に適用する。静的電流は暗電流を差し引く。1 mW のときの電流は $0.9\times10^{-3}\times10^{-1/20}=0.802126$ mA と決まる。**3 値だけでは RF 圧縮点は決まらない。**

検討対象は利得のない逆バイアス PIN 型 PD。Ge-on-Si を想定するが、実素子の接合配置と光の吸収分布を確認する。APD、UTC 型、強い電界反転、熱暴走、TIA 過負荷は適用外とする。

- 現行の [静的曲線](../src/oma_ber/saturation.py)と[正弦波計算](../src/oma_ber/rf.py)では、帯域一定・微小変調なら $C_{\rm RF}=3C_{\rm DC}$ となる。係数 3 は採用した関数形から生じる。
- Level 2 では、蓄積電荷が有効電界を弱め、抽出が遅くなる過程をモデル化する。**定常時に何割の電荷を回収できるか**と、**変調にどこまで追従できるか**を、同じ電荷収支から計算する。
- Ge-on-Si PD の実測で、受光感度がほぼ一定の領域でも帯域が低下した例がある。[Jiang ら、図 2〜4](https://www.mdpi.com/2079-4991/15/5/398)。空間電荷による PIN 型の電界遮蔽については[高出力 PD のレビュー、図 2](https://www.mdpi.com/2076-3417/14/8/3410)を参照。文献の素子の数値はこの PD に転用しない。

以下は**電荷を一つの状態に集約する本プロジェクトの仮説**。有効電界の近似、抽出率、損失率は検証対象である。電界の空間分布、電子と正孔の個別の走行・誘導電流を解く精度は想定しない。

## 2. パラメータと入手方法

### 評価条件と観測量

| 項目 | 記号・単位 | 設計値または入手方法 |
|---|---|---|
| 受光感度、帯域、DC 圧縮点 | $R_0$ [A/W], $f_0$ [Hz], $P_c$ [W] | 0.9、$80\times10^9$、$10^{-3}$。校正・検算に使用 |
| 波長、温度、偏光、光入力基準面 | $\lambda$ [m], $T$ [K] | 測定条件。PD 入力端までの結合損失を補正。温度や波長を変えた予測には別途校正が必要 |
| 逆バイアスの大きさ、暗電流 | $V_R$ [V], $I_d$ [A] | 電源の設定と暗時 I–V。逆電圧を正の大きさで渡す |
| 光入力、RF 周波数、変調度 | $P,\bar P$ [W], $f$ [Hz], $m$ [1] | 一定光または正弦波の平均光入力。有限変調は $0<m\le1$。微小変調は別の極限計算 |
| 有効範囲と定格 | [W], [Hz], [V] | 校正した平均光入力・ピーク入力・周波数・バイアス範囲と、絶対最大定格を分けて記録 |

### 一つの動作条件で順算に使う値

| 物理量 | 入力名案・単位 | 決め方 |
|---|---|---|
| 内蔵電位 $V_{\rm bi}$、電極間の有効距離 $d$ | `built_in_voltage_v` [V], `field_distance_m` [m] | 断面、C–V、デバイス解析。横型では電極方向の距離を使い、導波路長と区別 |
| DC 経路抵抗 $R_D$ | `dc_path_resistance_ohm` [Ω] | 接触・直列抵抗とバイアス供給経路の合計。バイアスティー使用時の RF 終端は通常 DC 経路から外れる |
| 直列抵抗 $R_s$、RF 負荷 $R_L$ | `series_resistance_ohm`, `load_ohm` [Ω] | S11、配線モデル、評価回路から取得。$R_A=R_s+R_L$。初版は実抵抗負荷 |
| 電気的な合成容量 $C$ | `total_capacitance_f` [F] | 接合と同じ節点に換算できる寄生分を含む。C–V と S11 で分離。合成容量に寄生分を再加算しない |
| 有効移動度 $\mu$、飽和速度 $v_s$、遷移指数 $\beta$ | `mobility_m2_per_v_s` [m²/(V·s)], `saturation_velocity_m_per_s` [m/s], `velocity_exponent` [1] | 対象材料・温度・結晶方位の速度特性を初期値とし、低光入力のバイアス掃引で確認 |
| 有効抽出長 $L$ | `extraction_length_m` [m] | 走行時間を一つの極で表すための有効値。構造・輸送解析で拘束するか、RC 分離後の応答で校正 |
| 損失率 $b$ | `loss_rate_per_s` [1/s] | 再結合・捕獲をまとめた有効率。$b=1/\tau_{\rm loss}$。独立な効率情報か複数条件のデータで推定 |
| 損失前の生成係数 $R_g$ | `generation_responsivity_a_per_w` [A/W] | 吸収率・量子効率から見積もるか、$R_0$ と収集効率から導出。非増倍型では $R_g\le q\lambda/(hc)$ |
| 遮蔽係数 $K$ | `screening_v_per_c` [V/C] | 構造から初期値を与えるか、DC 圧縮曲線から同定。下記の $\kappa$ と同時には調整しない |

$K$ の構造近似は $K=\kappa d/(\epsilon_0\epsilon_r A_{\rm eff})$。$\epsilon_r$ は比誘電率、$A_{\rm eff}$ [m²] は局所的な光生成領域を電界方向に投影した有効面積、$\kappa$ は電荷の偏りと分布を含む無次元係数。弱い遮蔽での電界低下を $\kappa Q/(\epsilon_0\epsilon_r A_{\rm eff})$ と置く。**接合容量を決める面積と光生成領域は別に取得する。** 面積が不明なら $K$ のみを報告する。$K$ のフィットだけで面積変更の効果を断定しない。

## 3. 共通の電荷収支と定常解

$Q$ [C] は一対につき電荷素量一つに換算した移動キャリアの蓄積量。領域全体の正味電荷とは異なる。$V_j$ [V] は接合に残る外部逆バイアス。$U=V_{\rm bi}+V_j$ とする。

```math
x=\frac{KQ}{U},\qquad E=\frac{U}{d(1+x)},\qquad
v(E)=\frac{\mu E}{[1+(\mu E/v_s)^\beta]^{1/\beta}},\qquad a(E)=\frac{v(E)}{L}.
```

$E$ [V/m] は輸送を律速する場所の代表電界。$1/(1+x)$ は弱い遮蔽で $E\simeq(U-KQ)/d$ となる滑らかな近似で、電極間の平均電界は $U/d$。強い遮蔽での精度は測定で確認する。速度式は [Caughey–Thomas 型の高電界移動度、式 4.104](https://www.iue.tuwien.ac.at/phd/dhar/node26.html) に電界を掛けた形を使う。Ge の係数は別途必要となる。

```math
g=R_g P,\qquad I=a(E)Q,\qquad \dot Q=g-I-bQ,\qquad
V_{j,\mathrm{dc}}=V_R-R_D(I_d+I_{\mathrm{dc}}).
```

$g$、$I$、$bQ$ はすべて A。$I$ は光電流源の電流で暗電流を含まない。定常解は $Q=g/(a+b)$、$I_{\rm dc}=g\,a/(a+b)$ を電界と整合させる。$b=0$ なら定常解がある範囲で $I_{\rm dc}=g$。この場合も電荷の応答速度は低下し得る。

**求解法**　$P=0$ では $Q=I=0$。$b>0$ では $I_{\rm dc}=g-bQ$ を電圧式に代入し、$0\le Q\le g/b$ かつ $V_j>0$ の区間で次の残差をゼロにする。

```math
F(Q)=Q\,a(E(Q,V_j(Q)))+bQ-g.
```

下限が $V_j=0$ の場合は片側極限で符号を調べ、境界の解を除く。次節の係数を使うと $F'=A+b(1+R_D B)>0$ で、許容解があれば一意。$b=0$ では $I=g$ から $U$ を固定し、$K>0$ のとき $g<\mu U^2/(LdK)$ が有限解の条件となる。無次元化した変数で区間を広げて求め、$K=0$ なら直接 $Q=g/a$。電圧不足や解なしは適用範囲外として返す。

DC 圧縮は $C_{\rm DC}=20\log_{10}(R_0 P/I_{\rm dc})$ [dB]。$P_c$ はこれが初めて 1 dB に達する光入力。0 W では極限値を使う。

### 3.1 NRZ 逆算で使う物理端と静的な制約

[層 2 の範囲算出](../src/oma_ber/transport.py) は暗時の接合電圧 $V_d=V_R-R_D I_d>0$ を使用する。各端点と、信号応答を使う場合の平均光に同じ物理条件を適用する。次の条件で求める有限上限はすべて開端。定格が未指定の場合、上限が存在しないことから入力の安全性は判断できない。

- **損失なし**　$b=0$ では $I=g$。$R_D>0$ なら $g<V_d/R_D$ が必要。さらに $K>0$ では $S=LdK/\mu$ として $R_Dg+\sqrt{Sg}<V_{\rm bi}+V_d$ が必要になる。等号での正根と電圧制限の小さい方を $R_g$ で割って上限 [W] を得る。$R_D=K=0$ なら有限上限はない。
- **損失あり**　$b>0$ では生成電流の増分を $bQ$ で失うこともできる。$R_D>0$ で接合逆バイアスが尽きるには $I_*=V_d/R_D$ が必要。$V_j=0$ に固定して $I(Q)=Qv(E)/L$ を考える。$V_{\rm bi}=0$ または $K>0$ かつ $I_*\ge V_{\rm bi}^2/S$ のとき、有限の $Q$ でこの電流に届かない。$R_D=0$ の場合も有限上限はない。それ以外では単調な $I(Q_*)=I_*$ を解き、$(I_*+bQ_*)/R_g$ が上限 [W] となる。
- **静的な光 1 制約**　現在の低入力受光感度から $R_c=R_0 10^{-1/20}$ を置く。$b>0$ では $Q/I=(R_g/R_c-1)/b$ と $V_j=V_d-R_D I$ を使い、速度則を満たす $I$ を解く。物理域内で到達すれば $P_c=I/R_c$ を `PDRange.static_p1_w` に返す。到達しないときは `None`。この制約を指定した場合だけ $P_1\le P_c$ を適用する。電流差圧縮制約と、定格・校正範囲は独立に扱う。

## 4. 小信号での RF 応答

電荷の抽出と電気回路を分ける考え方は [NTT の Ge-PD 等価回路、図 2〜3](https://ntt-review.jp/archive/ntttechnical.php?contents=ntr201601fa5.html)を参照。ここでは光電流源と $C$ を同じ接合節点に並列に置き、外部経路を $R_A$ とする。光電流の増加で逆電圧が減る向きに符号を取る。

平均光入力 $\bar P$ の定常点で、$\zeta=[1+(\mu E/v_s)^\beta]^{-1}$ とおく。光電流源の偏微分は次の通り。

```math
A=\left.\frac{\partial I}{\partial Q}\right|_{V_j}
=a\left(1-\frac{\zeta x}{1+x}\right)\ [\mathrm{s^{-1}}],\qquad
B=\left.\frac{\partial I}{\partial V_j}\right|_Q
=\frac{I\zeta(1+2x)}{U(1+x)}\ [\mathrm{S}].
```

$s=j2\pi f$、$R=R_A$ とし、電荷収支と接合節点の電流収支を線形化する。$\delta I_L$ は負荷に流れる変調電流。

```math
\begin{bmatrix}s+b+A & B \\ A & sC+1/R+B\end{bmatrix}
\begin{bmatrix}\delta Q\\ \delta V_j\end{bmatrix}
=\begin{bmatrix}R_g\delta P\\0\end{bmatrix},\qquad
\delta I_L=-\delta V_j/R .
```

```math
H(s;\bar P,R)=\frac{\delta I_L}{\delta P}
=\frac{R_g A}{(s+b+A)(1+sRC)+R B(s+b)}
\quad [\mathrm{A/W}].
```

- **DC 微分受光感度**は $dI_{\rm dc}/dP=H(0;\bar P,R_D)$。$R_D=0$ は伝達関数の極限で扱う。バイアスティーで DC と RF 経路が異なる場合は抵抗を使い分ける。
- **入力ごとの 3 dB 帯域**は $|H(j2\pi f;\bar P,R_A)|^2=|H(0;\bar P,R_A)|^2/2$ の最初の正根。ここでの 0 Hz は RF 負荷を保った低周波外挿を指す。
- **RF 圧縮**は同一周波数、同一変調度、同一負荷で低光入力からの外挿と比較する。微小変調で $C_{\rm RF}=20\log_{10}(|H(s;0,R_A)|/|H(s;\bar P,R_A)|)$ [dB]。最初の 1 dB 到達点を平均光入力 [W] で報告する。周波数ごとの通常の帯域損失はこの比に含めない。

低入力で $A=a_0$、$B=0$、$\tau_0=1/(a_0+b)$。従って

```math
R_0=R_g a_0\tau_0,\qquad
\frac{H(s;0,R_A)}{R_0}=\frac{1}{(1+s\tau_0)(1+sR_A C)}.
```

この 2 極に 80 GHz のフィルタを追加すると帯域損失を二重計上する。従来の `bandwidth_curve` は比較データとして使う。

## 5. 有限変調の RF 基本波（Phase 4 の計画、未実装）

小信号の傾きだけで変調度 59.85% を扱うと、周期内の電界変化を落としてしまう。正弦波 $P(t)=\bar P(1+m\cos\omega t)$ の周期定常解を高調波バランス法で計算する。前回と同じ光の上下限にする比較条件は $m=(10^{6/10}-1)/(10^{6/10}+1)=0.59847998\ldots$。NRZ の符号列は入力しない。

$X(t)=\sum_n X_n e^{jn\omega t}$ と置く。光の係数は $P_0=\bar P$、$P_{\pm1}=m\bar P/2$、その他は 0。添字 0 はここでは時間平均を表す。$I_n$ は瞬時の $Q\,a(E)$ のフーリエ係数。

```math
(jn\omega+b)Q_n=R_g P_n-I_n,\qquad
V_{j,0}=V_R-R_D(I_d+I_0),\qquad
V_{j,n}=-\frac{R_A I_n}{1+jn\omega R_A C}\quad(n\ne0).
```

```math
I_{\rm pk}=2\left|\frac{I_1}{1+j\omega R_A C}\right|,\qquad
P_{\rm RF}=\frac{R_L I_{\rm pk}^2}{2},\qquad
C_{\rm RF}=20\log_{10}\frac{m\bar P\,|H(j\omega;0,R_A)|}{I_{\rm pk}}.
```

$P_{\rm RF}$ は負荷に届く基本波の平均電力 [W]。直列抵抗での消費は含めない。$m\to0$ で前節に一致する。有限変調で生じる平均電流のずれも解き、$I_0=I_{\rm dc}(\bar P)$ と固定しない。高調波でも同じ実抵抗と容量を仮定するため、次数収束と実回路の妥当性は別に検証する。[15 GHz での RF 圧縮測定例、図 14](https://www.mdpi.com/2076-3417/9/4/623)のように周波数とバイアスを記録し、横軸が実測電流の場合には同時測定した光入力と対応づける。

## 6. 3 つの設計値を使った校正と検算

以下は他の入力を固定した場合の逆算手順。実測値が多数あれば全点の残差も評価する。一度校正した $R_g,L,K$ は同じ設計の電力・バイアス掃引で固定し、毎回 80 GHz や 1 mW に合わせ直さない。

1. **回路と輸送を分離する。** $\omega_0=2\pi f_0$ とおき、2 極の半電力条件から $\tau_0=\sqrt{2/[1+(\omega_0 R_A C)^2]-1}/\omega_0$。有限の正の輸送時間には $R_A C<1/\omega_0=1.9894$ ps が必要。例えば $R_A=50$ Ω なら $C<39.79$ fF。80 GHz が回路除去後の帯域ならこの逆算は使わず、どの応答が除去されたかを確認する。
2. **生成と損失を分離する。** $E_0=(V_{\rm bi}+V_R-R_D I_d)/d$。$b$ を独立に与えたとき、$a_0=1/\tau_0-b>0$、$L=v(E_0)/a_0$、$R_g=R_0/(a_0\tau_0)$。$L$ が既知なら $b=1/\tau_0-v(E_0)/L$ を逆算できる。負の損失率や量子効率上限の超過は条件不整合とする。
3. **静的圧縮点から遮蔽を拘束する。** $b>0$ のとき下式で $K$ を得る。$b=0$ では有効な定常解に 1 dB の DC 圧縮が生じないため、$P_c$ から $K$ を同定できない。

```math
I_c=R_0P_c10^{-1/20},\quad Q_c=(R_gP_c-I_c)/b,\quad
U_c=V_{\rm bi}+V_R-R_D(I_d+I_c),\quad v_c=L I_c/Q_c,
```

```math
E_c=\frac{v_c}{\mu[1-(v_c/v_s)^\beta]^{1/\beta}},\qquad
K=\frac{U_c}{Q_c}\left(\frac{U_c}{dE_c}-1\right).
```

$Q_c>0$、$U_c>V_{\rm bi}$、$0<v_c<v_s$、$K\ge0$ を確認する。条件が合わないときの丸め込みは禁止。$P_c$ を校正に使った場合はその再現を予測精度に数えない。

### 数値照合用の仮想例

**実機の推奨値や予測範囲を示す表ではない。** 3 つの設計値を満たす異なる組合せが存在することを、上記の逆算・順算で確認した。例では $\lambda=1550$ nm、$V_R=1.5$ V、$V_{\rm bi}=0.5$ V、$I_d=0$ A、$d=400$ nm、$\mu=0.04$ m²/(V·s)、$v_s=60000$ m/s、$\beta=1$、$R_D=R_s=10$ Ω、$R_L=50$ Ω、$C=20$ fF を仮定。$\tau_0=1.358735954$ ps。表の丸め値を再入力せず、損失時間から上式で再計算する。

| 評価量 | 仮想例 A | 仮想例 B |
|---|---:|---:|
| 仮定した損失時間 $1/b$ | 8 ps | 20 ps |
| 導出した $L$ | 75.541 nm | 67.282 nm |
| 導出した $R_g$ | 1.084131 A/W | 0.965600 A/W |
| 導出した $K$ | $2.7342162\times10^{15}$ V/C | $4.7203994\times10^{15}$ V/C |
| 低入力受光感度・帯域・DC 1 dB 入力 | 0.9 A/W・80 GHz・1 mW | 0.9 A/W・80 GHz・1 mW |
| 平均光入力 0.5 mW での小信号帯域 | 62.376 GHz | 47.451 GHz |
| 25 GHz 微小変調 RF 1 dB 入力 | 0.445303 mW | 0.409500 mW |
| 50 GHz 微小変調 RF 1 dB 入力 | 0.330084 mW | 0.262325 mW |
| 80 GHz 微小変調 RF 1 dB 入力 | 0.243930 mW | 0.177626 mW |
| 50 GHz、$m=0.59848$ の RF 1 dB 入力 | 0.326838 mW | 0.257743 mW |
| そのときの 50 Ω 負荷への基本波電力 | −33.41 dBm | −35.48 dBm |

[小信号のテスト](../tests/test_transport_rf.py)と[逆算のテスト](../tests/test_transport_calibration.py)で小信号までの照合値を検証する。計画作成時の独立した数値確認では、微分受光感度を静的電流の中心差分、伝達関数を複素 2 元連立方程式と照合した。有限変調では高調波次数を 7、15、31 と変えて上表の表示桁の一致を確認した。前回の 0.5396 mW と同じ変調条件で比べるのは表の下から 2 行目である。

**実測で確かめる項目**は、同じバイアス・負荷での光入力対 DC 電流と複素光電応答。例えば 0.5 mW では上の仮想 2 例の帯域が約 15 GHz 異なる。実機で取得できる点は [T12 の開始条件](T12_MEASUREMENT_VALIDATION.md#readiness) を確認し、[予備測定](T12_MEASUREMENT_VALIDATION.md#pilot) で決める。定格内の複数点を測れば、静的な 1 点だけでは分からない違いを検証できる。実測と合わない場合は、[実装計画](execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md)に沿って回路、抽出、遮蔽の順に切り分ける。
