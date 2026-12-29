# 新セッション用のプロンプト案

[引き継ぎ書](SESSION_HANDOFF.md)と同じローカル作業フォルダを開く。現状確認には A を使う。B・C の可視化と多点フィットは[合成データで実装・検証済み](PD_LEVEL2_PHASE3.md)のため、以下に当時の依頼内容を記録として残す。

## A　引き継ぎと現状確認だけを行う

```text
RX_System_PD の作業を前セッションから引き継いでください。日本語で対応してください。
AGENTS.md、docs/SESSION_HANDOFF.md、docs/PD_LEVEL2_MODEL.md、
docs/execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md の順に読み、
git status --short --branch --untracked-files=all と git log -1 --oneline を確認してください。

作成時点では feature/oma-ber-mvp の b92ad40 に、RFモデルとLevel 2 Phase 1・2の
未コミット・未追跡ファイルがありました。実際の作業ツリーを優先し、
examples/12_pd_transport.py の出力を引き継ぎ書の仮想PD A・Bと照合してください。
Phase 3の追加後は examples/12_plot_pd_transport.py と examples/13_fit_pd_transport.py も
実行し、docs/PD_LEVEL2_PHASE3.md の合成データでの検証結果と照合してください。
ファイルが不足していれば作業フォルダとworktreeを確認してください。

今回は現状、照合結果、未完了項目、次に必要なデータを簡潔に報告するところまでです。
ソースや文書の編集、Gitでの復元・削除・コミット・Pushは行わないでください。
```

## B　Level 2 Phase 3 の実装とテストに進む

```text
RX_System_PD のローカル作業を引き継ぎ、Level 2 Phase 3「実測校正と可視化」の
実装とテストを進めてください。日本語で対応してください。

最初に AGENTS.md、docs/SESSION_HANDOFF.md、docs/PD_LEVEL2_MODEL.md、
docs/execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md を読んでください。
git status --short --branch --untracked-files=all で未コミット分を含む現状を確認し、
examples/12_pd_transport.py で仮想例 A・B を再現してください。
従来の飽和モデルのPhase 3は実装済みです。今回の対象はTransportPDのPhase 3です。

・既存の定常解と小信号RF計算を使い、平均光入力に対する電界、蓄積電荷、
  DC圧縮、3 dB帯域、25/50/80 GHzのRF圧縮を比較できる図を作ってください。
  既存のテキスト例12を残し、図の保存・表示は --save と --show の指定時に限定してください。
・計画に沿って多点フィット、識別性の確認、校正に使わないデータでの評価を実装してください。
  実測がなければ合成データで実装・テストを進め、実機精度は未評価と明記してください。
  1 mWは静的光電流の1 dB圧縮点です。RFの上限に流用しないでください。
・既存APIと従来結果を保ち、テスト、実行例、README、計画書の進捗を更新してください。
  uv run --frozen pytest、uv run --frozen ruff check .、関連例、git diff --check を実行し、
  図と数値を確認した上で、結果と実測待ちの項目を報告してください。

リポジトリ内の通常の修正は確認を繰り返さず判断で進めてください。
未コミットの作業と .DS_Store を保持し、コミット・Pushは明示依頼まで行わないでください。
```

## C　実測前に可視化だけを先行する

```text
RX_System_PD で AGENTS.md、docs/SESSION_HANDOFF.md、
docs/execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md と docs/PD_LEVEL2_MODEL.md を読み、
git status --short --branch --untracked-files=all でローカルの変更を確認してください。
今回はLevel 2 Phase 3のうち、仮想PD A・Bの可視化とそのテストだけを実装してください。

examples/12_pd_transport.py の条件を再利用し、平均光入力に対する内部電界、蓄積電荷、
DC圧縮、帯域、25/50/80 GHzの小信号RF圧縮と1 dB到達点を比較してください。
仮想例と明示し、未到達や適用範囲外を区別してください。従来の数値出力は維持し、
作図例は --save、--show に対応させてください。実測フィットと有限変調は今回の対象外です。

通常の修正は裁量で進め、既存の未コミット分を保持してください。コミット・Pushは不要です。
全テスト、Ruff、図の保存と表示内容を検証し、結果と図の場所を日本語で報告してください。
```
