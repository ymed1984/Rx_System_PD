# 完了資料と現行資料の対応表

[README](../../README.md) ｜ [現在の引き継ぎ](../SESSION_HANDOFF.md) ｜ [v0.6 の実装記録](../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06) ｜ [T12 の開始条件](../T12_MEASUREMENT_VALIDATION.md#readiness)

2027-01-01 に、実装の経緯を確認するときだけ使う資料をここに移しました。旧計画の未採用案、レビュー時点の不具合や試験件数、依頼文中の実行指示・パスは当時の記録です。各行の右欄から現在の使い方と検証範囲を確認できます。

## 旧計画

移動前は `docs/execplans/` にありました。ファイル名はそのままです。

| 完了資料 | 保存した内容 | 現在参照する資料 |
|---|---|---|
| [OMA_BER_MVP_EXECPLAN.md](execplans/OMA_BER_MVP_EXECPLAN.md) | 初期 NRZ/OOK、単位、雑音、BER、リンク損失の設計 | [基本 API と数値例](../OMA_BER_IMPLEMENTATION.md) |
| [OMA_BER_STABILIZATION_EXECPLAN.md](execplans/OMA_BER_STABILIZATION_EXECPLAN.md) | しきい値、逆算、表示の修正前後の値 | [数値計算の要点](../OMA_BER_IMPLEMENTATION.md#数値計算の要点) |
| [OMA_BER_SATURATION_EXECPLAN.md](execplans/OMA_BER_SATURATION_EXECPLAN.md) | 静的圧縮、定格と帯域低下の Phase 1〜3 | [物理原理](../OMA_BER_PHYSICS.md)・[80 GHz の試算](../PD_DESIGN_80GHZ.md) |
| [OMA_BER_VISUALIZATION_EXECPLAN.md](execplans/OMA_BER_VISUALIZATION_EXECPLAN.md) | 可視化の当初案。雑音内訳図・リンク予算図の提案も含む | [実装済みの作図例](../OMA_BER_IMPLEMENTATION.md#サンプル一覧) |

## レビュー

移動前は `docs/reviews/` にありました。指摘番号は各版の採番を保っています。

| 完了資料 | 対象と主題 | 現在参照する資料 |
|---|---|---|
| [OMA_BER_THREE_LAYER_REVIEW.md](reviews/OMA_BER_THREE_LAYER_REVIEW.md) | v0.1 の層間の責務、単位、検証条件 | [3 層の仕様](../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#layers) |
| [OMA_BER_THREE_LAYER_REVIEW_V04.md](reviews/OMA_BER_THREE_LAYER_REVIEW_V04.md) | R01〜R09 の反例と独立検算 | [回帰試験と修正記録](../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v05) |
| [OMA_BER_THREE_LAYER_REVIEW_V05.md](reviews/OMA_BER_THREE_LAYER_REVIEW_V05.md) | R10〜R13 の出典、閉端、端点理由、比較域 | [v0.6 の確認結果](../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v06) |

## 実装依頼文

| 完了資料 | 移動前の場所 | 現在参照する資料 |
|---|---|---|
| [CODEX_TASK_PROMPTS.md](prompts/CODEX_TASK_PROMPTS.md) | リポジトリ直下 | [開発ルール](../../AGENTS.md)・[再現手順](../SESSION_HANDOFF.md) |
| [CODEX_VISUALIZATION_TASK_PROMPTS.md](prompts/CODEX_VISUALIZATION_TASK_PROMPTS.md) | リポジトリ直下 | [作図と保存先](../REFERENCE_EN.md#how-to-run-examples) |
| [NEXT_SESSION_PROMPTS.md](prompts/NEXT_SESSION_PROMPTS.md) | `docs/` | [実測前の確認事項](../T12_MEASUREMENT_VALIDATION.md#readiness) |

## 現行側に残した資料

- [3 層化計画](../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md) は受け渡し仕様・端点判定・試験条件を参照するため、[Level 2 計画](../execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md) は実測校正と未実装の Phase 4 を管理するため、従来の場所に残しました。
- 旧 README の日本語使用例は [受信器ガイド](../RECEIVER_GUIDE.md)、英文の数式・引数・コマンドは [英文リファレンス](../REFERENCE_EN.md) に移しました。
- [T12](../T12_MEASUREMENT_VALIDATION.md#checklist) は実機検証の進行に使います。完了したのは P3 までのソフトウェア実装と合成演習です。
