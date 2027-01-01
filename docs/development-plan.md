# robotorchan-reliability 開発計画書

対象: tanakakao/robotorchan-reliability / import robotorchan_reliability

## 目的と範囲
材料・構造・製造・設備に共通する故障確率、寿命、劣化、信頼性設計最適化を扱う。古典的解析を独立利用でき、GP・AL・BOはrobotorchanと統合する。故障は一般的な限界状態違反であり振動に限定しない。APIサーバー、GUI、認証、実設備の安全認証は対象外。初版は研究・設計支援用途。20 Phaseは提案であり、Phase 1の調査で合理的に調整可能。

## ロードマップ
| Phase | 実装成果 | 完了条件 |
|---|---|---|
| 1 | upstream監査、文献・競合比較、パッケージ骨格、CI、正規線形問題の試作 | SHA付き監査表、インストール、試作テスト、PR |
| 2 | 分布・相関・独立変換、Gaussian copula/Nataf、条件付き分布によるRosenblatt | 往復、周辺分布、相関、非正定値拒否、Jacobian検証 |
| 3 | 限界状態、問題定義、評価器、結果型、予算管理 | 符号・shape・例外・評価回数テスト |
| 4 | MC、scrambled Sobol QMC、区間推定 | 二項参照、ゼロ故障、独立scrambleによる誤差評価 |
| 5 | FORM (HLRFと安定化)、SORM (Breitung) | 線形厳密解、曲率検証、非収束明示 |
| 6 | Importance Sampling、Line Sampling | 重み・ESS・分散、複数設計点、参照比較 |
| 7 | Subset Simulation | 条件付きMCMC、閾値、相関考慮の誤差、独立反復 |
| 8 | GP代理モデル、robotorchanアダプター、故障確率積分 | 真値と代理の区別、共同サンプル、較正評価 |
| 9 | AK-MCS、U-function、EFF、SUR、候補集合・バッチ | ランダム/space-filling比較、重複防止、予算遵守 |
| 10 | ベイズ故障確率、停止判定 | epistemic区間とMC誤差分離、停止誤判定評価 |
| 11 | 直列・並列・k-out-of-n・一般論理系 | 共有入力の依存性保持、解析解比較 |
| 12 | 時間依存信頼性、初通過、outcrossing | 時間刻み収束、累積故障確率単調性 |
| 13 | Weibull/lognormal、打切り、Kaplan–Meier、寿命推定 | 尤度・打切り・参照ライブラリ比較 |
| 14 | Gamma/Wiener劣化、GP劣化、残存寿命 | 増分分布、初通過、観測誤差分離 |
| 15 | 関数値GPによる曲線規格適合 | 共同事後サンプル、格子収束、点別確率との区別 |
| 16 | Multi-fidelity、コスト考慮AL | 高忠実度基準の誤差、実コスト比較 |
| 17 | RBDO、RIA/PMA、二重ループ、BO | 真の制約再評価、設計点と確率変数の区別 |
| 18 | リスク・ロバスト・多目的設計 | CVaR、Pareto、確率制約の検証 |
| 19 | Factory、workflow、可視化、保存、外部連携 | 直接APIとの一致、再現性、optional依存テスト |
| 20 | 総合ベンチマーク、Notebook、理論・実装ガイド、配布 | 全公開API監査、実行済Notebook、wheel検証、残課題明記 |

## 優先ゲート
Phase 1–7: 古典的解析の正確性。8–10: GP/ALの実用性。11–16: 応用拡張。17–20: 設計・統合。後続機能のために未検証の前提を固定しない。Phase 1で既存機能との重複を解消し、外部ライブラリの再利用/独自実装を決定する。SORM、希少事象、時間依存、劣化の高度手法は精度検証ができなければexperimental扱いとする。

## 各Phase共通成果
コード、テスト、理論と実装の説明、実行コマンド、結果、制約、進捗台帳、コミット・PR（権限がある場合）。原則1 Phase 1 PR。Notebookは既存の章番号付き形式を参考にする。公開API名は実装前に既存命名と整合させる。
