---
name: post-race-review
description: 賽後檢討：用對手後來實際的進站和旗號，回頭看怎麼換胎最快。只查當時胎況或換胎紀錄不屬於這一類。
---

輸入：session_id、driver、as_of_lap。

## 計算步驟

1. 找最快的換法用 optimize_race_time，rival_policy 填 actual。
2. 使用者指定了進站圈和輪胎時用 simulate_field，rival_policy 一樣填 actual。

無法固定決策圈或工具失敗時就停止。

## 寫答案

- 第一句寫明「這是賽後檢討，用了對手後來的實際資料」，再寫最快的換法。
- 「比次快方案快幾秒」只能用 base_second_best_gap_s。
- 不說車隊當時應該這樣做，因為當時還不知道這些資料。

## 檢查重點

- 有說是賽後檢討，沒有寫成當時就能知道的決策。
- 沒有說這個換法真的會贏過當年，也沒有把當年的策略說成最佳答案。

## 參考

[共同規則](../references/rules.md)
