---
name: race-time-optimization
description: 考慮其他車（交通、卡住），搜尋讓完賽時間最短的進站圈與輪胎；使用者還沒指定要在哪一圈換什麼胎。
---

輸入：session_id、driver、as_of_lap；使用者有寫起迄圈時加上安全車情境。

## 計算步驟

1. 找最快的換法用 optimize_race_time。問題提到卡住、交通或其他車，又問怎麼換比較快時也用它，不要改用只看單車的 compare_strategies。
2. rival_policy 用 model_best；只有使用者明確要賽後檢討才用 actual。
3. 使用者寫了 SC、VSC 或紅旗的起迄圈才加 scenario。
4. 要區間、機率或隨機安全車時改用 run_field_monte_carlo。
5. 使用者已經指定進站圈和輪胎時改用 simulate_field，不重新搜尋。

工具說不支援、沒有合法換法或失敗時就停止。

## 寫答案

- 第一句寫第幾圈換什麼胎。有安全車情境時，先寫「如果第幾到第幾圈有安全車」。
- 「比次快方案快幾秒」只能用 base_second_best_gap_s。
- 不寫 sc_bunching_s 的秒數，它是負數，改寫成「縮短幾秒」會通不過核對；要提就只說安全車會讓車距變小。
- 使用者問會不會卡車時才寫交通損失的秒數。

## 檢查重點

- 秒數是模擬，不是真實比賽結果；安全車是使用者假設的，不是預測。
- 和次快方案的差距，沒有跟「不考慮其他車時最快的方案」的差距混在一起。
- field_complete=false 時有說部分車輛沒有算進去。
- 胎齡只核對答案和 tyre_age 是否一樣。tyre_age 比這一段跑過的圈數多不是錯誤，因為換上的可能是用過的胎。

## 參考

[共同規則](../references/rules.md)。超車模型只有門檻與跟車間距，沒有 DRS、藍旗、事故或罰秒。
