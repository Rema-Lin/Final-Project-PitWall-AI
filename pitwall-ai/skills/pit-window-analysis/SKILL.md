---
name: pit-window-analysis
description: 現在進站會排第幾、該不該進站，以及比較早一圈或晚一圈。
---

輸入：session_id、driver、as_of_lap。

## 計算步驟

1. 目前輪胎、胎齡、旗號和 strategy_mode 已經查過就不要重查。
2. 問「現在進站」（會排第幾、會不會卡在車後、對手會不會進站、先進站能不能超過前車）時用 short_term_outlook。
3. 問「該不該進站」時，同一次一起呼叫 short_term_outlook 和 compare_strategies。
4. 只比較換法、沒有問現在進站時，用 compare_strategies。
5. 使用者要機率、區間或 Monte Carlo 時才用 run_monte_carlo；提到其他車時改用 run_field_monte_carlo。

工具說不能預測或失敗時就停止，不改參數硬算。

## 寫答案

- 有問現在進站：先寫進站後大約第幾名和把握高低，再寫早一圈或晚一圈差幾秒。
- 工具說不能預測名次（下雨、安全車、紅旗）時寫出原因，不要自己猜名次。
- 使用者問的圈數不在工具列出的換法裡，就說這次沒有算到那一圈。
- 沒問到的對手進站機率和先進站成功率不用寫。

## 檢查重點

- 進站後的名次是出站時的預測，不是完賽名次；把握的百分比是測試時猜中的比例，不是這一次的機率。
- 沒有替使用者決定該不該進站；ranking_status 不是 clear 時有說分不出哪個快。
- 胎齡只核對答案和 tyre_age 是否一樣。tyre_age 比這一段跑過的圈數多不是錯誤，因為換上的可能是用過的胎。

## 參考

[共同規則](../references/rules.md)
