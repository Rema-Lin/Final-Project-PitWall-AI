---
name: safety-car-response
description: 假設某幾圈出安全車（SC）、虛擬安全車（VSC）或紅旗，比較怎麼換胎。
---

輸入：session_id、driver、as_of_lap，以及使用者指定的 kind=SC/VSC/RED、start_lap、end_lap。

## 計算步驟

1. scenario 的種類和起迄圈照使用者寫的填。沒寫起迄圈就不要自己加。
2. 只看單車用 compare_strategies；提到全場、交通或其他車用 optimize_race_time。兩者都帶同一個 scenario。
3. 要比較就讓工具搜尋，不要用 simulate_strategy 只試算一種換法。
4. 使用者要機率或區間時用 run_monte_carlo，帶同一個 scenario。
5. 有 scenario 時不要用 short_term_outlook，它不能算安全車。

情境超出剩餘圈數、沒有合法換法或工具失敗時就停止。

## 寫答案

- 第一句先寫「如果第幾到第幾圈有安全車」（或虛擬安全車、紅旗），再寫最快的換法和比次快方案快幾秒。
- 沒有起迄圈時，說明這次沒有把安全車算進去，請使用者補上第幾圈到第幾圈。
- 不寫 sc_bunching_s 的秒數，它是負數，改寫成「縮短幾秒」會通不過核對。

## 檢查重點

- 情境的種類和起迄圈和問題一樣，而且寫成假設，沒有說成預測會出安全車。
- 秒數差距是同一台車兩種換法的差距，不是和別台車的車距。
- 胎齡只核對答案和 tyre_age 是否一樣。tyre_age 比這一段跑過的圈數多不是錯誤，因為換上的可能是用過的胎。

## 參考

[共同規則](../references/rules.md)
