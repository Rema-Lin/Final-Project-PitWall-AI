---
name: safety-car-response
description: 假設某幾圈出安全車（SC）、虛擬安全車（VSC）或紅旗，比較怎麼換胎；只看單車或考慮其他車都用這一份。
---

輸入：session_id、driver、as_of_lap，以及使用者指定的 kind=SC/VSC/RED、start_lap、end_lap。

## 計算步驟

1. scenario 的種類和起迄圈照使用者寫的填。沒寫起迄圈就不要自己加。
2. 沒提到其他車或說只看單車時用 compare_strategies；提到全場、交通或其他車時用 optimize_race_time。只選一個，帶 scenario；兩個都算會變成拿不同的算法來比。
3. 要比較就讓工具搜尋，不要用 simulate_strategy 只試算一種換法。
4. 使用者要機率或區間時用 run_monte_carlo，提到其他車時用 run_field_monte_carlo，帶同一個 scenario。
5. 有 scenario 時不要用 short_term_outlook，它不能算安全車。
6. optimize_race_time 回傳 unsupported_lapped_field（有車落後太多圈）時，改用 compare_strategies 只看單車，帶同一個 scenario。

情境超出剩餘圈數、沒有合法換法或其他工具失敗時就停止。

## 第二輪

第一輪用了 compare_strategies 或 optimize_race_time，而且有帶 scenario 時，用成功的那個工具再算一次「沒有安全車」：拿掉 scenario，其他參數都不變。
第一輪沒有帶 scenario，或用的是 Monte Carlo 時，不用算。

## 寫答案

- 第一句先寫「如果第幾到第幾圈有安全車」（或虛擬安全車、紅旗），再寫最快的換法和比次快方案快幾秒。這是有 scenario 的那筆結果。
- 有第二筆沒有 scenario 的結果時，第二句寫「沒有安全車時，最快是第幾圈換什麼胎」，兩筆要是同一個工具的結果，stops 都要引用。兩種情況換法一樣，就寫「不管有沒有安全車，最快的換法都一樣」。
- 不要把兩種情況的秒數相減，也不要寫安全車省下或多花幾秒。
- 沒有起迄圈時，說明這次沒有把安全車算進去，請使用者補上第幾圈到第幾圈。
- 不寫 sc_bunching_s 的秒數，它是負數，改寫成「縮短幾秒」會通不過核對。

## 檢查重點

- 同時寫有安全車和沒有安全車是這份手冊要求的，不算混用情境。每個換法要對到自己那一種：有 scenario 的結果是有安全車，沒有 scenario 的結果是沒有安全車。
- 情境的種類和起迄圈和問題一樣，而且寫成假設，沒有說成預測會出安全車。
- 問題提到其他車或交通，卻只用 compare_strategies 計算時，答案有說沒有把其他車算進去；有說就可以接受。
- 秒數差距是同一台車兩種換法的差距，不是和別台車的車距。
- 胎齡只核對答案和 tyre_age 是否一樣。tyre_age 比這一段跑過的圈數多不是錯誤，因為換上的可能是用過的胎。

## 參考

[共同規則](../references/rules.md)
