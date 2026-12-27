---
name: safety-car-response
description: 在使用者指定的 SC/VSC 起迄圈情境內比較進站。
---

輸入：session_id、driver、as_of_lap，及 kind=SC/VSC/RED、start_lap、end_lap（由使用者指定；不自行加入）。

1. 先查狀態並確認情境只涵蓋決策圈之後、合法的剩餘圈數。
2. 明示 SC/VSC 速度及進站損失變化均為情境參數；不是預測安全車何時發生。
3. 在相同事件路徑比較合法策略，保留固定當前天氣與 pace。
4. 審查數值來源、資料截止點、規則及敏感度；不要輸出未校正的事件機率。

停止條件：缺少起迄圈、越界情境、規則未支援、無合法方案或引述審查不過。

限制與規則參考：[共同規則](../references/rules.md)。要看不確定性時可用 run_monte_carlo 帶同一個情境；它不抽樣安全車何時發生，情境仍是使用者指定的固定假設。
