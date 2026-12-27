---
name: pit-window-analysis
description: 在明確的歷史決策截點比較合法進站候選。
---

輸入：session_id、driver、as_of_lap；選用已註明的固定情境。

1. 查詢 get_race_state 與 get_stint_history，確認資料截止圈、目前旗號與 strategy_mode（validated_dry 或實驗性外推）。
2. 以 compare_strategies 列舉 0、1、2 次未來進站，計入已用配方。
3. 使用相同固定當前天氣、近期 pace 與額外進站損失比較候選。
4. 檢查模型校正誤差、外推範圍、敏感度及資料品質；差距太小則明示不足以排序。需要量化不確定性時用 run_monte_carlo（同樣參數），以 probability_best_faster_than_second 與 P5–P95 說明，機率不是勝率。
5. 回答必須包含 plan_id、數值欄位、秒數單位及 evidence trace_id，並通過程式審查。
   若明確要全場交通或隨機事件的不確定性，改用 run_field_monte_carlo，避免把單車區間當成全場結果。差值直接引用工具欄位，不自行相減。

停止條件：狀態缺失、規則未支援、無合法策略、工具失敗或證據不符。不得編造數字。

限制與規則參考：[共同規則](../references/rules.md)。由 Agent 依技能目錄選用後才載入；Skills 的成效以 C1–C4 評估報告為準，不由本文件宣稱。
