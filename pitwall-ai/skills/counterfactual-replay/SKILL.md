---
name: counterfactual-replay
description: 保留已知歷史後模擬指定替代策略。
---

輸入：session_id、driver、as_of_lap、stops；stop.lap 表示該圈結束進站，等於 as_of_lap 表示現在進站。

1. 查詢截止圈以前的狀態；使用 simulate_strategy 驗證並計算合法策略。
2. render_scenario 只輸出截止圈以前的歷史資料與獨立標示的模擬未來。
3. 新胎在下一圈的 tyre_age 為 1。額外進站損失只計一次。
4. 重播位置以圈數／時間簡化進度呈現，沒有 GPS 時不得假稱真實賽道座標。

停止條件：非法進站時點、配方、資料缺失、未支援特殊賽站或證據無法核對。

限制與規則參考：[共同規則](../references/rules.md)。使用者指定的進站圈與輪胎必須原樣帶入，不得替使用者更改；要放進全場交通時改用 simulate_field。
