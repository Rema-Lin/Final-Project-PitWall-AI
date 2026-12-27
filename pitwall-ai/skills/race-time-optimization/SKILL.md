---
name: race-time-optimization
description: 依目前賽況（含前後車交通）搜尋讓我方預期完賽時間最短的進站圈與輪胎。
---

輸入：session_id、driver、as_of_lap；rival_policy（model_best 即時決策／actual 賽後檢討）；選用固定 SC/VSC 情境。可否試算以 get_race_state 的 strategy_available／strategy_mode 為準；實驗性場次（雨戰、紅旗、2026）要標明是未驗證外推。

1. 先以 get_race_state 確認我方車手在截止圈可分析（乾地、非進站中、規則已支援）。
2. 呼叫 optimize_race_time。回答前確認 mode：decision_time 只用截止圈以前的資料；hindsight_review 使用當年實際的對手進站、退賽與 SC/VSC，只能當回顧。
3. 回報 recommended 的 stops 與 race_time_from_cutoff_s，並拆成 pure_model_time_s（單車圈速＋進站）、traffic_loss_s（卡在其他車後面）、sc_bunching_s（SC 收攏）。對照 references：time_best（只看單車時間最快的辦法，含交通後慢多少 delta_s）、baseline_s0、actual（只有賽後檢討才有，同時列出 real_race_time_from_cutoff_s）。
4. 若 time_best 與建議的 pure_model_time_s 幾乎相同，要說明單車模型分不出差別，是交通讓建議不同。
5. ranking_status 為 uncertain 時，明說前幾個辦法差距不到 1 秒或參數變動時最快的辦法會換。
6. 想比較其他辦法，用 simulate_field 帶入 stops，不要自行估算時間。
   若要求含全場交通、隨機安全車／事故的 Monte Carlo 或 P5–P95，使用 run_field_monte_carlo；回報機率只代表我方方案比較，不是勝率、名次或積分機率。
   所有差值直接引用工具提供的 saving_vs_time_best_s、delta_s 或 mean_delta_vs_best_s，不自行相減。
7. field_complete=false 時，明說部分車輛狀態未知而被排除，名次與交通只是條件式比較。不引用舊回測數字當作目前的準確度。

停止條件：狀態缺失、工具回報不支援、沒有合法策略或工具失敗。不得把模擬時間說成真實比賽結果，也不得在即時決策模式引用截止圈以後的資料。

限制與規則參考：[共同規則](../references/rules.md)。超車模型只有門檻與跟車間距，沒有 DRS、藍旗、事故或罰秒。
