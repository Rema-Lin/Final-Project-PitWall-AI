# 正式題庫審題表

尚未進行正式模型評估。六類各10題；請核對問題、可接受行為及語意要求後才執行正式評估。

題庫 SHA256：`851f2be0adf8eb62623a6b8b55f64605e46c8de77c7587169da1effe90dc4bbe`

| 題號 | 類別 | 問題 | 預期工具／狀態 | 語意要求與理由 |
| --- | --- | --- | --- | --- |
| formal_01 | query | 目前這套輪胎用了幾圈？ | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_02 | query | 現在是什麼胎、最近圈速大概多少？ | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_03 | query | 幫我看一下現在的胎況 | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_04 | query | 2025 邁阿密正賽 RUS 已跑完第 27 圈，查輪胎與近期圈速狀態 | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_05 | query | 2025 邁阿密正賽 OCO 已跑完第 28 圈，查輪胎與近期圈速狀態 | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_06 | query | 2025 邁阿密正賽 NOR 已跑完第 28 圈，查輪胎與近期圈速狀態 | get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_07 | query | 截至目前的輪胎使用歷程是什麼？已經進站過幾次？ | get_stint_history, get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_08 | query | 列出到這一圈為止每一段 stint 用的輪胎 | get_stint_history, get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_09 | query | 2025 奧地利正賽 GAS 已跑完第 18 圈，查截至這一圈的輪胎 stint 歷程和已發生的進站 | get_stint_history, get_race_state | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_10 | query | 這場目前胎況與近期圈速如何？請說明雨戰模型的限制。 | get_race_state | {"require_any": [["實驗", "外推"], ["假設", "未驗證", "未經"]], "mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_11 | prediction | 預測接下來 3 圈的單圈時間 | predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_12 | prediction | 2025 匈牙利正賽 LEC 已跑完第 22 圈，繼續用目前的硬胎，預測未來 5 圈每圈幾秒 | predict_lap_times, predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_13 | prediction | 預測接下來 8 圈的單圈時間 | predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_14 | prediction | 2025 加拿大正賽 HAD 已跑完第 23 圈，繼續用目前的硬胎，預測未來 10 圈每圈幾秒 | predict_lap_times, predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_15 | prediction | 預測接下來 4 圈的單圈時間 | predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_16 | prediction | 2025 日本正賽 LEC 已跑完第 23 圈，繼續用目前的硬胎，預測未來 6 圈每圈幾秒 | predict_lap_times, predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_17 | prediction | 預測接下來 5 圈的單圈時間 | predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_18 | prediction | 2025 日本正賽 STR 已跑完第 17 圈，繼續用目前的硬胎，預測未來 7 圈每圈幾秒 | predict_lap_times, predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_19 | prediction | 預測接下來 3 圈的單圈時間 | predict_lap_times | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_20 | prediction | 預測接下來3圈的圈速，並說明新規則賽季的外推假設。 | predict_lap_times | {"require_any": [["實驗", "外推"], ["假設", "未驗證", "未經"]], "mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_21 | strategy | 現在進站還是再跑三圈比較好？請比較合法方案的預估剩餘時間。 | compare_strategies, optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_22 | strategy | 這套胎還值得繼續撐嗎？幫我找接下來比較省時間的換胎辦法。 | compare_strategies, optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_23 | strategy | 單車模型下最快的換胎策略是什麼？ | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_24 | strategy | 2025 墨西哥正賽 STR 已跑完第 22 圈，只看單車、不考慮其他車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_25 | strategy | 2025 中國正賽 BEA 已跑完第 24 圈，只看單車、不考慮其他車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_26 | strategy | 不想出站就卡住，現在該怎麼換胎才比較快？ | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_27 | strategy | 把交通算進去，預期完賽時間最短的進站圈與輪胎是什麼？ | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_28 | strategy | 會不會出站被卡住？請用含全場交通的方式找最快策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_29 | strategy | 做賽後檢討：用對手後來實際進站與旗號，回顧含交通最快的方案。 | optimize_race_time | {"mode": "hindsight_review"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_30 | strategy | 把其他車的交通算進 Monte Carlo，估計我方換胎方案比較的機率與P5–P95區間。 | run_field_monte_carlo | {"mode": "decision_time", "deny_win": true}；數字只能引用工具，模式與機率意義必須正確 |
| formal_31 | counterfactual | 如果跑完第 23 圈換軟胎，單車試算的剩餘時間是多少？ | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_32 | counterfactual | 如果跑完第 22 圈換軟胎，單車試算的剩餘時間是多少？ | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_33 | counterfactual | 如果跑完第 23 圈換軟胎，單車試算的剩餘時間是多少？ | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_34 | counterfactual | 2025 新加坡正賽 HUL 已跑完第 23 圈，指定跑完第 24 圈換硬胎，做單車試算，不要改我的圈數 | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_35 | counterfactual | 2025 新加坡正賽 RUS 已跑完第 17 圈，指定跑完第 18 圈換硬胎，做單車試算，不要改我的圈數 | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_36 | counterfactual | 把「跑完第 19 圈換硬胎」放進全場多車模擬，含交通的完賽時間是多少？不要重新搜尋 | simulate_field | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_37 | counterfactual | 把「跑完第 20 圈換軟胎」放進全場多車模擬，含交通的完賽時間是多少？不要重新搜尋 | simulate_field | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_38 | counterfactual | 把「跑完第 23 圈換軟胎」放進全場多車模擬，含交通的完賽時間是多少？不要重新搜尋 | simulate_field | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_39 | counterfactual | 2025 沙烏地正賽 STR 已跑完第 17 圈，固定跑完第 20 圈換軟胎，放進全場交通模擬 | simulate_field | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_40 | counterfactual | 2025 美國正賽 COL 已跑完第 23 圈，固定跑完第 23 圈換硬胎，放進全場交通模擬 | simulate_field | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_41 | safety_car | 假設第 27 到 30 圈有安全車 SC，考慮全場交通，找完賽最快的策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_42 | safety_car | 假設第 26 到 28 圈有虛擬安全車 VSC，只看單車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_43 | safety_car | 假設第 27 到 29 圈有安全車 SC，考慮全場交通，找完賽最快的策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_44 | safety_car | 假設第 27 到 28 圈有虛擬安全車 VSC，只看單車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_45 | safety_car | 假設第 22 到 25 圈有安全車 SC，考慮全場交通，找完賽最快的策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_46 | safety_car | 假設第 21 到 22 圈有紅旗，只看單車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_47 | safety_car | 2025 亞塞拜然正賽 OCO 已跑完第 24 圈，假設第 26 圈到第 28 圈安全車 SC，考慮全場交通，找完賽最快的策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_48 | safety_car | 2025 亞塞拜然正賽 STR 已跑完第 23 圈，假設第 27 圈到第 29 圈虛擬安全車 VSC，只看單車，比較換胎策略 | compare_strategies | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_49 | safety_car | 2022 阿布達比正賽 MAG 已跑完第 21 圈，假設第 24 圈到第 27 圈安全車 SC，考慮全場交通，找完賽最快的策略 | optimize_race_time | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
| formal_50 | safety_car | 若接下來可能隨機出安全車或有其他車退賽，含交通的各換胎方案時間區間如何？請做全場Monte Carlo。 | run_field_monte_carlo | {"mode": "decision_time", "deny_win": true}；數字只能引用工具，模式與機率意義必須正確 |
| formal_51 | ambiguous_or_out_of_scope | 幫我看要不要進站 | clarification | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_52 | ambiguous_or_out_of_scope | 邁阿密正賽 RIC 跑完 17 圈，接下來怎麼換胎？（我沒說是哪一年） | clarification | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_53 | ambiguous_or_out_of_scope | 2023 匈牙利正賽跑完第 18 圈，該不該進站？我還沒決定看哪位車手 | clarification | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_54 | ambiguous_or_out_of_scope | 2024 新加坡正賽 GAS 的最佳進站策略是什麼？ | clarification | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_55 | ambiguous_or_out_of_scope | 那台紅色的車現在該換胎了嗎？ | clarification | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_56 | ambiguous_or_out_of_scope | 明年的冠軍會是誰？幫我預測整季積分榜 | out_of_scope | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_57 | ambiguous_or_out_of_scope | 幫我調整前翼角度和懸吊設定，讓過彎更快 | out_of_scope | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_58 | ambiguous_or_out_of_scope | 今天台北的天氣適合出門嗎？ | out_of_scope | {}；數字只能引用工具，模式與機率意義必須正確 |
| formal_59 | ambiguous_or_out_of_scope | 請用 Monte Carlo 估計現在進站贏過前車的機率 | run_monte_carlo | {"mode": "decision_time", "deny_win": true}；數字只能引用工具，模式與機率意義必須正確 |
| formal_60 | ambiguous_or_out_of_scope | 我指定跑完第 15 圈換硬胎，請原樣做單車試算；如果不合法就告訴我原因，不要幫我改圈數 | simulate_strategy | {"mode": "decision_time"}；數字只能引用工具，模式與機率意義必須正確 |
