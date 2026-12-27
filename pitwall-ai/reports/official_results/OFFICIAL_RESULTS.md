# 官方最終賽果核對

由 `python -m scripts.fetch_official_results` 產生。官方賽果只用於歷史顯示與賽後評分，決策工具不讀取。

## 範圍

- 快取中的正賽 113 場，其中 113 場已有 Formula 1 官方賽果頁的原始檔、SHA-256 與結構化結果（原本 4 場）。
- 賽前公告圈數與官方完成圈數相同、或已人工核對的有 106 場，決策距離標為已核對；其餘 7 場維持未核對。

## 官方賽果與計時推算的比較

「計時推算」是沒有官方賽果時的做法：完賽者在前，再依完成圈數、最後一圈的時間排序。

| 項目 | 一致場數 |
| --- | ---: |
| 完成圈數 | 113／113 |
| 冠軍 | 112／113 |
| 前十名順序 | 76／113 |
| 所有列入名次車輛的順序 | 59／113 |
| 完賽車輛名單 | 106／113 |

名次不一致多半來自賽後加秒、取消資格，或計時把被套圈的車排錯；這些場次現在改用官方順序顯示與評分。

## 與計時推算不一致的場次

| 場次 | 完成圈數（官方／快取） | 前十名 | 名次不同的車 | 完賽名單差異 | 未列入名次 |
| --- | --- | --- | --- | --- | --- |
| 2022_emiliaromagna_R | 63／63 | 一致 | ALB、GAS、HAM、OCO | — | ALO:DNF、SAI:DNF |
| 2022_miami_R | 57／57 | 不同 | OCO、ALB、STR、ALO、TSU、RIC、MSC、MAG | 計時完賽：MAG | GAS:DNF、NOR:DNF、ZHO:DNF |
| 2022_monaco_R | 64／64 | 不同 | BOT、VET、GAS、OCO | — | ALB:DNF、MSC:DNF、MAG:DNF |
| 2022_canada_R | 70／70 | 不同 | BOT、ZHO、ALO | — | TSU:DNF、MSC:DNF、PER:DNF |
| 2022_austria_R | 71／71 | 一致 | TSU、VET | — | SAI:DNF、LAT:DNF、PER:DNF |
| 2022_france_R | 53／53 | 一致 | — | 官方完賽：ZHO | LAT:DNF、MAG:DNF、LEC:DNF、TSU:DNF |
| 2022_hungary_R | 70／70 | 一致 | ZHO、MSC、RIC | — | — |
| 2022_belgium_R | 44／44 | 不同 | ALO、LEC | — | BOT:DNF、HAM:DNF |
| 2022_netherlands_R | 72／72 | 不同 | PER、ALO、NOR、SAI、MSC、VET | — | BOT:DNF、TSU:DNF |
| 2022_japan_R | 28／28 | 不同 | PER、LEC、VET、ALO、MSC、GAS | — | SAI:DNF、ALB:DNF |
| 2022_unitedstates_R | 56／56 | 一致 | OCO、ZHO、GAS | — | STR:DNF、BOT:DNF、SAI:DNF |
| 2022_saopaulo_R | 71／71 | 一致 | ZHO、MSC、GAS | — | NOR:DNF、MAG:DNF、RIC:DNF |
| 2023_australia_R | 58／58 | 不同 | STR、PER、NOR、HUL、PIA、ZHO、TSU、BOT、SAI | — | RUS:DNF、ALB:DNF、LEC:DNF |
| 2023_monaco_R | 78／78 | 一致 | PER、HUL | — | STR:DNF |
| 2023_spain_R | 66／66 | 不同 | ZHO、GAS、LEC、TSU | — | — |
| 2023_canada_R | 70／70 | 不同 | STR、BOT、PIA、GAS、NOR | — | RUS:DNF、SAR:DNF |
| 2023_austria_R | 71／71 | 不同 | NOR、ALO、SAI、RUS、HAM、STR、GAS、ZHO、OCO、BOT、PIA、DEV、MAG、TSU | — | HUL:DNF |
| 2023_greatbritain_R | 52／52 | 一致 | SAR、BOT、HUL、STR | — | MAG:DNF、OCO:DNF |
| 2023_hungary_R | 70／70 | 不同 | RUS、LEC | — | OCO:DNF、GAS:DNF |
| 2023_netherlands_R | 72／72 | 不同 | GAS、PER、LAW、BOT、TSU、MAG | — | ZHO:DNF、LEC:DNF、SAR:DNF |
| 2023_italy_R | 51／51 | 一致 | LAW、PIA | — | OCO:DNF、TSU:DNS |
| 2023_qatar_R | 57／57 | 不同 | ZHO、PER、STR、GAS | — | SAR:DNF、HAM:DNF、SAI:DNS |
| 2023_mexicocity_R | 71／71 | 一致 | TSU、HUL、ZHO、SAR | 計時完賽：SAR | ALO:DNF、MAG:DNF、PER:DNF |
| 2023_lasvegas_R | 50／50 | 不同 | OCO、STR、SAI、HAM、RUS | — | NOR:DNF |
| 2023_abudhabi_R | 58／58 | 不同 | LEC、RUS、PER、SAI、BOT、MAG | — | — |
| 2024_saudiarabia_R | 50／50 | 一致 | ALB、MAG、SAR、TSU | — | STR:DNF、GAS:DNF |
| 2024_australia_R | 58／58 | 不同 | STR、TSU、ALO | — | HAM:DNF、VER:DNF |
| 2024_china_R | 56／56 | 一致 | STR、MAG | — | RIC:DNF、TSU:DNF、BOT:DNF |
| 2024_miami_R | 57／57 | 不同 | PER、SAI、PIA、ZHO、RIC、BOT、STR、ALB、MAG | — | SAR:DNF |
| 2024_austria_R | 71／71 | 一致 | TSU、ALB | 官方完賽：NOR | — |
| 2024_netherlands_R | 72／72 | 一致 | RIC、STR | — | — |
| 2024_italy_R | 53／53 | 不同 | ALB、MAG、COL、RIC | — | TSU:DNF |
| 2024_unitedstates_R | 56／56 | 不同 | VER、NOR | — | HAM:DNF |
| 2024_saopaulo_R | 69／69 | 不同 | TSU、PIA | — | SAI:DNF、COL:DNF、ALB:DNS、STR:DNS、HUL:DSQ |
| 2024_abudhabi_R | 58／58 | 一致 | TSU、ZHO、STR | — | BOT:DNF、COL:DNF、PER:DNF |
| 2025_china_R | 56／56 | 不同 | HAD、LAW、DOO | 計時完賽：GAS、計時完賽：HAM、計時完賽：LEC | ALO:DNF、LEC:DSQ、HAM:DSQ、GAS:DSQ |
| 2025_bahrain_R | 57／57 | 一致 | HAD、ALO、LAW | 計時完賽：HUL | SAI:DNF、HUL:DSQ |
| 2025_saudiarabia_R | 50／50 | 一致 | ALO、LAW | — | TSU:DNF、GAS:DNF |
| 2025_spain_R | 66／66 | 不同 | HUL、HAM、HAD、GAS、ALO、VER、TSU、SAI、COL、OCO、BEA | — | ANT:DNF、ALB:DNF |
| 2025_hungary_R | 70／70 | 一致 | TSU、COL、GAS | — | BEA:DNF |
| 2025_netherlands_R | 72／72 | 不同 | BEA、STR、ALO、TSU、OCO、COL、LAW、SAI、HUL、BOR、ANT | — | LEC:DNF、HAM:DNF |
| 2025_italy_R | 53／53 | 不同 | BOR、ANT | — | ALO:DNF、HUL:DNS |
| 2025_azerbaijan_R | 51／51 | 一致 | BOR、BEA、ALB | — | PIA:DNF |
| 2025_singapore_R | 62／62 | 不同 | ALO、HAM | — | — |
| 2025_lasvegas_R | 50／50 | 不同 | — | 計時完賽：NOR、計時完賽：PIA | ALB:DNF、BOR:DNF、STR:DNF、NOR:DSQ、PIA:DSQ |
| 2025_abudhabi_R | 58／58 | 不同 | HUL、STR、BOR、BEA | — | — |
| 2026_miami_R | 57／57 | 不同 | HAM、COL、LEC | — | HUL:DNF、LAW:DNF、GAS:DNF、HAD:DNF |
| 2026_monaco_R | 78／78 | 不同 | HAD、PIA、LAW、LIN、GAS、OCO、ALO、BOR、RUS、HUL、COL、PER | — | LEC:DNF、STR:DNF、NOR:DNF、BEA:DNF、BOT:DNF、VER:DNF |
| 2026_barcelona_R | 66／66 | 不同 | LAW、LIN、COL | — | ALB:+11 laps、ALO:DNF、HUL:DNF、BOT:DNF、STR:DNF |
| 2026_greatbritain_R | 52／52 | 不同 | COL、GAS、PIA、BEA、OCO、PER、ANT、BOT、SAI | — | ALB:DNF、HUL:DNF |
| 2026_hungary_R | 70／70 | 不同 | LEC、HAM、ALB、SAI、BEA | — | PIA:DNF、PER:DNF、BOT:DNF |
| 2026_azerbaijan_R | 51／51 | 一致 | PIA、PER、BOR | — | COL:DNF、GAS:DNF、NOR:DNF、ALB:DNF、ALO:DNF、STR:DNF |
| 2026_kualalumpur_R | 55／55 | 不同 | LEC、HAD、PIA、LAW、ALO、NOR、LIN、HUL、STR、COL、BEA、OCO、GAS、SAI | — | ALB:DNF、BOT:DNF |
| 2026_singapore_R | 62／62 | 一致 | ALB、BOT | — | STR:DNF、COL:DNF、BOR:DNF |
| 2026_mexicocity_R | 71／71 | 不同 | LAW、BOR、HAD、HIR、ALB、SAI、PIA、HUL、COL、PER、GAS | — | LIN:DNF、BEA:DNF、BOT:DNF、STR:DNF、ALO:DNF |
| 2026_saopaulo_R | 71／71 | 不同 | LAW、LEC | — | STR:DNF、BOT:DNS |

## 決策距離尚未核對的場次

賽前公告圈數與官方完成圈數不同（縮短、延長或缺資料）。開賽當下車隊知道的距離需要逐場人工確認，在那之前決策工具沿用快取的實際完成圈數，並在輸出中標示距離未核對。

| 場次 | 賽前公告圈數 | 官方完成圈數 |
| --- | ---: | ---: |
| 2022_monaco_R | 78 | 64 |
| 2022_singapore_R | 61 | 59 |
| 2024_saopaulo_R | 71 | 69 |
| 2025_australia_R | 58 | 57 |
| 2025_austria_R | 71 | 70 |
| 2026_canada_R | 70 | 68 |
| 2026_kualalumpur_R | 56 | 55 |

## 沒有核對成功的場次

沒有。

## 對既有資料的影響

- 這一步沒有改動計時資料、模型或回測報告。`scripts.repair_race_data` 若套用到全部場次，會在 0 場移除尾端的空白計時列。
- 賽後檢討與歷史重現回測的名次現在以官方順序為準；既有的回測報告是用計時推算的順序算的，重跑後名次誤差會略有不同。
- 官方頁附註中的個別加秒沒有逐場整理（`penalty_s` 只有原本 4 場有值）；官方名次與時間已包含處分。
