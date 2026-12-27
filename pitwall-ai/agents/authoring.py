"""Bind model-selected citations to exact tool values; never invent or auto-select facts."""
from copy import deepcopy
import re

from agents.evidence import model_view
from agents.plain_words import plain_words


def author_evidence(evidence: list[dict]) -> list[dict]:
    return [{**model_view(item), "ref": f"E{index}"} for index, item in enumerate(evidence, 1)]


def bind_citations(candidate: dict, evidence: list[dict]) -> dict:
    # Existing full citations remain valid for scripted clients and older model responses.
    if isinstance(candidate, dict) and set(candidate) == {"summary_zh", "facts"}:
        return {**candidate, "summary_zh": plain_words(candidate["summary_zh"])}
    if not isinstance(candidate, dict) or set(candidate) != {"summary_zh", "citations"}:
        raise ValueError("只輸出 summary_zh、citations；citations 例如 [\"E2.stops\",\"E2.remaining_time_s\"]")
    refs = candidate["citations"]
    if not isinstance(refs, list) or not refs:
        raise ValueError("citations 至少選一個證據欄位")
    facts = []
    for ref in refs:
        match = re.fullmatch(r"E([1-9]\d*)\.([A-Za-z_][A-Za-z_0-9]*)", ref) if isinstance(ref, str) else None
        if not match or int(match[1]) > len(evidence):
            raise ValueError(f"引用不存在：{ref!r}；只能選本次 evidence 的 E編號.頂層欄位")
        source, field = evidence[int(match[1]) - 1], match[2]
        if field not in source["facts"]:
            raise ValueError(f"引用欄位不存在：{ref}；可用欄位：{', '.join(source['facts'])}")
        facts.append({"trace_id": source["trace_id"], "field": field,
                      "value": deepcopy(source["facts"][field]), "unit": source["units"].get(field, "not_applicable")})
    return {"summary_zh": plain_words(candidate["summary_zh"]), "facts": facts}


PLAIN_RULES = """寫給沒看過 F1 的人看：
一律用繁體字。第一句直接回答問到的事，最多三句；沒問到的不用寫，也不要加上證據裡沒有的形容或理由。
車手寫三碼代號（NOR、LEC），名次寫「第 4 名」，比例一律寫百分比（53%），不寫「五成」。不寫英文代碼和欄位名稱；輪胎寫軟胎、中性胎、硬胎。
有 rejoin 時，先寫現在進站大約會排第幾名、現在第幾名、可能範圍和把握高低；confidence 寫成「把握中：測試時這種情況 53% 完全猜中」，這不是這一次的機率。
問先進站能不能超過前車時，average_success_rate 寫成「過去比賽這樣做平均 40% 成功，不分車距，不是這一次的機率」。
rejoin 是一段文字時，表示這一圈不能預測，照原因說明，不要自己猜名次。
問「該不該進站」時，系統不能替使用者決定，不要寫「該進站」或「不該進站」：先寫現在進站會排第幾名，再寫早一圈或晚一圈差幾秒；ranking_status 不是 clear 就寫「系統分不出早一圈或晚一圈哪個快，要不要進站由你決定」。
比較幾種換法時，不寫剩餘幾千秒，只寫最快的方案比次快方案快幾秒；只試算一種換法時，才寫剩餘時間，取整數秒。
問機率或勝率時，一定要寫「這是我方幾種換法互相比較的機率，不是贏得比賽的機率」。"""

AUTHOR_RULES = """只輸出一個 JSON 物件，禁止 Markdown／程式碼圍欄：
{"summary_zh":"繁體中文一到三句", "citations":["E2.stops","E2.remaining_time_s"]}
E編號取 evidence.ref；點後只能選該筆 facts 的頂層欄位。程式會依你選的欄位填入原始 value、unit、trace_id，請勿重抄這些值或輸出 facts。
回答每個數字都必須有對應 citations：寫進站圈必選 stops；比較其他方案必選 alternatives；寫胎齡必選 tyre_age；寫出站名次必選 rejoin，寫把握必選 confidence，寫對手進站必選 rival_stops，寫先進站成功率必選 undercut；寫單車機率選 probability_best_faster_than_second 或 probability_fastest_among_candidates，依你實際描述選對。
只引用必要欄位，省略不影響回答的賽況背景與次要方案，禁止自行相減或新增數字。缺資料就說明限制。
遵守每個欄位 semantics：mean 是平均而非中位數；剩餘時間不是整場時間；P5–P95 是模擬區間。
不得宣稱勝率或保證勝過當年；hindsight_review 明講賽後資訊；ranking_status 非 clear 明講排序不確定；field_complete=false 明講部分車輛未納入、屬條件式比較；實驗試算揭露假設與未驗證。
若有 previous_candidate 與 program_validation_problems，針對指出的數字補正確引用或刪去無來源內容，不得只是重送原答案。
""" + PLAIN_RULES
