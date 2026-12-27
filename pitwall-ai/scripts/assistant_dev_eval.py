"""45 development questions with answers, scored like the real evaluation. May be read and tuned on; calls the language model.

    python -m scripts.assistant_dev_eval all      # or H (history), S (what if), E (why); -v prints every question
"""
import json
import sys

from scripts.assistant_eval import evaluate
from agents.llm import ServerLLM
H=lambda q,g,*acc:{"kind":"history","question":q,"answerable":g is not None,"gold":None if g is None else {"query":g},"accept":list(acc)}
SP={"session_id":"2024_spain_R","driver":"HAM","as_of_lap":30}
S=lambda q,sc,st,ok=True:{"kind":"scenario","question":q,"answerable":ok,"screen":SP,"gold":{"scenario":sc,"stops":st} if ok else None}
E=lambda q,screen,driver,laps,true=True,ok=True:{"kind":"explain","question":q,"answerable":ok,"screen":dict(zip(("session_id","driver","as_of_lap"),screen)),"gold":{"driver":driver,"laps":laps,"premise_true":true,"key_facts":[]} if ok else None}
k=lambda kind,a,b=None:{"kind":kind,"start_lap":a,"end_lap":b}
t=lambda *x:[{"lap":a,"compound":b} for a,b in x]
SETS={"H":[
 H("老漢去法拉利之後上過幾次頒獎台",{"subject":"race_results","measure":"podiums","drivers":["HAM"],"teams":["Ferrari"]},{"subject":"race_results","measure":"podiums","drivers":["HAM"],"seasons":[2025,2026]}),
 H("雨戰的時候半雨胎通常能撐幾圈",{"subject":"stints","measure":"average_laps","compounds":["INTERMEDIATE"],"weather":"rain"}),
 H("去年哪場比賽換胎次數最多",{"subject":"pit_stops","measure":"count","group_by":"race","seasons":[2025]}),
 H("虛擬安全車出來的時候，紅牛跟麥拉倫誰比較愛進站",{"subject":"safety_car_choices","measure":"pit_share","flags":["VSC"],"teams":["Red Bull","McLaren"],"group_by":"team"}),
 H("第二次進站平均都在第幾圈",{"subject":"pit_stops","measure":"average_lap","nth":2}),
 H("安全車通常都第幾圈出來",{"subject":"safety_cars","measure":"average_start_lap","flags":["SC"]}),
 H("2024 年拿最多分的是哪個車隊",{"subject":"race_results","measure":"points","group_by":"team","seasons":[2024]}),
 H("前 10 圈就進站的車通常會掉幾名",{"subject":"pit_stops","measure":"average_places_lost","lap_to":10}),
 H("加拿大站跟新加坡站哪個比較常出安全車",{"subject":"safety_cars","measure":"race_share","tracks":["canada","singapore"],"group_by":"track","flags":["SC"]},{"subject":"safety_cars","measure":"count","tracks":["canada","singapore"],"group_by":"track","flags":["SC"]}),
 H("今年誰退賽最多次",{"subject":"race_results","measure":"retirements","group_by":"driver","seasons":[2026]}),
 H("冠軍通常一場停幾次",{"subject":"race_results","measure":"average_stops","finish_within":1}),
 H("周冠宇拿過幾分",{"subject":"race_results","measure":"points","drivers":["ZHO"]}),
 H("哪條賽道軟胎撐最久",{"subject":"stints","measure":"longest_laps","compounds":["SOFT"],"group_by":"track"},{"subject":"stints","measure":"average_laps","compounds":["SOFT"],"group_by":"track"}),
 H("最快圈速是誰跑出來的",None),H("哪個車手超車次數最多",None),H("誰的反應時間起跑最快",None),
 H("潘子跟諾里斯誰比較會 undercut",{"subject":"undercuts","measure":"success_rate","drivers":["VER","NOR"],"group_by":"driver"}),
 H("這幾年有多少比例的比賽出過紅旗",{"subject":"safety_cars","measure":"race_share","flags":["RED"]}),
 H("下雨的比賽平均換幾次胎",{"subject":"race_results","measure":"average_stops","weather":"rain"}),
 H("維斯塔潘在日本站贏過幾次",{"subject":"race_results","measure":"wins","drivers":["VER"],"tracks":["japan"]}),
 H("站上頒獎台的人第一停平均在哪一圈",{"subject":"pit_stops","measure":"average_lap","nth":1,"finish_within":3}),
 H("哪個年份的安全車最多",{"subject":"safety_cars","measure":"count","flags":["SC"],"group_by":"season"})],
"S":[
 S("他現在換白胎一路跑到底行不行",None,t((30,"HARD"))),S("萬一第 40 圈出 VSC 呢",k("VSC",40),None),S("如果都不進站會掉到第幾",None,[]),
 S("要是第 35 圈紅旗，順便換黃胎",k("RED",35),t((35,"MEDIUM"))),S("40 圈換紅胎、55 圈再換一次紅胎好嗎",None,t((40,"SOFT"),(55,"SOFT"))),
 S("再等 10 圈才進來換白胎會不會比較好",None,t((40,"HARD"))),S("如果突然下大雨怎麼辦",None,None,False),S("安全車如果從 45 圈待到 50 圈，該不該進去",k("SC",45,50),None),
 S("如果後面那台先進站超我呢",None,None,False),S("如果輪胎沒那麼熱會不會比較快",None,None,False),S("下一圈就出安全車的話要換什麼胎",k("SC",31),None),
 S("假如進站慢了 5 秒會怎樣",None,None,False),S("如果第 38 圈安全車出來 3 圈，他留在場上不進去會怎樣",k("SC",38,40),[]),S("第 50 圈再進去呢",None,t((50,None))),
 S("虛擬安全車在 42 圈跑個兩圈，順勢換中性胎可行嗎",k("VSC",42,43),t((42,"MEDIUM")))],
"E":[
 E("為什麼最後只拿第三",("2024_spain_R","HAM",30),"HAM",None),E("隊友怎麼跑到他前面了",("2024_spain_R","HAM",40),"HAM",None),
 E("他那個 5 秒罰時是怎麼來的",("2025_bahrain_R","NOR",20),"NOR",[7,18]),E("他進站完怎麼一下掉十幾名",("2025_bahrain_R","NOR",11),"NOR",[9,11]),
 E("怎麼安全車之後名次就掉了",("2025_bahrain_R","NOR",34),"NOR",[31,38],False),E("2023 義大利站漢米爾頓怎麼從第二掉到第十",("2025_bahrain_R","NOR",34),"HAM",[26,28]),
 E("他是不是引擎壞掉才退的",("2022_bahrain_R","VER",40),"VER",None,True,False),E("為什麼輸給羅素",("2024_spain_R","HAM",50),"HAM",None,False)]}
which=sys.argv[1]; items=[]
for name in (SETS if which=="all" else which):
    items+= [{"id":f"{name}{i:02d}","split":"dev",**x} for i,x in enumerate(SETS[name],1)]
r=evaluate("dev",ServerLLM.from_env(),items)
print(json.dumps({kk:(v if not isinstance(v,dict) else {a:b for a,b in v.items() if a in('questions','assistant_correct','rules_correct','forced_answers','seconds_median','seconds_95','sentences_dropped')}) for kk,v in r["summary"].items() if kk!="gates"},ensure_ascii=False))
for x in r["records"]:
    a=x["assistant"]; ok=a["correct"]
    if not ok or x["kind"]=="explain" or '-v' in sys.argv:
        print(f"\n{x['id']} {'✓' if ok else '✗'} 規則{'✓' if x['rules']['correct'] else '✗'} {x['seconds']}s {a['why'] or ''} {x['question']}\n   {json.dumps(a['parsed'],ensure_ascii=False)}\n   {(a['answer'].get('summary_zh') or a['message'] or str(a['error']))[:260]}")
        if x["kind"]=="explain": print("   AI:","".join(s["text"] for s in a["answer"].get("commentary") or []),"| 丟:",a["dropped_sentences"])
