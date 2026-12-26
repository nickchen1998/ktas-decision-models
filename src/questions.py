"""送進模型的內容：病患資料怎麼寫成 JSON、題目怎麼問。改動這個檔案就等於改了題目，封存之後不再更動。"""
import copy

LEVELS = {
    "1": "Resuscitation: threat to life or limb, needs treatment immediately",
    "2": "Emergent: potential threat to life, limb or function, physician within 10 minutes",
    "3": "Urgent: could progress to a serious problem, physician within 30 minutes",
    "4": "Less urgent: some risk of deterioration or complications, physician within 1 hour",
    "5": "Non-urgent: minor or chronic problem, physician within 2 hours",
}
MAIN = "Which Korean Triage and Acuity Scale (KTAS) level fits this emergency department patient at triage?"
# 四種意思相同的寫法，只用在穩健性分析
REWORDED = [
    "Based on this triage record, which KTAS level should the patient be assigned?",
    "How urgent is this patient on the five-level Korean Triage and Acuity Scale (KTAS)?",
    "Read the findings recorded at triage and choose the most appropriate KTAS level.",
    "If you were the triage nurse, which KTAS level would you give this patient?",
]
# 成人疼痛規則，取自加拿大安大略省到院前 CTAS 手冊的 Table 5
PAIN_RULE = (
    " Apply this rule to adult patients with pain. Acute central pain (body cavity or organ):"
    " severe (8-10) is level 2, moderate (4-7) is level 3, mild (0-3) is level 4."
    " Acute peripheral pain (skin, soft tissue, bone or joint) is one level less urgent."
    " Chronic pain is one further level less urgent. Level 5 is the least urgent level possible."
    " Other findings can still make the patient more urgent."
)
AUDIT = "Is this patient more urgent than the KTAS level assigned by the triage nurse?"

# 選項的十種順序：由急到緩、由緩到急，各輪轉五次。每一級都輪過每個位置，平均以後不受位置影響
_UP = list(LEVELS)
ORDERS = [d[i:] + d[:i] for d in (_UP, _UP[::-1]) for i in range(5)]
TWO = (0, 5)                                   # 只問兩次的題目：由急到緩、由緩到急


def option(k):
    """敘述裡一定要寫出級數。d1 的模板只印代號（A～E）和敘述，不印選項名稱，少了這幾個字它就不知道哪一個是第幾級。"""
    return f"KTAS level {k}. {LEVELS[k]}"


def choice(instructions, order=0):
    return {"type": "choice", "instructions": instructions, "criteria": {k: option(k) for k in ORDERS[order]}}


def many(name, instructions, orders=range(10)):
    """同一道題目用好幾種選項順序各問一次。"""
    return {f"{name}_{i}": choice(instructions, i) for i in orders}


def score(instructions, reverse=False):
    """評分題：索引 0 是量表的一端。reverse=False 時 0 = 第 5 級，True 時 0 = 第 1 級。"""
    v = [option(k) for k in LEVELS]
    return {"type": "score", "instructions": instructions, "criteria": v if reverse else v[::-1]}


def level_probs(answer, reverse=False):
    """把任一題型的回答換成 [第 1 級, …, 第 5 級] 的機率。選擇題用級數當名稱，順序怎麼排都不影響。"""
    p = answer["probabilities"]
    if answer["type"] == "choice":
        return [p[str(k)] for k in range(1, 6)]
    v = [p[str(i)] for i in range(5)]
    return v if reverse else v[::-1]


NR, UM = "not recorded", "could not be measured"


def state(r):
    """r 是一位病患（欄位名稱見 make_cases.py）。缺漏寫成 not recorded。"""
    bad = r.get("unmeasurable", [])                              # 原始紀錄寫「측불」（無法測量）的項目
    g = lambda k: UM if k in bad else NR if r.get(k) is None else r[k]
    pain = r.get("pain")
    return {
        "age": g("age"), "sex": g("sex"), "arrival": g("arrival"), "injury": g("injury"),
        "chief_complaint": g("complaint"), "mental_status": g("mental"),
        "pain_score_0_to_10": NR if pain is None else ("no pain" if pain == 0 else pain),
        "blood_pressure_mmHg": g("sbp") if r.get("sbp") is None or r.get("dbp") is None else f"{r['sbp']}/{r['dbp']}",
        "heart_rate_per_min": g("hr"), "respiratory_rate_per_min": g("rr"),
        "body_temperature_c": g("temp"), "oxygen_saturation_pct": g("spo2"),
    }


def band(x, cuts, names):
    if x is None:
        return NR
    for c, n in zip(cuts, names):
        if x < c:
            return n
    return names[-1]


def state_in_words(r):
    """把生命徵象換成文字描述，其他欄位不變。界線沿用 NEWS2 的 0 分範圍與最高分範圍。"""
    s = state(r)
    for k in ("blood_pressure_mmHg", "heart_rate_per_min", "respiratory_rate_per_min", "body_temperature_c", "oxygen_saturation_pct"):
        s.pop(k)
    s["blood_pressure"] = band(r.get("sbp"), [91, 111, 220], ["very low", "low", "not low", "very high"])
    s["heart_rate"] = band(r.get("hr"), [41, 51, 91, 131], ["very slow", "slow", "normal", "fast", "very fast"])
    s["breathing_rate"] = band(r.get("rr"), [9, 12, 21, 25], ["very slow", "slow", "normal", "fast", "very fast"])
    s["body_temperature"] = band(r.get("temp"), [35.05, 36.05, 38.05, 39.05], ["very low", "low", "normal", "fever", "high fever"])
    s["oxygen_saturation"] = band(r.get("spo2"), [92, 96], ["very low", "slightly low", "normal"])
    for k, name in (("sbp", "blood_pressure"), ("hr", "heart_rate"), ("rr", "breathing_rate"), ("temp", "body_temperature"), ("spo2", "oxygen_saturation")):
        if k in r.get("unmeasurable", []):
            s[name] = UM
    return s


def with_nurse(s, level):
    s = copy.deepcopy(s)
    s["ktas_level_assigned_by_triage_nurse"] = int(level)
    return s


def with_random(s, level):
    """對照：同樣給一個級數，但寫明是亂數抽出來的，和病患無關。照理說不該影響答案。"""
    s = copy.deepcopy(s)
    s["ktas_level_drawn_by_random_number_generator"] = int(level)
    return s
