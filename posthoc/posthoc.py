"""事後補算：看到主要結果之後才寫的，不在封存的計畫裡，只用來說明結果，不能當成檢定。
呼叫的都是封存的計分程式，沒有再問模型任何問題。結果寫入 results/posthoc.json。
執行：uv run --with-requirements protocol/requirements.txt python posthoc/posthoc.py"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(H, "src"))
from analyse import MODELS, gemma, in_list, outputs, probs, spearman
from data import load, reworded
from metrics import ci, level_first, list_hits, news2, resample, strata, strat_auc, top_k
from questions import TWO
from stats import B, SEED, paired, three_gates

everyone = [r for r in load() if r["nurse"] >= 3]
A = sorted((r for r in everyone if r["nurse"] >= 4), key=lambda r: r["id"])
C = sorted((r for r in everyone if r["nurse"] == 3), key=lambda r: r["id"])
col = lambda R, f: np.array([f(r) for r in R])
nan = lambda x: float("nan") if x is None else float(x)
early = lambda r: float(news2(*(nan(r[k]) for k in ("rr", "spo2", "sbp", "hr", "temp")), r["mental"] == "alert"))
level, hosp, exp = col(A, lambda r: r["nurse"]), col(A, lambda r: r["hospital"] == "regional"), col(A, lambda r: r["expert"])
pos, pain, news, age = exp <= 3, col(A, lambda r: float(r["pain"] or 0)), col(A, early), col(A, lambda r: float(r["age"]))
injury, cause = col(A, lambda r: r["injury"] == "yes"), col(A, lambda r: int(r["error_group"] or 0))
layer = strata(hosp, level)
rule = pos & (cause == 4)                                # 專家寫的原因是沒有套對疼痛規則
other = pos & (cause != 4)
urgent = lambda p: p[:, :3].sum(1)
R = {"groups": {"pain_rule_errors": int(rule.sum()), "other_errors": int(other.sum()), "with_pain": int((pos & (pain > 0)).sum()), "without_pain": int((pos & (pain == 0)).sum())}, "models": {}}


def found(s, flag):
    t = in_list(s, hosp)
    return {"found": int((t & flag).sum()), "total": int(flag.sum())}


def cut(s, keep):
    """只留一部分漏掉的人當作要找的對象，其他漏掉的人先拿掉，看級內 AUROC。"""
    m = ~pos | keep
    return s[m], keep[m], level[m], hosp[m]


S = {}
for m, f in MODELS.items():
    out = outputs(f, everyone)
    base, told = urgent(probs(out, A, "base")), urgent(probs(out, A, "pain"))
    S[m] = base
    M = {}
    # 一、題目裡附上疼痛規則以後，多找到的是誰
    M["with_rule"] = {}
    for name, flag in (("all", pos), ("pain", pos & (pain > 0)), ("no_pain", pos & (pain == 0)), ("pain_rule_errors", rule), ("other_errors", other), ("expert_level_2", exp <= 2)):
        M["with_rule"][name] = {"without": found(base, flag), "with": found(told, flag)}
    for name, keep in (("pain_rule_errors", rule), ("other_errors", other)):
        a, k, l, h = cut(told, keep)
        b = cut(base, keep)[0]
        M["with_rule"][name]["auroc"] = paired(a, b, k, l, h)["auroc"]
    g = three_gates(told, pain, news, level, hosp, pos)
    M["with_rule"]["gates_if_tested"] = {k: g[k] for k in ("auroc", "auroc_ci", "recall", "found", "gate1", "gate2", "passed")} | {"gate3": {k: {x: v[x] for x in ("auroc", "diff", "ci", "found")} for k, v in g["gate3"].items()}}
    top = probs(out, A, "pain").argmax(1) + 1
    M["with_rule"]["answers"] = [int((top == k).sum()) for k in range(1, 6)]
    M["with_rule"]["list_pain"] = int((in_list(told, hosp) & (pain > 0)).sum())
    M["with_rule"]["list_injury"] = int((in_list(told, hosp) & injury).sum())
    # 二、分數跟著什麼走
    t = in_list(base, hosp)
    wound = col(A, lambda r: "wound" in r["complaint"].lower() or "lacer" in r["complaint"].lower())
    M["tracks"] = {"spearman": {"age": spearman(base, age), "pain": spearman(base, pain), "news2": spearman(base, news)}, "injury_mean": float(base[injury].mean()), "not_injury_mean": float(base[~injury].mean()),
                   "list_injury": int((t & injury).sum()), "all_injury": int(injury.sum()), "missed_injury": int((pos & injury).sum()), "found_injury": int((t & pos & injury).sum()), "list_wound": int((t & wound).sum()), "all_wound": int(wound.sum()),
                   "found_not_injury": int((t & pos & ~injury).sum()), "list_age_median": float(np.median(age[t]))}
    # 三、主訴改寫以後為什麼變好
    pert, two = urgent(probs(out, A, "perturbed", orders=TWO)), urgent(probs(out, A, "base", orders=TWO))
    plain = col(A, lambda r: reworded(r["complaint"]) == "patient reports " + " ".join(r["complaint"].lower().split()))
    M["reworded_wound"] = {"wound": float((pert - two)[wound].mean()), "other": float((pert - two)[~wound].mean()), "list_injury_before": int((in_list(two, hosp) & injury).sum()), "list_injury_after": int((in_list(pert, hosp) & injury).sum())}
    M["reworded"] = {n: {"n": int(k.sum()), "missed": int((pos & k).sum()), "shift_missed": float((pert - two)[k & pos].mean()), "shift_others": float((pert - two)[k & ~pos].mean()), "auroc_before": strat_auc(two[k], pos[k], layer[k]), "auroc_after": strat_auc(pert[k], pos[k], layer[k])} for n, k in (("words_changed", ~plain), ("prefix_only", plain))}
    R["models"][m] = M
g = urgent(gemma(A)); S["gemma"] = g
# 外傷先拿掉，只看其他 409 人：名單一樣是兩家各挑 20%
q = ~injury
w = resample(layer[q], B, np.random.default_rng(SEED))
R["not_injury"] = {"n": int(q.sum()), "positives": int((pos & q).sum()), "k": sum(top_k((hosp[q] == h).sum()) for h in (False, True)), "injury_n": int(injury.sum()), "injury_positives": int((pos & injury).sum())}
for k, s in {**S, "pain": pain, "news2": news}.items():
    ranked = level_first(s, level) if k in ("pain", "news2") else s
    R["not_injury"][k] = {"auroc": strat_auc(s[q], pos[q], layer[q]), "ci95": ci(strat_auc(s[q], pos[q], layer[q], w), .95), "found": list_hits(ranked[q], pos[q], hosp[q])}
R["not_injury"]["level_only"] = list_hits(-level[q].astype(float), pos[q], hosp[q])
t = in_list(g, hosp)
R["gemma_tracks"] = {"spearman": {"age": spearman(g, age), "pain": spearman(g, pain), "news2": spearman(g, news)}, "list_injury": int((t & injury).sum()), "list_age_median": float(np.median(age[t]))}
R["rules_track"] = {"injury_in_top_pain": list_hits(level_first(pain, level), injury, hosp), "injury_in_top_news2": list_hits(level_first(news, level), injury, hosp)}
R["agreement"] = {"winnow_d1": spearman(S["winnow"], S["d1"]), "winnow_gemma": spearman(S["winnow"], S["gemma"]), "winnow_gemma_both_lists": int((in_list(S["winnow"], hosp) & in_list(S["gemma"], hosp)).sum())}


def chance_in_list(s, h):
    """每個人上名單的機率：分數比門檻高是 1，和門檻同分就依剩下的名額平分。"""
    out = np.zeros(len(s))
    for v in np.unique(h):
        i = np.flatnonzero(h == v)
        k = top_k(len(i))
        c = np.sort(s[i])[::-1][k - 1]
        up, tie = s[i] > c, s[i] == c
        out[i[up]] = 1
        out[i[tie]] = (k - up.sum()) / tie.sum()
    return out


# 四、漏掉高危急的 34 人，NEWS2 和疼痛分數各有多少機會把他排進名單
hosp3 = col(C, lambda r: r["hospital"] == "regional")
rows = []
for B_, h, l in ((A, hosp, level), (C, hosp3, None)):
    n_, p_ = col(B_, early), col(B_, lambda r: float(r["pain"] or 0))
    a = chance_in_list(n_ if l is None else level_first(n_, l), h)
    b = chance_in_list(p_ if l is None else level_first(p_, l), h)
    rows += [{"id": r["id"], "news2": float(n_[i]), "news2_listed": float(a[i]), "pain_listed": float(b[i])} for i, r in enumerate(B_) if r["expert"] <= 2]
R["high_risk"] = rows
R["high_risk_totals"] = {"news2": sum(r["news2_listed"] for r in rows), "pain": sum(r["pain_listed"] for r in rows)}
# 五、34 人裡，NEWS2 比模型多找到幾位，差距可不可能只是碰巧
high, high3 = exp <= 2, col(C, lambda r: r["expert"]) <= 2
news3, pain3 = col(C, early), col(C, lambda r: float(r["pain"] or 0))
wA, wC = resample(layer, B, np.random.default_rng(SEED)), resample(hosp3.astype(int), B, np.random.default_rng(SEED + 1))
wide = lambda s, s3, a=None, c=None: list_hits(s, high, hosp, w=a) + list_hits(s3, high3, hosp3, w=c)
total = wA[:, high].sum(1) + wC[:, high3].sum(1)
S3 = {m: probs(outputs(f, everyone), C, "base")[:, :2].sum(1) for m, f in MODELS.items()} | {"gemma": gemma(C)[:, :2].sum(1)}
N = (level_first(news, level), news3)
R["news2_minus_model"] = {}
for k in S3:
    d = wide(*N) - wide(S[k], S3[k])
    R["news2_minus_model"][k] = {"diff": d, "ci95": ci(wide(*N, wA, wC) - wide(S[k], S3[k], wA, wC), .95), "share_ci95": ci((wide(*N, wA, wC) - wide(S[k], S3[k], wA, wC)) / total, .95)}
# 六、第 3 級的名單：各種做法把 27 人往前排的本事，以及分數跟著什麼走
R["level3"] = {k: {"auroc": strat_auc(s, high3, hosp3.astype(int)), "ci95": ci(strat_auc(s, high3, hosp3.astype(int), wC), .95)} for k, s in {**S3, "news2": news3, "pain": pain3}.items()}
age3, injury3 = col(C, lambda r: float(r["age"])), col(C, lambda r: r["injury"] == "yes")
for k, s in S3.items():
    R["level3"][k]["spearman"] = {"news2": spearman(s, news3), "pain": spearman(s, pain3), "age": spearman(s, age3)}
    R["level3"][k]["mean_news2_5up"], R["level3"][k]["mean_news2_0"] = float(s[news3 >= 5].mean()), float(s[news3 == 0].mean())
    R["level3"][k]["listed_news2_5up"] = int((in_list(s, hosp3) & (news3 >= 5)).sum())
R["level3"]["n_news2_5up"], R["level3"]["n_news2_0"] = int((news3 >= 5).sum()), int((news3 == 0).sum())
# 七、各看一半：名額一半給 NEWS2，一半給模型，兩邊重複的往後遞補。NEWS2 同分的人很多，隨機排 500 次取平均
def half(s, n, h, rng):
    out = np.zeros(len(s), bool)
    for v in np.unique(h):
        i = np.flatnonzero(h == v)
        k = top_k(len(i))
        a, b = i[np.lexsort((rng.random(len(i)), -n[i]))], i[np.argsort(-s[i], kind="stable")]
        x = list(a[:k // 2])
        seen = set(x)
        x += [j for j in b if j not in seen][:k - len(x)]
        out[x] = True
    return out
R["half_half"] = {}
for k in S3:
    rng, z = np.random.default_rng(SEED), np.zeros(3)
    for _ in range(500):
        a, c = half(S[k], N[0], hosp, rng), half(S3[k], news3, hosp3, rng)
        z += ((a & pos).sum(), (a & high).sum(), (c & high3).sum())
    R["half_half"][k] = dict(zip(("missed_urgent", "high_risk_main", "high_risk_level3"), (z / 500).tolist()))
# 八、故事裡提到的病患排在第幾名
R["place"] = {}
for r in A + C:
    if r["expert"] <= 2:
        g, h, src = (A, hosp, S) if r["nurse"] >= 4 else (C, hosp3, S3)
        i = [x["id"] for x in g].index(r["id"])
        same = h == h[i]
        R["place"][r["id"]] = {"of": int(same.sum()), "k": top_k(same.sum())} | {k: int((src[k][same] > src[k][i]).sum()) + 1 for k in S3} | {k + "_p": float(src[k][i]) for k in ("winnow", "d1")}
# 九、同一類主訴，兩個模型各把幾位排進名單
TEXT = {"胸口": r"chest", "半身無力、口齒不清、臉歪": r"hemipar|hemipleg|dysarth|facial palsy|one side|side weak", "開放性傷口": r"wound|lacer", "腹部或上腹痛": r"abd|epigast", "呼吸困難": r"dyspn", "發燒": r"fever", "頭痛": r"headache|^ha\b", "頭暈": r"dizz|vertigo", "自殺或中毒": r"suicid|intoxic|poison"}
R["complaints"] = {}
for name, pat in TEXT.items():
    d = {}
    for g, B_, s_, h_, flag in (("level45", A, S, hosp, pos), ("level3", C, S3, hosp3, high3)):
        m = col(B_, lambda r: bool(re.search(pat, r["complaint"].lower())))
        d[g] = {"n": int(m.sum()), "to_find": int((m & flag).sum())} | {k: int((in_list(s_[k], h_) & m).sum()) for k in S3} | {k + "_found": int((in_list(s_[k], h_) & m & flag).sum()) for k in S3} | {k + "_mean": float(s_[k][m].mean()) for k in S3 if m.any()}
    R["complaints"][name] = d
# 十、照痛分排，30 位疼痛規則的錯誤和其餘 48 位各找到幾位（同分取期望值）；有疼痛的人裡幾位打 4 分以上
R["pain_rule_finds"] = {n: {"found": list_hits(level_first(pain, level), k, hosp), "total": int(k.sum())} for n, k in (("pain_rule_errors", rule), ("other_errors", other), ("no_pain", pos & (pain == 0)))}
R["news2_finds"] = {n: {"found": list_hits(N[0], k, hosp), "total": int(k.sum())} for n, k in (("pain_rule_errors", rule), ("other_errors", other))}
R["pain4"] = {n: {"with_pain": int((k & (pain > 0)).sum()), "pain4up": int((k & (pain >= 4)).sum())} for n, k in (("missed", pos), ("others", ~pos))}
# 十一、Gemma 接寫的測試：對的欄位有幾個早就出現在給它看的 10 列裡；直接照抄其中一列會對幾個
from memory_test import KEYS, SHOW, same, table
head, rows = table()
idx = [head.index(k) for k in KEYS]
hit, seen, copy = 0, 0, []
for o in json.load(open(os.path.join(H, "outputs", "memory_next_gemma.json"), encoding="utf-8"))["detail"]:
    i, g = o["row"] - 1, o["written"].split(";")
    shown = rows[i - SHOW:i]
    for j in idx:
        if j < len(g) and rows[i][j] != "" and g[j].strip().lower() == rows[i][j].strip().lower():
            hit += 1
            seen += any(r[j].strip().lower() == rows[i][j].strip().lower() for r in shown)
    copy.append(np.mean([same(r, rows[i], idx) for r in shown]))
R["next_row"] = {"fields_right": hit, "already_shown": seen, "copy_one_of_ten": float(np.mean(copy))}
# 十二、漏掉的人分成兩種：疼痛規則沒有套對的 30 位，和其餘 48 位。各種做法分別找到幾位、排不排得出來
told_ = {m + "_with_rule": urgent(probs(outputs(f, everyone), A, "pain")) for m, f in MODELS.items()}
R["two_kinds"] = {"chance": {n: float(sum(k[hosp == h].mean() * top_k((hosp == h).sum()) for h in (False, True))) for n, k in (("rule", rule), ("other", other))}}
for k, s in {**S, **told_, "pain": pain, "news2": news}.items():
    ranked = level_first(s, level) if k in ("pain", "news2") else s
    d = {}
    for n, keep in (("rule", rule), ("other", other)):
        x, y_, l, h = cut(s, keep)
        lay = strata(h, l)
        ww = resample(lay, B, np.random.default_rng(SEED))
        d[n] = {"found": list_hits(ranked, keep, hosp), "total": int(keep.sum()), "auroc": strat_auc(x, y_, lay), "ci95": ci(strat_auc(x, y_, lay, ww), .95)}
    R["two_kinds"][k] = d
# 十三、照 CTAS 的規則，急性中樞痛 4 分以上至少是第 3 級。腹部、腰背、頭部疼痛又打 4 分以上的有幾人，其中幾人被漏掉
central = col(A, lambda r: bool(re.search(r"abd|epigast|[rl][lu]q|back|flank|headache|^ha\b", r["complaint"].lower()))) & (pain >= 4)
R["central_pain4"] = {"n": int(central.sum()), "missed": int((central & pos).sum()), "rule_errors": int((central & rule).sum()), "expert_level_2": int((central & (exp <= 2)).sum()), "all_pain4": int((pain >= 4).sum()), "all_pain4_missed": int(((pain >= 4) & pos).sum()),
                      "by_hospital": {n: {"n": int((central & (hosp == h)).sum()), "missed": int((central & pos & (hosp == h)).sum())} for n, h in (("local", False), ("regional", True))},
                      "listed": {k: int((in_list(s, hosp) & central).sum()) for k, s in {**S, **told_, "pain": level_first(pain, level)}.items()}}
# 以下是第四、五章審稿以後補算的。審稿人都是 AI 代理
# 十四、兩家急診漏掉的比率，扣掉疼痛規則的錯誤以後差多少
R["by_hospital"] = {n: {"n": int((hosp == h).sum()), "missed": int((pos & (hosp == h)).sum()), "pain_rule": int((rule & (hosp == h)).sum()), "rate": float(pos[hosp == h].mean()), "rate_without_pain_rule": float(other[hosp == h].mean())} for n, h in (("local", False), ("regional", True))}
# 十五、RQ3 的差距換一組亂數重抽，信賴區間會不會碰到 0（封存的種子以外，再換 60 個種子各抽一萬次）
R["rq3_other_seeds"] = {}
for m, f in list(MODELS.items())[:1]:                    # 只有 Winnow 的區間貼近 0
    after = urgent(probs(outputs(f, everyone), A, "nurse"))
    d = lambda w: strat_auc(after, pos, layer, w) - strat_auc(S[m], pos, layer, w)
    with ThreadPoolExecutor(6) as pool:
        draws = list(pool.map(lambda i: d(resample(layer, B, np.random.default_rng(5000 + i))), range(60)))
    top = [ci(x, .95)[1] for x in draws]
    R["rq3_other_seeds"][m] = {"frozen_seed": ci(d(resample(layer, B, np.random.default_rng(SEED))), .95), "upper_at_or_above_0": int(np.sum(np.array(top) >= 0)), "seeds": len(top), "upper_range": [float(min(top)), float(max(top))], "pooled": ci(np.concatenate(draws), .95)}
# 十六、d1 換成直接問法、Winnow 只看其餘 48 位：照三關用的 97.5% 信賴區間再看一次
audit = {m: np.array([outputs(f, everyone)[a["id"]]["audit"]["audit"]["noul"] for a in A]) for m, f in MODELS.items()}
wide_ci = lambda s, y_, lay: ci(strat_auc(s, y_, lay, resample(lay, B, np.random.default_rng(SEED))), .975)
R["audit"] = {m: {"auroc": strat_auc(s, pos, layer), "ci975": wide_ci(s, pos, layer)} for m, s in audit.items()}
x, y_, l, h = cut(S["winnow"], other)
R["winnow_only_other_48"] = {"auroc": strat_auc(x, y_, strata(h, l)), "ci975": wide_ci(x, y_, strata(h, l))}
# 十七、其餘 48 位：邏輯迴歸和單獨一個欄位排不排得出來；錯誤原因寫的東西，檔案裡有沒有
from analyse import BAD, logistic
lr = logistic(A, pos, level, hosp, pain, news)[0]
R["two_kinds"]["logistic"] = {}
for n, keep in (("rule", rule), ("other", other)):
    x, y_, l, h = cut(lr, keep)
    lay = strata(h, l)
    R["two_kinds"]["logistic"][n] = {"found": list_hits(lr, keep, hosp), "total": int(keep.sum()), "auroc": strat_auc(x, y_, lay), "ci95": ci(strat_auc(x, y_, lay, resample(lay, B, np.random.default_rng(SEED))), .95)}
ambulance = col(A, lambda r: float("ambulance" in r["arrival"]))
R["other_48"] = {}
for n, s in (("logistic", lr), ("not_injury", (~injury).astype(float)), ("ambulance", ambulance), ("age", age), ("central_pain4", central.astype(float))):
    x, y_, l, h = cut(s, other)
    lay = strata(h, l)
    R["other_48"][n] = {"auroc": strat_auc(x, y_, lay), "ci95": ci(strat_auc(x, y_, lay, resample(lay, B, np.random.default_rng(SEED))), .95)}
in_file = other & np.isin(cause, (1, 5))                 # 生命徵象、意識：欄位就在檔案裡
R["other_48"]["causes"] = {int(c): int((other & (cause == c)).sum()) for c in sorted(set(cause[other]))}
R["other_48"]["in_file"] = {"n": int(in_file.sum())} | {k: int((in_list(S[k], hosp) & in_file).sum()) for k in S}
R["other_48"]["ids_in_file"] = [int(A[i]["id"]) for i in np.flatnonzero(in_file)]
# 十八、第 3 級裡只有一項生命徵象拿到 3 分、其他都是 0 分的病患，兩個模型排進幾位
def single(r):
    x = {k: nan(r[k]) for k in ("rr", "spo2", "sbp", "hr", "temp")}
    pts = {k: float(news2(*(x[j] if j == k else float("nan") for j in x), True)) for k in x} | {"mental": 0.0 if r["mental"] == "alert" else 3.0}
    hit = [k for k, v in pts.items() if v]
    return hit[0] if len(hit) == 1 and pts[hit[0]] == 3 else None
one = [single(r) for r in C]
R["single_abnormal"] = {}
for k in sorted({x for x in one if x}):
    for part, ok in (("low", lambda r: k != "mental" and nan(r[k]) < {"rr": 12, "spo2": 96, "sbp": 111, "hr": 51, "temp": 36.1}[k]), ("high", lambda r: k == "mental" or not nan(r[k]) < {"rr": 12, "spo2": 96, "sbp": 111, "hr": 51, "temp": 36.1}[k])):
        i = np.array([x == k and ok(r) for x, r in zip(one, C)])
        if i.any():
            R["single_abnormal"][k + "_" + part] = {"n": int(i.sum()), "to_find": int((i & high3).sum())} | {m: int((in_list(S3[m], hosp3) & i).sum()) for m in S3}
R["single_abnormal"]["all"] = {"n": sum(x is not None for x in one)} | {m: int((in_list(S3[m], hosp3) & np.array([x is not None for x in one])).sum()) for m in S3}
# 十九、只看地方急診：漏掉緊急的 30 位、漏掉高危急的 13 位
R["local"] = {"missed": int((pos & ~hosp).sum()), "high_risk": int((high & ~hosp).sum() + (high3 & ~hosp3).sum()), "chance_high": float(sum(f[~h].mean() * top_k((~h).sum()) for f, h in ((high, hosp), (high3, hosp3)))), "level_only": list_hits(-level[~hosp].astype(float), pos[~hosp], hosp[~hosp])}
for k in S3:
    R["local"][k] = {"missed": int((in_list(S[k], hosp) & pos & ~hosp).sum()), "high_risk": int((in_list(S[k], hosp) & high & ~hosp).sum() + (in_list(S3[k], hosp3) & high3 & ~hosp3).sum())}
# 二十、模型直接說出口的級數，比專家判得更急的比率（和過度檢傷的算法一致）
R["says_more_urgent_than_expert"] = {}
for m, f in MODELS.items():
    says = probs(outputs(f, everyone), A, "base").argmax(1) + 1
    R["says_more_urgent_than_expert"][m] = {"over": float((says < exp).mean()), "over_n": int((says < exp).sum()), "same": float((says == exp).mean()), "under": float((says > exp).mean())}
# 二十一、離院動向：後來住院、手術、進加護病房或死亡的比率（計畫只把它用在標籤檢查，這裡超出計畫）
bad = np.isin(col(A, lambda r: r["disposition"]), BAD)
R["disposition"] = {n: {"n": int(k.sum()), "bad": int((bad & k).sum()), "rate": float(bad[k].mean())} for n, k in (("pain_rule_errors", rule), ("other_errors", other), ("not_missed", ~pos))}
# 二十二、NEWS2 在 3 分以上的人，漏掉的和其他人各占多少
R["news2_3up"] = {n: {"n": int((k & (news >= 3)).sum()), "share": float((news[k] >= 3).mean())} for n, k in (("missed", pos), ("others", ~pos))}
# 二十三、中樞痛 4 分以上那 40 人：拿掉背痛再算一次；其中幾位屬於疼痛規則的錯誤
back = col(A, lambda r: bool(re.search(r"back", r["complaint"].lower())))
c2 = central & ~back
R["central_pain4"]["without_back_pain"] = {"n": int(c2.sum()), "missed": int((c2 & pos).sum()), "rule_errors": int((c2 & rule).sum())}
R["central_pain4"]["other_errors"] = int((central & other).sum())
# 二十四、主訴改寫只套用在傷口病患，或只套用在其他人，各找到幾位
R["reworded_only"] = {}
for m, f in MODELS.items():
    o = outputs(f, everyone)
    two, pert = urgent(probs(o, A, "base", orders=TWO)), urgent(probs(o, A, "perturbed", orders=TWO))
    R["reworded_only"][m] = {n: int((in_list(s, hosp) & pos).sum()) for n, s in (("before", two), ("wound_only", np.where(wound, pert, two)), ("others_only", np.where(wound, two, pert)), ("all", pert))}
# 二十五、名單上的 117 人，專家認為判輕了的有幾位（第 5 級該判第 4 級的也算）
R["listed_not_under"] = {k: {"listed": int(in_list(S[k], hosp).sum()), "missed_urgent": int((in_list(S[k], hosp) & pos).sum()), "level5_to_4": int((in_list(S[k], hosp) & (level == 5) & (exp == 4)).sum()), "not_under": int((in_list(S[k], hosp) & (exp >= level)).sum())} for k in S}
# 二十六、哪一類主訴漏得最多：腹痛人數最多，頭痛比例最高
R["complaint_rates"] = {n: {"n": R["complaints"][n]["level45"]["n"], "missed": R["complaints"][n]["level45"]["to_find"], "rate": R["complaints"][n]["level45"]["to_find"] / R["complaints"][n]["level45"]["n"]} for n in R["complaints"] if R["complaints"][n]["level45"]["n"]}
# 二十七之一、告訴模型一個級數（護理師判的，或亂數抽的），它有幾位跟著回答同一級
R["repeats_level"] = {}
for m, f in MODELS.items():
    o = outputs(f, everyone)
    R["repeats_level"][m] = {b: int((probs(o, A, b, orders=TWO).argmax(1) + 1 == int(b[-1])).sum()) for b in ("nurse3", "nurse5", "random3", "random5")}
# 二十七之二、名單放寬到 35% 時，打 4 分以上的人是不是都看完了
R["pain4_vs_35_percent"] = {n: {"pain4up": int(((pain >= 4) & (hosp == h)).sum()), "list_35": top_k((hosp == h).sum(), .35)} for n, h in (("local", False), ("regional", True))}
# 二十七之三、結語那位病患的對照：第 3 級、胸口不適的 16 人，各排第幾
R["chest_level3"] = [{"id": r["id"], "age": r["age"], "sex": r["sex"], "expert": r["expert"], "of": int((hosp3 == hosp3[i]).sum())} | {k: int((S3[k][hosp3 == hosp3[i]] > S3[k][i]).sum()) + 1 for k in S3} for i, r in enumerate(C) if re.search(r"chest", r["complaint"].lower())]
# 以下是第一輪全文審稿（急診護理角度，AI 代理）以後補算的。急診診斷、停留時間和檢傷花費的時間取自原始檔，不曾交給模型
import openpyxl
sheet = openpyxl.load_workbook(os.path.join(H, "data", "plos", "pone.0216972.s001.xlsx"), read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True)
names = [h.strip() for h in next(sheet)]
RAW = {i: dict(zip(names, x)) for i, x in enumerate(sheet, 1)}
diagnosis = lambda r: str(RAW[r["id"]]["Diagnosis in ED"] or "").strip()
listed, listed3 = {k: in_list(s, hosp) for k, s in S.items()}, {k: in_list(s, hosp3) for k, s in S3.items()}
chance_ = {"news2": (chance_in_list(N[0], hosp), chance_in_list(news3, hosp3)), "pain": (chance_in_list(level_first(pain, level), hosp), chance_in_list(pain3, hosp3))}
rank = lambda s, h, i: int((s[h == h[i]] > s[i]).sum()) + 1
# 二十八、漏掉高危急的 34 位，加上正文點名的兩位（編號 92、166）：診斷、去向、錯誤原因、各排第幾
R["cases"] = {}
for g, h, s, two_ in ((A, hosp, S, 0), (C, hosp3, S3, 1)):
    for i, r in enumerate(g):
        if r["expert"] <= 2 or r["id"] in (92, 166):
            R["cases"][r["id"]] = {"nurse": r["nurse"], "expert": r["expert"], "diagnosis": diagnosis(r), "disposition": r["disposition"], "cause": int(r["error_group"] or 0), "stay_min": RAW[r["id"]]["Length of stay_min"],
                                   "of": int((h == h[i]).sum()), "k": top_k((h == h[i]).sum()), "rank": {k: rank(v, h, i) for k, v in s.items()}, "news2": early(r), "listed_by": {k: float(v[two_][i]) for k, v in chance_.items()}}
            if two_ == 0:
                R["cases"][r["id"]]["rank_with_rule"] = {m: rank(told_[m + "_with_rule"], hosp, i) for m in MODELS}
R["intensive_care"] = [int(r["id"]) for r in A if r["disposition"] == 3]
# 二十九、漏掉高危急的 34 位分組來看：發燒的、專家寫生命徵象或意識的，各種做法找到幾位
def tally(pick):
    a, c = high & col(A, pick), high3 & col(C, pick)
    return {"n": int(a.sum() + c.sum())} | {k: int((listed[k] & a).sum() + (listed3[k] & c).sum()) for k in S} | {k: float(v[0][a].sum() + v[1][c].sum()) for k, v in chance_.items()}
fever, sign = lambda r: "fever" in r["complaint"].lower(), lambda r: int(r["error_group"] or 0) in (1, 5)
R["high_risk_groups"] = {"fever": tally(fever), "not_fever": tally(lambda r: not fever(r)), "vital_signs_or_consciousness": tally(sign), "other_causes": tally(lambda r: not sign(r))}
# 三十、漏掉緊急的 78 位裡，後來住院、手術、進加護病房或死亡的，各種做法找到幾位
q = pos & bad
R["missed_and_admitted"] = {"n": int(q.sum()), "chance": float(sum(q[hosp == h].mean() * top_k((hosp == h).sum()) for h in (False, True)))} | {k: int((listed[k] & q).sum()) for k in S} | {k: float(v[0][q].sum()) for k, v in chance_.items()}
# 三十一、把中樞痛 4 分以上的 40 人全部調到第 3 級，兩家急診的第 3 級各會變成幾人
R["central_pain4"]["level3_if_raised"] = {n: [int((hosp3 == h).sum()), int((hosp3 == h).sum() + (central & (hosp == h)).sum())] for n, h in (("local", False), ("regional", True))}
# 三十二、區域急診診斷寫著缺血性胸痛的病患，後來怎麼了
same_dx = [r for r in load() if r["hospital"] == "regional" and diagnosis(r).lower() == "ischaemic chest pain"]
R["ischaemic_chest_pain"] = {"n": len(same_dx), "ward_or_operation": sum(r["disposition"] in (2, 7) for r in same_dx), "discharged": [int(r["id"]) for r in same_dx if r["disposition"] == 1]}
# 三十三、一次檢傷花幾分鐘（中位數），六個人再看一次要多久
R["triage_minutes"] = {n: float(np.median([x for x in (RAW[r["id"]]["KTAS duration_min"] for r in load() if r["hospital"] == n) if isinstance(x, (int, float))])) for n in ("local", "regional")}
# 三十四、標籤檢查把轉院、自動離院也算進去，結論會不會變（第 4 級、專家也判第 4 級的人）
wide_bad, agree = np.isin(col(A, lambda r: r["disposition"]), (*BAD, 4, 5)), np.flatnonzero((exp == 4) & (level == 4))
R["label_check_wider"] = {}
for k, s in {**S, "age": age}.items():
    top = in_list(s[agree], hosp[agree])
    R["label_check_wider"][k] = {"high": [int(wide_bad[agree][top].sum()), int(top.sum())], "low": [int(wide_bad[agree][~top].sum()), int((~top).sum())]}
# 以下是第一輪全文審稿（人工智慧角度，AI 代理）以後補算的
from itertools import combinations
from analyse import GEMMA
from questions import level_probs
O = {m: outputs(f, everyone) for m, f in MODELS.items()}
urgent_ = lambda p: p[..., :3].sum(-1)
split = lambda o, b, orders=range(10): np.array([[level_probs(o[r["id"]][b][f"main_{i}"]) for i in orders] for r in A])      # 人 × 選項順序 × 五級
with open(os.path.join(H, "outputs", GEMMA + ".jsonl"), encoding="utf-8") as f:
    raw_gemma = {o["id"]: o["levels"] for o in map(json.loads, f)}
P10 = {m: split(o, "base") for m, o in O.items()} | {"gemma": np.array([raw_gemma[r["id"]] for r in A])}
say = lambda p: p.mean(1).argmax(1) + 1
# 三十五、十種選項順序拆開來看：說緊急的有幾人、AUROC、找到幾位、停在第幾關、同一位病患的緊急機率上下差多少
R["ten_orders"] = {}
for k, p in P10.items():
    u, each = urgent_(p), p.argmax(2) + 1
    g = [three_gates(u[:, i], pain, news, level, hosp, pos) for i in range(10)]
    R["ten_orders"][k] = {"says_urgent": (each <= 3).sum(0).tolist(), "over_triage": (each < exp[:, None]).mean(0).round(3).tolist(), "auroc": [round(x["auroc"], 3) for x in g], "found": [round(x["found"], 1) for x in g],
                          "stops_at": [next((i + 1 for i, y in enumerate(x["passed"]) if not y), 0) for x in g], "median_range": float(np.median(u.max(1) - u.min(1))), "brier": float(((u.mean(1) - pos) ** 2).mean())}
# 三十六、告訴模型護理師的級數以後：照答的有幾位、名額給了誰、機率變多少；第 4 級的人聽到 5 會怎樣
R["told_level"] = {}
for m, o in O.items():
    told, two4, two5 = split(o, "nurse"), split(o, "nurse", TWO), split(o, "nurse5", TWO)
    q4 = level == 4
    d = {"repeats": int((say(told) == level).sum()), "says4_of_level4": [int((say(P10[m])[q4] == 4).sum()), int((say(told)[q4] == 4).sum())], "says5_when_told5": [int((say(P10[m][:, list(TWO)]) == 5).sum()), int((say(two5) == 5).sum())],
         "level4_told_4_then_5": [float(urgent_(two4.mean(1))[q4].mean()), float(urgent_(two5.mean(1))[q4].mean())],
         "auroc_change_by_order": [round(strat_auc(urgent_(told[:, i]), pos, layer) - strat_auc(urgent_(P10[m][:, i]), pos, layer), 3) for i in range(10)]}
    for n, p in (("without", P10[m]), ("with", told)):
        u = urgent_(p.mean(1))
        t = in_list(u, hosp)
        d[n] = {"list_injury": int((t & injury).sum()), "found": int((t & pos).sum()), "mean_urgent": float(u.mean()), "brier": float(((u - pos) ** 2).mean())}
    R["told_level"][m] = d
# 三十七、把第 3 級的 445 人加回來一起排（只在同一家急診裡比）
Y, HH = np.concatenate([pos, col(C, lambda r: r["expert"]) <= 3]), np.concatenate([hosp, hosp3]).astype(int)
R["with_level3"] = {"n": len(Y), "urgent": int(Y.sum())} | {m: strat_auc(urgent(probs(o, A + C, "base")), Y, HH) for m, o in O.items()} | {"gemma": strat_auc(urgent(gemma(A + C)), Y, HH)}
# 三十八、改寫主訴那一項，只看真的換過字、又不是傷口的人
wound = col(A, lambda r: "wound" in r["complaint"].lower() or "lacer" in r["complaint"].lower())
real = ~col(A, lambda r: reworded(r["complaint"]) == "patient reports " + " ".join(r["complaint"].lower().split())) & ~wound
R["reworded_not_wound"] = {"n": int(real.sum()), "missed": int((real & pos).sum())} | {m: paired(urgent(probs(o, A, "perturbed", orders=TWO))[real], urgent(probs(o, A, "base", orders=TWO))[real], pos[real], level[real], hosp[real])["auroc"] for m, o in O.items()}
# 三十九、過度檢傷改用三類（第 1、2 級，第 3 級，第 4、5 級）來算，和 Taş 與 Yorgun 的算法一致
three = lambda x: np.select([x <= 2, x == 3], [1, 2], 3)
R["over_triage_three_classes"] = {k: float((three(say(p)) < three(exp)).mean()) for k, p in P10.items()}
# 四十、Winnow 和 Gemma 4 的名單重疊：隨機會重疊幾人，Winnow 自己的十種順序對半拆開又重疊幾人；d1 在區域急診把名額給了誰
half_lists = [int((in_list(urgent_(P10["winnow"][:, list(c)].mean(1)), hosp) & in_list(urgent_(P10["winnow"][:, [i for i in range(10) if i not in c]].mean(1)), hosp)).sum()) for c in combinations(range(10), 5)]
exact = col(A, lambda r: r["complaint"].strip().lower() == "open wound")
R["overlap"] = {"winnow_gemma": R["agreement"]["winnow_gemma_both_lists"], "chance": float(sum(top_k((hosp == h).sum()) ** 2 / (hosp == h).sum() for h in (False, True))), "winnow_split_half": [float(np.mean(half_lists)), min(half_lists), max(half_lists)]}
R["d1_regional_open_wound"] = {"n": int((exact & hosp).sum()), "listed": int((exact & hosp & in_list(S["d1"], hosp)).sum()), "places": top_k(int(hosp.sum()))}


# 四十一、表 1 的模擬換幾組亂數，連過兩關的機會差多少；人數放大幾倍才夠
def chance_two_gates(true_auc, times, seed, runs=4000, zc=2.2414):
    from statistics import NormalDist
    rng = np.random.default_rng(seed)
    M = {k: (n * times, m * times) for k, (n, m) in {(0, 4): (284, 28), (0, 5): (60, 2), (1, 4): (215, 41), (1, 5): (27, 7)}.items()}
    h_, l_ = (np.concatenate([np.full(n, k[i]) for k, (n, _) in M.items()]) for i in (0, 1))
    y = np.concatenate([np.arange(n) < m for n, m in M.values()])
    base = sum(top_k((h_ == k).sum()) * M[(k, 4)][1] / M[(k, 4)][0] for k in (0, 1))
    U, F = [], []
    for _ in range(0, runs, 250):
        x = rng.standard_normal((250, len(y))) + 2 ** .5 * NormalDist().inv_cdf(true_auc) * y
        a, c = 0, 0
        for h, l in M:
            q = (h_ == h) & (l_ == l)
            rk, z = x[:, q].argsort(1).argsort(1) + 1, y[q]
            a = a + (rk[:, z].sum(1) - z.sum() * (z.sum() + 1) / 2) / (~z).sum()
        s = x - 1e-3 * l_
        for h in (0, 1):
            i = np.flatnonzero(h_ == h)
            k = top_k(len(i))
            c = c + y[i[np.argpartition(-s[:, i], k, 1)[:, :k]]].sum(1)
        U.append(a / y.sum())
        F.append(c)
    u, f = np.concatenate(U), np.concatenate(F)
    return float((((u - .5) / u.std() > zc) & ((f - base) / f.std() > zc)).mean())


with ThreadPoolExecutor(6) as pool:
    jobs = [(a, 1, s) for a in (.60, .65) for s in range(8)] + [(.63, 2, 20), (.60, 2, 20), (.60, 3, 20)]
    got = dict(zip(jobs, pool.map(lambda j: round(chance_two_gates(*j), 3), jobs)))
R["power"] = {"same_size": {str(a): [got[(a, 1, s)] for s in range(8)] for a in (.60, .65)}, "0.63_double": got[(.63, 2, 20)], "0.60_double": got[(.60, 2, 20)], "0.60_triple": got[(.60, 3, 20)]}
# 以下是第一輪全文審稿（生物統計角度，AI 代理）以後補算的
from scipy.stats import binomtest, hypergeom, norm
rng_ = lambda i=0: np.random.default_rng(SEED + i)


def shuffled_p(s, flag, lay, times=20000):
    """在每一層裡把「漏掉」的標記隨機重排，看有幾次離 0.5 至少一樣遠（雙尾）。"""
    total, rng = np.zeros(times), rng_()
    for g in np.unique(lay):
        i = np.flatnonzero(lay == g)
        a = int(flag[i].sum())
        if a:
            r = np.array([(s[i] < v).sum() + ((s[i] == v).sum() + 1) / 2 for v in s[i]])
            total += (r[rng.random((times, len(i))).argsort(1)[:, :a]].sum(1) - a * (a + 1) / 2) / (len(i) - a)
    return float((np.sum(abs(total / flag.sum() - .5) >= abs(strat_auc(s, flag, lay) - .5) - 1e-12) + 1) / (times + 1))


# 四十二、外傷先拿掉，再看疼痛規則以外的原因漏掉的人排不排得出來
R["other_not_injury"] = {}
calm = ~injury & (~pos | other)
outside = other & ~np.isin(cause, (1, 5))                 # 錯誤原因寫的是檔案裡沒有的東西
for k, s in {**S, **told_, "pain": pain, "news2": news, "logistic": lr}.items():
    ww = resample(layer[calm], B, rng_())
    x = strat_auc(s[calm], other[calm], layer[calm], ww)
    d = {"n": int(calm.sum()), "to_find": int((calm & other).sum()), "auroc": strat_auc(s[calm], other[calm], layer[calm]), "ci95": ci(x, .95), "ci975": ci(x, .975), "p_shuffled": shuffled_p(s[calm], other[calm], layer[calm]),
         "by_hospital": [strat_auc(s[calm & (hosp == h)], other[calm & (hosp == h)], layer[calm & (hosp == h)]) for h in (False, True)]}
    m = ~injury & (~pos | outside)
    d["reason_not_in_file"] = {"to_find": int((m & outside).sum()), "auroc": strat_auc(s[m], outside[m], layer[m]), "ci95": ci(strat_auc(s[m], outside[m], layer[m], resample(layer[m], B, rng_())), .95)}
    R["other_not_injury"][k] = d
# 四十三、名單照舊 117 人，外傷一律排到最後：總共找到幾位，兩種原因各找到幾位
R["injury_last"] = {}
for k, s in {**S, **told_, "pain": level_first(pain, level), "news2": level_first(news, level), "logistic": lr}.items():
    t = s - 1e4 * injury
    R["injury_last"][k] = {n: list_hits(t, f, hosp) for n, f in (("all", pos), ("rule", rule), ("other", other), ("high_risk", high))}
R["injury_last"]["level_only"] = {n: list_hits(-level - 1e4 * injury, f, hosp) for n, f in (("all", pos), ("rule", rule), ("other", other), ("high_risk", high))}
# 四十四、離院動向分醫院來看。合起來的差距照 Mantel–Haenszel 的權重
R["disposition_by_hospital"] = {n: [[int((bad & f & (hosp == h)).sum()), int((f & (hosp == h)).sum())] for h in (False, True)] for n, f in (("pain_rule_errors", rule), ("other_errors", other), ("not_missed", ~pos))}
a_, b_ = R["disposition_by_hospital"]["pain_rule_errors"], R["disposition_by_hospital"]["other_errors"]
wt = [p[1] * q[1] / (p[1] + q[1]) for p, q in zip(a_, b_)]
dif = sum(w * (p[0] / p[1] - q[0] / q[1]) for w, p, q in zip(wt, a_, b_)) / sum(wt)
se = sum(w * w * (p[0] * (p[1] - p[0]) / p[1] ** 3 + q[0] * (q[1] - q[0]) / q[1] ** 3) for w, p, q in zip(wt, a_, b_)) ** .5 / sum(wt)
R["disposition_by_hospital"]["rule_minus_other"] = {"diff": dif, "ci95": [dif - 1.96 * se, dif + 1.96 * se]}
# 四十五、兩份名單比隨機挑選多找到幾位（主要名單找漏掉緊急的人，第 3 級名單找漏掉高危急的人）
random_hits = lambda flag, h, w: sum(w[:, (h == v) & flag].sum(1) * top_k((h == v).sum()) / (h == v).sum() for v in (False, True))
u1, u3 = np.ones((1, len(A)), int), np.ones((1, len(C)), int)
R["above_chance"] = {}
for k in S3:
    e = [list_hits(S[k], pos, hosp) - random_hits(pos, hosp, u1)[0], list_hits(S3[k], high3, hosp3) - random_hits(high3, hosp3, u3)[0]]
    b = [list_hits(S[k], pos, hosp, w=wA) - random_hits(pos, hosp, wA), list_hits(S3[k], high3, hosp3, w=wC) - random_hits(high3, hosp3, wC)]
    R["above_chance"][k] = {n: {"more": float(x), "ci95": ci(y, .95)} for n, x, y in (("main", e[0], b[0]), ("level3", e[1], b[1]), ("both", sum(e), sum(b)))} | {"found": [list_hits(S[k], pos, hosp), list_hits(S3[k], high3, hosp3)]}


# 四十六、高危急的 34 位，隨機挑選要找到這麼多（或這麼少）有多難
def luck(groups):
    """各份名單隨機挑選，合計找到 0、1、2……位的機率。"""
    p = np.ones(1)
    for flag, h in groups:
        for v in (False, True):
            n, m, k = int((h == v).sum()), int((flag & (h == v)).sum()), top_k(int((h == v).sum()))
            p = np.convolve(p, hypergeom(n, m, k).pmf(np.arange(m + 1)))
    return p
both_, third_ = luck(((high, hosp), (high3, hosp3))), luck(((high3, hosp3),))
R["high_risk_luck"] = {"at_least_14": float(both_[14:].sum()), "at_least_15": float(both_[15:].sum()), "at_most_4": float(both_[:5].sum()), "level3_at_least_11": float(third_[11:].sum()), "level3_at_least_13": float(third_[13:].sum())}
# 四十七、標籤檢查：外傷病患後來住院的本來就少，拿掉以後再比一次
def two_rates(a, n, b, m):
    """兩個比例的差與 95% 信賴區間（Newcombe）。"""
    w = [binomtest(x, y).proportion_ci(.95, "wilson") for x, y in ((a, n), (b, m))]
    d = a / n - b / m
    return {"counts": [[a, n], [b, m]], "diff": d, "ci95": [d - ((a / n - w[0].low) ** 2 + (w[1].high - b / m) ** 2) ** .5, d + ((w[0].high - a / n) ** 2 + (b / m - w[1].low) ** 2) ** .5]}
R["label_check_injury"] = {"admitted": {n: [int(bad[agree][f].sum()), int(f.sum())] for n, f in (("injury", injury[agree]), ("not_injury", ~injury[agree]))}}
for k, s in S.items():
    for n, i in (("all", agree), ("not_injury", agree[~injury[agree]])):
        t = in_list(s[i], hosp[i])
        R["label_check_injury"].setdefault(k, {})[n] = two_rates(int(bad[i][t].sum()), int(t.sum()), int(bad[i][~t].sum()), int((~t).sum()))
# 四十八、名單上的人幾歲
R["ages"] = {"all": float(np.median(age)), "missed": float(np.median(age[pos]))} | {k: float(np.median(age[in_list(s, hosp)])) for k, s in S.items()}


# 四十九、換一種不靠重抽的算法（DeLong）看兩個 AUROC 的差
def delong(a, b, flag, lay):
    d = v = 0
    for g in np.unique(lay):
        p, q = flag & (lay == g), ~flag & (lay == g)
        if p.any():
            w = p.sum() / flag.sum()
            M = [(x[p][:, None] > x[q][None]) + .5 * (x[p][:, None] == x[q][None]) for x in (a, b)]
            z = M[0] - M[1]
            d += w * z.mean()
            v += w * w * (z.mean(1).var(ddof=1) / p.sum() + z.mean(0).var(ddof=1) / q.sum())
    se = v ** .5
    return {"diff": float(d), "ci95": [float(d - 1.95996 * se), float(d + 1.95996 * se)], "p": float(2 * norm.sf(abs(d / se)))}
R["delong"] = {m: {b: delong(urgent(probs(o, A, b)), S[m], pos, layer) for b in ("nurse", "pain")} for m, o in O.items()}
R["delong"]["news2_minus_model_level3"] = {k: delong(news3, S3[k], high3, hosp3.astype(int)) for k in S3}
# 五十、34 位裡 NEWS2 比模型多找到的人數，換成成對的 McNemar 檢定；NEWS2 同分的人隨機排 2,000 次
R["mcnemar_news2"] = {}
nw = np.concatenate([chance_["news2"][0][high], chance_["news2"][1][high3]])
for k in S3:
    md, r_ = np.concatenate([listed[k][high], listed3[k][high3]]), rng_()
    ps = []
    for _ in range(2000):
        t = r_.random(len(nw)) < nw
        x, y = int((t & ~md).sum()), int((~t & md).sum())
        ps.append(binomtest(x, x + y).pvalue)
    R["mcnemar_news2"][k] = [float(np.median(ps)), *np.quantile(ps, [.05, .95]).round(3).tolist()]
# 五十一、第二關要看出多找 6.5 個百分點（Winnow 量到的差距），大約需要幾倍的人數
half_ = (json.load(open(os.path.join(H, "results", "results.json"), encoding="utf-8"))["models"]["winnow"]["gates"]["gate2"]["ci"])
se = (half_[1] - half_[0]) / 2 / norm.ppf(.9875)
R["gate2_size"] = {"se_points": se * 100} | {str(p): {"times": (se * (norm.ppf(.9875) + norm.ppf(.8)) / (p / 100)) ** 2, "people": 586 * (se * (norm.ppf(.9875) + norm.ppf(.8)) / (p / 100)) ** 2} for p in (5, 6.5, 10)}
# 五十二、圖 2 的邏輯迴歸也換成 97.5% 的信賴區間（沿用封存程式裡同一批重抽的值）
import analyse
kept = []
analyse.ci = lambda v, c: kept.append(v) or ci(v, c)
logistic(A, pos, level, hosp, pain, news)
analyse.ci = ci
R["logistic_ci"] = {"ci95": ci(kept[0], .95), "ci975": ci(kept[0], .975)}
# 五十三、表 8 的分組各排一份名單，主要名單上則是另一種分法：兩種算法各找到幾位
R["subgroup_on_main_list"] = {k: {n: int((listed[k] & pos & f).sum()) for n, f in (("local", ~hosp), ("regional", hosp), ("pain", pain > 0), ("no_pain", pain == 0))} for k in S}
# 五十四、腹部主訴裡沒有寫到痛的有幾人
belly = col(A, lambda r: bool(re.search(r"abd|epigast", r["complaint"].lower())))
mute = belly & ~col(A, lambda r: "pain" in r["complaint"].lower())
R["belly"] = {"n": int(belly.sum()), "missed": int((belly & pos).sum()), "without_the_word_pain": int(mute.sum()), "of_them_missed": int((mute & pos).sum())}
# 五十五、能力檢查的虛構病患，只留第 3 級和第 4、5 級來比，還分不分得開
made = json.load(open(os.path.join(H, "protocol", "check30_result.json"), encoding="utf-8"))["probs"]
ktas = np.array([x["ktas"] for x in json.load(open(os.path.join(H, "protocol", "cases30.json"), encoding="utf-8"))])
R["made_up_level3_vs_45"] = {k: strat_auc(np.array(p)[ktas >= 3][:, :3].sum(1), ktas[ktas >= 3] == 3, np.zeros(int((ktas >= 3).sum()))) for k, p in made.items()}
# 以下是兩位 AI 代理（急診護理、生物統計角度）複查時補算的
# 五十六、告訴模型護理師的級數以後，名單上第 5 級的人變成幾位；不是外傷的 409 人還排不排得好
R["told_level_list"] = {}
for m, o in O.items():
    s = {"without": S[m], "with": urgent(probs(o, A, "nurse"))}
    R["told_level_list"][m] = {n: {"level5": int((in_list(v, hosp) & (level == 5)).sum()), "level4": int((in_list(v, hosp) & (level == 4)).sum()), "not_injury_auroc": strat_auc(v[~injury], pos[~injury], layer[~injury])} for n, v in s.items()}
# 五十七、發燒的病患：漏掉高危急的 8 位和隨機挑選、NEWS2 相比；第 3 級發燒的人，組內排不排得出來，整群的分數又落在哪裡
hot, hot3 = high & col(A, fever), high3 & col(C, fever)
R["fever"] = {"chance": float(sum(hot[hosp == h].mean() * top_k((hosp == h).sum()) + hot3[hosp3 == h].mean() * top_k((hosp3 == h).sum()) for h in (False, True))), "mcnemar_news2": {},
              "diagnosis": sorted(diagnosis(r) for g, f in ((A, hot), (C, hot3)) for i, r in enumerate(g) if f[i])}
nf = np.concatenate([chance_["news2"][0][hot], chance_["news2"][1][hot3]])
place = lambda s, h: np.array([(s[h == h[i]] < s[i]).mean() + (s[h == h[i]] == s[i]).mean() / 2 for i in range(len(s))])   # 在自己醫院裡贏過幾成的人
f3 = col(C, fever)
for k in S3:
    md, r_ = np.concatenate([listed[k][hot], listed3[k][hot3]]), rng_()
    ps = []
    for _ in range(2000):
        t = r_.random(len(nf)) < nf
        x, y = int((t & ~md).sum()), int((~t & md).sum())
        ps.append(binomtest(x, x + y).pvalue if x + y else 1.)
    R["fever"]["mcnemar_news2"][k] = float(np.median(ps))
    R["fever"][k] = {"level3_n": int(f3.sum()), "level3_high_risk": int((f3 & high3).sum()), "level3_listed": int((listed3[k] & f3).sum()), "auroc_among_fever": strat_auc(S3[k][f3], high3[f3], hosp3[f3].astype(int)),
                     "median_place": float(np.median(place(S3[k], hosp3)[f3])), "main_list_n": int(col(A, fever).sum()), "main_list_listed": int((listed[k] & col(A, fever)).sum())}
R["fever"]["news2"] = {"auroc_among_fever": strat_auc(news3[f3], high3[f3], hosp3[f3].astype(int)), "median_place": float(np.median(place(news3, hosp3)[f3]))}
# 五十八、把第 3 級加回來一起排，再拿掉外傷
calm_ = ~np.concatenate([injury, injury3])
R["with_level3"]["not_injury"] = {"n": int(calm_.sum()), "urgent": int(Y[calm_].sum())} | {m: strat_auc(urgent(probs(o, A + C, "base"))[calm_], Y[calm_], HH[calm_]) for m, o in O.items()} | {"gemma": strat_auc(urgent(gemma(A + C))[calm_], Y[calm_], HH[calm_])}
# 五十九、外傷一律排到最後時，隨機挑選在兩種原因裡各會碰到幾位
flat = np.zeros(len(A)) - 1e4 * injury
R["injury_last"]["chance"] = {n: float(chance_in_list(flat, hosp)[f].sum()) for n, f in (("all", pos), ("rule", rule), ("other", other), ("high_risk", high))}
R["injury_last"]["chance_before"] = {n: float(chance_in_list(np.zeros(len(A)), hosp)[f].sum()) for n, f in (("all", pos), ("rule", rule), ("other", other), ("high_risk", high))}
# 六十、級數排序只排一次（同分的人抽籤決定先後），找到的人會差多少；名單全落在第 4 級，用超幾何分配直接算
one_draw = []
for h in (False, True):
    m = hosp == h
    n_, k_, y_ = int((m & (level == 4)).sum()), top_k(m.sum()), int((m & (level == 4) & pos).sum())
    assert k_ <= n_
    one_draw.append((k_ * y_ / n_, k_ * y_ / n_ * (1 - y_ / n_) * (n_ - k_) / (n_ - 1)))
R["level_only_one_draw"] = {"mean": sum(x[0] for x in one_draw), "sd": sum(x[1] for x in one_draw) ** .5, "sd_recall": sum(x[1] for x in one_draw) ** .5 / int(pos.sum())}
json.dump(R, open(os.path.join(H, "results", "posthoc.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("寫入 results/posthoc.json")
